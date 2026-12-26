//! Authoritative Z3 continuous-batching scheduler & lifecycle state machine.
//!
//! Single ownership guarantees:
//! - Every `RequestId` follows explicit `RequestState::can_transition_to()` rules.
//! - Native `seq_id` slots are tagged with monotonic `SeqSlot::generation` preventing stale reuse.
//! - Exactly-once terminal emission (`Completed` / `Cancelled` / `Failed`) and exactly-once
//!   KV + sequence slot reclamation.
//! - Bounded per-request output buffer (`VecDeque` + non-blocking `EventSink::try_send`):
//!   slow consumers pause only their own sequence, never block fast peers, and never hold a
//!   global lock across network I/O.

mod events;
mod lifecycle;
mod plan;
mod request;
mod step;

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::admission::{AdmissionController, ResourceBudget};
use super::backend::{BatchEngine, ExecStatsSnapshot};
use super::types::{
    AdmissionError, EventSink, FinishReason, RequestId, RequestSpec, RequestState, SchedulerConfig,
    SchedulerEvent, SchedulerFaultConfig, SchedulerSnapshot,
};
use request::ActiveRequest;

pub struct Scheduler<E: BatchEngine> {
    engine: E,
    cfg: SchedulerConfig,
    admission: AdmissionController,
    faults: SchedulerFaultConfig,
    next_req_id: u64,
    next_seq_gen: u64,
    seq_owner_gen: HashMap<i32, (RequestId, u64)>,
    queue: VecDeque<RequestId>,
    requests: HashMap<RequestId, ActiveRequest>,
    /// Bounded tail buffer for requests already reclaimed whose final SSE/channel events
    /// are still waiting for a slow consumer to drain.
    draining_tails: VecDeque<(Box<dyn EventSink>, VecDeque<SchedulerEvent>, Instant)>,
    decode_rr_cursor: usize,
    prefill_rr_cursor: usize,
    consecutive_decode_steps: usize,
    consecutive_prefill_steps: usize,
    seq_create_calls: u64,
    prev_exec_stats: ExecStatsSnapshot,
    snap: SchedulerSnapshot,
}

impl<E: BatchEngine> Scheduler<E> {
    pub fn new(engine: E, mut cfg: SchedulerConfig) -> Result<Self, String> {
        cfg.validate()?;
        let caps = engine.caps();
        cfg.max_batch_tokens = cfg.max_batch_tokens.min(caps.n_ubatch.max(1));
        cfg.prefill_chunk_size = cfg.prefill_chunk_size.min(cfg.max_batch_tokens.max(1));
        cfg.max_active_seqs = cfg.max_active_seqs.min(caps.n_seq_max.max(1));

        let budget = ResourceBudget {
            model_weight_gpu_bytes: caps.model_weight_gpu_bytes,
            model_weight_host_bytes: caps.model_weight_host_bytes,
            gpu_memory_budget_bytes: cfg.gpu_memory_budget_bytes,
            host_memory_budget_bytes: cfg.host_memory_budget_bytes,
            kv_reserved_gpu_bytes: caps.kv_reserved_gpu_bytes,
            kv_reserved_host_bytes: caps.kv_reserved_host_bytes,
            kv_alignment_padding_bytes: 0,
            compute_workspace_gpu_bytes: caps.compute_workspace_gpu_bytes,
            compute_workspace_cpu_bytes: caps.compute_workspace_cpu_bytes,
            temp_graph_buffer_bytes: caps.temp_graph_bytes,
            migration_staging_bytes: caps.migration_staging_bytes,
            kv_row_bytes_all_layers: caps.kv_row_bytes_all_layers,
            n_ctx: caps.n_ctx,
            n_seq_max: caps.n_seq_max,
            kv_token_capacity: caps.kv_token_capacity,
            paged_kv: caps.paged_kv,
            paged_block_size: caps.block_size,
        };
        let admission = AdmissionController::new(
            budget,
            cfg.max_active_seqs,
            cfg.conservative_output_reservation,
        );
        let prev_exec_stats = engine.exec_stats();
        let snap = SchedulerSnapshot {
            kv_reserved_gpu_bytes: caps.kv_reserved_gpu_bytes,
            kv_reserved_host_bytes: caps.kv_reserved_host_bytes,
            compute_workspace_gpu_bytes: caps.compute_workspace_gpu_bytes,
            compute_workspace_cpu_bytes: caps.compute_workspace_cpu_bytes,
            temp_graph_bytes: caps.temp_graph_bytes,
            migration_staging_bytes: caps.migration_staging_bytes,
            kv_tokens_capacity: caps.kv_token_capacity,
            paged_kv: caps.paged_kv,
            ..Default::default()
        };

        Ok(Self {
            engine,
            cfg,
            admission,
            faults: SchedulerFaultConfig::default(),
            next_req_id: 1,
            next_seq_gen: 1,
            seq_owner_gen: HashMap::new(),
            queue: VecDeque::new(),
            requests: HashMap::new(),
            draining_tails: VecDeque::new(),
            decode_rr_cursor: 0,
            prefill_rr_cursor: 0,
            consecutive_decode_steps: 0,
            consecutive_prefill_steps: 0,
            seq_create_calls: 0,
            prev_exec_stats,
            snap,
        })
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn engine(&self) -> &E {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut E {
        &mut self.engine
    }

    pub fn admission(&self) -> &AdmissionController {
        &self.admission
    }

    pub fn set_fault_config(&mut self, fc: SchedulerFaultConfig) {
        self.faults = fc;
    }

    pub fn has_pending_work(&self) -> bool {
        !self.queue.is_empty() || !self.requests.is_empty() || !self.draining_tails.is_empty()
    }

    pub fn active_count(&self) -> usize {
        self.requests
            .values()
            .filter(|r| {
                matches!(
                    r.state,
                    RequestState::Admitted | RequestState::Prefilling | RequestState::Decoding
                )
            })
            .count()
    }

    pub fn queued_count(&self) -> usize {
        self.queue.len()
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        let mut s = self.snap.clone();
        s.queued_reqs = self.queue.len();
        s.active_reqs = self.active_count();
        s.paused_backpressure_reqs = self
            .requests
            .values()
            .filter(|r| r.paused_since.is_some())
            .count();
        s.kv_tokens_reserved = self.admission.snapshot().kv_tokens_reserved;
        s.kv_tokens_committed = self.admission.snapshot().kv_tokens_committed;
        s.active_output_buffer_items = self
            .requests
            .values()
            .map(|r| r.pending_events.len())
            .sum::<usize>()
            + self
                .draining_tails
                .iter()
                .map(|(_, q, _)| q.len())
                .sum::<usize>();
        s
    }

    pub fn submit(
        &mut self,
        spec: RequestSpec,
        sink: Box<dyn EventSink>,
    ) -> Result<RequestId, AdmissionError> {
        self.snap.submitted_total += 1;

        if self.engine.is_invalid() {
            if let Err(e) = self.engine.recreate_context() {
                self.snap.rejected_total += 1;
                return Err(AdmissionError::EngineInvalid(e.to_string()));
            }
            let now = Instant::now();
            let stale_active: Vec<RequestId> = self
                .requests
                .values()
                .filter(|r| r.seq_slot.is_some())
                .map(|r| r.id)
                .collect();
            for rid in stale_active {
                self.finish_and_reclaim(
                    rid,
                    RequestState::Failed,
                    FinishReason::Error("context recreated after invalidation".to_string()),
                    now,
                    true,
                );
            }
            self.seq_owner_gen.clear();
            self.admission.reset_all();
            self.snap.context_recreations += 1;
            self.prev_exec_stats = self.engine.exec_stats();
        }

        // Reject permanently impossible requests immediately (never silently truncate or deadlock queue).
        if let Err(err) = self.admission.validate_request_permanently_admissible(
            spec.prompt_tokens.len(),
            spec.max_tokens,
            spec.sampling.base.temperature,
            spec.sampling.base.top_p,
            spec.sampling.base.min_p,
            spec.sampling.base.repeat_penalty,
        ) {
            self.snap.rejected_total += 1;
            return Err(err);
        }

        if self.queue.len() >= self.cfg.max_queue_depth {
            self.snap.rejected_total += 1;
            return Err(AdmissionError::QueueFull {
                capacity: self.cfg.max_queue_depth,
            });
        }

        let req_id = RequestId(self.next_req_id);
        self.next_req_id += 1;

        let req = ActiveRequest {
            id: req_id,
            state: RequestState::Queued,
            spec,
            sink,
            seq_slot: None,
            reserved_tokens: 0,
            committed_kv_tokens: 0,
            prefill_cursor: 0,
            prefill_chunks: 0,
            output_tokens: Vec::new(),
            pending_events: VecDeque::new(),
            paused_since: None,
            admitted_at: None,
            first_token_at: None,
            last_token_at: None,
            itl_sum_ms: 0.0,
            itl_max_ms: 0.0,
            itl_count: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            hol_skips: 0,
            terminal_emitted: false,
            reclaimed: false,
        };
        self.queue.push_back(req_id);
        self.requests.insert(req_id, req);
        Ok(req_id)
    }

    pub fn cancel(&mut self, req_id: RequestId) -> bool {
        if let Some(req) = self.requests.get_mut(&req_id) {
            req.spec.cancel_flag.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    pub fn cancel_all(&mut self) -> usize {
        let mut n = 0usize;
        for req in self.requests.values_mut() {
            req.spec.cancel_flag.store(true, Ordering::Release);
            n += 1;
        }
        n
    }
}
