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
use std::sync::Arc;
use std::time::Instant;

use super::admission::{AdmissionController, ResourceBudget};
use super::backend::{BatchEngine, ExecStatsSnapshot};
use super::policy::SafetyFloorHeadroom;
use super::prefix_cache::{
    evaluate_prefix_cache_support, validate_isolation_domain, PrefixCacheCompatKey,
    PrefixCacheConfig, PrefixCacheSupport, PrefixRadixCache,
};
#[cfg(any(test, debug_assertions))]
use super::types::SchedulerFaultConfig;
use super::types::{
    AdmissionError, DecisionReason, EventSink, FinishReason, RequestId, RequestSpec, RequestState,
    SchedulerConfig, SchedulerEvent, SchedulerSnapshot, SchedulingDecision, SeqSlot,
};
use request::ActiveRequest;

const ITL_RING_CAP: usize = 32;

pub struct Scheduler<E: BatchEngine> {
    engine: E,
    cfg: SchedulerConfig,
    admission: AdmissionController,
    #[cfg(any(test, debug_assertions))]
    faults: SchedulerFaultConfig,
    next_req_id: u64,
    next_seq_gen: u64,
    next_arrival_seq: u64,
    seq_owner_gen: HashMap<i32, (RequestId, u64)>,
    retained_prefix_slots: HashMap<i32, SeqSlot>,
    prefix_cache: Option<PrefixRadixCache>,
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
    itl_ring: [f64; ITL_RING_CAP],
    itl_ring_pos: usize,
    itl_ring_len: usize,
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
            kv_fragmentation_overhead_ratio: cfg.kv_fragmentation_overhead_ratio,
            pcie_transfer_cost_weight: cfg.pcie_transfer_cost_weight,
            ..ResourceBudget::default()
        };
        let admission = AdmissionController::new(
            budget,
            cfg.max_active_seqs,
            cfg.conservative_output_reservation,
        );
        let eff_kv_cap = admission.effective_kv_token_capacity();
        let prev_exec_stats = engine.exec_stats();
        let snap = SchedulerSnapshot {
            kv_reserved_gpu_bytes: caps.kv_reserved_gpu_bytes,
            kv_reserved_host_bytes: caps.kv_reserved_host_bytes,
            compute_workspace_gpu_bytes: caps.compute_workspace_gpu_bytes,
            compute_workspace_cpu_bytes: caps.compute_workspace_cpu_bytes,
            temp_graph_bytes: caps.temp_graph_bytes,
            migration_staging_bytes: caps.migration_staging_bytes,
            kv_tokens_capacity: eff_kv_cap,
            paged_kv: caps.paged_kv,
            effective_prefill_chunk_size: cfg.prefill_chunk_size,
            ..Default::default()
        };

        Ok(Self {
            engine,
            cfg,
            admission,
            #[cfg(any(test, debug_assertions))]
            faults: SchedulerFaultConfig::default(),
            next_req_id: 1,
            next_seq_gen: 1,
            next_arrival_seq: 1,
            seq_owner_gen: HashMap::new(),
            retained_prefix_slots: HashMap::new(),
            prefix_cache: None,
            queue: VecDeque::new(),
            requests: HashMap::new(),
            draining_tails: VecDeque::new(),
            decode_rr_cursor: 0,
            prefill_rr_cursor: 0,
            consecutive_decode_steps: 0,
            consecutive_prefill_steps: 0,
            seq_create_calls: 0,
            itl_ring: [0.0; ITL_RING_CAP],
            itl_ring_pos: 0,
            itl_ring_len: 0,
            prev_exec_stats,
            snap,
        })
    }

    /// Attach a lock-free `SafetyFloorHeadroom` bridge read during admission and step sizing.
    pub fn set_safety_floor_headroom(&mut self, headroom: Arc<SafetyFloorHeadroom>) {
        self.admission.set_safety_floor_headroom(headroom);
    }

    /// Enable the Z7.4a in-memory RadixAttention prefix cache using engine-derived capability gating.
    pub fn enable_prefix_cache(
        &mut self,
        cfg: PrefixCacheConfig,
        base_compat: PrefixCacheCompatKey,
        has_swa_non_paged: bool,
    ) -> Result<(), String> {
        let support = evaluate_prefix_cache_support(
            self.engine.caps().paged_kv,
            self.cfg.is_hybrid_recurrent,
            self.cfg.hybrid_checkpoint_verified,
            has_swa_non_paged,
        );
        let cache = PrefixRadixCache::new(cfg, base_compat, support).map_err(|e| e.to_string())?;
        self.clear_prefix_cache();
        self.prefix_cache = Some(cache);
        Ok(())
    }

    /// Attach a pre-constructed `PrefixRadixCache` (forcing `Unsupported` if engine is non-paged).
    pub fn set_prefix_cache(&mut self, mut cache: PrefixRadixCache) {
        if !self.engine.caps().paged_kv && cache.support().is_supported() {
            cache.set_support(PrefixCacheSupport::Unsupported {
                reason: "paged_kv disabled on active engine; falling back to uncached prefill"
                    .to_string(),
            });
        }
        self.clear_prefix_cache();
        self.prefix_cache = Some(cache);
    }

    pub fn prefix_cache(&self) -> Option<&PrefixRadixCache> {
        self.prefix_cache.as_ref()
    }

    pub fn prefix_cache_mut(&mut self) -> Option<&mut PrefixRadixCache> {
        self.prefix_cache.as_mut()
    }

    /// Drop all cached prefix entries and destroy any cache-owned retained sequence slots.
    pub fn clear_prefix_cache(&mut self) {
        let invalid = self.engine.is_invalid();
        if let Some(cache) = self.prefix_cache.as_mut() {
            let slots = cache.clear();
            for slot in slots {
                self.destroy_retained_prefix_slot(slot, invalid);
            }
        }
        let leftover: Vec<SeqSlot> = self.retained_prefix_slots.values().copied().collect();
        self.retained_prefix_slots.clear();
        for slot in leftover {
            if !invalid {
                let _ = self.engine.seq_destroy(slot.seq_id);
            }
            self.snap.seq_reclaim_count += 1;
        }
    }

    pub(super) fn destroy_retained_prefix_slot(&mut self, slot: SeqSlot, skip_engine_call: bool) {
        if self.retained_prefix_slots.get(&slot.seq_id).copied() == Some(slot) {
            self.retained_prefix_slots.remove(&slot.seq_id);
            if !skip_engine_call && !self.engine.is_invalid() {
                let _ = self.engine.seq_destroy(slot.seq_id);
            }
            self.snap.seq_reclaim_count += 1;
        }
    }

    pub(super) fn reclaim_prefix_slots(&mut self, slots: Vec<SeqSlot>) {
        let invalid = self.engine.is_invalid();
        for slot in slots {
            self.destroy_retained_prefix_slot(slot, invalid);
        }
    }

    pub(super) fn sync_prefix_pressure(&mut self) {
        let band = self.admission.pressure_band();
        let evicted = match self.prefix_cache.as_mut() {
            Some(cache) => cache.on_pressure_band(band),
            None => return,
        };
        self.reclaim_prefix_slots(evicted);
    }

    pub(super) fn clear_prefix_state_after_recreate(&mut self) {
        if let Some(cache) = self.prefix_cache.as_mut() {
            let _ = cache.clear();
        }
        self.retained_prefix_slots.clear();
    }

    /// Record a measured inter-token latency sample (ms) into the fixed-size zero-alloc ring.
    #[inline]
    pub fn record_itl_sample(&mut self, itl_ms: f64) {
        if itl_ms.is_finite() && itl_ms >= 0.0 {
            self.itl_ring[self.itl_ring_pos] = itl_ms;
            self.itl_ring_pos = (self.itl_ring_pos + 1) % ITL_RING_CAP;
            if self.itl_ring_len < ITL_RING_CAP {
                self.itl_ring_len += 1;
            }
        }
    }

    /// Compute rolling ITL p95 (ms) on the stack with zero heap allocation.
    pub fn rolling_itl_p95_ms(&self) -> Option<f64> {
        if self.itl_ring_len == 0 {
            return None;
        }
        let mut buf = [0.0f64; ITL_RING_CAP];
        let n = self.itl_ring_len;
        buf[..n].copy_from_slice(&self.itl_ring[..n]);
        let slice = &mut buf[..n];
        let p95_idx = ((n.saturating_mul(95)).div_ceil(100))
            .saturating_sub(1)
            .min(n - 1);
        slice.select_nth_unstable_by(p95_idx, |a, b| a.total_cmp(b));
        Some(slice[p95_idx])
    }

    #[inline]
    pub(super) fn record_decision(&mut self, reason: DecisionReason, req_id: u64, value: u32) {
        self.snap.decision_counters.record(reason);
        self.snap.last_decision = Some(SchedulingDecision {
            reason,
            req_id,
            value,
        });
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

    #[cfg(any(test, debug_assertions))]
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
        s.kv_tokens_capacity = self.admission.effective_kv_token_capacity();
        s.pressure_band = self.admission.pressure_band();
        s.rolling_itl_p95_ms = self.rolling_itl_p95_ms().unwrap_or(0.0);
        if let Some(cache) = self.prefix_cache.as_ref() {
            s.prefix_cache = cache.telemetry();
        }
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
            self.clear_prefix_state_after_recreate();
            self.admission.reset_all();
            self.snap.context_recreations += 1;
            self.prev_exec_stats = self.engine.exec_stats();
        }

        // Fail closed on reserved `"__private_seq_"` domains or conflicting compat-key domains.
        if let Some(cache) = self.prefix_cache.as_ref() {
            if let Err(err) = cache.resolve_compat_key(
                spec.isolation_domain.as_deref(),
                spec.prefix_compat_key.as_ref(),
            ) {
                self.snap.rejected_total += 1;
                self.record_decision(
                    DecisionReason::RejectedInvalid,
                    0,
                    spec.prompt_tokens.len() as u32,
                );
                return Err(AdmissionError::InvalidRequest(err.to_string()));
            }
        } else if let Err(err) = validate_isolation_domain(spec.isolation_domain.as_deref()) {
            self.snap.rejected_total += 1;
            self.record_decision(
                DecisionReason::RejectedInvalid,
                0,
                spec.prompt_tokens.len() as u32,
            );
            return Err(AdmissionError::InvalidRequest(err.to_string()));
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
            let reason = match err {
                AdmissionError::ContextExceeded { .. } => DecisionReason::RejectedContextExceeded,
                AdmissionError::MemoryBudgetExceeded { .. } => DecisionReason::RejectedKvCapacity,
                AdmissionError::QueueFull { .. } => DecisionReason::RejectedQueueFull,
                AdmissionError::InvalidRequest(_) | AdmissionError::EngineInvalid(_) => {
                    DecisionReason::RejectedInvalid
                }
            };
            self.record_decision(reason, 0, spec.prompt_tokens.len() as u32);
            return Err(err);
        }

        if self.queue.len() >= self.cfg.max_queue_depth {
            self.snap.rejected_total += 1;
            self.record_decision(
                DecisionReason::RejectedQueueFull,
                0,
                self.cfg.max_queue_depth as u32,
            );
            return Err(AdmissionError::QueueFull {
                capacity: self.cfg.max_queue_depth,
            });
        }

        let req_id = RequestId(self.next_req_id);
        self.next_req_id += 1;
        let arrival_seq = self.next_arrival_seq;
        self.next_arrival_seq += 1;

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
            arrival_seq,
            preemption_count: 0,
            priority_boost: 0,
            recomputing_from_prefix: false,
            offloaded_seq_id: None,
            offloaded_tokens: 0,
            prefix_cache_pin: None,
            prefix_cache_indexed: None,
            prefix_cache_hit: false,
            prefix_reused_tokens: 0,
            prefix_stats_recorded: false,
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
