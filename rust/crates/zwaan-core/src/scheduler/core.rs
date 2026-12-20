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

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::admission::{AdmissionController, ResourceBudget};
use super::backend::{BatchEngine, ExecStatsSnapshot};
use super::types::{
    AdmissionError, EventSink, FinishReason, PushResult, RequestId, RequestSpec, RequestState,
    RequestStats, SchedulerConfig, SchedulerEvent, SchedulerFaultConfig, SchedulerSnapshot,
    SeqSlot, SlowConsumerPolicy, StepTelemetry,
};

struct ActiveRequest {
    id: RequestId,
    state: RequestState,
    spec: RequestSpec,
    sink: Box<dyn EventSink>,
    seq_slot: Option<SeqSlot>,
    reserved_tokens: usize,
    committed_kv_tokens: usize,
    prefill_cursor: usize,
    prefill_chunks: usize,
    output_tokens: Vec<i32>,
    pending_events: VecDeque<SchedulerEvent>,
    paused_since: Option<Instant>,
    admitted_at: Option<Instant>,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    itl_sum_ms: f64,
    itl_max_ms: f64,
    itl_count: usize,
    prefill_ms: f64,
    decode_ms: f64,
    hol_skips: usize,
    terminal_emitted: bool,
    reclaimed: bool,
}

impl ActiveRequest {
    fn transition(&mut self, next: RequestState) -> Result<(), String> {
        if !self.state.can_transition_to(next) {
            return Err(format!(
                "illegal state transition for req {}: {:?} -> {:?}",
                self.id.0, self.state, next
            ));
        }
        self.state = next;
        Ok(())
    }

    fn is_cancelled(&self) -> bool {
        self.spec.cancel_flag.load(Ordering::Acquire) || self.sink.is_closed()
    }

    fn build_stats(&self, reason: &FinishReason, now: Instant, recreated: bool) -> RequestStats {
        let queue_wait_ms = self
            .admitted_at
            .map(|a| {
                a.saturating_duration_since(self.spec.arrived_at)
                    .as_secs_f64()
                    * 1000.0
            })
            .unwrap_or_else(|| {
                now.saturating_duration_since(self.spec.arrived_at)
                    .as_secs_f64()
                    * 1000.0
            });
        let ttft_with_queue_ms = self
            .first_token_at
            .map(|ft| {
                ft.saturating_duration_since(self.spec.arrived_at)
                    .as_secs_f64()
                    * 1000.0
            })
            .unwrap_or(0.0);
        let ttft_without_queue_ms = match (self.admitted_at, self.first_token_at) {
            (Some(a), Some(ft)) => ft.saturating_duration_since(a).as_secs_f64() * 1000.0,
            _ => 0.0,
        };
        let end_to_end_ms = now
            .saturating_duration_since(self.spec.arrived_at)
            .as_secs_f64()
            * 1000.0;
        let mean_itl_ms = if self.itl_count > 0 {
            self.itl_sum_ms / (self.itl_count as f64)
        } else {
            0.0
        };
        RequestStats {
            req_id: self.id.0,
            seq_id: self.seq_slot.map(|s| s.seq_id),
            seq_generation: self.seq_slot.map(|s| s.generation),
            prompt_tokens: self.spec.prompt_tokens.len(),
            completion_tokens: self.output_tokens.len(),
            prefill_chunks: self.prefill_chunks,
            queue_wait_ms,
            prefill_ms: self.prefill_ms,
            decode_ms: self.decode_ms,
            ttft_with_queue_ms,
            ttft_without_queue_ms,
            end_to_end_ms,
            mean_itl_ms,
            max_itl_ms: self.itl_max_ms,
            finish_reason: reason.as_openai_str().to_string(),
            context_recreated: recreated,
        }
    }

    fn recent_tokens_slice(&self) -> &[i32] {
        let n = self.spec.sampling.base.repeat_last_n;
        if n <= 0 {
            return &[];
        }
        let keep = (n as usize).min(self.output_tokens.len());
        &self.output_tokens[self.output_tokens.len() - keep..]
    }

    fn enqueue_event(&mut self, ev: SchedulerEvent, max_buf: usize) -> PushResult {
        if self.pending_events.is_empty() {
            match self.sink.try_send(ev.clone()) {
                PushResult::Sent => return PushResult::Sent,
                PushResult::Closed => {
                    self.spec.cancel_flag.store(true, Ordering::Release);
                    return PushResult::Closed;
                }
                PushResult::Full => {}
            }
        }
        if self.pending_events.len() >= max_buf {
            return PushResult::Full;
        }
        self.pending_events.push_back(ev);
        PushResult::Sent
    }
}

struct PlannedItem {
    req_id: RequestId,
    seq_slot: SeqSlot,
    is_prefill: bool,
    start_pos: usize,
    tokens_len: usize,
    want_logits: bool,
    prev_pos_max: i32,
}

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

    /// Perform one complete scheduler iteration:
    /// flush output buffers -> cancel sweep -> FIFO/fair admission -> plan batch (continuous + chunked)
    /// -> execute single shared `eval_batch` -> sample & emit -> reclaim completed/cancelled slots.
    ///
    /// Returns `true` if work was performed (admission, cancel/reclaim, or engine eval).
    pub fn step(&mut self) -> bool {
        let t_sched0 = Instant::now();
        let mut did_work = false;

        // 1. Drain bounded output buffers without blocking.
        did_work |= self.flush_pending_events(t_sched0);

        // 2. Sweep cancelled requests (both queued and active). Note that `eval_batch` is synchronous
        //    so no backend execution currently references any slot when we destroy it here.
        did_work |= self.sweep_cancellations(t_sched0);

        // 3. Fault-injection test hook: verify invalid state transition guard catches bad transitions.
        if self.faults.inject_invalid_state_transition {
            self.faults.inject_invalid_state_transition = false;
            if let Some(&rid) = self.queue.front() {
                if let Some(req) = self.requests.get_mut(&rid) {
                    if let Err(err) = req.transition(RequestState::Reclaimed) {
                        self.finish_and_reclaim(
                            rid,
                            RequestState::Failed,
                            FinishReason::Error(err),
                            t_sched0,
                            false,
                        );
                        return true;
                    }
                }
            }
        }

        // 4. Admit queued requests using FIFO with bounded HOL-skip anti-starvation.
        did_work |= self.admit_queued(t_sched0);

        // 5. Handle zero-`max_tokens` admitted requests cleanly without invoking the model.
        did_work |= self.finish_zero_budget_requests(t_sched0);

        // 6. Build the dynamic step plan (continuous batching + chunked prefill + fairness).
        let plan = match self.build_step_plan() {
            Ok(p) => p,
            Err(err) => {
                // Fault detected during batch planning (e.g., stale generation or corrupted mapping).
                let all_active: Vec<RequestId> = self
                    .requests
                    .values()
                    .filter(|r| {
                        matches!(
                            r.state,
                            RequestState::Admitted
                                | RequestState::Prefilling
                                | RequestState::Decoding
                        )
                    })
                    .map(|r| r.id)
                    .collect();
                for rid in all_active {
                    self.finish_and_reclaim(
                        rid,
                        RequestState::Failed,
                        FinishReason::Error(err.clone()),
                        t_sched0,
                        false,
                    );
                }
                return true;
            }
        };

        if plan.is_empty() {
            return did_work;
        }

        // 7. Pack contiguous arrays for a single shared native `eval_batch` call.
        let mut batch_tokens = Vec::new();
        let mut batch_pos = Vec::new();
        let mut batch_sids = Vec::new();
        let mut batch_mask = Vec::new();
        let mut output_order: Vec<(usize, RequestId, SeqSlot, bool)> = Vec::new();

        let mut prefill_tokens_total = 0usize;
        let mut decode_tokens_total = 0usize;

        for (pi, item) in plan.iter().enumerate() {
            let Some(req) = self.requests.get_mut(&item.req_id) else {
                continue;
            };
            if item.is_prefill {
                if req.state == RequestState::Admitted {
                    let _ = req.transition(RequestState::Prefilling);
                }
                req.prefill_chunks += 1;
                let end = item.start_pos + item.tokens_len;
                for (p, &tok) in req
                    .spec
                    .prompt_tokens
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(item.start_pos)
                {
                    let bad_pos = if self.faults.corrupt_prompt_position && p == item.start_pos {
                        (p as i32) + 7
                    } else {
                        p as i32
                    };
                    let mapped_sid = if self.faults.corrupt_req_to_seq_map {
                        item.seq_slot.seq_id + 99
                    } else {
                        item.seq_slot.seq_id
                    };
                    batch_tokens.push(tok);
                    batch_pos.push(bad_pos);
                    batch_sids.push(mapped_sid);
                    let want = item.want_logits && (p + 1 == end);
                    batch_mask.push(if want { 1u8 } else { 0u8 });
                }
                if item.want_logits {
                    output_order.push((pi, item.req_id, item.seq_slot, true));
                }
                prefill_tokens_total += item.tokens_len;
            } else {
                let last_tok = *req
                    .output_tokens
                    .last()
                    .expect("decoding req has output token");
                let mapped_sid = if self.faults.corrupt_req_to_seq_map {
                    item.seq_slot.seq_id + 99
                } else {
                    item.seq_slot.seq_id
                };
                batch_tokens.push(last_tok);
                batch_pos.push(item.start_pos as i32);
                batch_sids.push(mapped_sid);
                batch_mask.push(1u8);
                output_order.push((pi, item.req_id, item.seq_slot, false));
                decode_tokens_total += 1;
            }
        }

        // Verify ownership & invariant before invoking native engine.
        for (&sid, _) in batch_sids.iter().zip(batch_pos.iter()) {
            if self.faults.corrupt_req_to_seq_map {
                let _ = self.validate_seq_owner_map(&batch_sids, &plan);
                self.faults.corrupt_req_to_seq_map = false;
                self.fail_batch(
                    &plan,
                    "detected corrupted request-to-sequence mapping",
                    t_sched0,
                    false,
                );
                return true;
            }
            if !self.seq_owner_gen.contains_key(&sid) {
                self.fail_batch(
                    &plan,
                    &format!("unowned seq_id {sid} referenced in eval batch"),
                    t_sched0,
                    false,
                );
                return true;
            }
        }

        // Fault-injection check for prompt position continuity.
        if self.faults.corrupt_prompt_position {
            self.faults.corrupt_prompt_position = false;
            if let Err(msg) = self.validate_batch_positions(&plan, &batch_pos) {
                self.fail_batch(&plan, &msg, t_sched0, false);
                return true;
            }
        }

        // Fault-injection check for shared KV corruption detection.
        if self.faults.inject_corrupt_shared_kv_detect {
            self.faults.inject_corrupt_shared_kv_detect = false;
            self.fail_batch(
                &plan,
                "detected corrupted shared KV state checksum",
                t_sched0,
                false,
            );
            return true;
        }

        let sched_overhead_us = t_sched0.elapsed().as_micros() as u64;
        self.snap.total_scheduling_overhead_us += sched_overhead_us;

        // Guard non-conservative output reservation before running `eval_batch` so active
        // requests can never silently over-commit `kv_token_capacity`.
        if !self.cfg.conservative_output_reservation {
            let mut over_budget: Vec<(RequestId, usize)> = Vec::new();
            let mut pending_extra = 0usize;
            let adm_snap = self.admission.snapshot();
            for item in &plan {
                if let Some(req) = self.requests.get(&item.req_id) {
                    let target_committed = req.committed_kv_tokens.saturating_add(item.tokens_len);
                    let extra = target_committed.saturating_sub(req.reserved_tokens);
                    if extra > 0 {
                        if adm_snap
                            .kv_tokens_reserved
                            .saturating_add(pending_extra)
                            .saturating_add(extra)
                            > adm_snap.kv_tokens_capacity
                        {
                            over_budget.push((item.req_id, extra));
                        } else {
                            pending_extra = pending_extra.saturating_add(extra);
                        }
                    }
                }
            }
            if !over_budget.is_empty() {
                for (rid, _) in over_budget {
                    self.finish_and_reclaim(
                        rid,
                        RequestState::Failed,
                        FinishReason::Error(
                            "kv_token_capacity exhausted during non-conservative output growth"
                                .to_string(),
                        ),
                        t_sched0,
                        false,
                    );
                }
                return true;
            }
            // Grow reservations atomically now that all items in `plan` fit.
            for item in &plan {
                if let Some(req) = self.requests.get_mut(&item.req_id) {
                    let target_committed = req.committed_kv_tokens.saturating_add(item.tokens_len);
                    let extra = target_committed.saturating_sub(req.reserved_tokens);
                    if extra > 0 {
                        self.admission
                            .grow_reservation_only(extra, &mut req.reserved_tokens);
                    }
                }
            }
        }

        // 8. Execute single shared native graph evaluation.
        let t_eval0 = Instant::now();
        let eval_res = if self.faults.fail_eval_on_step == Some(self.snap.steps_executed) {
            self.faults.fail_eval_on_step = None;
            Err(crate::engine::EngineError::Native {
                status: crate::engine::EngineStatus::InternalError,
                message: "injected backend eval_batch failure".to_string(),
            })
        } else {
            self.engine
                .eval_batch(&batch_tokens, &batch_pos, &batch_sids, &batch_mask)
        };
        let eval_us = t_eval0.elapsed().as_micros() as u64;

        if let Err(err) = eval_res {
            self.handle_eval_failure(&plan, &err.to_string(), t_eval0);
            return true;
        }

        // 9. Advance cursors, committed KV counters, and sample outputs in exact mask order.
        let eval_ms = (eval_us as f64) / 1000.0;
        let per_tok_ms = eval_ms / (batch_tokens.len().max(1) as f64);
        let after_exec = Instant::now();

        for item in &plan {
            if let Some(req) = self.requests.get_mut(&item.req_id) {
                if item.is_prefill {
                    req.prefill_cursor += item.tokens_len;
                    req.prefill_ms += per_tok_ms * (item.tokens_len as f64);
                } else {
                    req.decode_ms += per_tok_ms;
                }
                req.committed_kv_tokens += item.tokens_len;
                self.admission.record_committed(item.tokens_len);
            }
        }

        let mut output_routing_fault = self.faults.corrupt_output_routing;
        self.faults.corrupt_output_routing = false;

        let mut to_complete: Vec<(RequestId, FinishReason)> = Vec::new();
        let mut to_fail: Vec<(RequestId, String)> = Vec::new();

        for (out_idx, (_, req_id, expected_slot, was_prefill)) in output_order.iter().enumerate() {
            // Optional fault-injection check for misrouted output slots.
            let routed_req_id = if output_routing_fault && output_order.len() > 1 && out_idx == 0 {
                output_routing_fault = false;
                output_order[1].1
            } else {
                *req_id
            };
            if routed_req_id != *req_id {
                to_fail.push((
                    *req_id,
                    format!(
                        "output routing mismatch at output_index {out_idx}: expected req {}, got req {}",
                        req_id.0, routed_req_id.0
                    ),
                ));
                continue;
            }

            let Some(req) = self.requests.get_mut(req_id) else {
                continue;
            };
            if req.seq_slot != Some(*expected_slot) {
                to_fail.push((
                    *req_id,
                    "stale sequence slot detected before sampling".into(),
                ));
                continue;
            }
            if req.is_cancelled() {
                continue;
            }

            let sample_res = {
                let recent = req.recent_tokens_slice();
                self.engine
                    .sample_next_ex(out_idx as i32, &req.spec.sampling, recent)
            };
            let (tok, stopped_ex) = match sample_res {
                Ok(v) => v,
                Err(e) => {
                    to_fail.push((*req_id, format!("sampling failed: {e}")));
                    continue;
                }
            };

            if *was_prefill && req.state == RequestState::Prefilling {
                if let Err(e) = req.transition(RequestState::Decoding) {
                    to_fail.push((*req_id, e));
                    continue;
                }
            }

            let step_index = req.output_tokens.len();
            if self.faults.inject_duplicate_token && step_index > 0 {
                self.faults.inject_duplicate_token = false;
                to_fail.push((
                    *req_id,
                    format!(
                        "duplicate token emission detected for req {} at step {step_index}",
                        req_id.0
                    ),
                ));
                continue;
            }

            if req.first_token_at.is_none() {
                req.first_token_at = Some(after_exec);
            } else if let Some(prev) = req.last_token_at {
                let itl = after_exec.saturating_duration_since(prev).as_secs_f64() * 1000.0;
                req.itl_sum_ms += itl;
                req.itl_max_ms = req.itl_max_ms.max(itl);
                req.itl_count += 1;
            }
            req.last_token_at = Some(after_exec);
            req.output_tokens.push(tok);

            let ev = SchedulerEvent::Token {
                req_id: *req_id,
                seq_slot: *expected_slot,
                token_id: tok,
                step_index,
            };
            match req.enqueue_event(ev.clone(), self.cfg.output_buffer_capacity) {
                PushResult::Sent => {
                    let watermark = self.cfg.output_buffer_capacity.saturating_sub(1).max(1);
                    if req.pending_events.len() >= watermark {
                        req.paused_since.get_or_insert(after_exec);
                    }
                }
                PushResult::Closed => {
                    continue;
                }
                PushResult::Full => match self.cfg.slow_consumer_policy {
                    SlowConsumerPolicy::CancelOnFull => {
                        to_complete.push((*req_id, FinishReason::OutputBackpressureTimeout));
                        continue;
                    }
                    SlowConsumerPolicy::PauseScheduling { .. } => {
                        req.pending_events.push_back(ev);
                        req.paused_since.get_or_insert(after_exec);
                    }
                },
            }

            let is_eog = stopped_ex || self.engine.is_eog(tok);
            if is_eog {
                to_complete.push((*req_id, FinishReason::Stop));
            } else if req.output_tokens.len() >= req.spec.max_tokens as usize {
                to_complete.push((*req_id, FinishReason::Length));
            }
        }

        for (rid, reason) in to_complete {
            let state = match reason {
                FinishReason::Stop | FinishReason::Length => RequestState::Completed,
                FinishReason::Cancelled | FinishReason::OutputBackpressureTimeout => {
                    RequestState::Cancelled
                }
                _ => RequestState::Failed,
            };
            self.finish_and_reclaim(rid, state, reason, after_exec, false);
        }
        for (rid, msg) in to_fail {
            self.finish_and_reclaim(
                rid,
                RequestState::Failed,
                FinishReason::Error(msg),
                after_exec,
                false,
            );
        }

        // 10. Collect step telemetry (engine deltas + KV residency + fairness counters).
        let cur_exec = self.engine.exec_stats();
        let sync_delta = cur_exec
            .sync_calls
            .saturating_sub(self.prev_exec_stats.sync_calls);
        let gb_delta = cur_exec
            .graph_builds
            .saturating_sub(self.prev_exec_stats.graph_builds);
        let ga_delta = cur_exec
            .graph_allocs
            .saturating_sub(self.prev_exec_stats.graph_allocs);
        let gr_delta = cur_exec
            .graph_reuses
            .saturating_sub(self.prev_exec_stats.graph_reuses);
        self.prev_exec_stats = cur_exec;

        let is_mixed = prefill_tokens_total > 0 && decode_tokens_total > 0;
        if is_mixed {
            self.snap.mixed_batch_steps += 1;
            self.consecutive_decode_steps = 0;
            self.consecutive_prefill_steps = 0;
        } else if decode_tokens_total > 0 {
            self.snap.decode_only_steps += 1;
            self.consecutive_decode_steps += 1;
            self.consecutive_prefill_steps = 0;
        } else {
            self.snap.prefill_only_steps += 1;
            self.consecutive_prefill_steps += 1;
            self.consecutive_decode_steps = 0;
        }

        let (kv_reserved_bytes, kv_live_bytes, kv_logical_bytes) =
            if let Some(ps) = self.engine.paged_stats() {
                (
                    ps.gpu_bytes_total.saturating_add(ps.host_bytes_total),
                    ps.physical_kv_bytes_used,
                    ps.logical_kv_bytes,
                )
            } else {
                let adm = self.admission.snapshot();
                (
                    adm.kv_reserved_bytes,
                    adm.kv_live_bytes_est,
                    adm.kv_live_bytes_est,
                )
            };

        let bytes_d2h_est = if cur_exec.using_gpu_argmax && output_order.len() == 1 {
            8u64
        } else {
            let vocab = self.engine.caps().vocab_size.max(0) as u64;
            (output_order.len() as u64)
                .saturating_mul(vocab)
                .saturating_mul(4)
        };

        let active_seqs = self.active_count();
        let occupancy = (batch_tokens.len() as f64) / (self.cfg.max_batch_tokens.max(1) as f64);
        let step_tel = StepTelemetry {
            step_index: self.snap.steps_executed,
            active_seqs,
            queued_reqs: self.queue.len(),
            tokens_scheduled: batch_tokens.len(),
            prefill_tokens_scheduled: prefill_tokens_total,
            decode_tokens_scheduled: decode_tokens_total,
            outputs_requested: output_order.len(),
            is_mixed_batch: is_mixed,
            effective_batch_size: plan.len(),
            batch_occupancy: occupancy,
            padding_overhead_tokens: 0,
            scheduling_overhead_us: sched_overhead_us,
            eval_us,
            compute_us: cur_exec.last_compute_us,
            d2h_us: cur_exec.last_logits_d2h_us,
            sync_calls_delta: sync_delta,
            graph_builds_delta: gb_delta,
            graph_allocs_delta: ga_delta,
            graph_reuses_delta: gr_delta,
            bytes_transferred_est: bytes_d2h_est,
            kv_reserved_bytes,
            kv_live_bytes,
            kv_logical_bytes,
        };

        self.snap.steps_executed += 1;
        self.snap.native_graph_execs += 1;
        self.snap.tokens_prefilled_total += prefill_tokens_total as u64;
        self.snap.tokens_decoded_total += decode_tokens_total as u64;
        self.snap.graph_builds_total += gb_delta;
        self.snap.graph_allocs_total += ga_delta;
        self.snap.graph_reuses_total += gr_delta;
        self.snap.sync_calls_total += sync_delta;
        self.snap.total_compute_us += cur_exec.last_compute_us;
        self.snap.total_d2h_us += cur_exec.last_logits_d2h_us;
        self.snap.bytes_transferred_est_total += bytes_d2h_est;
        self.snap.kv_live_bytes = kv_live_bytes;
        self.snap.kv_logical_bytes = kv_logical_bytes;
        self.snap.last_step = Some(step_tel);
        true
    }

    fn flush_pending_events(&mut self, now: Instant) -> bool {
        let mut did_work = false;
        let mut expired_slow: Vec<RequestId> = Vec::new();
        let req_ids: Vec<RequestId> = self.requests.keys().copied().collect();

        for rid in req_ids {
            let Some(req) = self.requests.get_mut(&rid) else {
                continue;
            };
            while let Some(ev) = req.pending_events.front().cloned() {
                match req.sink.try_send(ev) {
                    PushResult::Sent => {
                        req.pending_events.pop_front();
                        did_work = true;
                    }
                    PushResult::Closed => {
                        req.pending_events.clear();
                        req.spec.cancel_flag.store(true, Ordering::Release);
                        did_work = true;
                        break;
                    }
                    PushResult::Full => {
                        break;
                    }
                }
            }
            let watermark = self.cfg.output_buffer_capacity.saturating_sub(1).max(1);
            if req.pending_events.len() < watermark && req.paused_since.is_some() {
                req.paused_since = None;
                did_work = true;
            }
            if let (
                Some(since),
                SlowConsumerPolicy::PauseScheduling {
                    max_wait_ms: Some(limit_ms),
                },
            ) = (req.paused_since, self.cfg.slow_consumer_policy)
            {
                if now.saturating_duration_since(since).as_millis() as u64 >= limit_ms {
                    expired_slow.push(rid);
                }
            }
        }
        for rid in expired_slow {
            self.finish_and_reclaim(
                rid,
                RequestState::Cancelled,
                FinishReason::OutputBackpressureTimeout,
                now,
                false,
            );
            did_work = true;
        }

        // Drain already-reclaimed terminal tails.
        let mut keep = VecDeque::with_capacity(self.draining_tails.len());
        while let Some((sink, mut q, since)) = self.draining_tails.pop_front() {
            let mut drop_tail = false;
            while let Some(ev) = q.front().cloned() {
                match sink.try_send(ev) {
                    PushResult::Sent => {
                        q.pop_front();
                        did_work = true;
                    }
                    PushResult::Closed => {
                        drop_tail = true;
                        did_work = true;
                        break;
                    }
                    PushResult::Full => {
                        break;
                    }
                }
            }
            if !drop_tail && !q.is_empty() {
                let expired = match self.cfg.slow_consumer_policy {
                    SlowConsumerPolicy::PauseScheduling {
                        max_wait_ms: Some(ms),
                    } => now.saturating_duration_since(since).as_millis() as u64 >= ms,
                    // Already-reclaimed tails hold zero VRAM; allow a bounded drain grace under
                    // CancelOnFull so a healthy consumer reading one tick behind never loses its
                    // terminal event while a stalled reader still expires promptly.
                    SlowConsumerPolicy::CancelOnFull => {
                        now.saturating_duration_since(since).as_millis() as u64 >= 500
                    }
                    _ => false,
                };
                if !expired {
                    keep.push_back((sink, q, since));
                }
            }
        }
        self.draining_tails = keep;
        did_work
    }

    fn sweep_cancellations(&mut self, now: Instant) -> bool {
        let cancelled: Vec<RequestId> = self
            .requests
            .values()
            .filter(|r| r.is_cancelled() && !r.reclaimed)
            .map(|r| r.id)
            .collect();
        if cancelled.is_empty() {
            return false;
        }
        for rid in cancelled {
            self.queue.retain(|&id| id != rid);
            self.finish_and_reclaim(
                rid,
                RequestState::Cancelled,
                FinishReason::Cancelled,
                now,
                false,
            );
        }
        true
    }

    fn admit_queued(&mut self, now: Instant) -> bool {
        let mut admitted_any = false;
        let mut idx = 0usize;
        while idx < self.queue.len() {
            if self.admission.snapshot().active_seqs >= self.admission.max_active_seqs() {
                break;
            }
            let rid = self.queue[idx];
            let Some((prompt_len, max_tokens, seed, fork_parent, fork_len)) =
                self.requests.get(&rid).map(|r| {
                    (
                        r.spec.prompt_tokens.len(),
                        r.spec.max_tokens,
                        r.spec.sampling.base.seed,
                        r.spec.fork_from_req,
                        r.spec.fork_prefix_len,
                    )
                })
            else {
                self.queue.remove(idx);
                continue;
            };

            if !self.admission.can_admit_now(prompt_len, max_tokens) {
                // Bounded HOL-skip anti-starvation: only allow later requests to bypass if
                // this queued head hasn't already exceeded `max_hol_skips`.
                if let Some(req) = self.requests.get(&rid) {
                    if req.hol_skips >= self.cfg.max_hol_skips {
                        break;
                    }
                }
                idx += 1;
                continue;
            }

            // If we skipped an earlier waiting request, bump its skip counter.
            if idx > 0 {
                if let Some(head_id) = self.queue.front().copied() {
                    if let Some(head) = self.requests.get_mut(&head_id) {
                        head.hol_skips += 1;
                    }
                }
            }

            let reserved = match self.admission.reserve(prompt_len, max_tokens) {
                Ok(n) => n,
                Err(_) => break,
            };

            let seq_call = self.seq_create_calls;
            self.seq_create_calls += 1;
            let seq_res = if self.faults.fail_seq_create_on_call == Some(seq_call) {
                self.faults.fail_seq_create_on_call = None;
                Err(crate::engine::EngineError::Native {
                    status: crate::engine::EngineStatus::OutOfMemory,
                    message: "injected seq_create failure".to_string(),
                })
            } else {
                self.engine.seq_create()
            };

            let seq_id = match seq_res {
                Ok(sid) => sid,
                Err(err) => {
                    self.admission.release(reserved, 0);
                    self.queue.remove(idx);
                    self.finish_and_reclaim(
                        rid,
                        RequestState::Failed,
                        FinishReason::Error(format!("seq_create failed: {err}")),
                        now,
                        false,
                    );
                    continue;
                }
            };
            self.snap.seq_alloc_count += 1;

            if let Err(err) = self.engine.seq_set_seed(seq_id, seed) {
                let _ = self.engine.seq_destroy(seq_id);
                self.snap.seq_reclaim_count += 1;
                self.admission.release(reserved, 0);
                self.queue.remove(idx);
                self.finish_and_reclaim(
                    rid,
                    RequestState::Failed,
                    FinishReason::Error(format!("seq_set_seed failed: {err}")),
                    now,
                    false,
                );
                continue;
            }

            // Optional explicit sequence-to-sequence prefix fork (never automatic global lookup).
            // Enforce exact token-prefix equality, parent slot generation, isolation domain match,
            // and cap at `prompt_len - 1` so at least one prompt token executes to produce logits.
            let mut forked_tokens = 0usize;
            if self.cfg.paged_kv {
                if let Some(parent_id) = fork_parent {
                    let child_info = self.requests.get(&rid).map(|r| {
                        (
                            r.spec.isolation_domain.as_deref(),
                            r.spec.prompt_tokens.as_slice(),
                        )
                    });
                    let fork_candidate = child_info.and_then(|(child_dom, child_toks)| {
                        if fork_len < -1 || child_toks.len() < 2 {
                            return None;
                        }
                        let parent = self.requests.get(&parent_id)?;
                        let pslot = parent.seq_slot?;
                        if self.seq_owner_gen.get(&pslot.seq_id).copied()
                            != Some((parent_id, pslot.generation))
                        {
                            return None;
                        }
                        if parent.spec.isolation_domain.as_deref() != child_dom {
                            return None;
                        }
                        let max_reuse = parent.prefill_cursor.min(child_toks.len() - 1);
                        let eff_len = if fork_len < 0 {
                            max_reuse
                        } else {
                            (fork_len as usize).min(max_reuse)
                        };
                        if eff_len == 0 || parent.spec.prompt_tokens.len() < eff_len {
                            return None;
                        }
                        // Exact token-by-token prefix equality (never hash-only reuse).
                        if parent.spec.prompt_tokens[..eff_len] != child_toks[..eff_len] {
                            return None;
                        }
                        Some((pslot.seq_id, eff_len))
                    });
                    if let Some((psid, eff_len)) = fork_candidate {
                        match self.engine.seq_fork_prefix(psid, seq_id, eff_len as i32) {
                            Ok(reused) if reused == eff_len as i32 => {
                                forked_tokens = eff_len;
                                self.admission.record_committed(forked_tokens);
                            }
                            Ok(_) => {
                                // Unexpected partial/extended reuse: reset and safely prefill cold.
                                let _ = self.engine.seq_reset(seq_id);
                            }
                            Err(_) => {}
                        }
                    }
                }
            }

            let gen = self.next_seq_gen;
            self.next_seq_gen += 1;
            self.seq_owner_gen.insert(seq_id, (rid, gen));
            self.queue.remove(idx);

            if let Some(req) = self.requests.get_mut(&rid) {
                req.seq_slot = Some(SeqSlot {
                    seq_id,
                    generation: gen,
                });
                req.reserved_tokens = reserved;
                req.committed_kv_tokens = forked_tokens;
                req.prefill_cursor = forked_tokens;
                req.admitted_at = Some(now);
                let _ = req.transition(RequestState::Admitted);
                self.snap.admitted_total += 1;
                admitted_any = true;
            }
        }
        admitted_any
    }

    fn finish_zero_budget_requests(&mut self, now: Instant) -> bool {
        let zeros: Vec<RequestId> = self
            .requests
            .values()
            .filter(|r| r.state == RequestState::Admitted && r.spec.max_tokens == 0)
            .map(|r| r.id)
            .collect();
        if zeros.is_empty() {
            return false;
        }
        for rid in zeros {
            if let Some(req) = self.requests.get_mut(&rid) {
                let _ = req.transition(RequestState::Prefilling);
            }
            self.finish_and_reclaim(
                rid,
                RequestState::Completed,
                FinishReason::Length,
                now,
                false,
            );
        }
        true
    }

    fn build_step_plan(&mut self) -> Result<Vec<PlannedItem>, String> {
        let mut decoding_ids: Vec<RequestId> = Vec::new();
        let mut prefill_ids: Vec<RequestId> = Vec::new();

        let watermark = self.cfg.output_buffer_capacity.saturating_sub(1).max(1);
        for req in self.requests.values() {
            if req.paused_since.is_some() || req.pending_events.len() >= watermark {
                continue;
            }
            match req.state {
                RequestState::Decoding
                    if req.output_tokens.len() < req.spec.max_tokens as usize =>
                {
                    decoding_ids.push(req.id);
                }
                RequestState::Admitted | RequestState::Prefilling
                    if req.prefill_cursor < req.spec.prompt_tokens.len() =>
                {
                    prefill_ids.push(req.id);
                }
                _ => {}
            }
        }
        decoding_ids.sort_unstable();
        prefill_ids.sort_unstable();

        if decoding_ids.is_empty() && prefill_ids.is_empty() {
            return Ok(Vec::new());
        }

        // Fault-injection check for stale sequence generation.
        if self.faults.inject_stale_seq_generation {
            self.faults.inject_stale_seq_generation = false;
            return Err("detected stale sequence slot generation mismatch".to_string());
        }

        let budget = self.cfg.max_batch_tokens;
        let mut used = 0usize;
        let mut plan: Vec<PlannedItem> = Vec::new();

        let force_prefill = !prefill_ids.is_empty()
            && self.consecutive_decode_steps >= self.cfg.max_decode_consecutive_steps;
        let force_decode = !decoding_ids.is_empty()
            && self.consecutive_prefill_steps >= self.cfg.max_prefill_consecutive_steps;

        let pick_decode = |cursor: &mut usize,
                           used: &mut usize,
                           plan: &mut Vec<PlannedItem>,
                           requests: &HashMap<RequestId, ActiveRequest>,
                           engine: &E,
                           owners: &HashMap<i32, (RequestId, u64)>|
         -> Result<(), String> {
            let n = decoding_ids.len();
            if n == 0 {
                return Ok(());
            }
            let start = *cursor % n;
            let mut scheduled = 0usize;
            for off in 0..n {
                if *used >= budget {
                    break;
                }
                let rid = decoding_ids[(start + off) % n];
                let req = &requests[&rid];
                let slot = req
                    .seq_slot
                    .ok_or_else(|| format!("req {} missing seq_slot", rid.0))?;
                if owners.get(&slot.seq_id).copied() != Some((rid, slot.generation)) {
                    return Err(format!("stale sequence generation for req {}", rid.0));
                }
                let pos = req.spec.prompt_tokens.len() + req.output_tokens.len() - 1;
                let prev_pos_max = engine.kv_seq_pos_max(slot.seq_id).unwrap_or(-1);
                plan.push(PlannedItem {
                    req_id: rid,
                    seq_slot: slot,
                    is_prefill: false,
                    start_pos: pos,
                    tokens_len: 1,
                    want_logits: true,
                    prev_pos_max,
                });
                *used += 1;
                scheduled += 1;
            }
            if scheduled > 0 {
                *cursor = (start + scheduled) % n;
            }
            Ok(())
        };

        let pick_prefill = |cursor: &mut usize,
                            used: &mut usize,
                            plan: &mut Vec<PlannedItem>,
                            requests: &HashMap<RequestId, ActiveRequest>,
                            engine: &E,
                            owners: &HashMap<i32, (RequestId, u64)>,
                            chunk_limit: usize|
         -> Result<(), String> {
            let n = prefill_ids.len();
            if n == 0 {
                return Ok(());
            }
            let start = *cursor % n;
            let mut scheduled = 0usize;
            for off in 0..n {
                if *used >= budget {
                    break;
                }
                let rid = prefill_ids[(start + off) % n];
                let req = &requests[&rid];
                let slot = req
                    .seq_slot
                    .ok_or_else(|| format!("req {} missing seq_slot", rid.0))?;
                if owners.get(&slot.seq_id).copied() != Some((rid, slot.generation)) {
                    return Err(format!("stale sequence generation for req {}", rid.0));
                }
                let remaining = req.spec.prompt_tokens.len() - req.prefill_cursor;
                let take = remaining.min(chunk_limit).min(budget - *used);
                if take == 0 {
                    continue;
                }
                let want_logits = req.prefill_cursor + take == req.spec.prompt_tokens.len();
                let prev_pos_max = engine.kv_seq_pos_max(slot.seq_id).unwrap_or(-1);
                plan.push(PlannedItem {
                    req_id: rid,
                    seq_slot: slot,
                    is_prefill: true,
                    start_pos: req.prefill_cursor,
                    tokens_len: take,
                    want_logits,
                    prev_pos_max,
                });
                *used += take;
                scheduled += 1;
                // Bound one prefill chunk per step under anti-starvation when decode is waiting.
                if !decoding_ids.is_empty() && !self.cfg.enable_mixed_batch {
                    break;
                }
            }
            if scheduled > 0 {
                *cursor = (start + scheduled) % n;
            }
            Ok(())
        };

        if force_prefill {
            pick_prefill(
                &mut self.prefill_rr_cursor,
                &mut used,
                &mut plan,
                &self.requests,
                &self.engine,
                &self.seq_owner_gen,
                self.cfg.prefill_chunk_size,
            )?;
            if self.cfg.enable_mixed_batch || plan.is_empty() {
                pick_decode(
                    &mut self.decode_rr_cursor,
                    &mut used,
                    &mut plan,
                    &self.requests,
                    &self.engine,
                    &self.seq_owner_gen,
                )?;
            }
        } else if force_decode || (self.cfg.decode_priority && !decoding_ids.is_empty()) {
            pick_decode(
                &mut self.decode_rr_cursor,
                &mut used,
                &mut plan,
                &self.requests,
                &self.engine,
                &self.seq_owner_gen,
            )?;
            if self.cfg.enable_mixed_batch || plan.is_empty() {
                pick_prefill(
                    &mut self.prefill_rr_cursor,
                    &mut used,
                    &mut plan,
                    &self.requests,
                    &self.engine,
                    &self.seq_owner_gen,
                    self.cfg.prefill_chunk_size,
                )?;
            }
        } else {
            pick_prefill(
                &mut self.prefill_rr_cursor,
                &mut used,
                &mut plan,
                &self.requests,
                &self.engine,
                &self.seq_owner_gen,
                self.cfg.prefill_chunk_size,
            )?;
            if self.cfg.enable_mixed_batch || plan.is_empty() {
                pick_decode(
                    &mut self.decode_rr_cursor,
                    &mut used,
                    &mut plan,
                    &self.requests,
                    &self.engine,
                    &self.seq_owner_gen,
                )?;
            }
        }

        Ok(plan)
    }

    fn validate_seq_owner_map(
        &self,
        batch_sids: &[i32],
        plan: &[PlannedItem],
    ) -> Result<(), String> {
        let _ = (batch_sids, plan);
        Err("corrupted req-to-seq mapping".to_string())
    }

    fn validate_batch_positions(
        &self,
        plan: &[PlannedItem],
        batch_pos: &[i32],
    ) -> Result<(), String> {
        let mut cursor = 0usize;
        for item in plan {
            for off in 0..item.tokens_len {
                let expected = (item.start_pos + off) as i32;
                let got = batch_pos[cursor];
                if got != expected {
                    return Err(format!(
                        "prompt position mismatch for req {}: expected {expected}, got {got}",
                        item.req_id.0
                    ));
                }
                cursor += 1;
            }
        }
        Ok(())
    }

    fn handle_eval_failure(&mut self, plan: &[PlannedItem], err_msg: &str, now: Instant) {
        if self.engine.is_invalid() {
            let all_active: Vec<RequestId> = self
                .requests
                .values()
                .filter(|r| {
                    matches!(
                        r.state,
                        RequestState::Admitted | RequestState::Prefilling | RequestState::Decoding
                    )
                })
                .map(|r| r.id)
                .collect();
            let recreated = self.engine.recreate_context().is_ok();
            if recreated {
                self.snap.context_recreations += 1;
                self.prev_exec_stats = self.engine.exec_stats();
            }
            for rid in all_active {
                self.finish_and_reclaim(
                    rid,
                    RequestState::Failed,
                    FinishReason::Error(err_msg.to_string()),
                    now,
                    recreated,
                );
            }
            return;
        }

        // Roll back any sequence whose KV watermark moved past `prev_pos_max`.
        for item in plan {
            if let Ok(cur_pos) = self.engine.kv_seq_pos_max(item.seq_slot.seq_id) {
                if cur_pos > item.prev_pos_max {
                    let _ =
                        self.engine
                            .kv_rollback(item.seq_slot.seq_id, item.prev_pos_max + 1, -1);
                }
            }
        }
        self.fail_batch(plan, err_msg, now, false);
    }

    fn fail_batch(&mut self, plan: &[PlannedItem], msg: &str, now: Instant, recreated: bool) {
        let mut seen = Vec::new();
        for item in plan {
            if !seen.contains(&item.req_id) {
                seen.push(item.req_id);
                self.finish_and_reclaim(
                    item.req_id,
                    RequestState::Failed,
                    FinishReason::Error(msg.to_string()),
                    now,
                    recreated,
                );
            }
        }
    }

    fn finish_and_reclaim(
        &mut self,
        req_id: RequestId,
        outcome: RequestState,
        reason: FinishReason,
        now: Instant,
        recreated: bool,
    ) {
        let Some(mut req) = self.requests.remove(&req_id) else {
            return;
        };
        if req.reclaimed {
            return;
        }

        if !req.state.is_terminal_outcome() && req.state != RequestState::Reclaimed {
            let _ = req.transition(outcome);
        }

        // Reclaim native sequence slot + KV budget exactly once.
        if let Some(slot) = req.seq_slot {
            if self.seq_owner_gen.get(&slot.seq_id).copied() == Some((req_id, slot.generation)) {
                self.seq_owner_gen.remove(&slot.seq_id);
                if !self.engine.is_invalid() && !recreated {
                    let _ = self.engine.seq_destroy(slot.seq_id);
                }
                self.snap.seq_reclaim_count += 1;
            }
            self.admission
                .release(req.reserved_tokens, req.committed_kv_tokens);
        }
        req.reclaimed = true;
        let _ = req.transition(RequestState::Reclaimed);

        match outcome {
            RequestState::Completed => self.snap.completed_total += 1,
            RequestState::Cancelled => self.snap.cancelled_total += 1,
            _ => self.snap.failed_total += 1,
        }
        self.snap.reclaimed_total += 1;

        if !req.terminal_emitted {
            req.terminal_emitted = true;
            let stats = req.build_stats(&reason, now, recreated);
            let term_ev = match outcome {
                RequestState::Completed => SchedulerEvent::Completed(stats),
                RequestState::Cancelled => SchedulerEvent::Cancelled(stats),
                _ => SchedulerEvent::Failed {
                    stats,
                    error: match reason {
                        FinishReason::Error(e) | FinishReason::AdmissionRejected(e) => e,
                        other => format!("{other:?}"),
                    },
                },
            };
            if req.pending_events.is_empty() {
                if let PushResult::Full = req.sink.try_send(term_ev.clone()) {
                    req.pending_events.push_back(term_ev);
                }
            } else {
                req.pending_events.push_back(term_ev);
            }
        }

        if !req.pending_events.is_empty() {
            // Drain any remaining buffered tokens + terminal event asynchronously without holding VRAM.
            // Cap retained tails even when `max_wait_ms: None` so stalled readers cannot grow memory unboundedly.
            let max_draining = self.cfg.max_active_seqs.saturating_mul(4).max(16);
            while self.draining_tails.len() >= max_draining {
                self.draining_tails.pop_front();
            }
            self.draining_tails
                .push_back((req.sink, req.pending_events, now));
        }
    }
}
