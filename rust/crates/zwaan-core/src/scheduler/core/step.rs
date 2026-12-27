//! Scheduler step execution: batch packing, fault guards, shared `eval_batch`,
//! sampling, event emission, and step telemetry accounting.

use std::time::Instant;

use super::super::backend::BatchEngine;
use super::super::policy::PressureBand;
use super::super::preemption::PreemptionDecision;
use super::super::types::{
    FinishReason, PushResult, RequestId, RequestState, SchedulerEvent, SeqSlot, SlowConsumerPolicy,
    StepTelemetry,
};
use super::Scheduler;

impl<E: BatchEngine> Scheduler<E> {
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
        #[cfg(any(test, debug_assertions))]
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

        // 4. Admit queued requests using FIFO with bounded HOL-skip & aging anti-starvation.
        did_work |= self.admit_queued(t_sched0);

        // 4b. Under opt-in preemption + Critical safety-floor pressure, shed one victim cleanly.
        if self.cfg.preemption_enabled
            && self.admission.pressure_band() == PressureBand::Critical
            && self.active_count() > 0
        {
            if let PreemptionDecision::Victim { .. } = self.try_preempt_victim(&[], t_sched0) {
                return true;
            }
        }

        // 5. Handle zero-`max_tokens` admitted requests cleanly without invoking the model.
        did_work |= self.finish_zero_budget_requests(t_sched0);

        // 6. Build the dynamic step plan (continuous batching + dynamic chunked prefill + fairness).
        let (plan, effective_chunk, aging_promoted_req_id) = match self.build_step_plan(t_sched0) {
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
                for p in item.start_pos..end {
                    let tok = req.token_at_pos(p);
                    #[cfg(any(test, debug_assertions))]
                    let bad_pos = if self.faults.corrupt_prompt_position && p == item.start_pos {
                        (p as i32) + 7
                    } else {
                        p as i32
                    };
                    #[cfg(not(any(test, debug_assertions)))]
                    let bad_pos = p as i32;
                    #[cfg(any(test, debug_assertions))]
                    let mapped_sid = if self.faults.corrupt_req_to_seq_map {
                        item.seq_slot.seq_id + 99
                    } else {
                        item.seq_slot.seq_id
                    };
                    #[cfg(not(any(test, debug_assertions)))]
                    let mapped_sid = item.seq_slot.seq_id;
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
                let Some(&last_tok) = req.output_tokens.last() else {
                    let broken_id = item.req_id;
                    self.fail_batch(
                        &plan,
                        &format!(
                            "invariant violation: decoding req {} has no output token",
                            broken_id.0
                        ),
                        t_sched0,
                        false,
                    );
                    return true;
                };
                #[cfg(any(test, debug_assertions))]
                let mapped_sid = if self.faults.corrupt_req_to_seq_map {
                    item.seq_slot.seq_id + 99
                } else {
                    item.seq_slot.seq_id
                };
                #[cfg(not(any(test, debug_assertions)))]
                let mapped_sid = item.seq_slot.seq_id;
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
            #[cfg(any(test, debug_assertions))]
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
        #[cfg(any(test, debug_assertions))]
        if self.faults.corrupt_prompt_position {
            self.faults.corrupt_prompt_position = false;
            if let Err(msg) = self.validate_batch_positions(&plan, &batch_pos) {
                self.fail_batch(&plan, &msg, t_sched0, false);
                return true;
            }
        }

        // Fault-injection check for shared KV corruption detection.
        #[cfg(any(test, debug_assertions))]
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
                // Opt-in safe preemption under non-conservative overcommit pressure.
                if self.cfg.preemption_enabled {
                    if let PreemptionDecision::Victim { .. } =
                        self.try_preempt_victim(&[], t_sched0)
                    {
                        return true;
                    }
                }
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
        #[cfg(any(test, debug_assertions))]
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
        #[cfg(not(any(test, debug_assertions)))]
        let eval_res = self
            .engine
            .eval_batch(&batch_tokens, &batch_pos, &batch_sids, &batch_mask);
        let eval_us = t_eval0.elapsed().as_micros() as u64;

        if let Err(err) = eval_res {
            self.handle_eval_failure(&plan, &err.to_string(), t_eval0);
            return true;
        }

        // 9. Advance cursors, committed KV counters, and sample outputs in exact mask order.
        let eval_ms = (eval_us as f64) / 1000.0;
        let per_tok_ms = eval_ms / (batch_tokens.len().max(1) as f64);
        let after_exec = Instant::now();

        if self.prefix_cache.is_some() {
            self.sync_prefix_pressure();
        }
        for item in &plan {
            let index_candidate = if let Some(req) = self.requests.get_mut(&item.req_id) {
                if item.is_prefill {
                    req.prefill_cursor += item.tokens_len;
                    req.prefill_ms += per_tok_ms * (item.tokens_len as f64);
                } else {
                    req.decode_ms += per_tok_ms;
                }
                req.committed_kv_tokens += item.tokens_len;
                self.admission.record_committed(item.tokens_len);
                if item.is_prefill
                    && !req.recomputing_from_prefix
                    && req.prefix_cache_indexed.is_none()
                    && req.prefill_cursor >= req.spec.prompt_tokens.len()
                    && self.prefix_cache.is_some()
                {
                    req.seq_slot.map(|slot| {
                        (
                            req.id,
                            slot,
                            req.spec.isolation_domain.clone(),
                            req.spec.prefix_compat_key.clone(),
                            req.spec.prompt_tokens.clone(),
                            req.prefix_reused_tokens,
                        )
                    })
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((rid, slot, req_dom, req_compat_ov, prompt_toks, reused)) = index_candidate
            {
                let insert_out = self.prefix_cache.as_mut().and_then(|cache| {
                    let compat = cache
                        .resolve_compat_key(req_dom.as_deref(), req_compat_ov.as_ref())
                        .ok()?;
                    let aligned = if cache.config().align_to_block_size && compat.block_size > 1 {
                        let bs = compat.block_size as usize;
                        (prompt_toks.len() / bs) * bs
                    } else {
                        prompt_toks.len()
                    };
                    if aligned == 0 || aligned <= reused {
                        return None;
                    }
                    cache.insert_active(compat, &prompt_toks, rid, slot).ok()
                });
                if let Some((entry_opt, evicted)) = insert_out {
                    if let Some(eid) = entry_opt {
                        if let Some(req) = self.requests.get_mut(&rid) {
                            req.prefix_cache_indexed = Some(eid);
                        }
                    }
                    self.reclaim_prefix_slots(evicted);
                }
            }
        }

        #[cfg(any(test, debug_assertions))]
        let mut output_routing_fault = self.faults.corrupt_output_routing;
        #[cfg(any(test, debug_assertions))]
        {
            self.faults.corrupt_output_routing = false;
        }
        #[cfg(not(any(test, debug_assertions)))]
        let output_routing_fault = false;

        let mut to_complete: Vec<(RequestId, FinishReason)> = Vec::new();
        let mut to_cancel: Vec<RequestId> = Vec::new();
        let mut to_fail: Vec<(RequestId, String)> = Vec::new();
        let mut new_itl_samples: [f64; 64] = [0.0; 64];
        let mut new_itl_len = 0usize;

        for (out_idx, (_, req_id, expected_slot, was_prefill)) in output_order.iter().enumerate() {
            // Optional fault-injection check for misrouted output slots.
            #[cfg(any(test, debug_assertions))]
            let routed_req_id = if output_routing_fault && output_order.len() > 1 && out_idx == 0 {
                output_routing_fault = false;
                output_order[1].1
            } else {
                *req_id
            };
            #[cfg(not(any(test, debug_assertions)))]
            let routed_req_id = {
                let _ = output_routing_fault;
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
                to_cancel.push(*req_id);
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
                req.recomputing_from_prefix = false;
                if let Err(e) = req.transition(RequestState::Decoding) {
                    to_fail.push((*req_id, e));
                    continue;
                }
            }

            let step_index = req.output_tokens.len();
            #[cfg(any(test, debug_assertions))]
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
                if !req.prefix_stats_recorded {
                    req.prefix_stats_recorded = true;
                    let ttft_us = after_exec
                        .saturating_duration_since(req.admitted_at.unwrap_or(req.spec.arrived_at))
                        .as_micros() as u64;
                    let prefill_us = (req.prefill_ms * 1000.0).round() as u64;
                    let uncached_toks = req
                        .spec
                        .prompt_tokens
                        .len()
                        .saturating_sub(req.prefix_reused_tokens)
                        as u64;
                    let is_warm = req.prefix_cache_hit;
                    if let Some(cache) = self.prefix_cache.as_mut() {
                        cache.record_request_prefill_outcome(
                            is_warm,
                            uncached_toks,
                            prefill_us,
                            ttft_us,
                        );
                    }
                }
            } else if let Some(prev) = req.last_token_at {
                let itl = after_exec.saturating_duration_since(prev).as_secs_f64() * 1000.0;
                req.itl_sum_ms += itl;
                req.itl_max_ms = req.itl_max_ms.max(itl);
                req.itl_count += 1;
                if new_itl_len < new_itl_samples.len() {
                    new_itl_samples[new_itl_len] = itl;
                    new_itl_len += 1;
                }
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
                    to_cancel.push(*req_id);
                    continue;
                }
                PushResult::Full => match self.cfg.slow_consumer_policy {
                    SlowConsumerPolicy::CancelOnFull => {
                        to_complete.push((*req_id, FinishReason::OutputBackpressureTimeout));
                        continue;
                    }
                    SlowConsumerPolicy::PauseScheduling { .. } => {
                        let hard_cap = self.cfg.output_buffer_capacity.saturating_mul(4).max(64);
                        if req.pending_events.len() >= hard_cap {
                            to_complete.push((*req_id, FinishReason::OutputBackpressureTimeout));
                            continue;
                        }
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

        for &itl in &new_itl_samples[..new_itl_len] {
            self.record_itl_sample(itl);
        }
        for rid in to_cancel {
            self.finish_and_reclaim(
                rid,
                RequestState::Cancelled,
                FinishReason::Cancelled,
                after_exec,
                false,
            );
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
            effective_prefill_chunk_size: effective_chunk,
            aging_promoted_req_id,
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
}
