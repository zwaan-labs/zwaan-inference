//! Cancellation sweep, eval failure rollback, batch failure, and exactly-once slot reclamation.

use std::time::Instant;

use super::super::backend::BatchEngine;
use super::super::preemption::{
    select_preemption_victim, PreemptionCandidate, PreemptionDecision, PreemptionMode,
    PreemptionPolicy,
};
use super::super::types::{
    DecisionReason, FinishReason, PushResult, RequestId, RequestState, SchedulerEvent, SeqSlot,
};
use super::request::PlannedItem;
use super::Scheduler;

const MAX_CANDIDATES: usize = 64;

impl<E: BatchEngine> Scheduler<E> {
    pub(super) fn sweep_cancellations(&mut self, now: Instant) -> bool {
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

    pub(super) fn finish_zero_budget_requests(&mut self, now: Instant) -> bool {
        let zeros: Vec<RequestId> = self
            .requests
            .values()
            .filter(|r| {
                r.state == RequestState::Admitted
                    && (r.spec.max_tokens == 0 || r.remaining_output_budget() == 0)
            })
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

    /// Deterministically preempt one active request using stack-only candidate selection.
    /// Returns the `PreemptionDecision` so callers can audit hybrid/livelock refusals cleanly.
    pub(super) fn try_preempt_victim(
        &mut self,
        excluded: &[RequestId],
        now: Instant,
    ) -> PreemptionDecision {
        let policy = PreemptionPolicy {
            enabled: self.cfg.preemption_enabled,
            preferred_mode: self.cfg.preemption_mode,
            max_preemptions_per_request: self.cfg.max_preemptions_per_request,
            is_hybrid_recurrent: self.cfg.is_hybrid_recurrent,
            hybrid_checkpoint_verified: self.cfg.hybrid_checkpoint_verified,
        };
        if !policy.enabled {
            return PreemptionDecision::RefusedDisabled;
        }
        if policy.is_hybrid_recurrent && !policy.hybrid_checkpoint_verified {
            self.record_decision(DecisionReason::PreemptRefusedHybrid, 0, 0);
            return PreemptionDecision::RefusedHybridRecurrent;
        }

        let mut buf = [PreemptionCandidate {
            req_id: RequestId(0),
            seq_slot: SeqSlot {
                seq_id: 0,
                generation: 0,
            },
            priority: 0,
            preemption_count: 0,
            remaining_output_tokens: 0,
            arrival_seq: 0,
            committed_kv_tokens: 0,
        }; MAX_CANDIDATES];
        let mut len = 0usize;
        for req in self.requests.values() {
            if len >= MAX_CANDIDATES {
                break;
            }
            if !req.state.can_preempt_to_queued() || excluded.contains(&req.id) {
                continue;
            }
            let Some(slot) = req.seq_slot else {
                continue;
            };
            let aged_bonus = i32::from(req.is_aged(
                now,
                self.cfg.max_hol_skips,
                self.cfg.aging_boost_interval_ms,
            ));
            buf[len] = PreemptionCandidate {
                req_id: req.id,
                seq_slot: slot,
                priority: req.priority_boost.saturating_add(aged_bonus),
                preemption_count: req.preemption_count,
                remaining_output_tokens: (req.spec.max_tokens as usize)
                    .saturating_sub(req.output_tokens.len()),
                arrival_seq: req.arrival_seq,
                committed_kv_tokens: req.committed_kv_tokens,
            };
            len += 1;
        }

        let decision = select_preemption_victim(
            &buf[..len],
            &policy,
            self.cfg.paged_kv,
            self.cfg.paged_host_blocks,
        );
        match decision {
            PreemptionDecision::Victim { req_id, action } => {
                let actual = self.execute_preemption(req_id, action);
                PreemptionDecision::Victim {
                    req_id,
                    action: actual,
                }
            }
            PreemptionDecision::RefusedAllMaxPreemptions => {
                self.record_decision(
                    DecisionReason::PreemptRefusedLivelock,
                    0,
                    self.cfg.max_preemptions_per_request,
                );
                decision
            }
            other => other,
        }
    }

    fn execute_preemption(&mut self, req_id: RequestId, action: PreemptionMode) -> PreemptionMode {
        let Some((slot, reserved, committed, has_output)) =
            self.requests.get(&req_id).and_then(|r| {
                r.seq_slot.map(|s| {
                    (
                        s,
                        r.reserved_tokens,
                        r.committed_kv_tokens,
                        !r.output_tokens.is_empty(),
                    )
                })
            })
        else {
            return PreemptionMode::RecomputeFromPrefix;
        };

        let mut offloaded = false;
        if action == PreemptionMode::HostTierOffload && !self.engine.is_invalid() {
            offloaded = matches!(self.engine.kv_offload_to_host(slot.seq_id), Ok(true));
        }

        if self.seq_owner_gen.get(&slot.seq_id).copied() == Some((req_id, slot.generation)) {
            self.seq_owner_gen.remove(&slot.seq_id);
            if !offloaded && !self.engine.is_invalid() {
                let _ = self.engine.seq_destroy(slot.seq_id);
                self.snap.seq_reclaim_count += 1;
            }
        }
        self.admission.release(reserved, committed);

        let mut new_count = 0u32;
        let (pin_id, indexed_id) = if let Some(req) = self.requests.get_mut(&req_id) {
            req.seq_slot = None;
            req.reserved_tokens = 0;
            req.committed_kv_tokens = 0;
            req.prefill_cursor = 0;
            req.admitted_at = None;
            req.paused_since = None;
            req.preemption_count = req.preemption_count.saturating_add(1);
            req.priority_boost = req.priority_boost.saturating_add(1);
            new_count = req.preemption_count;
            let pins = (req.prefix_cache_pin.take(), req.prefix_cache_indexed.take());
            req.prefix_cache_hit = false;
            req.prefix_reused_tokens = 0;
            req.prefix_stats_recorded = false;
            if offloaded {
                req.offloaded_seq_id = Some(slot.seq_id);
                req.offloaded_tokens = committed;
                req.recomputing_from_prefix = false;
            } else {
                req.offloaded_seq_id = None;
                req.offloaded_tokens = 0;
                req.recomputing_from_prefix = has_output;
            }
            let _ = req.transition_preempt_to_queued();
            pins
        } else {
            (None, None)
        };
        if let Some(cache) = self.prefix_cache.as_mut() {
            let mut evicted = Vec::new();
            if let Some(eid) = pin_id {
                evicted.extend(cache.release_pin(eid));
            }
            if let Some(eid) = indexed_id {
                let (_, more) = cache.finish_owner(eid, false);
                evicted.extend(more);
            }
            self.reclaim_prefix_slots(evicted);
        }
        self.queue.push_front(req_id);
        self.snap.preemptions_total = self.snap.preemptions_total.saturating_add(1);

        if offloaded {
            self.record_decision(DecisionReason::PreemptHostOffload, req_id.0, new_count);
            PreemptionMode::HostTierOffload
        } else {
            self.record_decision(DecisionReason::PreemptRecompute, req_id.0, new_count);
            PreemptionMode::RecomputeFromPrefix
        }
    }

    pub(super) fn handle_eval_failure(
        &mut self,
        plan: &[PlannedItem],
        err_msg: &str,
        now: Instant,
    ) {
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
                self.seq_owner_gen.clear();
                self.clear_prefix_state_after_recreate();
                self.admission.reset_all();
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

    pub(super) fn fail_batch(
        &mut self,
        plan: &[PlannedItem],
        msg: &str,
        now: Instant,
        recreated: bool,
    ) {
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

    pub(super) fn finish_and_reclaim(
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
            if let Err(err) = req.transition(outcome) {
                tracing::debug!(req_id = req_id.0, from = ?req.state, to = ?outcome, error = %err, "unexpected terminal state transition");
            }
        }

        // Release prefix-cache pins and either retain a cleanly completed slot or reclaim it.
        self.sync_prefix_pressure();
        let pin_id = req.prefix_cache_pin.take();
        let indexed_id = req.prefix_cache_indexed.take();
        let slot_owned = req.seq_slot.is_some_and(|s| {
            self.seq_owner_gen.get(&s.seq_id).copied() == Some((req_id, s.generation))
        });
        let allow_retain = outcome == RequestState::Completed
            && !recreated
            && !self.engine.is_invalid()
            && self.engine.caps().n_seq_max > 1
            && slot_owned;
        let mut retained_owner_slot = false;
        let mut prefix_evicted = Vec::new();
        if let Some(cache) = self.prefix_cache.as_mut() {
            if let Some(eid) = pin_id {
                prefix_evicted.extend(cache.release_pin(eid));
            }
            if let Some(eid) = indexed_id {
                let (retained, more) = cache.finish_owner(eid, allow_retain);
                retained_owner_slot = retained;
                prefix_evicted.extend(more);
            }
        }
        self.reclaim_prefix_slots(prefix_evicted);

        // Reclaim native sequence slot (or host-offloaded slot) + KV budget exactly once.
        if let Some(slot) = req.seq_slot {
            if self.seq_owner_gen.get(&slot.seq_id).copied() == Some((req_id, slot.generation)) {
                self.seq_owner_gen.remove(&slot.seq_id);
                if retained_owner_slot {
                    self.retained_prefix_slots.insert(slot.seq_id, slot);
                } else {
                    if !self.engine.is_invalid() && !recreated {
                        let _ = self.engine.seq_destroy(slot.seq_id);
                    }
                    self.snap.seq_reclaim_count += 1;
                }
            }
            self.admission
                .release(req.reserved_tokens, req.committed_kv_tokens);
        } else if let Some(off_sid) = req.offloaded_seq_id.take() {
            if !self.engine.is_invalid() && !recreated {
                let _ = self.engine.seq_destroy(off_sid);
            }
            self.snap.seq_reclaim_count += 1;
        }
        req.reclaimed = true;
        let _ = req.transition(RequestState::Reclaimed);

        let reclaim_reason = match outcome {
            RequestState::Completed => {
                self.snap.completed_total += 1;
                DecisionReason::ReclaimedCompleted
            }
            RequestState::Cancelled => {
                self.snap.cancelled_total += 1;
                DecisionReason::ReclaimedCancelled
            }
            _ => {
                self.snap.failed_total += 1;
                DecisionReason::ReclaimedFailed
            }
        };
        self.snap.reclaimed_total += 1;
        self.record_decision(reclaim_reason, req_id.0, req.output_tokens.len() as u32);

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
