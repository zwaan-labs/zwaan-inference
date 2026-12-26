//! Cancellation sweep, eval failure rollback, batch failure, and exactly-once slot reclamation.

use std::time::Instant;

use super::super::backend::BatchEngine;
use super::super::types::{FinishReason, PushResult, RequestId, RequestState, SchedulerEvent};
use super::request::PlannedItem;
use super::Scheduler;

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
