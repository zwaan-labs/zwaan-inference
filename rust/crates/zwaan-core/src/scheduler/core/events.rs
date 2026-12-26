//! Non-blocking bounded output buffer draining and slow-consumer tail reclamation.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::super::backend::BatchEngine;
use super::super::types::{FinishReason, PushResult, RequestId, RequestState, SlowConsumerPolicy};
use super::Scheduler;

impl<E: BatchEngine> Scheduler<E> {
    pub(super) fn flush_pending_events(&mut self, now: Instant) -> bool {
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
}
