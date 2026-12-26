//! Per-request runtime state and planned batch item structures for `Scheduler`.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::super::types::{
    EventSink, FinishReason, PushResult, RequestId, RequestSpec, RequestState, RequestStats,
    SchedulerEvent, SeqSlot,
};

pub(super) struct ActiveRequest {
    pub(super) id: RequestId,
    pub(super) state: RequestState,
    pub(super) spec: RequestSpec,
    pub(super) sink: Box<dyn EventSink>,
    pub(super) seq_slot: Option<SeqSlot>,
    pub(super) reserved_tokens: usize,
    pub(super) committed_kv_tokens: usize,
    pub(super) prefill_cursor: usize,
    pub(super) prefill_chunks: usize,
    pub(super) output_tokens: Vec<i32>,
    pub(super) pending_events: VecDeque<SchedulerEvent>,
    pub(super) paused_since: Option<Instant>,
    pub(super) admitted_at: Option<Instant>,
    pub(super) first_token_at: Option<Instant>,
    pub(super) last_token_at: Option<Instant>,
    pub(super) itl_sum_ms: f64,
    pub(super) itl_max_ms: f64,
    pub(super) itl_count: usize,
    pub(super) prefill_ms: f64,
    pub(super) decode_ms: f64,
    pub(super) hol_skips: usize,
    pub(super) terminal_emitted: bool,
    pub(super) reclaimed: bool,
}

impl ActiveRequest {
    pub(super) fn transition(&mut self, next: RequestState) -> Result<(), String> {
        if !self.state.can_transition_to(next) {
            return Err(format!(
                "illegal state transition for req {}: {:?} -> {:?}",
                self.id.0, self.state, next
            ));
        }
        self.state = next;
        Ok(())
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.spec.cancel_flag.load(Ordering::Acquire) || self.sink.is_closed()
    }

    pub(super) fn build_stats(
        &self,
        reason: &FinishReason,
        now: Instant,
        recreated: bool,
    ) -> RequestStats {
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

    pub(super) fn recent_tokens_slice(&self) -> &[i32] {
        let n = self.spec.sampling.base.repeat_last_n;
        if n <= 0 {
            return &[];
        }
        let keep = (n as usize).min(self.output_tokens.len());
        &self.output_tokens[self.output_tokens.len() - keep..]
    }

    pub(super) fn enqueue_event(&mut self, ev: SchedulerEvent, max_buf: usize) -> PushResult {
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

pub(super) struct PlannedItem {
    pub(super) req_id: RequestId,
    pub(super) seq_slot: SeqSlot,
    pub(super) is_prefill: bool,
    pub(super) start_pos: usize,
    pub(super) tokens_len: usize,
    pub(super) want_logits: bool,
    pub(super) prev_pos_max: i32,
}
