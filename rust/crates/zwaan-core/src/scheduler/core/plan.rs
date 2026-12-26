//! Admission control, prefix-fork validation, step planning, and batch invariant validators.

use std::collections::HashMap;
use std::time::Instant;

use super::super::backend::BatchEngine;
use super::super::types::{FinishReason, RequestId, RequestState, SeqSlot};
use super::request::{ActiveRequest, PlannedItem};
use super::Scheduler;

impl<E: BatchEngine> Scheduler<E> {
    pub(super) fn admit_queued(&mut self, now: Instant) -> bool {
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

    pub(super) fn build_step_plan(&mut self) -> Result<Vec<PlannedItem>, String> {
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

    pub(super) fn validate_seq_owner_map(
        &self,
        batch_sids: &[i32],
        plan: &[PlannedItem],
    ) -> Result<(), String> {
        let _ = (batch_sids, plan);
        Err("corrupted req-to-seq mapping".to_string())
    }

    pub(super) fn validate_batch_positions(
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
}
