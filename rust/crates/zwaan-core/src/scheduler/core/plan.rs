//! Admission control, prefix-fork validation, step planning, and batch invariant validators.

use std::collections::HashMap;
use std::time::Instant;

use super::super::backend::BatchEngine;
use super::super::policy::{compute_dynamic_prefill_chunk, ChunkShrinkCause};
use super::super::types::{DecisionReason, FinishReason, RequestId, RequestState, SeqSlot};
use super::request::{ActiveRequest, PlannedItem};
use super::Scheduler;

impl<E: BatchEngine> Scheduler<E> {
    pub(super) fn admit_queued(&mut self, now: Instant) -> bool {
        self.sync_prefix_pressure();
        let mut admitted_any = false;
        let mut idx = 0usize;
        while idx < self.queue.len() {
            if !self.admission.safety_floor_allows_admission() {
                let qid = self.queue[idx].0;
                self.record_decision(
                    DecisionReason::SafetyFloorThrottle,
                    qid,
                    self.admission.pressure_band() as u32,
                );
                break;
            }
            if self.admission.snapshot().active_seqs >= self.admission.max_active_seqs() {
                let qid = self.queue[idx].0;
                self.record_decision(
                    DecisionReason::SlotCapWait,
                    qid,
                    self.admission.max_active_seqs() as u32,
                );
                break;
            }
            let rid = self.queue[idx];
            let Some((
                eff_prompt_len,
                rem_max_tokens,
                seed,
                fork_parent,
                fork_len,
                offloaded_sid,
                offloaded_tokens,
                mut recomputing,
                has_output,
            )) = self.requests.get(&rid).map(|r| {
                (
                    r.effective_prefill_len(),
                    r.remaining_output_budget(),
                    r.spec.sampling.base.seed,
                    r.spec.fork_from_req,
                    r.spec.fork_prefix_len,
                    r.offloaded_seq_id,
                    r.offloaded_tokens,
                    r.recomputing_from_prefix,
                    !r.output_tokens.is_empty(),
                )
            })
            else {
                self.queue.remove(idx);
                continue;
            };

            if let Some(block_reason) = self
                .admission
                .admission_block_reason(eff_prompt_len, rem_max_tokens)
            {
                self.record_decision(block_reason, rid.0, eff_prompt_len as u32);
                // Bounded HOL-skip & monotonic aging anti-starvation: stop bypassing any queued
                // request once it hits `max_hol_skips` or the time-based aging threshold.
                if let Some(req) = self.requests.get(&rid) {
                    if req.is_aged(
                        now,
                        self.cfg.max_hol_skips,
                        self.cfg.aging_boost_interval_ms,
                    ) {
                        self.snap.aging_promotions_total =
                            self.snap.aging_promotions_total.saturating_add(1);
                        self.record_decision(
                            DecisionReason::AgingPriorityBoost,
                            rid.0,
                            req.hol_skips as u32,
                        );
                        break;
                    }
                }
                idx += 1;
                continue;
            }

            // Bump HOL-skip counter on every skipped earlier request so none can starve.
            if idx > 0 {
                let skipped_ids: Vec<RequestId> = self.queue.iter().take(idx).copied().collect();
                for sid in skipped_ids {
                    let promote_val = if let Some(skipped) = self.requests.get_mut(&sid) {
                        skipped.hol_skips = skipped.hol_skips.saturating_add(1);
                        let reached = skipped.hol_skips >= self.cfg.max_hol_skips;
                        if reached {
                            skipped.priority_boost = skipped.priority_boost.saturating_add(1);
                        }
                        (skipped.hol_skips as u32, reached)
                    } else {
                        continue;
                    };
                    self.record_decision(DecisionReason::QueueHolSkip, sid.0, promote_val.0);
                    if promote_val.1 {
                        self.snap.aging_promotions_total =
                            self.snap.aging_promotions_total.saturating_add(1);
                        self.record_decision(
                            DecisionReason::AgingPriorityBoost,
                            sid.0,
                            promote_val.0,
                        );
                    }
                }
            }

            let reserved = match self.admission.reserve(eff_prompt_len, rem_max_tokens) {
                Ok(n) => n,
                Err(_) => break,
            };

            // If this request was previously offloaded to host tier, try restoring it first.
            let mut restored_tokens = 0usize;
            let mut restored_sid: Option<i32> = None;
            if let Some(off_sid) = offloaded_sid {
                match self.engine.kv_restore_from_host(off_sid) {
                    Ok(true) => {
                        restored_sid = Some(off_sid);
                        restored_tokens = offloaded_tokens;
                    }
                    _ => {
                        let _ = self.engine.seq_destroy(off_sid);
                        self.snap.seq_reclaim_count += 1;
                        recomputing = has_output;
                        if let Some(req) = self.requests.get_mut(&rid) {
                            req.offloaded_seq_id = None;
                            req.offloaded_tokens = 0;
                            req.recomputing_from_prefix = has_output;
                        }
                    }
                }
            }

            // Z7.4a automatic radix prefix lookup runs BEFORE `seq_create()` so matching entries
            // are pinned (protected from LRU eviction if allocating a destination slot needs to
            // reclaim an unreferenced retained slot).
            let mut prefix_hit: Option<(u64, usize, Option<RequestId>, SeqSlot, bool)> = None;
            let mut prefix_hit_flag = false;
            if restored_sid.is_none() && !recomputing && fork_parent.is_none() {
                let req_meta = self.requests.get(&rid).map(|r| {
                    (
                        r.spec.isolation_domain.clone(),
                        r.spec.prefix_compat_key.clone(),
                        r.spec.prompt_tokens.clone(),
                    )
                });
                if let Some((req_dom, req_compat_ov, prompt_toks)) = req_meta {
                    if prompt_toks.len() >= 2 {
                        let max_reuse = prompt_toks.len() - 1;
                        let lookup_res = self.prefix_cache.as_mut().and_then(|cache| {
                            let compat = cache
                                .resolve_compat_key(req_dom.as_deref(), req_compat_ov.as_ref())
                                .ok()?;
                            cache
                                .lookup_longest_prefix(&compat, &prompt_toks, max_reuse)
                                .ok()
                                .flatten()
                        });
                        if let Some(hit) = lookup_res {
                            let source_valid = if hit.retained_by_cache {
                                self.retained_prefix_slots
                                    .get(&hit.source_slot.seq_id)
                                    .copied()
                                    == Some(hit.source_slot)
                            } else if let Some(owner_id) = hit.source_req_id {
                                self.seq_owner_gen.get(&hit.source_slot.seq_id).copied()
                                    == Some((owner_id, hit.source_slot.generation))
                            } else {
                                false
                            };
                            if source_valid {
                                prefix_hit = Some((
                                    hit.entry_id,
                                    hit.matched_len,
                                    hit.source_req_id,
                                    hit.source_slot,
                                    hit.retained_by_cache,
                                ));
                            } else {
                                let evicted = self
                                    .prefix_cache
                                    .as_mut()
                                    .map(|c| c.abort_lookup_hit(hit.entry_id, hit.matched_len))
                                    .unwrap_or_default();
                                self.reclaim_prefix_slots(evicted);
                            }
                        }
                    }
                }
            }

            // Reclaim unreferenced retained prefix cache slots if active + retained demand exceeds
            // effective KV token capacity (never evicts the pinned hit above).
            if self.prefix_cache.is_some() {
                let adm_snap = self.admission.snapshot();
                let avail_for_cache = adm_snap
                    .kv_tokens_capacity
                    .saturating_sub(adm_snap.kv_tokens_reserved);
                let evicted = self
                    .prefix_cache
                    .as_mut()
                    .map(|c| c.evict_to_token_budget(avail_for_cache))
                    .unwrap_or_default();
                self.reclaim_prefix_slots(evicted);
            }

            let seq_id = if let Some(sid) = restored_sid {
                sid
            } else {
                let seq_call = self.seq_create_calls;
                self.seq_create_calls += 1;
                #[cfg(any(test, debug_assertions))]
                let mut seq_res = if self.faults.fail_seq_create_on_call == Some(seq_call) {
                    self.faults.fail_seq_create_on_call = None;
                    Err(crate::engine::EngineError::Native {
                        status: crate::engine::EngineStatus::OutOfMemory,
                        message: "injected seq_create failure".to_string(),
                    })
                } else {
                    self.engine.seq_create()
                };
                #[cfg(not(any(test, debug_assertions)))]
                let mut seq_res = {
                    let _ = seq_call;
                    self.engine.seq_create()
                };
                // Free unreferenced retained prefix cache slots on slot exhaustion and retry.
                while matches!(
                    seq_res,
                    Err(crate::engine::EngineError::Native {
                        status: crate::engine::EngineStatus::OutOfMemory,
                        ..
                    })
                ) {
                    let evicted_slot = self.prefix_cache.as_mut().and_then(|c| c.evict_one_lru());
                    let Some(slot) = evicted_slot else {
                        break;
                    };
                    self.destroy_retained_prefix_slot(slot, false);
                    seq_res = self.engine.seq_create();
                }

                let sid = match seq_res {
                    Ok(sid) => sid,
                    Err(err) => {
                        if let Some((eid, mlen, _, _, _)) = prefix_hit.take() {
                            let evicted = self
                                .prefix_cache
                                .as_mut()
                                .map(|c| c.abort_lookup_hit(eid, mlen))
                                .unwrap_or_default();
                            self.reclaim_prefix_slots(evicted);
                        }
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

                if let Err(err) = self.engine.seq_set_seed(sid, seed) {
                    if let Some((eid, mlen, _, _, _)) = prefix_hit.take() {
                        let evicted = self
                            .prefix_cache
                            .as_mut()
                            .map(|c| c.abort_lookup_hit(eid, mlen))
                            .unwrap_or_default();
                        self.reclaim_prefix_slots(evicted);
                    }
                    let _ = self.engine.seq_destroy(sid);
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
                sid
            };

            // Optional explicit sequence-to-sequence prefix fork or Z7.4a radix cache COW fork.
            // Enforce exact token-prefix equality, parent slot generation, isolation domain match,
            // and cap at `prompt_len - 1` so at least one prompt token executes to produce logits.
            let mut forked_tokens = restored_tokens;
            let mut pinned_entry_id: Option<u64> = None;
            if restored_sid.is_some() {
                if restored_tokens > 0 {
                    self.admission.record_committed(restored_tokens);
                }
            } else if let Some((eid, matched_len, _, src_slot, _)) = prefix_hit.take() {
                let t_fork0 = Instant::now();
                match self
                    .engine
                    .seq_fork_prefix(src_slot.seq_id, seq_id, matched_len as i32)
                {
                    Ok(reused) if reused == matched_len as i32 => {
                        let restore_us = t_fork0.elapsed().as_micros() as u64;
                        forked_tokens = matched_len;
                        prefix_hit_flag = true;
                        pinned_entry_id = Some(eid);
                        self.admission.record_committed(forked_tokens);
                        if let Some(cache) = self.prefix_cache.as_mut() {
                            cache.record_cow_fork_ok(restore_us);
                        }
                    }
                    Ok(_) | Err(_) => {
                        let _ = self.engine.seq_reset(seq_id);
                        let evicted = self
                            .prefix_cache
                            .as_mut()
                            .map(|c| c.abort_lookup_hit(eid, matched_len))
                            .unwrap_or_default();
                        self.reclaim_prefix_slots(evicted);
                    }
                }
            } else if self.cfg.paged_kv && !recomputing {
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
                req.offloaded_seq_id = None;
                req.offloaded_tokens = 0;
                req.prefix_cache_pin = pinned_entry_id;
                req.prefix_cache_hit = prefix_hit_flag;
                req.prefix_reused_tokens = if prefix_hit_flag { forked_tokens } else { 0 };
                req.reserved_tokens = reserved;
                req.committed_kv_tokens = forked_tokens;
                req.prefill_cursor = forked_tokens;
                req.admitted_at = Some(now);
                let _ = req.transition(RequestState::Admitted);
                if restored_sid.is_some()
                    && !req.output_tokens.is_empty()
                    && forked_tokens
                        >= (req.spec.prompt_tokens.len() + req.output_tokens.len())
                            .saturating_sub(1)
                {
                    let _ = req.transition(RequestState::Prefilling);
                    let _ = req.transition(RequestState::Decoding);
                }
                self.snap.admitted_total += 1;
                admitted_any = true;
            }
            self.record_decision(DecisionReason::Admitted, rid.0, reserved as u32);
        }
        admitted_any
    }

    pub(super) fn build_step_plan(
        &mut self,
        now: Instant,
    ) -> Result<(Vec<PlannedItem>, usize, Option<u64>), String> {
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
                    if req.prefill_cursor < req.effective_prefill_len() =>
                {
                    prefill_ids.push(req.id);
                }
                _ => {}
            }
        }
        decoding_ids.sort_unstable();
        prefill_ids.sort_unstable();

        // Promote aged/boosted prefill requests ahead of unboosted peers while preserving
        // exact deterministic RR ordering when all requests share the same priority tier.
        let mut aging_promoted_req_id: Option<u64> = None;
        let max_skips = self.cfg.max_hol_skips;
        let boost_ms = self.cfg.aging_boost_interval_ms;
        if prefill_ids.len() > 1 {
            let has_boosted = prefill_ids.iter().any(|id| {
                self.requests
                    .get(id)
                    .is_some_and(|r| r.is_aged(now, max_skips, boost_ms))
            });
            if has_boosted {
                prefill_ids.sort_by(|a, b| {
                    let ra = &self.requests[a];
                    let rb = &self.requests[b];
                    let ka = (
                        !ra.is_aged(now, max_skips, boost_ms),
                        std::cmp::Reverse(ra.priority_boost),
                        std::cmp::Reverse(ra.hol_skips),
                        ra.arrival_seq,
                    );
                    let kb = (
                        !rb.is_aged(now, max_skips, boost_ms),
                        std::cmp::Reverse(rb.priority_boost),
                        std::cmp::Reverse(rb.hol_skips),
                        rb.arrival_seq,
                    );
                    ka.cmp(&kb)
                });
                aging_promoted_req_id = Some(prefill_ids[0].0);
            }
        }

        if decoding_ids.is_empty() && prefill_ids.is_empty() {
            return Ok((Vec::new(), self.cfg.prefill_chunk_size, None));
        }

        // Fault-injection check for stale sequence generation.
        #[cfg(any(test, debug_assertions))]
        if self.faults.inject_stale_seq_generation {
            self.faults.inject_stale_seq_generation = false;
            return Err("detected stale sequence slot generation mismatch".to_string());
        }

        let rolling_itl = self.rolling_itl_p95_ms();
        let (effective_chunk, shrink_cause) = compute_dynamic_prefill_chunk(
            self.cfg.prefill_chunk_size,
            self.cfg.max_batch_tokens,
            decoding_ids.len(),
            rolling_itl,
            self.cfg.target_itl_ms,
            self.admission.pressure_band(),
            self.cfg.pcie_transfer_cost_weight,
        );
        self.snap.effective_prefill_chunk_size = effective_chunk;
        if !prefill_ids.is_empty() {
            match shrink_cause {
                ChunkShrinkCause::ItlSlo => self.record_decision(
                    DecisionReason::PrefillChunkShrunkItl,
                    prefill_ids[0].0,
                    effective_chunk as u32,
                ),
                ChunkShrinkCause::DecodeLoad => self.record_decision(
                    DecisionReason::PrefillChunkShrunkLoad,
                    prefill_ids[0].0,
                    effective_chunk as u32,
                ),
                ChunkShrinkCause::PressureBand => self.record_decision(
                    DecisionReason::PrefillChunkShrunkPressure,
                    prefill_ids[0].0,
                    effective_chunk as u32,
                ),
                ChunkShrinkCause::None => {}
            }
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
                let eff_len = req.effective_prefill_len();
                let remaining = eff_len - req.prefill_cursor;
                let take = remaining.min(chunk_limit).min(budget - *used);
                if take == 0 {
                    continue;
                }
                let want_logits = req.prefill_cursor + take == eff_len;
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
                effective_chunk,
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
                    effective_chunk,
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
                effective_chunk,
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

        Ok((plan, effective_chunk, aging_promoted_req_id))
    }

    #[cfg(any(test, debug_assertions))]
    pub(super) fn validate_seq_owner_map(
        &self,
        batch_sids: &[i32],
        plan: &[PlannedItem],
    ) -> Result<(), String> {
        let _ = (batch_sids, plan);
        Err("corrupted req-to-seq mapping".to_string())
    }

    #[cfg(any(test, debug_assertions))]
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
