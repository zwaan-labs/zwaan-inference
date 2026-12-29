//! Z3 deterministic scheduler validation: lifecycle state machine, continuous batching,
//! chunked prefill, fairness, admission control, bounded backpressure, all 15 fault-injection
//! negative controls, and >=10,000-transition randomized stress test against a reference oracle.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc;

use zwaan_core::engine::{EngineError, EngineResult, EngineStatus, PagedKvStats, SamplingExParams};
use zwaan_core::scheduler::{
    BatchEngine, EngineCapsSnapshot, ExecStatsSnapshot, RequestSpec, SchedulerEvent,
};

/// Deterministic fake engine simulating per-sequence KV watermarks, independent RNG seeds,
/// shared `eval_batch` graph tracking, and controllable failures.
pub(super) struct MockBatchEngine {
    pub(super) n_ctx: usize,
    pub(super) n_ubatch: usize,
    pub(super) n_seq_max: usize,
    pub(super) paged_kv: bool,
    pub(super) block_size: u32,
    pub(super) active_seqs: HashMap<i32, (Vec<i32>, u32)>, // seq_id -> (written_tokens, seed)
    pub(super) next_seq_hint: i32,
    pub(super) last_outputs: Vec<(i32, i32)>, // (seq_id, next_tok_hint)
    pub(super) invalid: bool,
    pub(super) recreate_count: usize,
    pub(super) max_batch_seqs_seen: usize,
    pub(super) mixed_batches_seen: usize,
    pub(super) eval_calls: u64,
    pub(super) graph_builds: u64,
    pub(super) graph_reuses: u64,
    pub(super) sync_calls: u64,
    pub(super) last_shape: (usize, usize),
    pub(super) fail_next_eval_partial: bool,
    pub(super) eog_token: i32,
    pub(super) eos_after_len: Option<usize>,
    pub(super) fork_calls: usize,
}

impl MockBatchEngine {
    pub(super) fn new(n_ctx: usize, n_ubatch: usize, n_seq_max: usize, paged_kv: bool) -> Self {
        Self {
            n_ctx,
            n_ubatch,
            n_seq_max,
            paged_kv,
            block_size: 16,
            active_seqs: HashMap::new(),
            next_seq_hint: 0,
            last_outputs: Vec::new(),
            invalid: false,
            recreate_count: 0,
            max_batch_seqs_seen: 0,
            mixed_batches_seen: 0,
            eval_calls: 0,
            graph_builds: 0,
            graph_reuses: 0,
            sync_calls: 0,
            last_shape: (0, 0),
            fail_next_eval_partial: false,
            eog_token: 999_999,
            eos_after_len: None,
            fork_calls: 0,
        }
    }
}

impl BatchEngine for MockBatchEngine {
    fn caps(&self) -> EngineCapsSnapshot {
        EngineCapsSnapshot {
            backend_name: "mock".into(),
            n_ctx: self.n_ctx,
            n_ubatch: self.n_ubatch,
            n_seq_max: self.n_seq_max,
            vocab_size: 1024,
            paged_kv: self.paged_kv,
            block_size: if self.paged_kv { self.block_size } else { 0 },
            kv_row_bytes_all_layers: 1024,
            kv_reserved_gpu_bytes: 0,
            kv_reserved_host_bytes: (self.n_ctx as u64) * 1024,
            kv_token_capacity: self.n_ctx,
            compute_workspace_gpu_bytes: 0,
            compute_workspace_cpu_bytes: 65536,
            temp_graph_bytes: 16384,
            migration_staging_bytes: 0,
            model_weight_gpu_bytes: 0,
            model_weight_host_bytes: 1_048_576,
        }
    }

    fn seq_create(&mut self) -> EngineResult<i32> {
        for off in 0..self.n_seq_max {
            let sid = ((self.next_seq_hint as usize + off) % self.n_seq_max) as i32;
            if let std::collections::hash_map::Entry::Vacant(e) = self.active_seqs.entry(sid) {
                e.insert((Vec::new(), 42));
                self.next_seq_hint = (sid + 1) % (self.n_seq_max as i32);
                return Ok(sid);
            }
        }
        Err(EngineError::Native {
            status: EngineStatus::OutOfMemory,
            message: "no free mock seq slots".into(),
        })
    }

    fn seq_destroy(&mut self, seq_id: i32) -> EngineResult<()> {
        self.active_seqs
            .remove(&seq_id)
            .map(|_| ())
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })
    }

    fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()> {
        if let Some((toks, _)) = self.active_seqs.get_mut(&seq_id) {
            toks.clear();
            return Ok(());
        }
        Err(EngineError::Native {
            status: EngineStatus::InvalidArgument,
            message: format!("unknown seq_id {seq_id}"),
        })
    }

    fn seq_set_seed(&mut self, seq_id: i32, seed: u32) -> EngineResult<()> {
        if let Some((_, s)) = self.active_seqs.get_mut(&seq_id) {
            *s = seed;
            return Ok(());
        }
        Err(EngineError::Native {
            status: EngineStatus::InvalidArgument,
            message: format!("unknown seq_id {seq_id}"),
        })
    }

    fn seq_fork_prefix(&mut self, src: i32, dst: i32, len: i32) -> EngineResult<i32> {
        if !self.paged_kv {
            return Err(EngineError::Native {
                status: EngineStatus::Unsupported,
                message: "fork requires paged".into(),
            });
        }
        let prefix = {
            let (st, _) = self
                .active_seqs
                .get(&src)
                .ok_or_else(|| EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: "bad src".into(),
                })?;
            let n = if len < 0 { st.len() } else { len as usize }.min(st.len());
            st[..n].to_vec()
        };
        let (dt, _) = self
            .active_seqs
            .get_mut(&dst)
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: "bad dst".into(),
            })?;
        *dt = prefix.clone();
        self.fork_calls += 1;
        Ok(prefix.len() as i32)
    }

    fn eval_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_ids: &[i32],
        logits_mask: &[u8],
    ) -> EngineResult<()> {
        assert_eq!(tokens.len(), positions.len());
        assert_eq!(tokens.len(), seq_ids.len());
        assert_eq!(tokens.len(), logits_mask.len());
        assert!(
            tokens.len() <= self.n_ubatch,
            "eval_batch exceeded n_ubatch"
        );

        // Validate contiguous positions per sequence and reject duplicate (seq_id, pos).
        let mut seen_sp = HashSet::new();
        let mut seq_counts: HashMap<i32, usize> = HashMap::new();
        for i in 0..tokens.len() {
            let sid = seq_ids[i];
            let pos = positions[i];
            assert!(
                seen_sp.insert((sid, pos)),
                "duplicate (seq_id, pos)=({sid},{pos})"
            );
            *seq_counts.entry(sid).or_insert(0) += 1;
            let (st, _) = self
                .active_seqs
                .get(&sid)
                .ok_or_else(|| EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: format!("inactive seq {sid}"),
                })?;
            assert!(
                pos >= 0 && (pos as usize) < self.n_ctx,
                "pos {pos} out of n_ctx"
            );
            let expected_floor = st.len() as i32;
            if pos > expected_floor + (i as i32) {
                return Err(EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: "position gap".into(),
                });
            }
        }
        self.max_batch_seqs_seen = self.max_batch_seqs_seen.max(seq_counts.len());
        let has_multi_tok_seq = seq_counts.values().any(|&c| c > 1);
        if seq_counts.len() >= 2 && has_multi_tok_seq {
            self.mixed_batches_seen += 1;
        }

        // Write tokens (simulate partial batch failure mutating first token before failing).
        let mut outs = Vec::new();
        for i in 0..tokens.len() {
            let sid = seq_ids[i];
            let pos = positions[i] as usize;
            let (st, seed) = self.active_seqs.get_mut(&sid).unwrap();
            if pos == st.len() {
                st.push(tokens[i]);
            } else if pos < st.len() {
                st[pos] = tokens[i];
            } else {
                return Err(EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: "non-contiguous KV write".into(),
                });
            }
            if self.fail_next_eval_partial && i == 0 {
                self.fail_next_eval_partial = false;
                return Err(EngineError::Native {
                    status: EngineStatus::InternalError,
                    message: "injected partial batch failure after mutating first seq".into(),
                });
            }
            if logits_mask[i] != 0 {
                // Deterministic token derived ONLY from this sequence's seed and its own pos.
                let tok = if self.eos_after_len.is_some_and(|lim| st.len() >= lim) {
                    self.eog_token
                } else {
                    (((*seed as usize).wrapping_mul(17)
                        + pos * 3
                        + tokens[i].unsigned_abs() as usize)
                        % 1000) as i32
                };
                outs.push((sid, tok));
            }
        }

        self.eval_calls += 1;
        self.sync_calls += 1;
        let shape = (tokens.len(), outs.len());
        if shape == self.last_shape && shape.0 == 1 && shape.1 == 1 {
            self.graph_reuses += 1;
        } else {
            self.graph_builds += 1;
            self.last_shape = shape;
        }
        self.last_outputs = outs;
        Ok(())
    }

    fn sample_next_ex(
        &mut self,
        output_index: i32,
        params: &SamplingExParams,
        _recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)> {
        let (_, tok) = self
            .last_outputs
            .get(output_index as usize)
            .copied()
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("bad output_index {output_index}"),
            })?;
        let stopped = tok == self.eog_token || params.stop_tokens.contains(&tok);
        Ok((tok, stopped))
    }

    fn is_eog(&self, token: i32) -> bool {
        token == self.eog_token
    }

    fn is_invalid(&self) -> bool {
        self.invalid
    }

    fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32> {
        let (st, _) = self
            .active_seqs
            .get(&seq_id)
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })?;
        Ok(st.len() as i32 - 1)
    }

    fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, _pos_max: i32) -> EngineResult<()> {
        let (st, _) = self
            .active_seqs
            .get_mut(&seq_id)
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })?;
        let keep = pos_min.max(0) as usize;
        if keep < st.len() {
            st.truncate(keep);
        }
        Ok(())
    }

    fn exec_stats(&self) -> ExecStatsSnapshot {
        ExecStatsSnapshot {
            graph_builds: self.graph_builds,
            graph_allocs: self.graph_builds,
            graph_reuses: self.graph_reuses,
            sync_calls: self.sync_calls,
            last_n_outputs: self.last_outputs.len() as u32,
            ..ExecStatsSnapshot::default()
        }
    }

    fn paged_stats(&self) -> Option<PagedKvStats> {
        if !self.paged_kv {
            return None;
        }
        let total_toks: usize = self.active_seqs.values().map(|(t, _)| t.len()).sum();
        let blocks = total_toks.div_ceil(self.block_size as usize) as u32;
        Some(PagedKvStats {
            block_size: self.block_size,
            host_blocks_total: (self.n_ctx as u32).div_ceil(self.block_size),
            host_blocks_used: blocks,
            host_bytes_total: (self.n_ctx as u64) * 1024,
            logical_kv_bytes: (total_toks as u64) * 1024,
            physical_kv_bytes_used: (blocks as u64) * (self.block_size as u64) * 1024,
            ..PagedKvStats::default()
        })
    }

    fn reset_all(&mut self) -> EngineResult<()> {
        self.active_seqs.clear();
        self.last_outputs.clear();
        Ok(())
    }

    fn recreate_context(&mut self) -> EngineResult<()> {
        self.active_seqs.clear();
        self.last_outputs.clear();
        self.invalid = false;
        self.recreate_count += 1;
        Ok(())
    }
}

pub(super) fn make_spec(prompt_len: usize, max_tokens: u32, seed: u32) -> RequestSpec {
    let toks: Vec<i32> = (0..prompt_len)
        .map(|i| ((i + seed as usize) % 200) as i32 + 1)
        .collect();
    let mut sp = SamplingExParams::default();
    sp.base.seed = seed;
    RequestSpec::new(toks, sp, max_tokens)
}

#[derive(Default)]
pub(super) struct Collected {
    pub(super) tokens: Vec<(i32, usize)>,
    pub(super) terminals: usize,
    pub(super) outcome: Option<&'static str>,
}

pub(super) fn drain_rx(rx: &mpsc::Receiver<SchedulerEvent>, acc: &mut Collected) {
    while let Ok(ev) = rx.try_recv() {
        match ev {
            SchedulerEvent::Token {
                token_id,
                step_index,
                ..
            } => {
                assert_eq!(acc.terminals, 0, "token emitted after terminal event!");
                acc.tokens.push((token_id, step_index));
            }
            SchedulerEvent::Completed(_) => {
                acc.terminals += 1;
                acc.outcome = Some("completed");
            }
            SchedulerEvent::Cancelled(_) => {
                acc.terminals += 1;
                acc.outcome = Some("cancelled");
            }
            SchedulerEvent::Failed { .. } => {
                acc.terminals += 1;
                acc.outcome = Some("failed");
            }
        }
    }
}
