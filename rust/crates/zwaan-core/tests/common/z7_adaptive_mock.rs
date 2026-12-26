//! Synthetic deterministic mock `BatchEngine` for Z7.3 scheduler tests.
//! Never used for physical GPU benchmarks or roofline measurements.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use zwaan_core::engine::{EngineError, EngineResult, EngineStatus, PagedKvStats, SamplingExParams};
use zwaan_core::scheduler::{BatchEngine, EngineCapsSnapshot, ExecStatsSnapshot};

const MIB: u64 = 1024 * 1024;

pub struct AdaptiveMockEngine {
    pub caps: EngineCapsSnapshot,
    pub next_sid: i32,
    pub seqs: HashMap<i32, Vec<i32>>,
    pub offloaded_seqs: HashMap<i32, Vec<i32>>,
    pub support_host_offload: bool,
    pub last_outputs: Vec<i32>,
    pub next_tok: i32,
    pub eval_calls: u64,
    pub eval_history: Vec<(usize, usize, bool)>,
    pub offload_calls: u64,
    pub restore_calls: u64,
    pub fail_next_restore: bool,
    pub fork_calls: u64,
    pub destroy_calls: u64,
    pub fail_next_eval: bool,
    pub cancel_on_sample_req_flag: Option<Arc<AtomicBool>>,
    pub cancel_after_samples: usize,
    pub samples_done: usize,
    pub last_batch_tokens: Vec<(i32, i32, i32)>,
}

impl AdaptiveMockEngine {
    pub fn new(n_ctx: usize, n_ubatch: usize, n_seq_max: usize, paged_kv: bool) -> Self {
        Self {
            caps: EngineCapsSnapshot {
                backend_name: "synthetic_cuda".into(),
                n_ctx,
                n_ubatch,
                n_seq_max,
                vocab_size: 256,
                paged_kv,
                block_size: if paged_kv { 16 } else { 0 },
                kv_row_bytes_all_layers: 1024,
                kv_reserved_gpu_bytes: (n_ctx as u64) * 1024,
                kv_reserved_host_bytes: 0,
                kv_token_capacity: n_ctx,
                compute_workspace_gpu_bytes: 64 * MIB,
                compute_workspace_cpu_bytes: 16 * MIB,
                temp_graph_bytes: 8 * MIB,
                migration_staging_bytes: 0,
                model_weight_gpu_bytes: 512 * MIB,
                model_weight_host_bytes: 0,
            },
            next_sid: 0,
            seqs: HashMap::new(),
            offloaded_seqs: HashMap::new(),
            support_host_offload: false,
            last_outputs: Vec::new(),
            next_tok: 1000,
            eval_calls: 0,
            eval_history: Vec::new(),
            offload_calls: 0,
            restore_calls: 0,
            fail_next_restore: false,
            fork_calls: 0,
            destroy_calls: 0,
            fail_next_eval: false,
            cancel_on_sample_req_flag: None,
            cancel_after_samples: 0,
            samples_done: 0,
            last_batch_tokens: Vec::new(),
        }
    }
}

impl BatchEngine for AdaptiveMockEngine {
    fn caps(&self) -> EngineCapsSnapshot {
        self.caps.clone()
    }

    fn seq_create(&mut self) -> EngineResult<i32> {
        let max = self.caps.n_seq_max;
        for off in 0..max {
            let sid = ((self.next_sid as usize + off) % max) as i32;
            if !self.seqs.contains_key(&sid) && !self.offloaded_seqs.contains_key(&sid) {
                self.seqs.insert(sid, Vec::new());
                self.next_sid = (sid + 1) % (max as i32);
                return Ok(sid);
            }
        }
        Err(EngineError::Native {
            status: EngineStatus::OutOfMemory,
            message: "synthetic no free slots".into(),
        })
    }

    fn seq_destroy(&mut self, seq_id: i32) -> EngineResult<()> {
        self.destroy_calls += 1;
        let removed_active = self.seqs.remove(&seq_id).is_some();
        let removed_offload = self.offloaded_seqs.remove(&seq_id).is_some();
        if removed_active || removed_offload {
            Ok(())
        } else {
            Err(EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })
        }
    }

    fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()> {
        if let Some(v) = self.seqs.get_mut(&seq_id) {
            v.clear();
            return Ok(());
        }
        Err(EngineError::Native {
            status: EngineStatus::InvalidArgument,
            message: format!("unknown seq_id {seq_id}"),
        })
    }

    fn seq_set_seed(&mut self, _seq_id: i32, _seed: u32) -> EngineResult<()> {
        Ok(())
    }

    fn seq_fork_prefix(&mut self, src: i32, dst: i32, len: i32) -> EngineResult<i32> {
        let prefix = self.seqs.get(&src).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InvalidArgument,
            message: "bad src".into(),
        })?[..len.max(0) as usize]
            .to_vec();
        let d = self.seqs.get_mut(&dst).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InvalidArgument,
            message: "bad dst".into(),
        })?;
        *d = prefix.clone();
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
        if self.fail_next_eval {
            self.fail_next_eval = false;
            return Err(EngineError::Native {
                status: EngineStatus::InternalError,
                message: "synthetic eval failure".into(),
            });
        }
        self.eval_calls += 1;
        self.last_outputs.clear();
        self.last_batch_tokens.clear();

        let mut per_seq_counts: HashMap<i32, usize> = HashMap::new();
        for &sid in seq_ids {
            *per_seq_counts.entry(sid).or_insert(0) += 1;
        }
        let mut prefill_toks = 0usize;
        let mut decode_toks = 0usize;
        let mut seen_sp = HashSet::new();
        for i in 0..tokens.len() {
            let sid = seq_ids[i];
            let pos = positions[i];
            assert!(
                seen_sp.insert((sid, pos)),
                "duplicate (seq_id={sid}, pos={pos})"
            );
            let st = self.seqs.get_mut(&sid).expect("active seq exists");
            assert_eq!(
                pos as usize,
                st.len(),
                "non-contiguous KV position for seq {sid}: got {pos}, expected {}",
                st.len()
            );
            st.push(tokens[i]);
            self.last_batch_tokens.push((sid, pos, tokens[i]));
            if per_seq_counts[&sid] > 1 || pos == 0 {
                prefill_toks += 1;
            } else {
                decode_toks += 1;
            }
            if logits_mask[i] != 0 {
                let tok = self.next_tok;
                self.next_tok += 1;
                self.last_outputs.push(tok);
            }
        }
        if let Some(ref flag) = self.cancel_on_sample_req_flag {
            if self.cancel_after_samples == 0 {
                flag.store(true, Ordering::Release);
            }
        }
        self.eval_history.push((
            prefill_toks,
            decode_toks,
            prefill_toks > 0 && decode_toks > 0,
        ));
        Ok(())
    }

    fn sample_next_ex(
        &mut self,
        output_index: i32,
        _params: &SamplingExParams,
        _recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)> {
        self.samples_done += 1;
        if let Some(ref flag) = self.cancel_on_sample_req_flag {
            if self.samples_done >= self.cancel_after_samples {
                flag.store(true, Ordering::Release);
            }
        }
        Ok((self.last_outputs[output_index as usize], false))
    }

    fn is_eog(&self, _token: i32) -> bool {
        false
    }

    fn is_invalid(&self) -> bool {
        false
    }

    fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32> {
        Ok(self
            .seqs
            .get(&seq_id)
            .map(|v| v.len() as i32 - 1)
            .unwrap_or(-1))
    }

    fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, _pos_max: i32) -> EngineResult<()> {
        if let Some(v) = self.seqs.get_mut(&seq_id) {
            v.truncate(pos_min.max(0) as usize);
        }
        Ok(())
    }

    fn kv_offload_to_host(&mut self, seq_id: i32) -> EngineResult<bool> {
        if !self.support_host_offload {
            return Ok(false);
        }
        if let Some(st) = self.seqs.remove(&seq_id) {
            self.offloaded_seqs.insert(seq_id, st);
            self.offload_calls += 1;
            return Ok(true);
        }
        Ok(false)
    }

    fn kv_restore_from_host(&mut self, seq_id: i32) -> EngineResult<bool> {
        if !self.support_host_offload || self.fail_next_restore {
            self.fail_next_restore = false;
            return Ok(false);
        }
        if let Some(st) = self.offloaded_seqs.remove(&seq_id) {
            self.seqs.insert(seq_id, st);
            self.restore_calls += 1;
            return Ok(true);
        }
        Ok(false)
    }

    fn exec_stats(&self) -> ExecStatsSnapshot {
        ExecStatsSnapshot {
            paged_kv_active: self.caps.paged_kv,
            ..Default::default()
        }
    }

    fn paged_stats(&self) -> Option<PagedKvStats> {
        None
    }

    fn reset_all(&mut self) -> EngineResult<()> {
        self.seqs.clear();
        self.offloaded_seqs.clear();
        Ok(())
    }

    fn recreate_context(&mut self) -> EngineResult<()> {
        self.seqs.clear();
        self.offloaded_seqs.clear();
        Ok(())
    }
}
