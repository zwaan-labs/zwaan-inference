//! Shared deterministic mock engine and helpers for Z7.4a prefix cache tests.

use std::collections::HashMap;

use zwaan_core::engine::{EngineError, EngineResult, EngineStatus, PagedKvStats, SamplingExParams};
use zwaan_core::scheduler::{
    BatchEngine, EngineCapsSnapshot, ExecStatsSnapshot, PrefixCacheCompatKey, PrefixCacheConfig,
    RequestSpec, RequestStats, Scheduler, SchedulerConfig, SchedulerEvent,
};

pub fn test_cfg(
    max_retained_entries: usize,
    max_cached_blocks: usize,
    align_to_block_size: bool,
) -> PrefixCacheConfig {
    PrefixCacheConfig {
        enabled: true,
        max_retained_entries,
        max_cached_blocks,
        align_to_block_size,
        retain_completed_seqs: true,
        min_prefix_tokens: 1,
    }
}

pub struct PrefixMockEngine {
    pub n_ctx: usize,
    pub n_ubatch: usize,
    pub n_seq_max: usize,
    pub paged_kv: bool,
    pub block_size: u32,
    pub seqs: HashMap<i32, Vec<i32>>,
    next_seq_hint: i32,
    last_outputs: Vec<(i32, i32)>,
    pub invalid: bool,
    pub eval_calls: u64,
    pub total_eval_tokens: usize,
    pub fork_calls: Vec<(i32, i32, i32)>,
    pub fail_next_fork: bool,
    pub destroy_calls: usize,
    pub eog_token: i32,
}

impl PrefixMockEngine {
    pub fn new(n_ctx: usize, n_seq_max: usize, paged_kv: bool, block_size: u32) -> Self {
        Self {
            n_ctx,
            n_ubatch: n_ctx.max(64),
            n_seq_max,
            paged_kv,
            block_size,
            seqs: HashMap::new(),
            next_seq_hint: 0,
            last_outputs: Vec::new(),
            invalid: false,
            eval_calls: 0,
            total_eval_tokens: 0,
            fork_calls: Vec::new(),
            fail_next_fork: false,
            destroy_calls: 0,
            eog_token: 999_999,
        }
    }
}

impl BatchEngine for PrefixMockEngine {
    fn caps(&self) -> EngineCapsSnapshot {
        EngineCapsSnapshot {
            backend_name: "prefix_mock".into(),
            n_ctx: self.n_ctx,
            n_ubatch: self.n_ubatch,
            n_seq_max: self.n_seq_max,
            vocab_size: 2048,
            paged_kv: self.paged_kv,
            block_size: if self.paged_kv { self.block_size } else { 0 },
            kv_row_bytes_all_layers: 1024,
            kv_reserved_gpu_bytes: 0,
            kv_reserved_host_bytes: (self.n_ctx as u64) * 1024,
            kv_token_capacity: self.n_ctx,
            compute_workspace_gpu_bytes: 0,
            compute_workspace_cpu_bytes: 65_536,
            temp_graph_bytes: 16_384,
            migration_staging_bytes: 0,
            model_weight_gpu_bytes: 0,
            model_weight_host_bytes: 1_048_576,
        }
    }

    fn seq_create(&mut self) -> EngineResult<i32> {
        for off in 0..self.n_seq_max {
            let sid = ((self.next_seq_hint as usize + off) % self.n_seq_max) as i32;
            if let std::collections::hash_map::Entry::Vacant(e) = self.seqs.entry(sid) {
                e.insert(Vec::new());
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
        self.destroy_calls += 1;
        self.seqs
            .remove(&seq_id)
            .map(|_| ())
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })
    }

    fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()> {
        if let Some(toks) = self.seqs.get_mut(&seq_id) {
            toks.clear();
            Ok(())
        } else {
            Err(EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })
        }
    }

    fn seq_set_seed(&mut self, _seq_id: i32, _seed: u32) -> EngineResult<()> {
        Ok(())
    }

    fn seq_fork_prefix(
        &mut self,
        src_seq_id: i32,
        dst_seq_id: i32,
        prefix_len: i32,
    ) -> EngineResult<i32> {
        self.fork_calls.push((src_seq_id, dst_seq_id, prefix_len));
        if self.fail_next_fork {
            self.fail_next_fork = false;
            return Err(EngineError::Native {
                status: EngineStatus::InternalError,
                message: "injected fork failure".into(),
            });
        }
        if !self.paged_kv {
            return Err(EngineError::Native {
                status: EngineStatus::Unsupported,
                message: "paged_kv off".into(),
            });
        }
        let src = self
            .seqs
            .get(&src_seq_id)
            .cloned()
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: "missing src seq".into(),
            })?;
        let n = (prefix_len.max(0) as usize).min(src.len());
        let dst = self
            .seqs
            .get_mut(&dst_seq_id)
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: "missing dst seq".into(),
            })?;
        // Deep copy simulates COW-isolated physical blocks per sequence.
        *dst = src[..n].to_vec();
        Ok(n as i32)
    }

    fn eval_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_ids: &[i32],
        logits_mask: &[u8],
    ) -> EngineResult<()> {
        self.eval_calls += 1;
        self.total_eval_tokens += tokens.len();
        self.last_outputs.clear();
        for i in 0..tokens.len() {
            let sid = seq_ids[i];
            let pos = positions[i] as usize;
            let entry = self.seqs.entry(sid).or_default();
            assert_eq!(
                pos,
                entry.len(),
                "position discontinuity on seq {sid}: expected {}, got {pos}",
                entry.len()
            );
            entry.push(tokens[i]);
            if logits_mask[i] != 0 {
                let next_tok = (tokens[i].wrapping_mul(31).wrapping_add(pos as i32)) & 0x7fff;
                self.last_outputs.push((sid, next_tok));
            }
        }
        Ok(())
    }

    fn sample_next_ex(
        &mut self,
        output_index: i32,
        _params: &SamplingExParams,
        _recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)> {
        let (_sid, tok) = self.last_outputs[output_index as usize];
        Ok((tok, tok == self.eog_token))
    }

    fn is_eog(&self, token: i32) -> bool {
        token == self.eog_token
    }

    fn is_invalid(&self) -> bool {
        self.invalid
    }

    fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32> {
        Ok(self
            .seqs
            .get(&seq_id)
            .map(|t| t.len() as i32 - 1)
            .unwrap_or(-1))
    }

    fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, _pos_max: i32) -> EngineResult<()> {
        if let Some(toks) = self.seqs.get_mut(&seq_id) {
            if pos_min <= 0 {
                toks.clear();
            } else {
                toks.truncate(pos_min as usize);
            }
        }
        Ok(())
    }

    fn exec_stats(&self) -> ExecStatsSnapshot {
        ExecStatsSnapshot {
            last_compute_us: 100,
            paged_kv_active: self.paged_kv,
            ..Default::default()
        }
    }

    fn paged_stats(&self) -> Option<PagedKvStats> {
        if self.paged_kv {
            Some(PagedKvStats {
                block_size: self.block_size,
                gpu_blocks_total: (self.n_ctx / self.block_size.max(1) as usize) as u32,
                gpu_bytes_total: (self.n_ctx as u64) * 1024,
                ..Default::default()
            })
        } else {
            None
        }
    }

    fn reset_all(&mut self) -> EngineResult<()> {
        self.seqs.clear();
        Ok(())
    }

    fn recreate_context(&mut self) -> EngineResult<()> {
        self.seqs.clear();
        self.invalid = false;
        Ok(())
    }
}

pub fn base_compat(domain: &str, block_size: u32) -> PrefixCacheCompatKey {
    PrefixCacheCompatKey {
        isolation_domain: domain.to_string(),
        model_sha256: "aaa111".to_string(),
        model_revision: "rev1".to_string(),
        tokenizer_sha256: "tok111".to_string(),
        arch_kind: "qwen2".to_string(),
        adapter_id: "base".to_string(),
        rope_config_digest: "rope_default".to_string(),
        kv_dtype_k: "f16".to_string(),
        kv_dtype_v: "f16".to_string(),
        exec_config_digest: "exec_fa_on".to_string(),
        block_size,
        position_semantics: "causal_0_based".to_string(),
    }
}

pub fn make_sched(
    n_ctx: usize,
    n_seq_max: usize,
    paged_kv: bool,
    block_size: u32,
    prefill_chunk_size: usize,
) -> Scheduler<PrefixMockEngine> {
    let eng = PrefixMockEngine::new(n_ctx, n_seq_max, paged_kv, block_size);
    let cfg = SchedulerConfig {
        max_active_seqs: n_seq_max,
        max_batch_tokens: n_ctx,
        prefill_chunk_size,
        paged_kv,
        paged_block_size: block_size,
        ..Default::default()
    };
    Scheduler::new(eng, cfg).expect("scheduler init")
}

pub fn make_spec(tokens: Vec<i32>, max_tokens: u32, domain: Option<&str>) -> RequestSpec {
    let mut s = RequestSpec::new(tokens, SamplingExParams::default(), max_tokens);
    s.isolation_domain = domain.map(str::to_string);
    s
}

pub fn seq_tokens(start: i32, len: usize) -> Vec<i32> {
    (0..len as i32).map(|i| start + i).collect()
}

pub fn collide_tok(_tok: i32) -> u64 {
    42
}

pub fn collide_compat(_k: &PrefixCacheCompatKey) -> u64 {
    42
}

pub fn drain_completed(rx: &std::sync::mpsc::Receiver<SchedulerEvent>) -> Option<RequestStats> {
    let mut done = None;
    while let Ok(ev) = rx.try_recv() {
        if let SchedulerEvent::Completed(st) = ev {
            done = Some(st);
        }
    }
    done
}

pub fn run_to_idle<E: BatchEngine>(sched: &mut Scheduler<E>) {
    for _ in 0..256 {
        if !sched.has_pending_work() {
            return;
        }
        if !sched.step() {
            break;
        }
    }
    assert!(!sched.has_pending_work(), "scheduler did not reach idle");
}
