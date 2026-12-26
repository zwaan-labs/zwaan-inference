//! Execution backend abstraction bridging `zwaan_core::scheduler` and `NativeContext`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::engine::{
    ContextParams, EngineError, EngineResult, EngineStatus, NativeContext, NativeModel,
    PagedKvParams, PagedKvStats, SamplingExParams,
};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineCapsSnapshot {
    pub backend_name: String,
    pub n_ctx: usize,
    pub n_ubatch: usize,
    pub n_seq_max: usize,
    pub vocab_size: i32,
    pub paged_kv: bool,
    pub block_size: u32,
    pub kv_row_bytes_all_layers: u64,
    pub kv_reserved_gpu_bytes: u64,
    pub kv_reserved_host_bytes: u64,
    pub kv_token_capacity: usize,
    pub compute_workspace_gpu_bytes: u64,
    pub compute_workspace_cpu_bytes: u64,
    pub temp_graph_bytes: u64,
    pub migration_staging_bytes: u64,
    pub model_weight_gpu_bytes: u64,
    pub model_weight_host_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ExecStatsSnapshot {
    pub graph_builds: u64,
    pub graph_allocs: u64,
    pub graph_reuses: u64,
    pub sync_calls: u64,
    pub last_graph_build_us: u64,
    pub last_graph_alloc_us: u64,
    pub last_compute_us: u64,
    pub last_logits_d2h_us: u64,
    pub compute_workspace_gpu: u64,
    pub compute_workspace_cpu: u64,
    pub kv_cache_bytes: u64,
    pub last_sched_splits: i32,
    pub last_n_outputs: u32,
    pub using_flash_attn: bool,
    pub using_gpu_argmax: bool,
    pub using_pinned_host: bool,
    pub paged_kv_active: bool,
}

pub trait BatchEngine: Send {
    fn caps(&self) -> EngineCapsSnapshot;
    fn seq_create(&mut self) -> EngineResult<i32>;
    fn seq_destroy(&mut self, seq_id: i32) -> EngineResult<()>;
    fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()>;
    fn seq_set_seed(&mut self, seq_id: i32, seed: u32) -> EngineResult<()>;
    fn seq_fork_prefix(
        &mut self,
        src_seq_id: i32,
        dst_seq_id: i32,
        prefix_len: i32,
    ) -> EngineResult<i32>;
    fn eval_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_ids: &[i32],
        logits_mask: &[u8],
    ) -> EngineResult<()>;
    fn sample_next_ex(
        &mut self,
        output_index: i32,
        params: &SamplingExParams,
        recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)>;
    fn is_eog(&self, token: i32) -> bool;
    fn is_invalid(&self) -> bool;
    fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32>;
    fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, pos_max: i32) -> EngineResult<()>;
    /// Optional opt-in host-tier offload hook for paged KV preemption.
    /// Returns `Ok(true)` if the sequence KV was offloaded to host memory and its GPU slot released.
    fn kv_offload_to_host(&mut self, _seq_id: i32) -> EngineResult<bool> {
        Ok(false)
    }
    /// Optional opt-in restore hook paired with `kv_offload_to_host`.
    /// Returns `Ok(true)` if the sequence KV is back in execution tier and ready to resume.
    fn kv_restore_from_host(&mut self, _seq_id: i32) -> EngineResult<bool> {
        Ok(false)
    }
    fn exec_stats(&self) -> ExecStatsSnapshot;
    fn paged_stats(&self) -> Option<PagedKvStats>;
    fn reset_all(&mut self) -> EngineResult<()>;
    fn recreate_context(&mut self) -> EngineResult<()>;
}

/// Real native engine adapter wrapping a single `!Sync` `NativeContext` (owned exclusively
/// by the scheduler worker thread) and shared immutable `NativeModel`.
pub struct NativeBatchEngine {
    model: Arc<NativeModel>,
    ctx: NativeContext,
    ctx_params: ContextParams,
    paged_params: Option<PagedKvParams>,
    caps: EngineCapsSnapshot,
}

fn release_default_seq0(ctx: &mut NativeContext) -> EngineResult<()> {
    // Release the engine's default pre-active seq_id=0 so the scheduler owns all
    // `n_seq_max` slots cleanly (including n_seq_max==1); ignore Unsupported on older libs.
    match ctx.seq_destroy(0) {
        Ok(()) => Ok(()),
        Err(EngineError::Native {
            status: EngineStatus::InvalidArgument | EngineStatus::Unsupported,
            ..
        }) => Ok(()),
        Err(e) => Err(e),
    }
}

impl NativeBatchEngine {
    pub fn new(
        model: Arc<NativeModel>,
        mut ctx: NativeContext,
        ctx_params: ContextParams,
        paged_params: Option<PagedKvParams>,
        backend_name: String,
    ) -> EngineResult<Self> {
        let info = model.info()?;
        release_default_seq0(&mut ctx)?;
        let exec = ctx.exec_stats().unwrap_or_default();
        let pstats = paged_params
            .as_ref()
            .and_then(|_| ctx.paged_kv_stats().ok());

        let (kv_reserved_gpu, kv_reserved_host, kv_token_capacity, block_size) =
            if let Some(ps) = pstats {
                let bs = ps.block_size.max(1);
                let exec_blocks = if ps.gpu_blocks_total > 0 {
                    ps.gpu_blocks_total
                } else {
                    ps.host_blocks_total
                };
                let cap = (exec_blocks as usize)
                    .saturating_mul(bs as usize)
                    .min(ctx_params.n_ctx as usize);
                (ps.gpu_bytes_total, ps.host_bytes_total, cap, bs)
            } else {
                let total_kv = exec.kv_cache_bytes;
                let (g, h) = if ctx_params.kv_offload && !backend_name.eq_ignore_ascii_case("cpu") {
                    (total_kv, 0)
                } else {
                    (0, total_kv)
                };
                (g, h, ctx_params.n_ctx as usize, 0)
            };

        let kv_row_bytes_all_layers = if kv_token_capacity > 0 {
            let total_kv = kv_reserved_gpu.saturating_add(kv_reserved_host);
            total_kv / (kv_token_capacity as u64)
        } else {
            0
        };

        let n_seq_max = ctx_params.n_seq_max.max(1) as usize;
        let n_ubatch = ctx_params.n_ubatch.max(1) as usize;
        let vocab = info.vocab_size.max(1) as u64;
        // Conservative estimate of pinned logits + mask staging buffers owned by Qwen2Runner.
        let logits_buf = (n_seq_max.min(n_ubatch) as u64)
            .saturating_mul(vocab)
            .saturating_mul(4);
        let mask_elem = if ctx_params.flash_attn { 2u64 } else { 4u64 };
        let mask_buf = (n_ubatch as u64)
            .saturating_mul(ctx_params.n_ctx as u64)
            .saturating_mul(mask_elem);
        let temp_graph_bytes = logits_buf.saturating_add(mask_buf);

        let (weight_gpu, weight_host) = if backend_name.eq_ignore_ascii_case("cpu") {
            (0, info.model_size_bytes)
        } else {
            (info.model_size_bytes, 0)
        };

        let caps = EngineCapsSnapshot {
            backend_name,
            n_ctx: ctx_params.n_ctx as usize,
            n_ubatch,
            n_seq_max,
            vocab_size: info.vocab_size,
            paged_kv: paged_params.is_some(),
            block_size,
            kv_row_bytes_all_layers,
            kv_reserved_gpu_bytes: kv_reserved_gpu,
            kv_reserved_host_bytes: kv_reserved_host,
            kv_token_capacity,
            compute_workspace_gpu_bytes: exec.compute_workspace_gpu,
            compute_workspace_cpu_bytes: exec.compute_workspace_cpu,
            temp_graph_bytes,
            // Synchronous migration currently uses ggml backend copy without extra persistent slab duplicates.
            migration_staging_bytes: 0,
            model_weight_gpu_bytes: weight_gpu,
            model_weight_host_bytes: weight_host,
        };

        Ok(Self {
            model,
            ctx,
            ctx_params,
            paged_params,
            caps,
        })
    }

    pub fn model(&self) -> &Arc<NativeModel> {
        &self.model
    }

    /// Override modeled GPU/host weight split using the reconciled placement plan so partial-GPU
    /// and heterogeneous MoE executions do not attribute 100% of model bytes to VRAM (Z10B-29).
    pub fn with_weight_split(mut self, gpu_bytes: u64, host_bytes: u64) -> Self {
        self.caps.model_weight_gpu_bytes = gpu_bytes;
        self.caps.model_weight_host_bytes = host_bytes;
        self
    }
}

impl BatchEngine for NativeBatchEngine {
    fn caps(&self) -> EngineCapsSnapshot {
        self.caps.clone()
    }

    fn seq_create(&mut self) -> EngineResult<i32> {
        match self.ctx.seq_create(None) {
            Ok(id) => Ok(id),
            Err(EngineError::Native {
                status: EngineStatus::Unsupported,
                ..
            }) if self.caps.n_seq_max == 1 => {
                // Single-sequence fallback for older reference libraries lacking `zwaan_seq_create`.
                self.ctx.reset()?;
                Ok(0)
            }
            Err(e) => Err(e),
        }
    }

    fn seq_destroy(&mut self, seq_id: i32) -> EngineResult<()> {
        match self.ctx.seq_destroy(seq_id) {
            Ok(()) => Ok(()),
            Err(EngineError::Native {
                status: EngineStatus::Unsupported,
                ..
            }) if self.caps.n_seq_max == 1 && seq_id == 0 => self.ctx.reset(),
            Err(e) => Err(e),
        }
    }

    fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()> {
        match self.ctx.seq_reset(seq_id) {
            Ok(()) => Ok(()),
            Err(EngineError::Native {
                status: EngineStatus::Unsupported,
                ..
            }) if self.caps.n_seq_max == 1 && seq_id == 0 => self.ctx.reset(),
            Err(e) => Err(e),
        }
    }

    fn seq_set_seed(&mut self, seq_id: i32, seed: u32) -> EngineResult<()> {
        match self.ctx.seq_set_seed(seq_id, seed) {
            Ok(()) => Ok(()),
            Err(EngineError::Native {
                status: EngineStatus::Unsupported,
                ..
            }) if self.caps.n_seq_max == 1 && seq_id == 0 => Ok(()),
            Err(e) => Err(e),
        }
    }

    fn seq_fork_prefix(
        &mut self,
        src_seq_id: i32,
        dst_seq_id: i32,
        prefix_len: i32,
    ) -> EngineResult<i32> {
        self.ctx.seq_fork_prefix(src_seq_id, dst_seq_id, prefix_len)
    }

    fn eval_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_ids: &[i32],
        logits_mask: &[u8],
    ) -> EngineResult<()> {
        self.ctx
            .eval_batch(tokens, positions, Some(seq_ids), Some(logits_mask))
    }

    fn sample_next_ex(
        &mut self,
        output_index: i32,
        params: &SamplingExParams,
        recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)> {
        match self.ctx.sample_next_ex(output_index, params, recent_tokens) {
            Ok(v) => Ok(v),
            Err(EngineError::Native {
                status: EngineStatus::Unsupported,
                ..
            }) => {
                // Graceful fallback on alpha.2-era libraries lacking `sample_next_ex`.
                let tok = self
                    .ctx
                    .sample_next(output_index, &params.base, recent_tokens)?;
                let stopped = self.model.is_eog(tok) || params.stop_tokens.contains(&tok);
                Ok((tok, stopped))
            }
            Err(e) => Err(e),
        }
    }

    fn is_eog(&self, token: i32) -> bool {
        self.model.is_eog(token)
    }

    fn is_invalid(&self) -> bool {
        self.ctx.is_invalid()
    }

    fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32> {
        self.ctx.kv_seq_pos_max(seq_id)
    }

    fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, pos_max: i32) -> EngineResult<()> {
        self.ctx.kv_rollback(seq_id, pos_min, pos_max)
    }

    fn exec_stats(&self) -> ExecStatsSnapshot {
        if let Some(es) = self.ctx.exec_stats() {
            ExecStatsSnapshot {
                graph_builds: es.graph_builds,
                graph_allocs: es.graph_allocs,
                graph_reuses: es.graph_reuses,
                sync_calls: es.sync_calls,
                last_graph_build_us: es.last_graph_build_us,
                last_graph_alloc_us: es.last_graph_alloc_us,
                last_compute_us: es.last_compute_us,
                last_logits_d2h_us: es.last_logits_d2h_us,
                compute_workspace_gpu: es.compute_workspace_gpu,
                compute_workspace_cpu: es.compute_workspace_cpu,
                kv_cache_bytes: es.kv_cache_bytes,
                last_sched_splits: es.last_sched_splits,
                last_n_outputs: es.last_n_outputs,
                using_flash_attn: es.using_flash_attn,
                using_gpu_argmax: es.using_gpu_argmax,
                using_pinned_host: es.using_pinned_host,
                paged_kv_active: es.paged_kv_active,
            }
        } else if let Ok(tel) = self.ctx.telemetry() {
            ExecStatsSnapshot {
                last_compute_us: tel.last_eval_us,
                last_logits_d2h_us: tel.last_logits_view_us,
                sync_calls: tel.eval_prefill_calls.saturating_add(tel.eval_decode_calls),
                ..ExecStatsSnapshot::default()
            }
        } else {
            ExecStatsSnapshot::default()
        }
    }

    fn paged_stats(&self) -> Option<PagedKvStats> {
        if self.paged_params.is_some() {
            self.ctx.paged_kv_stats().ok()
        } else {
            None
        }
    }

    fn reset_all(&mut self) -> EngineResult<()> {
        self.ctx.reset()
    }

    fn recreate_context(&mut self) -> EngineResult<()> {
        let mut fresh = if let Some(ref pkv) = self.paged_params {
            self.model.create_context_paged(&self.ctx_params, pkv)?
        } else {
            self.model.create_context(&self.ctx_params)?
        };
        release_default_seq0(&mut fresh)?;
        self.ctx = fresh;
        Ok(())
    }
}
