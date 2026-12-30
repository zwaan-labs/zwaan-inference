//! Safe RAII wrapper for mutable native execution contexts (`NativeContext`, `LogitsView`).

use std::cell::Cell;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr::{self, NonNull};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::ffi::{self, ZwaanEngineSymbols, ZWAAN_ENGINE_ABI_VERSION};
use super::types::{
    EngineError, EngineStatus, EngineTelemetry, NativeExecStats, PagedKvStats, SamplingExParams,
    SamplingParams,
};
use super::{check_status, CancelState, CancelToken, EngineResult, ModelInner};

/// Zero-copy borrowed logits slice tied at compile time to `&'ctx NativeContext`.
pub struct LogitsView<'ctx> {
    data: &'ctx [f32],
    generation: u64,
}

impl<'ctx> LogitsView<'ctx> {
    pub fn as_slice(&self) -> &'ctx [f32] {
        self.data
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn argmax(&self) -> Option<i32> {
        let mut best_i = 0usize;
        let mut best_v = *self.data.first()?;
        for (i, &v) in self.data.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        Some(best_i as i32)
    }
}

/// Mutable execution context handle (`Send`, explicitly `!Sync`).
pub struct NativeContext {
    pub(super) raw: NonNull<ffi::zwaan_context_t>,
    pub(super) model: Arc<ModelInner>,
    pub(super) cancel: Arc<CancelState>,
    // Prevents `Sync` so concurrent threads cannot alias mutable context operations.
    pub(super) _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: A context may be moved across threads (e.g., into `tokio::task::spawn_blocking`)
// as long as only one thread executes on it at a time (`!Sync` enforces this).
unsafe impl Send for NativeContext {}

impl Drop for NativeContext {
    fn drop(&mut self) {
        // Clear cancel handle FIRST so no concurrent `CancelToken::cancel()` can race `free`.
        {
            let mut guard = self.cancel.handle.lock().unwrap_or_else(|e| e.into_inner());
            *guard = None;
        }
        // SAFETY: `self.raw` is a live context handle owned uniquely by `self`; `Drop` runs once
        // and clears `self.cancel.handle` above so no concurrent cancel call can race `context_free`.
        unsafe { (self.model.engine.syms.context_free)(self.raw.as_ptr()) };
    }
}

impl NativeContext {
    fn syms(&self) -> &ZwaanEngineSymbols {
        &self.model.engine.syms
    }

    pub(crate) fn raw_ptr(&self) -> *mut ffi::zwaan_context_t {
        self.raw.as_ptr()
    }

    pub(crate) fn model_handle(&self) -> super::NativeModel {
        super::NativeModel {
            inner: Arc::clone(&self.model),
        }
    }

    pub fn cancel_token(&self) -> CancelToken {
        CancelToken {
            state: Arc::clone(&self.cancel),
        }
    }

    pub fn is_invalid(&self) -> bool {
        // SAFETY: `self.raw` is a valid non-null context handle borrowed for `&self` (`!Sync`).
        unsafe { (self.syms().context_is_invalid)(self.raw.as_ptr()) }
    }

    pub fn reset(&mut self) -> EngineResult<()> {
        self.cancel.cancelled.store(false, Ordering::Release);
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and remains valid for the call.
        let st = unsafe { (self.syms().context_reset)(self.raw.as_ptr()) };
        check_status(self.syms(), st)
    }

    pub fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, pos_max: i32) -> EngineResult<()> {
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and remains valid for the call.
        let st = unsafe { (self.syms().kv_rollback)(self.raw.as_ptr(), seq_id, pos_min, pos_max) };
        check_status(self.syms(), st)
    }

    pub fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32> {
        let mut out_pos: i32 = -1;
        // SAFETY: `self.raw` is valid for `&self` (`!Sync`) and `out_pos` is a valid writable stack local.
        let st = unsafe { (self.syms().kv_seq_pos_max)(self.raw.as_ptr(), seq_id, &mut out_pos) };
        check_status(self.syms(), st)?;
        Ok(out_pos)
    }

    pub fn eval_prefill(
        &mut self,
        seq_id: i32,
        tokens: &[i32],
        pos_start: i32,
        compute_last_logits: bool,
    ) -> EngineResult<()> {
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self`; `tokens` is valid for `tokens.len()` reads.
        let st = unsafe {
            (self.syms().eval_prefill)(
                self.raw.as_ptr(),
                seq_id,
                tokens.as_ptr(),
                tokens.len(),
                pos_start,
                compute_last_logits,
            )
        };
        check_status(self.syms(), st)
    }

    pub fn eval_decode(
        &mut self,
        seq_id: i32,
        token: i32,
        pos: i32,
        compute_logits: bool,
    ) -> EngineResult<()> {
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and remains valid for the call.
        let st = unsafe {
            (self.syms().eval_decode)(self.raw.as_ptr(), seq_id, token, pos, compute_logits)
        };
        check_status(self.syms(), st)
    }

    pub fn eval_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_ids: Option<&[i32]>,
        logits_mask: Option<&[u8]>,
    ) -> EngineResult<()> {
        if tokens.len() != positions.len()
            || seq_ids.is_some_and(|s| s.len() != tokens.len())
            || logits_mask.is_some_and(|m| m.len() != tokens.len())
        {
            return Err(EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: "eval_batch slice lengths must match".to_string(),
            });
        }
        let view = ffi::zwaan_batch_view_t {
            struct_size: size_of::<ffi::zwaan_batch_view_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            tokens: tokens.as_ptr(),
            positions: positions.as_ptr(),
            seq_ids: seq_ids.map_or(ptr::null(), |s| s.as_ptr()),
            logits_mask: logits_mask.map_or(ptr::null(), |m| m.as_ptr()),
            n_tokens: tokens.len(),
        };
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self`; `view` and all non-null slice pointers
        // were length-checked above to hold at least `view.n_tokens` elements for the call duration.
        let st = unsafe { (self.syms().eval_batch)(self.raw.as_ptr(), &view) };
        check_status(self.syms(), st)
    }

    /// Borrow zero-copy output logits (`output_index = -1` for the last computed output).
    pub fn logits_view<'ctx>(&'ctx self, output_index: i32) -> EngineResult<LogitsView<'ctx>> {
        let mut view = ffi::zwaan_logits_view_t {
            struct_size: size_of::<ffi::zwaan_logits_view_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            data: ptr::null(),
            vocab_size: 0,
            _pad: 0,
            generation: 0,
        };
        // SAFETY: `self.raw` is valid for `&self` (`!Sync`) and `view` is a valid initialized out-struct.
        let st = unsafe {
            (self.syms().context_get_logits_view)(self.raw.as_ptr(), output_index, &mut view)
        };
        check_status(self.syms(), st)?;
        if view.data.is_null() || view.vocab_size <= 0 {
            return Err(EngineError::Native {
                status: EngineStatus::InternalError,
                message: "native logits view returned NULL or empty vocab".to_string(),
            });
        }
        // SAFETY: `view.data` is engine-owned and remains valid until the next `&mut self` call;
        // tying the slice lifetime to `&'ctx self` statically prevents mutation while borrowed.
        let slice = unsafe { std::slice::from_raw_parts(view.data, view.vocab_size as usize) };
        Ok(LogitsView {
            data: slice,
            generation: view.generation,
        })
    }

    pub fn seq_create(&mut self, requested_seq_id: Option<i32>) -> EngineResult<i32> {
        let f = self.syms().seq_create.ok_or_else(|| EngineError::Native {
            status: EngineStatus::Unsupported,
            message: "loaded engine library does not export zwaan_seq_create".to_string(),
        })?;
        let mut out_seq_id: i32 = -1;
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and `out_seq_id` is a valid stack local.
        let st = unsafe {
            f(
                self.raw.as_ptr(),
                requested_seq_id.unwrap_or(-1),
                &mut out_seq_id,
            )
        };
        check_status(self.syms(), st)?;
        Ok(out_seq_id)
    }

    pub fn seq_destroy(&mut self, seq_id: i32) -> EngineResult<()> {
        let f = self.syms().seq_destroy.ok_or_else(|| EngineError::Native {
            status: EngineStatus::Unsupported,
            message: "loaded engine library does not export zwaan_seq_destroy".to_string(),
        })?;
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and remains valid for the call.
        let st = unsafe { f(self.raw.as_ptr(), seq_id) };
        check_status(self.syms(), st)
    }

    pub fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()> {
        let f = self.syms().seq_reset.ok_or_else(|| EngineError::Native {
            status: EngineStatus::Unsupported,
            message: "loaded engine library does not export zwaan_seq_reset".to_string(),
        })?;
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and remains valid for the call.
        let st = unsafe { f(self.raw.as_ptr(), seq_id) };
        check_status(self.syms(), st)
    }

    pub fn seq_set_seed(&mut self, seq_id: i32, seed: u32) -> EngineResult<()> {
        let f = self
            .syms()
            .seq_set_seed
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::Unsupported,
                message: "loaded engine library does not export zwaan_seq_set_seed".to_string(),
            })?;
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and remains valid for the call.
        let st = unsafe { f(self.raw.as_ptr(), seq_id, seed) };
        check_status(self.syms(), st)
    }

    pub fn sample_next(
        &mut self,
        output_index: i32,
        params: &SamplingParams,
        recent_tokens: &[i32],
    ) -> EngineResult<i32> {
        let raw_params = to_raw_sampling(params);
        let mut out_tok: i32 = 0;
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self`; `raw_params`, `out_tok`, and any
        // non-null `recent_tokens` pointer stay valid with matching length for the call duration.
        let st = unsafe {
            (self.syms().sample_next)(
                self.raw.as_ptr(),
                output_index,
                &raw_params,
                if recent_tokens.is_empty() {
                    ptr::null()
                } else {
                    recent_tokens.as_ptr()
                },
                recent_tokens.len(),
                &mut out_tok,
            )
        };
        check_status(self.syms(), st)?;
        Ok(out_tok)
    }

    /// Sample next token with frequency/presence penalties and stop-token check.
    /// Returns `(token, stopped)` where `stopped` is true if `token` is EOG or in `params.stop_tokens`.
    pub fn sample_next_ex(
        &mut self,
        output_index: i32,
        params: &SamplingExParams,
        recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)> {
        let f = self
            .syms()
            .sample_next_ex
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::Unsupported,
                message: "loaded engine library does not export zwaan_sample_next_ex".to_string(),
            })?;
        let mut stopped = false;
        let raw_ex = ffi::zwaan_sampling_ex_params_t {
            struct_size: size_of::<ffi::zwaan_sampling_ex_params_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            base: to_raw_sampling(&params.base),
            frequency_penalty: params.frequency_penalty,
            presence_penalty: params.presence_penalty,
            stop_tokens: if params.stop_tokens.is_empty() {
                ptr::null()
            } else {
                params.stop_tokens.as_ptr()
            },
            n_stop_tokens: params.stop_tokens.len(),
            out_stopped: &mut stopped,
        };
        let mut out_tok: i32 = 0;
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self`; `raw_ex` (including `stop_tokens` and
        // `out_stopped`), `recent_tokens` (when non-null), and `out_tok` remain valid for the call.
        let st = unsafe {
            f(
                self.raw.as_ptr(),
                output_index,
                &raw_ex,
                if recent_tokens.is_empty() {
                    ptr::null()
                } else {
                    recent_tokens.as_ptr()
                },
                recent_tokens.len(),
                &mut out_tok,
            )
        };
        check_status(self.syms(), st)?;
        Ok((out_tok, stopped))
    }

    pub fn telemetry(&self) -> EngineResult<EngineTelemetry> {
        let mut raw = ffi::zwaan_telemetry_t {
            struct_size: size_of::<ffi::zwaan_telemetry_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            eval_prefill_calls: 0,
            eval_decode_calls: 0,
            tokens_prefilled: 0,
            tokens_decoded: 0,
            last_eval_us: 0,
            last_logits_view_us: 0,
            last_cancel_us: 0,
            kv_mirror_cells: 0,
            kv_total_cells: 0,
            p3_calls: 0,
            p3_arena_bytes: 0,
            p3_buffers_active: 0,
            p3_ready: false,
            context_invalid: false,
            _pad: [0; 2],
            vram_free_bytes: 0,
            vram_total_bytes: 0,
        };
        // SAFETY: `self.raw` is valid for `&self` (`!Sync`) and `raw` is an initialized out-struct.
        let st = unsafe { (self.syms().context_get_telemetry)(self.raw.as_ptr(), &mut raw) };
        check_status(self.syms(), st)?;
        Ok(EngineTelemetry {
            eval_prefill_calls: raw.eval_prefill_calls,
            eval_decode_calls: raw.eval_decode_calls,
            tokens_prefilled: raw.tokens_prefilled,
            tokens_decoded: raw.tokens_decoded,
            last_eval_us: raw.last_eval_us,
            last_logits_view_us: raw.last_logits_view_us,
            last_cancel_us: raw.last_cancel_us,
            kv_mirror_cells: raw.kv_mirror_cells,
            kv_total_cells: raw.kv_total_cells,
            p3_calls: raw.p3_calls,
            p3_arena_bytes: raw.p3_arena_bytes,
            p3_buffers_active: raw.p3_buffers_active,
            p3_ready: raw.p3_ready,
            context_invalid: raw.context_invalid,
            vram_free_bytes: raw.vram_free_bytes,
            vram_total_bytes: raw.vram_total_bytes,
        })
    }

    pub fn seq_fork_prefix(
        &mut self,
        src_seq_id: i32,
        dst_seq_id: i32,
        prefix_len: i32,
    ) -> EngineResult<i32> {
        let f = self
            .syms()
            .seq_fork_prefix
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::Unsupported,
                message: "loaded engine library does not export zwaan_seq_fork_prefix".to_string(),
            })?;
        let mut reused: i32 = 0;
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and `reused` is a valid stack local.
        let st = unsafe {
            f(
                self.raw.as_ptr(),
                src_seq_id,
                dst_seq_id,
                prefix_len,
                &mut reused,
            )
        };
        check_status(self.syms(), st)?;
        Ok(reused)
    }

    pub fn paged_kv_stats(&self) -> EngineResult<PagedKvStats> {
        let f = self
            .syms()
            .kv_get_paged_stats
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::Unsupported,
                message: "loaded engine library does not export zwaan_kv_get_paged_stats"
                    .to_string(),
            })?;
        let mut raw = ffi::zwaan_paged_kv_stats_t {
            struct_size: size_of::<ffi::zwaan_paged_kv_stats_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            block_size: 0,
            gpu_blocks_total: 0,
            gpu_blocks_used: 0,
            gpu_blocks_pinned: 0,
            host_blocks_total: 0,
            host_blocks_used: 0,
            host_blocks_pinned: 0,
            shared_blocks: 0,
            cached_unreferenced: 0,
            migrating_blocks: 0,
            _pad: 0,
            gpu_bytes_total: 0,
            host_bytes_total: 0,
            logical_kv_bytes: 0,
            physical_kv_bytes_used: 0,
            prefix_hits: 0,
            prefix_misses: 0,
            cow_copies: 0,
            cow_bytes: 0,
            mig_h2d_count: 0,
            mig_d2h_count: 0,
            mig_bytes: 0,
            evictions: 0,
            reclaims: 0,
        };
        // SAFETY: `self.raw` is valid for `&self` (`!Sync`) and `raw` is an initialized out-struct.
        let st = unsafe { f(self.raw.as_ptr(), &mut raw) };
        check_status(self.syms(), st)?;
        Ok(PagedKvStats {
            block_size: raw.block_size,
            gpu_blocks_total: raw.gpu_blocks_total,
            gpu_blocks_used: raw.gpu_blocks_used,
            gpu_blocks_pinned: raw.gpu_blocks_pinned,
            host_blocks_total: raw.host_blocks_total,
            host_blocks_used: raw.host_blocks_used,
            host_blocks_pinned: raw.host_blocks_pinned,
            shared_blocks: raw.shared_blocks,
            cached_unreferenced: raw.cached_unreferenced,
            migrating_blocks: raw.migrating_blocks,
            gpu_bytes_total: raw.gpu_bytes_total,
            host_bytes_total: raw.host_bytes_total,
            logical_kv_bytes: raw.logical_kv_bytes,
            physical_kv_bytes_used: raw.physical_kv_bytes_used,
            prefix_hits: raw.prefix_hits,
            prefix_misses: raw.prefix_misses,
            cow_copies: raw.cow_copies,
            cow_bytes: raw.cow_bytes,
            mig_h2d_count: raw.mig_h2d_count,
            mig_d2h_count: raw.mig_d2h_count,
            mig_bytes: raw.mig_bytes,
            evictions: raw.evictions,
            reclaims: raw.reclaims,
        })
    }

    pub fn kv_migrate_seq(&mut self, seq_id: i32, target_tier: u32) -> EngineResult<()> {
        let f = self
            .syms()
            .kv_migrate_seq
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::Unsupported,
                message: "loaded engine library does not export zwaan_kv_migrate_seq".to_string(),
            })?;
        // SAFETY: `self.raw` is uniquely borrowed via `&mut self` and remains valid for the call.
        let st = unsafe { f(self.raw.as_ptr(), seq_id, target_tier) };
        check_status(self.syms(), st)
    }

    pub fn exec_stats(&self) -> Option<NativeExecStats> {
        let f = self.syms().context_get_exec_stats?;
        let mut raw = ffi::zwaan_exec_stats_t {
            struct_size: size_of::<ffi::zwaan_exec_stats_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            graph_builds: 0,
            graph_allocs: 0,
            graph_reuses: 0,
            sync_calls: 0,
            last_graph_build_us: 0,
            last_graph_alloc_us: 0,
            last_compute_us: 0,
            last_logits_d2h_us: 0,
            compute_workspace_gpu: 0,
            compute_workspace_cpu: 0,
            kv_cache_bytes: 0,
            last_sched_splits: 0,
            last_n_outputs: 0,
            using_flash_attn: false,
            using_gpu_argmax: false,
            using_pinned_host: false,
            paged_kv_active: false,
            _pad: [0; 4],
        };
        // SAFETY: `self.raw` is valid for `&self` (`!Sync`) and `raw` is an initialized out-struct.
        let st = unsafe { f(self.raw.as_ptr(), &mut raw) };
        if EngineStatus::from_raw(st) != EngineStatus::Ok {
            return None;
        }
        Some(NativeExecStats {
            graph_builds: raw.graph_builds,
            graph_allocs: raw.graph_allocs,
            graph_reuses: raw.graph_reuses,
            sync_calls: raw.sync_calls,
            last_graph_build_us: raw.last_graph_build_us,
            last_graph_alloc_us: raw.last_graph_alloc_us,
            last_compute_us: raw.last_compute_us,
            last_logits_d2h_us: raw.last_logits_d2h_us,
            compute_workspace_gpu: raw.compute_workspace_gpu,
            compute_workspace_cpu: raw.compute_workspace_cpu,
            kv_cache_bytes: raw.kv_cache_bytes,
            last_sched_splits: raw.last_sched_splits,
            last_n_outputs: raw.last_n_outputs,
            using_flash_attn: raw.using_flash_attn,
            using_gpu_argmax: raw.using_gpu_argmax,
            using_pinned_host: raw.using_pinned_host,
            paged_kv_active: raw.paged_kv_active,
        })
    }
}

fn to_raw_sampling(params: &SamplingParams) -> ffi::zwaan_sampling_params_t {
    ffi::zwaan_sampling_params_t {
        struct_size: size_of::<ffi::zwaan_sampling_params_t>() as u32,
        abi_version: ZWAAN_ENGINE_ABI_VERSION,
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        min_p: params.min_p,
        repeat_penalty: params.repeat_penalty,
        repeat_last_n: params.repeat_last_n,
        seed: params.seed,
        _pad: 0,
    }
}
