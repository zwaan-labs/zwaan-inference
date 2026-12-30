//! Safe RAII bindings for `include/zwaan_spec.h` (20 public C99 symbols: 14 v1 + 6 v2).
//! Note: v1 structs use `ZWAAN_EXT_ABI_VERSION` (1); v2 structs (`method_caps`,
//! `session_params`, `session_stats`) use `ZWAAN_SPEC_SESSION_ABI_VERSION` (2).

use std::cell::Cell;
use std::ffi::{c_char, CString};
use std::marker::PhantomData;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::engine::ffi::{zwaan_pos_t, zwaan_seq_id_t, zwaan_token_t};
use crate::engine::{
    EngineError, EngineResult, EngineStatus, NativeContext, NativeEngine, NativeModel,
};

use super::{
    read_last_error, ExtSymbols, ZwaanExtLibrary, ZWAAN_EXT_ABI_VERSION,
    ZWAAN_SPEC_SESSION_ABI_VERSION,
};

#[repr(C)]
pub struct zwaan_spec_context_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct zwaan_spec_session_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_spec_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub n_ctx: i32,
    pub n_seq_max: i32,
    pub n_threads: i32,
    pub _pad: u32,
    pub max_draft_vram_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_spec_info_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub arch: u32,
    pub n_embd: i32,
    pub n_embd_target: i32,
    pub n_vocab: i32,
    pub n_draft_vocab: i32,
    pub n_layers: i32,
    pub n_extract_layers: i32,
    pub extract_layers: [i32; 3],
    pub norm_before_residual: bool,
    pub norm_before_fc: bool,
    pub has_own_tok_embd: bool,
    pub has_own_output: bool,
    pub has_d2t: bool,
    pub _pad: [u8; 3],
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub arch_name: [c_char; 32],
}

impl Default for zwaan_spec_info_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            arch: 0,
            n_embd: 0,
            n_embd_target: 0,
            n_vocab: 0,
            n_draft_vocab: 0,
            n_layers: 0,
            n_extract_layers: 0,
            extract_layers: [0; 3],
            norm_before_residual: false,
            norm_before_fc: false,
            has_own_tok_embd: false,
            has_own_output: false,
            has_d2t: false,
            _pad: [0; 3],
            weight_bytes: 0,
            kv_bytes: 0,
            arch_name: [0; 32],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_spec_draft_request_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub seq_id: zwaan_seq_id_t,
    pub _pad: u32,
    pub tokens: *const zwaan_token_t,
    pub positions: *const zwaan_pos_t,
    pub n_tokens: usize,
    pub g_embd: *const f32,
    pub g_embd_len: usize,
    pub out_logits: *mut f32,
    pub out_logits_len: usize,
    pub out_h_next: *mut f32,
    pub out_h_next_len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_spec_ngram_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub enabled: bool,
    pub _pad: [u8; 3],
    pub n_gram_min: i32,
    pub n_gram_max: i32,
    pub max_draft_tokens: i32,
    pub max_lookup_window: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_spec_ngram_stats_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub draft_proposals: u64,
    pub draft_accepted: u64,
    pub verify_steps: u64,
    pub rollback_calls: u64,
    pub verify_us: u64,
    pub total_us: u64,
    pub output_tokens: u64,
    pub acceptance_rate: f64,
    pub effective_tok_s: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_spec_method_caps_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub method: u32,
    pub admitted: bool,
    pub requires_hidden_capture: bool,
    pub supports_recurrent_target: bool,
    pub requires_own_kv: bool,
    pub has_d2t: bool,
    pub has_pairwise_selector: bool,
    pub _pad: [u8; 2],
    pub parallel_block_size: i32,
    pub tap_layer_count: i32,
    pub tap_layers: [i32; 8],
    pub estimated_weight_bytes: u64,
    pub estimated_kv_bytes: u64,
    pub estimated_scratch_bytes: u64,
    pub name: [c_char; 32],
    pub reject_reason: [c_char; 96],
}

impl Default for zwaan_spec_method_caps_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: ZWAAN_SPEC_SESSION_ABI_VERSION,
            method: 0,
            admitted: false,
            requires_hidden_capture: false,
            supports_recurrent_target: false,
            requires_own_kv: false,
            has_d2t: false,
            has_pairwise_selector: false,
            _pad: [0; 2],
            parallel_block_size: 0,
            tap_layer_count: 0,
            tap_layers: [0; 8],
            estimated_weight_bytes: 0,
            estimated_kv_bytes: 0,
            estimated_scratch_bytes: 0,
            name: [0; 32],
            reject_reason: [0; 96],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_spec_session_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub mode: u32,
    pub forced_method: u32,
    pub disabled_mask: u32,
    pub max_draft_tokens: i32,
    pub hysteresis_pct: i32,
    pub allow_composition: bool,
    pub _pad: [u8; 3],
    pub max_extra_vram_bytes: usize,
    pub max_extra_ram_bytes: usize,
    pub n_ctx: i32,
    pub n_seq_max: i32,
    pub n_threads: i32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_spec_session_stats_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub active_method: u32,
    pub active_k: i32,
    pub output_tokens: u64,
    pub draft_proposals: u64,
    pub draft_accepted: u64,
    pub verify_steps: u64,
    pub rollback_calls: u64,
    pub fallback_events: u64,
    pub method_switches: u64,
    pub composition_hits: u64,
    pub draft_us: u64,
    pub verify_us: u64,
    pub rollback_us: u64,
    pub xfer_us: u64,
    pub total_us: u64,
    pub acceptance_rate: f64,
    pub committed_tok_s: f64,
    pub native_baseline_tok_s: f64,
    pub pool_hits: u64,
    pub pool_allocs: u64,
}

pub struct SpecContext {
    raw: NonNull<zwaan_spec_context_t>,
    syms: Arc<ExtSymbols>,
    _target_model: Option<NativeModel>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `SpecContext` owns `raw` exclusively, is `!Sync`, and keeps shared target model alive.
unsafe impl Send for SpecContext {}

impl Drop for SpecContext {
    fn drop(&mut self) {
        // SAFETY: `raw` is freed while `self.syms._lib` and `_target_model` remain alive.
        unsafe { (self.syms.spec_free)(self.raw.as_ptr()) };
    }
}

pub struct SpecSession<'ctx> {
    raw: NonNull<zwaan_spec_session_t>,
    syms: Arc<ExtSymbols>,
    _ctx: PhantomData<&'ctx mut NativeContext>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `SpecSession` owns `raw`, is `!Sync`, and mutably borrows its target `NativeContext`.
unsafe impl Send for SpecSession<'_> {}

impl Drop for SpecSession<'_> {
    fn drop(&mut self) {
        // SAFETY: `raw` drops before the borrowed `'ctx` `NativeContext` can be dropped.
        unsafe { (self.syms.spec_session_free)(self.raw.as_ptr()) };
    }
}

fn check_spec(syms: &ExtSymbols, st: i32) -> EngineResult<()> {
    if st != 0 {
        return Err(EngineError::Native {
            status: EngineStatus::from_raw(st),
            message: read_last_error(syms.spec_last_error_message, "unknown spec error"),
        });
    }
    Ok(())
}

impl ZwaanExtLibrary {
    pub fn spec_default_params(&self) -> zwaan_spec_params_t {
        // SAFETY: Pure POD default initializer exported by `libzwaan_native_ext`.
        unsafe { (self.syms.spec_default_params)() }
    }

    pub fn ngram_default_params(&self) -> zwaan_spec_ngram_params_t {
        // SAFETY: Pure POD default initializer exported by `libzwaan_native_ext`.
        unsafe { (self.syms.spec_ngram_default_params)() }
    }

    pub fn spec_session_default_params(&self) -> zwaan_spec_session_params_t {
        // SAFETY: Pure POD default initializer exported by `libzwaan_native_ext`.
        unsafe { (self.syms.spec_session_default_params)() }
    }

    pub fn load_spec(
        &self,
        engine: Option<&NativeEngine>,
        draft_gguf_path: &Path,
        target_ctx: Option<&NativeContext>,
        params: &zwaan_spec_params_t,
    ) -> EngineResult<SpecContext> {
        let c_path = CString::new(draft_gguf_path.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::InvalidString(draft_gguf_path.display().to_string()))?;
        let eng_ptr = engine.map_or(ptr::null_mut(), NativeEngine::raw_ptr);
        let ctx_ptr = target_ctx.map_or(ptr::null_mut(), NativeContext::raw_ptr);
        let mut out_ptr: *mut zwaan_spec_context_t = ptr::null_mut();
        // SAFETY: All pointers remain valid for `zwaan_spec_load`.
        let st = unsafe {
            (self.syms.spec_load)(eng_ptr, c_path.as_ptr(), ctx_ptr, params, &mut out_ptr)
        };
        check_spec(&self.syms, st)?;
        let raw = NonNull::new(out_ptr).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_spec_load returned null handle".into(),
        })?;
        Ok(SpecContext {
            raw,
            syms: Arc::clone(&self.syms),
            _target_model: target_ctx.map(NativeContext::model_handle),
            _not_sync: PhantomData,
        })
    }

    pub fn ngram_draft(
        &self,
        history: &[zwaan_token_t],
        params: &zwaan_spec_ngram_params_t,
        out_draft: &mut [zwaan_token_t],
    ) -> EngineResult<usize> {
        let mut draft_len: usize = 0;
        // SAFETY: Slices remain valid for `zwaan_spec_ngram_draft`.
        let st = unsafe {
            (self.syms.spec_ngram_draft)(
                history.as_ptr(),
                history.len(),
                params,
                out_draft.as_mut_ptr(),
                out_draft.len(),
                &mut draft_len,
            )
        };
        check_spec(&self.syms, st)?;
        Ok(draft_len)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ngram_generate(
        &self,
        ctx: &mut NativeContext,
        seq_id: zwaan_seq_id_t,
        prompt_tokens: &[zwaan_token_t],
        max_new_tokens: usize,
        stop_tokens: &[zwaan_token_t],
        params: &zwaan_spec_ngram_params_t,
        out_tokens: &mut [zwaan_token_t],
    ) -> EngineResult<(usize, zwaan_spec_ngram_stats_t)> {
        let mut n_gen: usize = 0;
        let mut stats = zwaan_spec_ngram_stats_t {
            struct_size: size_of::<zwaan_spec_ngram_stats_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: All slices and output pointers stay live across `zwaan_spec_ngram_generate`.
        let st = unsafe {
            (self.syms.spec_ngram_generate)(
                ctx.raw_ptr(),
                seq_id,
                prompt_tokens.as_ptr(),
                prompt_tokens.len(),
                max_new_tokens,
                if stop_tokens.is_empty() {
                    ptr::null()
                } else {
                    stop_tokens.as_ptr()
                },
                stop_tokens.len(),
                params,
                out_tokens.as_mut_ptr(),
                out_tokens.len(),
                &mut n_gen,
                &mut stats,
            )
        };
        check_spec(&self.syms, st)?;
        Ok((n_gen, stats))
    }

    pub fn probe_spec_capabilities(
        &self,
        ctx: &NativeContext,
        draft_gguf_path: Option<&Path>,
        max_extra_vram_bytes: usize,
        max_extra_ram_bytes: usize,
    ) -> EngineResult<Vec<zwaan_spec_method_caps_t>> {
        let c_path = match draft_gguf_path {
            Some(p) => Some(
                CString::new(p.to_string_lossy().as_bytes())
                    .map_err(|_| EngineError::InvalidString(p.display().to_string()))?,
            ),
            None => None,
        };
        let p_ptr = c_path.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        let mut count: usize = 0;
        // SAFETY: Null output buffer with cap 0 queries required count.
        let st = unsafe {
            (self.syms.spec_probe_capabilities)(
                ctx.raw_ptr(),
                p_ptr,
                max_extra_vram_bytes,
                max_extra_ram_bytes,
                ptr::null_mut(),
                0,
                &mut count,
            )
        };
        check_spec(&self.syms, st)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut caps = vec![zwaan_spec_method_caps_t::default(); count];
        let mut out_count: usize = count;
        // SAFETY: `caps` has `count` initialized v2 structs.
        let st = unsafe {
            (self.syms.spec_probe_capabilities)(
                ctx.raw_ptr(),
                p_ptr,
                max_extra_vram_bytes,
                max_extra_ram_bytes,
                caps.as_mut_ptr(),
                caps.len(),
                &mut out_count,
            )
        };
        check_spec(&self.syms, st)?;
        caps.truncate(out_count.min(caps.len()));
        Ok(caps)
    }

    pub fn create_spec_session<'ctx>(
        &self,
        ctx: &'ctx mut NativeContext,
        draft_gguf_path: Option<&Path>,
        params: &zwaan_spec_session_params_t,
    ) -> EngineResult<SpecSession<'ctx>> {
        let c_path = match draft_gguf_path {
            Some(p) => Some(
                CString::new(p.to_string_lossy().as_bytes())
                    .map_err(|_| EngineError::InvalidString(p.display().to_string()))?,
            ),
            None => None,
        };
        let p_ptr = c_path.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        let mut out_ptr: *mut zwaan_spec_session_t = ptr::null_mut();
        // SAFETY: `ctx` is mutably borrowed for `'ctx`, preventing alias or premature free.
        let st =
            unsafe { (self.syms.spec_session_create)(ctx.raw_ptr(), p_ptr, params, &mut out_ptr) };
        check_spec(&self.syms, st)?;
        let raw = NonNull::new(out_ptr).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_spec_session_create returned null handle".into(),
        })?;
        Ok(SpecSession {
            raw,
            syms: Arc::clone(&self.syms),
            _ctx: PhantomData,
            _not_sync: PhantomData,
        })
    }
}

impl SpecContext {
    pub fn info(&self) -> EngineResult<zwaan_spec_info_t> {
        let mut info = zwaan_spec_info_t::default();
        // SAFETY: `self.raw` is valid and `info` carries matching v1 size/version fields.
        let st = unsafe { (self.syms.spec_get_info)(self.raw.as_ptr(), &mut info) };
        check_spec(&self.syms, st)?;
        Ok(info)
    }

    pub fn encode_features(
        &mut self,
        seq_id: zwaan_seq_id_t,
        target_hidden: &[f32],
        n_tokens: usize,
        n_embd_in: usize,
        out_g_embd: &mut [f32],
    ) -> EngineResult<()> {
        // SAFETY: Slices stay live for `zwaan_spec_encode_features`.
        let st = unsafe {
            (self.syms.spec_encode_features)(
                self.raw.as_ptr(),
                seq_id,
                target_hidden.as_ptr(),
                n_tokens,
                n_embd_in,
                out_g_embd.as_mut_ptr(),
                out_g_embd.len(),
            )
        };
        check_spec(&self.syms, st)
    }

    pub fn draft_step(&mut self, req: &zwaan_spec_draft_request_t) -> EngineResult<()> {
        // SAFETY: Caller supplies a valid initialized v1 request struct.
        let st = unsafe { (self.syms.spec_draft_step)(self.raw.as_ptr(), req) };
        check_spec(&self.syms, st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_from_target(
        &mut self,
        target_ctx: &NativeContext,
        seq_id: zwaan_seq_id_t,
        tokens: &[zwaan_token_t],
        positions: &[zwaan_pos_t],
        out_logits: &mut [f32],
        out_h_next: Option<&mut [f32]>,
    ) -> EngineResult<()> {
        let (h_ptr, h_len) = match out_h_next {
            Some(buf) => (buf.as_mut_ptr(), buf.len()),
            None => (ptr::null_mut(), 0),
        };
        // SAFETY: All slices remain valid across `zwaan_spec_draft_from_target`.
        let st = unsafe {
            (self.syms.spec_draft_from_target)(
                self.raw.as_ptr(),
                target_ctx.raw_ptr(),
                seq_id,
                tokens.as_ptr(),
                positions.as_ptr(),
                tokens.len(),
                out_logits.as_mut_ptr(),
                out_logits.len(),
                h_ptr,
                h_len,
            )
        };
        check_spec(&self.syms, st)
    }

    pub fn rollback(
        &mut self,
        target_ctx: Option<&mut NativeContext>,
        seq_id: zwaan_seq_id_t,
        n_past: zwaan_pos_t,
    ) -> EngineResult<zwaan_pos_t> {
        let mut draft_pos_max: zwaan_pos_t = -1;
        let tgt_ptr = target_ctx.map_or(ptr::null_mut(), |c| c.raw_ptr());
        // SAFETY: Handles remain valid for `zwaan_spec_rollback`.
        let st = unsafe {
            (self.syms.spec_rollback)(
                self.raw.as_ptr(),
                tgt_ptr,
                seq_id,
                n_past,
                &mut draft_pos_max,
            )
        };
        check_spec(&self.syms, st)?;
        Ok(draft_pos_max)
    }

    pub fn reset_seq(&mut self, seq_id: zwaan_seq_id_t) -> EngineResult<()> {
        // SAFETY: `self.raw` is a live context handle owned exclusively by `self`.
        let st = unsafe { (self.syms.spec_reset_seq)(self.raw.as_ptr(), seq_id) };
        check_spec(&self.syms, st)
    }
}

impl SpecSession<'_> {
    pub fn generate(
        &mut self,
        seq_id: zwaan_seq_id_t,
        prompt_tokens: &[zwaan_token_t],
        max_new_tokens: usize,
        stop_tokens: &[zwaan_token_t],
        out_tokens: &mut [zwaan_token_t],
    ) -> EngineResult<(usize, zwaan_spec_session_stats_t)> {
        let mut n_gen: usize = 0;
        let mut stats = zwaan_spec_session_stats_t {
            struct_size: size_of::<zwaan_spec_session_stats_t>() as u32,
            abi_version: ZWAAN_SPEC_SESSION_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: All slices and v2 stats output stay live across `zwaan_spec_session_generate`.
        let st = unsafe {
            (self.syms.spec_session_generate)(
                self.raw.as_ptr(),
                seq_id,
                prompt_tokens.as_ptr(),
                prompt_tokens.len(),
                max_new_tokens,
                if stop_tokens.is_empty() {
                    ptr::null()
                } else {
                    stop_tokens.as_ptr()
                },
                stop_tokens.len(),
                out_tokens.as_mut_ptr(),
                out_tokens.len(),
                &mut n_gen,
                &mut stats,
            )
        };
        check_spec(&self.syms, st)?;
        Ok((n_gen, stats))
    }

    pub fn stats(&self) -> EngineResult<zwaan_spec_session_stats_t> {
        let mut stats = zwaan_spec_session_stats_t {
            struct_size: size_of::<zwaan_spec_session_stats_t>() as u32,
            abi_version: ZWAAN_SPEC_SESSION_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: `self.raw` is live and `stats` carries matching v2 size/version fields.
        let st = unsafe { (self.syms.spec_session_get_stats)(self.raw.as_ptr(), &mut stats) };
        check_spec(&self.syms, st)?;
        Ok(stats)
    }
}
