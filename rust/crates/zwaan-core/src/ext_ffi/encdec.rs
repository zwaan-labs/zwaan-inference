//! Safe RAII bindings for `include/zwaan_encdec.h` (10 public C99 symbols).

use std::cell::Cell;
use std::ffi::CString;
use std::marker::PhantomData;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::engine::ffi::{zwaan_pos_t, zwaan_seq_id_t, zwaan_token_t};
use crate::engine::{EngineError, EngineResult, EngineStatus};

use super::{read_last_error, ExtSymbols, ZwaanExtLibrary, ZWAAN_EXT_ABI_VERSION};

#[repr(C)]
pub struct zwaan_encdec_context_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_encdec_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub n_gpu_layers: i32,
    pub n_threads: i32,
    pub n_ctx: i32,
    pub n_seq_max: i32,
    pub max_memory_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_encdec_info_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub n_enc_layers: i32,
    pub n_dec_layers: i32,
    pub n_embd: i32,
    pub n_vocab: i32,
    pub n_seq_max: i32,
    pub n_ctx: i32,
    pub dec_start_token_id: i32,
    pub n_rel_buckets: i32,
    pub weight_bytes: u64,
    pub cross_kv_bytes: u64,
    pub self_kv_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_encdec_logits_view_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub data: *const f32,
    pub n_rows: i32,
    pub vocab_size: i32,
    pub dec_pos_end: i32,
    pub reserved: i32,
}

#[derive(Debug, Clone)]
pub struct EncdecLogits {
    pub values: Vec<f32>,
    pub n_rows: usize,
    pub vocab_size: usize,
    pub dec_pos_end: i32,
}

impl ZwaanExtLibrary {
    pub fn encdec_default_params(&self) -> zwaan_encdec_params_t {
        // SAFETY: Pure POD default initializer exported by `libzwaan_native_ext`.
        unsafe { (self.syms.encdec_default_params)() }
    }

    pub fn load_encdec(
        &self,
        model_path: &Path,
        params: &zwaan_encdec_params_t,
    ) -> EngineResult<EncdecContext> {
        let c_path = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::InvalidString(model_path.display().to_string()))?;
        let mut out_ptr: *mut zwaan_encdec_context_t = ptr::null_mut();
        // SAFETY: `c_path`, `params`, and `out_ptr` remain live for `zwaan_encdec_load`.
        let st = unsafe { (self.syms.encdec_load)(c_path.as_ptr(), params, &mut out_ptr) };
        if st != 0 || out_ptr.is_null() {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(
                    self.syms.encdec_last_error_message,
                    "unknown encdec error",
                ),
            });
        }
        let raw = NonNull::new(out_ptr).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_encdec_load returned null handle".into(),
        })?;
        Ok(EncdecContext {
            raw,
            syms: Arc::clone(&self.syms),
            _not_sync: PhantomData,
        })
    }
}

pub struct EncdecContext {
    raw: NonNull<zwaan_encdec_context_t>,
    syms: Arc<ExtSymbols>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `EncdecContext` owns `raw` exclusively, is `!Sync`, and mutates only via `&mut self`.
unsafe impl Send for EncdecContext {}

impl Drop for EncdecContext {
    fn drop(&mut self) {
        // SAFETY: `raw` is freed while `self.syms._lib` remains loaded.
        unsafe { (self.syms.encdec_free)(self.raw.as_ptr()) };
    }
}

impl EncdecContext {
    fn check(&self, st: i32) -> EngineResult<()> {
        if st != 0 {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(
                    self.syms.encdec_last_error_message,
                    "unknown encdec error",
                ),
            });
        }
        Ok(())
    }

    pub fn info(&self) -> EngineResult<zwaan_encdec_info_t> {
        let mut info = zwaan_encdec_info_t {
            struct_size: size_of::<zwaan_encdec_info_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: `self.raw` is valid and `info` carries matching version/size fields.
        let st = unsafe { (self.syms.encdec_get_info)(self.raw.as_ptr(), &mut info) };
        self.check(st)?;
        Ok(info)
    }

    pub fn encode(
        &mut self,
        seq_id: zwaan_seq_id_t,
        enc_tokens: &[zwaan_token_t],
    ) -> EngineResult<()> {
        // SAFETY: `enc_tokens` slice stays alive across the synchronous C99 call.
        let st = unsafe {
            (self.syms.encdec_encode)(
                self.raw.as_ptr(),
                seq_id,
                enc_tokens.as_ptr(),
                enc_tokens.len(),
            )
        };
        self.check(st)
    }

    pub fn decode(
        &mut self,
        seq_id: zwaan_seq_id_t,
        dec_tokens: &[zwaan_token_t],
        pos_start: zwaan_pos_t,
        all_logits: bool,
    ) -> EngineResult<EncdecLogits> {
        let mut view = zwaan_encdec_logits_view_t {
            struct_size: size_of::<zwaan_encdec_logits_view_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: `dec_tokens` and `view` stay valid; returned floats are copied immediately.
        let st = unsafe {
            (self.syms.encdec_decode)(
                self.raw.as_ptr(),
                seq_id,
                dec_tokens.as_ptr(),
                dec_tokens.len(),
                pos_start,
                i32::from(all_logits),
                &mut view,
            )
        };
        self.check(st)?;
        let n_rows = view.n_rows.max(0) as usize;
        let vocab_size = view.vocab_size.max(0) as usize;
        let count = n_rows.saturating_mul(vocab_size);
        let values = if count == 0 || view.data.is_null() {
            Vec::new()
        } else {
            // SAFETY: `zwaan_encdec_decode` populates `n_rows * vocab_size` floats until next call.
            unsafe { std::slice::from_raw_parts(view.data, count) }.to_vec()
        };
        Ok(EncdecLogits {
            values,
            n_rows,
            vocab_size,
            dec_pos_end: view.dec_pos_end,
        })
    }

    pub fn rollback_decoder(
        &mut self,
        seq_id: zwaan_seq_id_t,
        new_pos_len: zwaan_pos_t,
    ) -> EngineResult<()> {
        // SAFETY: `self.raw` is a live context handle owned exclusively by `self`.
        let st =
            unsafe { (self.syms.encdec_rollback_decoder)(self.raw.as_ptr(), seq_id, new_pos_len) };
        self.check(st)
    }

    pub fn clear_encoder_state(&mut self, seq_id: zwaan_seq_id_t) -> EngineResult<()> {
        // SAFETY: `self.raw` is a live context handle owned exclusively by `self`.
        let st = unsafe { (self.syms.encdec_clear_encoder_state)(self.raw.as_ptr(), seq_id) };
        self.check(st)
    }
}
