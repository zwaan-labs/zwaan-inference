//! Safe RAII bindings for `include/zwaan_encode.h` (8 public C99 symbols).

use std::cell::Cell;
use std::ffi::CString;
use std::marker::PhantomData;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::engine::{EngineError, EngineResult, EngineStatus};

use super::{read_last_error, ExtSymbols, ZwaanExtLibrary, ZWAAN_EXT_ABI_VERSION};

#[repr(C)]
pub struct zwaan_encode_context_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_encode_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub n_gpu_layers: i32,
    pub n_threads: i32,
    pub n_ctx_max: i32,
    pub max_memory_bytes: usize,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_encode_info_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub arch: i32,
    pub default_pooling: i32,
    pub n_layers: i32,
    pub n_embd: i32,
    pub n_embd_out: i32,
    pub n_vocab: i32,
    pub n_ctx_train: i32,
    pub has_token_types: i32,
    pub has_rank_head: i32,
    pub has_task_lora: i32,
    pub weight_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_encode_input_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub tokens: *const i32,
    pub n_tokens: usize,
    pub token_type_ids: *const i32,
    pub attn_mask: *const u8,
    pub pooling_override: i32,
    pub l2_normalize: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_encode_view_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub data: *const f32,
    pub n_rows: i32,
    pub n_cols: i32,
    pub pooling: i32,
    pub normalized: i32,
}

#[derive(Debug, Clone)]
pub struct EncodingOutput {
    pub values: Vec<f32>,
    pub n_rows: usize,
    pub n_cols: usize,
    pub normalized: bool,
}

impl ZwaanExtLibrary {
    pub fn encode_default_params(&self) -> zwaan_encode_params_t {
        // SAFETY: Pure POD default initializer exported by `libzwaan_native_ext`.
        unsafe { (self.syms.encode_default_params)() }
    }

    pub fn load_encoder(
        &self,
        model_path: &Path,
        n_threads: i32,
        max_memory_bytes: usize,
    ) -> EngineResult<EncodeContext> {
        let c_path = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::InvalidString(model_path.display().to_string()))?;
        let mut params = self.encode_default_params();
        params.n_threads = n_threads;
        params.max_memory_bytes = max_memory_bytes;
        let mut out_ptr: *mut zwaan_encode_context_t = ptr::null_mut();
        // SAFETY: All pointers remain valid for the duration of `zwaan_encode_load`.
        let st = unsafe { (self.syms.encode_load)(c_path.as_ptr(), &params, &mut out_ptr) };
        if st != 0 || out_ptr.is_null() {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(
                    self.syms.encode_last_error_message,
                    "unknown encoder error",
                ),
            });
        }
        let raw = NonNull::new(out_ptr).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_encode_load returned null handle".into(),
        })?;
        Ok(EncodeContext {
            raw,
            syms: Arc::clone(&self.syms),
            _not_sync: PhantomData,
        })
    }
}

pub struct EncodeContext {
    raw: NonNull<zwaan_encode_context_t>,
    syms: Arc<ExtSymbols>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `EncodeContext` owns `raw` exclusively, is `!Sync`, and takes `&mut self` for inference.
unsafe impl Send for EncodeContext {}

impl Drop for EncodeContext {
    fn drop(&mut self) {
        // SAFETY: `raw` is freed while `self.syms._lib` remains loaded.
        unsafe { (self.syms.encode_free)(self.raw.as_ptr()) };
    }
}

impl EncodeContext {
    pub fn info(&self) -> EngineResult<zwaan_encode_info_t> {
        let mut info = zwaan_encode_info_t {
            struct_size: size_of::<zwaan_encode_info_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: `self.raw` is valid and `info` has matching `struct_size` and `abi_version`.
        let st = unsafe { (self.syms.encode_get_info)(self.raw.as_ptr(), &mut info) };
        if st != 0 {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(
                    self.syms.encode_last_error_message,
                    "unknown encoder error",
                ),
            });
        }
        Ok(info)
    }

    pub fn set_task_lora(&mut self, adapter_path: Option<&Path>, scale: f32) -> EngineResult<()> {
        let c_path = match adapter_path {
            Some(p) => Some(
                CString::new(p.to_string_lossy().as_bytes())
                    .map_err(|_| EngineError::InvalidString(p.display().to_string()))?,
            ),
            None => None,
        };
        let ptr = c_path.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        // SAFETY: `self.raw` is valid and `ptr` is either NULL or live NUL-terminated UTF-8.
        let st = unsafe { (self.syms.encode_set_task_lora)(self.raw.as_ptr(), ptr, scale) };
        if st != 0 {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(
                    self.syms.encode_last_error_message,
                    "unknown encoder error",
                ),
            });
        }
        Ok(())
    }

    pub fn run_tokens(
        &mut self,
        tokens: &[i32],
        pooling_override: i32,
        l2_normalize: bool,
    ) -> EngineResult<EncodingOutput> {
        let inp = zwaan_encode_input_t {
            struct_size: size_of::<zwaan_encode_input_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            tokens: tokens.as_ptr(),
            n_tokens: tokens.len(),
            token_type_ids: ptr::null(),
            attn_mask: ptr::null(),
            pooling_override,
            l2_normalize: i32::from(l2_normalize),
            reserved: 0,
        };
        let mut view = zwaan_encode_view_t {
            struct_size: size_of::<zwaan_encode_view_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: `inp.tokens` stays alive across the call; `view.data` is copied immediately.
        let st = unsafe { (self.syms.encode_run)(self.raw.as_ptr(), &inp, &mut view) };
        if st != 0 {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(
                    self.syms.encode_last_error_message,
                    "unknown encoder error",
                ),
            });
        }
        let n_rows = view.n_rows.max(0) as usize;
        let n_cols = view.n_cols.max(0) as usize;
        let count = n_rows.saturating_mul(n_cols);
        let values = if count == 0 || view.data.is_null() {
            Vec::new()
        } else {
            // SAFETY: `zwaan_encode_run` keeps `view.data` valid for `n_rows * n_cols` floats until next call.
            unsafe { std::slice::from_raw_parts(view.data, count) }.to_vec()
        };
        Ok(EncodingOutput {
            values,
            n_rows,
            n_cols,
            normalized: view.normalized != 0,
        })
    }
}
