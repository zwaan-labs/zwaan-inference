//! Safe RAII bindings for `include/zwaan_diffusion.h` (8 public C99 symbols).

use std::cell::Cell;
use std::ffi::CString;
use std::marker::PhantomData;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::engine::ffi::zwaan_token_t;
use crate::engine::{EngineError, EngineResult, EngineStatus};

use super::{read_last_error, ExtSymbols, ZwaanExtLibrary, ZWAAN_EXT_ABI_VERSION};

#[repr(C)]
pub struct zwaan_diffusion_context_t {
    _private: [u8; 0],
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum zwaan_diffusion_arch_t {
    Unknown = 0,
    Dream = 1,
    Llada = 2,
    LladaMoe = 3,
    Rnd1 = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_diffusion_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub n_gpu_layers: i32,
    pub n_threads: i32,
    pub max_memory_bytes: usize,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_diffusion_info_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub arch: i32,
    pub shift_logits: i32,
    pub n_layers: i32,
    pub n_embd: i32,
    pub n_vocab: i32,
    pub n_ctx_train: i32,
    pub kv_cache_bytes: i32,
    pub weight_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_diffusion_step_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub canvas_tokens: *mut zwaan_token_t,
    pub out_confidence: *mut f32,
    pub n_tokens: usize,
    pub mask_token_id: zwaan_token_t,
    pub unmask_count: i32,
    pub temperature: f32,
    pub seed: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_diffusion_step_result_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub unmasked_now: i32,
    pub remaining_masks: i32,
}

impl ZwaanExtLibrary {
    pub fn diffusion_default_params(&self) -> zwaan_diffusion_params_t {
        // SAFETY: Pure POD default initializer exported by `libzwaan_native_ext`.
        unsafe { (self.syms.diffusion_default_params)() }
    }

    pub fn load_diffusion(
        &self,
        model_path: &Path,
        params: &zwaan_diffusion_params_t,
    ) -> EngineResult<DiffusionContext> {
        let c_path = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::InvalidString(model_path.display().to_string()))?;
        let mut out_ptr: *mut zwaan_diffusion_context_t = ptr::null_mut();
        // SAFETY: All pointers remain valid for the duration of `zwaan_diffusion_load`.
        let st = unsafe { (self.syms.diffusion_load)(c_path.as_ptr(), params, &mut out_ptr) };
        if st != 0 || out_ptr.is_null() {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(
                    self.syms.diffusion_last_error_message,
                    "unknown diffusion error",
                ),
            });
        }
        let raw = NonNull::new(out_ptr).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_diffusion_load returned null handle".into(),
        })?;
        Ok(DiffusionContext {
            raw,
            syms: Arc::clone(&self.syms),
            _not_sync: PhantomData,
        })
    }
}

pub struct DiffusionContext {
    raw: NonNull<zwaan_diffusion_context_t>,
    syms: Arc<ExtSymbols>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `DiffusionContext` owns `raw` exclusively, is `!Sync`, and mutates only via `&mut self`.
unsafe impl Send for DiffusionContext {}

impl Drop for DiffusionContext {
    fn drop(&mut self) {
        // SAFETY: `raw` is freed while `self.syms._lib` remains loaded.
        unsafe { (self.syms.diffusion_free)(self.raw.as_ptr()) };
    }
}

impl DiffusionContext {
    fn check(&self, st: i32) -> EngineResult<()> {
        if st != 0 {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(
                    self.syms.diffusion_last_error_message,
                    "unknown diffusion error",
                ),
            });
        }
        Ok(())
    }

    pub fn info(&self) -> EngineResult<zwaan_diffusion_info_t> {
        let mut info = zwaan_diffusion_info_t {
            struct_size: size_of::<zwaan_diffusion_info_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: `self.raw` is valid and `info` has matching version/size fields.
        let st = unsafe { (self.syms.diffusion_get_info)(self.raw.as_ptr(), &mut info) };
        self.check(st)?;
        Ok(info)
    }

    pub fn logits(&mut self, tokens: &[zwaan_token_t], out_logits: &mut [f32]) -> EngineResult<()> {
        // SAFETY: Both slices remain live for the duration of `zwaan_diffusion_logits`.
        let st = unsafe {
            (self.syms.diffusion_logits)(
                self.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                out_logits.as_mut_ptr(),
                out_logits.len(),
            )
        };
        self.check(st)
    }

    pub fn step(
        &mut self,
        canvas_tokens: &mut [zwaan_token_t],
        out_confidence: Option<&mut [f32]>,
        mask_token_id: zwaan_token_t,
        unmask_count: i32,
        temperature: f32,
        seed: u64,
    ) -> EngineResult<zwaan_diffusion_step_result_t> {
        let conf_ptr = match out_confidence {
            Some(buf) => {
                if buf.len() < canvas_tokens.len() {
                    return Err(EngineError::Native {
                        status: EngineStatus::BufferTooSmall,
                        message: "out_confidence shorter than canvas_tokens".into(),
                    });
                }
                buf.as_mut_ptr()
            }
            None => ptr::null_mut(),
        };
        let params = zwaan_diffusion_step_params_t {
            struct_size: size_of::<zwaan_diffusion_step_params_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            canvas_tokens: canvas_tokens.as_mut_ptr(),
            out_confidence: conf_ptr,
            n_tokens: canvas_tokens.len(),
            mask_token_id,
            unmask_count,
            temperature,
            seed,
        };
        let mut res = zwaan_diffusion_step_result_t {
            struct_size: size_of::<zwaan_diffusion_step_result_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: `canvas_tokens` and optional `out_confidence` stay valid for `n_tokens`.
        let st = unsafe { (self.syms.diffusion_step)(self.raw.as_ptr(), &params, &mut res) };
        self.check(st)?;
        Ok(res)
    }
}
