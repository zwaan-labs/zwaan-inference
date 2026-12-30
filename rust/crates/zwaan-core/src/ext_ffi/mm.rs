//! Safe RAII bindings for `include/zwaan_mm.h` (11 public C99 symbols).
//! `MediaEmbd` retains an `Arc<MmContextInner>` so `zwaan_media_embd_free` always runs
//! strictly before `zwaan_mm_free` (`include/zwaan_mm.h:22`).

use std::cell::Cell;
use std::ffi::{c_char, c_void, CString};
use std::marker::PhantomData;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::engine::ffi::{zwaan_pos_t, zwaan_seq_id_t, zwaan_token_t};
use crate::engine::{EngineError, EngineResult, EngineStatus, NativeContext, NativeEngine};

use super::{read_last_error, ExtSymbols, ZwaanExtLibrary, ZWAAN_EXT_ABI_VERSION};

#[repr(C)]
pub struct zwaan_mm_context_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct zwaan_media_embd_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_mm_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub n_gpu_layers: i32,
    pub n_threads: i32,
    pub max_media_vram_bytes: usize,
    pub max_tiles: u32,
    pub enable_audio: bool,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_mm_info_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub arch: u32,
    pub projector: u32,
    pub fusion: u32,
    pub n_embd_vision: i32,
    pub n_embd_out: i32,
    pub n_embd_audio: i32,
    pub patch_size: i32,
    pub temporal_patch_size: i32,
    pub spatial_merge: i32,
    pub n_layers_vision: i32,
    pub n_layers_audio: i32,
    pub n_deepstack_layers: i32,
    pub n_cross_kv_layers: i32,
    pub vq_codebook_size: i32,
    pub has_audio: bool,
    pub supports_tiling: bool,
    pub _pad: [u8; 6],
    pub weight_bytes: u64,
    pub arch_name: [c_char; 32],
}

impl Default for zwaan_mm_info_t {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            arch: 0,
            projector: 0,
            fusion: 0,
            n_embd_vision: 0,
            n_embd_out: 0,
            n_embd_audio: 0,
            patch_size: 0,
            temporal_patch_size: 0,
            spatial_merge: 0,
            n_layers_vision: 0,
            n_layers_audio: 0,
            n_deepstack_layers: 0,
            n_cross_kv_layers: 0,
            vq_codebook_size: 0,
            has_audio: false,
            supports_tiling: false,
            _pad: [0; 6],
            weight_bytes: 0,
            arch_name: [0; 32],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_media_desc_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub kind: u32,
    pub n_channels: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub sample_rate: u32,
    pub data: *const c_void,
    pub data_bytes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct zwaan_media_embd_view_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub data: *const f32,
    pub n_tokens: i32,
    pub n_embd: i32,
    pub n_deepstack_layers: i32,
    pub grid_t: i32,
    pub grid_h: i32,
    pub grid_w: i32,
    pub mrope_pos_thw: *const i32,
    pub vq_token_ids: *const i32,
    pub n_vq_tokens: i32,
    pub has_cross_kv: bool,
    pub is_vq_discrete: bool,
    pub is_audio: bool,
    pub _pad: u8,
    pub cross_kv_bytes: u64,
    pub generation: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_mixed_batch_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub tokens: *const zwaan_token_t,
    pub positions: *const zwaan_pos_t,
    pub seq_ids: *const zwaan_seq_id_t,
    pub media_spans: *const *const zwaan_media_embd_t,
    pub media_offsets: *const usize,
    pub n_tokens: usize,
    pub n_media: usize,
    pub flags: u32,
    pub seq_id: zwaan_seq_id_t,
    pub pos_start: zwaan_pos_t,
    pub _pad: u32,
    pub mm_ctx: *mut zwaan_mm_context_t,
    pub out_logits: *mut f32,
    pub out_logits_len: usize,
}

struct MmContextInner {
    raw: NonNull<zwaan_mm_context_t>,
    syms: Arc<ExtSymbols>,
    _engine: Option<NativeEngine>,
}

// SAFETY: Access is serialized by `MmContext` being `!Sync`; `MediaEmbd` holds `Arc` only for drop order.
unsafe impl Send for MmContextInner {}
// SAFETY: Shared `Arc` only prevents `mm_free` until all `MediaEmbd` values drop; calls require `&mut MmContext`.
unsafe impl Sync for MmContextInner {}

impl Drop for MmContextInner {
    fn drop(&mut self) {
        // SAFETY: All `MediaEmbd` children hold an `Arc<MmContextInner>` and have already dropped.
        unsafe { (self.syms.mm_free)(self.raw.as_ptr()) };
    }
}

pub struct MmContext {
    inner: Arc<MmContextInner>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `MmContext` is `!Sync` and mutates native state only via `&mut self`.
unsafe impl Send for MmContext {}

pub struct MediaEmbd {
    raw: NonNull<zwaan_media_embd_t>,
    mm: Arc<MmContextInner>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `MediaEmbd` owns `raw` exclusively, is `!Sync`, and keeps parent `MmContextInner` alive.
unsafe impl Send for MediaEmbd {}

impl Drop for MediaEmbd {
    fn drop(&mut self) {
        // SAFETY: `self.mm` remains alive until after `zwaan_media_embd_free` completes.
        unsafe { (self.mm.syms.media_embd_free)(self.raw.as_ptr()) };
    }
}

impl ZwaanExtLibrary {
    pub fn mm_default_params(&self) -> zwaan_mm_params_t {
        // SAFETY: Pure POD default initializer exported by `libzwaan_native_ext`.
        unsafe { (self.syms.mm_default_params)() }
    }

    pub fn load_mm(
        &self,
        engine: Option<&NativeEngine>,
        mmproj_path: &Path,
        params: &zwaan_mm_params_t,
    ) -> EngineResult<MmContext> {
        let c_path = CString::new(mmproj_path.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::InvalidString(mmproj_path.display().to_string()))?;
        let eng_ptr = engine.map_or(ptr::null_mut(), NativeEngine::raw_ptr);
        let mut out_ptr: *mut zwaan_mm_context_t = ptr::null_mut();
        // SAFETY: `eng_ptr`, `c_path`, and `params` remain valid for `zwaan_mm_load`.
        let st = unsafe { (self.syms.mm_load)(eng_ptr, c_path.as_ptr(), params, &mut out_ptr) };
        if st != 0 || out_ptr.is_null() {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(self.syms.mm_last_error_message, "unknown mm error"),
            });
        }
        let raw = NonNull::new(out_ptr).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_mm_load returned null handle".into(),
        })?;
        Ok(MmContext {
            inner: Arc::new(MmContextInner {
                raw,
                syms: Arc::clone(&self.syms),
                _engine: engine.cloned(),
            }),
            _not_sync: PhantomData,
        })
    }

    pub fn eval_mixed_batch(
        &self,
        ctx: &mut NativeContext,
        batch: &zwaan_mixed_batch_t,
    ) -> EngineResult<()> {
        // SAFETY: Caller supplies a live `NativeContext` and initialized `zwaan_mixed_batch_t`.
        let st = unsafe { (self.syms.eval_mixed_batch)(ctx.raw_ptr(), batch) };
        if st != 0 {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(self.syms.mm_last_error_message, "unknown mm error"),
            });
        }
        Ok(())
    }
}

impl MmContext {
    fn check(&self, st: i32) -> EngineResult<()> {
        if st != 0 {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(self.inner.syms.mm_last_error_message, "unknown mm error"),
            });
        }
        Ok(())
    }

    pub fn info(&self) -> EngineResult<zwaan_mm_info_t> {
        let mut info = zwaan_mm_info_t::default();
        // SAFETY: `self.inner.raw` is valid and `info` has matching version/size fields.
        let st = unsafe { (self.inner.syms.mm_get_info)(self.inner.raw.as_ptr(), &mut info) };
        self.check(st)?;
        Ok(info)
    }

    pub fn encode_media(&mut self, desc: &zwaan_media_desc_t) -> EngineResult<MediaEmbd> {
        let mut out_ptr: *mut zwaan_media_embd_t = ptr::null_mut();
        // SAFETY: `desc` remains valid for the duration of `zwaan_mm_encode_media`.
        let st = unsafe {
            (self.inner.syms.mm_encode_media)(self.inner.raw.as_ptr(), desc, &mut out_ptr)
        };
        self.check(st)?;
        let raw = NonNull::new(out_ptr).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_mm_encode_media returned null handle".into(),
        })?;
        Ok(MediaEmbd {
            raw,
            mm: Arc::clone(&self.inner),
            _not_sync: PhantomData,
        })
    }

    pub fn rollback_media_spans(
        &mut self,
        ctx: &mut NativeContext,
        seq_id: zwaan_seq_id_t,
        n_past: zwaan_pos_t,
    ) -> EngineResult<usize> {
        let mut invalidated: usize = 0;
        // SAFETY: Both `mm` and `ctx` are live and uniquely borrowed for this call.
        let st = unsafe {
            (self.inner.syms.mm_rollback_media_spans)(
                self.inner.raw.as_ptr(),
                ctx.raw_ptr(),
                seq_id,
                n_past,
                &mut invalidated,
            )
        };
        self.check(st)?;
        Ok(invalidated)
    }

    pub fn raw_ptr(&self) -> *mut zwaan_mm_context_t {
        self.inner.raw.as_ptr()
    }
}

impl MediaEmbd {
    pub fn view(&self) -> EngineResult<zwaan_media_embd_view_t> {
        let mut v = zwaan_media_embd_view_t {
            struct_size: size_of::<zwaan_media_embd_view_t>() as u32,
            abi_version: ZWAAN_EXT_ABI_VERSION,
            ..Default::default()
        };
        // SAFETY: `self.raw` is valid while `self` is borrowed.
        let st = unsafe { (self.mm.syms.media_embd_get_view)(self.raw.as_ptr(), &mut v) };
        if st != 0 {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(self.mm.syms.mm_last_error_message, "unknown mm error"),
            });
        }
        Ok(v)
    }

    pub fn raw_ptr(&self) -> *const zwaan_media_embd_t {
        self.raw.as_ptr()
    }
}
