//! Complete dynamic Rust bindings over unified `libzwaan_native_ext` (57/57 public C99 symbols).
//!
//! Zero breakage when `libzwaan_native_ext` is absent: `ZwaanExtLibrary::open()` returns
//! `Err(EngineError::LibraryLoad(_))`. Every context/handle is `Send + !Sync`, enforces
//! child-before-parent drop order via `Arc` or lifetime borrows, and validates `struct_size`
//! and `abi_version` (v1 for encode/encdec/diffusion/mm/spec-v1, v2 for spec-session).
#![allow(non_camel_case_types)]

pub mod diffusion;
pub mod encdec;
pub mod encode;
pub mod mm;
pub mod spec;

pub use diffusion::*;
pub use encdec::*;
pub use encode::*;
pub use mm::*;
pub use spec::*;

use std::ffi::{c_char, CStr};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;

use crate::engine::ffi::{
    zwaan_context_t, zwaan_engine_t, zwaan_pos_t, zwaan_seq_id_t, zwaan_token_t,
};
use crate::engine::{EngineError, EngineResult};

pub const ZWAAN_EXT_ABI_VERSION: u32 = 1;
pub const ZWAAN_SPEC_SESSION_ABI_VERSION: u32 = 2;

pub struct ExtSymbols {
    // encode (8)
    pub encode_abi_version: unsafe extern "C" fn() -> u32,
    pub encode_default_params: unsafe extern "C" fn() -> zwaan_encode_params_t,
    pub encode_last_error_message: unsafe extern "C" fn() -> *const c_char,
    pub encode_load: unsafe extern "C" fn(
        *const c_char,
        *const zwaan_encode_params_t,
        *mut *mut zwaan_encode_context_t,
    ) -> i32,
    pub encode_free: unsafe extern "C" fn(*mut zwaan_encode_context_t),
    pub encode_get_info:
        unsafe extern "C" fn(*const zwaan_encode_context_t, *mut zwaan_encode_info_t) -> i32,
    pub encode_set_task_lora:
        unsafe extern "C" fn(*mut zwaan_encode_context_t, *const c_char, f32) -> i32,
    pub encode_run: unsafe extern "C" fn(
        *mut zwaan_encode_context_t,
        *const zwaan_encode_input_t,
        *mut zwaan_encode_view_t,
    ) -> i32,

    // encdec (10)
    pub encdec_abi_version: unsafe extern "C" fn() -> u32,
    pub encdec_default_params: unsafe extern "C" fn() -> zwaan_encdec_params_t,
    pub encdec_last_error_message: unsafe extern "C" fn() -> *const c_char,
    pub encdec_load: unsafe extern "C" fn(
        *const c_char,
        *const zwaan_encdec_params_t,
        *mut *mut zwaan_encdec_context_t,
    ) -> i32,
    pub encdec_free: unsafe extern "C" fn(*mut zwaan_encdec_context_t),
    pub encdec_get_info:
        unsafe extern "C" fn(*const zwaan_encdec_context_t, *mut zwaan_encdec_info_t) -> i32,
    pub encdec_encode: unsafe extern "C" fn(
        *mut zwaan_encdec_context_t,
        zwaan_seq_id_t,
        *const zwaan_token_t,
        usize,
    ) -> i32,
    pub encdec_decode: unsafe extern "C" fn(
        *mut zwaan_encdec_context_t,
        zwaan_seq_id_t,
        *const zwaan_token_t,
        usize,
        zwaan_pos_t,
        i32,
        *mut zwaan_encdec_logits_view_t,
    ) -> i32,
    pub encdec_rollback_decoder:
        unsafe extern "C" fn(*mut zwaan_encdec_context_t, zwaan_seq_id_t, zwaan_pos_t) -> i32,
    pub encdec_clear_encoder_state:
        unsafe extern "C" fn(*mut zwaan_encdec_context_t, zwaan_seq_id_t) -> i32,

    // diffusion (8)
    pub diffusion_abi_version: unsafe extern "C" fn() -> u32,
    pub diffusion_default_params: unsafe extern "C" fn() -> zwaan_diffusion_params_t,
    pub diffusion_last_error_message: unsafe extern "C" fn() -> *const c_char,
    pub diffusion_load: unsafe extern "C" fn(
        *const c_char,
        *const zwaan_diffusion_params_t,
        *mut *mut zwaan_diffusion_context_t,
    ) -> i32,
    pub diffusion_free: unsafe extern "C" fn(*mut zwaan_diffusion_context_t),
    pub diffusion_get_info:
        unsafe extern "C" fn(*const zwaan_diffusion_context_t, *mut zwaan_diffusion_info_t) -> i32,
    pub diffusion_logits: unsafe extern "C" fn(
        *mut zwaan_diffusion_context_t,
        *const zwaan_token_t,
        usize,
        *mut f32,
        usize,
    ) -> i32,
    pub diffusion_step: unsafe extern "C" fn(
        *mut zwaan_diffusion_context_t,
        *const zwaan_diffusion_step_params_t,
        *mut zwaan_diffusion_step_result_t,
    ) -> i32,

    // mm (11)
    pub mm_abi_version: unsafe extern "C" fn() -> u32,
    pub mm_default_params: unsafe extern "C" fn() -> zwaan_mm_params_t,
    pub mm_last_error_message: unsafe extern "C" fn() -> *const c_char,
    pub mm_load: unsafe extern "C" fn(
        *mut zwaan_engine_t,
        *const c_char,
        *const zwaan_mm_params_t,
        *mut *mut zwaan_mm_context_t,
    ) -> i32,
    pub mm_free: unsafe extern "C" fn(*mut zwaan_mm_context_t),
    pub mm_get_info: unsafe extern "C" fn(*const zwaan_mm_context_t, *mut zwaan_mm_info_t) -> i32,
    pub mm_encode_media: unsafe extern "C" fn(
        *mut zwaan_mm_context_t,
        *const zwaan_media_desc_t,
        *mut *mut zwaan_media_embd_t,
    ) -> i32,
    pub media_embd_free: unsafe extern "C" fn(*mut zwaan_media_embd_t),
    pub media_embd_get_view:
        unsafe extern "C" fn(*const zwaan_media_embd_t, *mut zwaan_media_embd_view_t) -> i32,
    pub eval_mixed_batch:
        unsafe extern "C" fn(*mut zwaan_context_t, *const zwaan_mixed_batch_t) -> i32,
    pub mm_rollback_media_spans: unsafe extern "C" fn(
        *mut zwaan_mm_context_t,
        *mut zwaan_context_t,
        zwaan_seq_id_t,
        zwaan_pos_t,
        *mut usize,
    ) -> i32,

    // spec (20: 14 v1 + 6 v2)
    pub spec_abi_version: unsafe extern "C" fn() -> u32,
    pub spec_default_params: unsafe extern "C" fn() -> zwaan_spec_params_t,
    pub spec_last_error_message: unsafe extern "C" fn() -> *const c_char,
    pub spec_load: unsafe extern "C" fn(
        *mut zwaan_engine_t,
        *const c_char,
        *mut zwaan_context_t,
        *const zwaan_spec_params_t,
        *mut *mut zwaan_spec_context_t,
    ) -> i32,
    pub spec_free: unsafe extern "C" fn(*mut zwaan_spec_context_t),
    pub spec_get_info:
        unsafe extern "C" fn(*const zwaan_spec_context_t, *mut zwaan_spec_info_t) -> i32,
    pub spec_encode_features: unsafe extern "C" fn(
        *mut zwaan_spec_context_t,
        zwaan_seq_id_t,
        *const f32,
        usize,
        usize,
        *mut f32,
        usize,
    ) -> i32,
    pub spec_draft_step:
        unsafe extern "C" fn(*mut zwaan_spec_context_t, *const zwaan_spec_draft_request_t) -> i32,
    pub spec_draft_from_target: unsafe extern "C" fn(
        *mut zwaan_spec_context_t,
        *mut zwaan_context_t,
        zwaan_seq_id_t,
        *const zwaan_token_t,
        *const zwaan_pos_t,
        usize,
        *mut f32,
        usize,
        *mut f32,
        usize,
    ) -> i32,
    pub spec_rollback: unsafe extern "C" fn(
        *mut zwaan_spec_context_t,
        *mut zwaan_context_t,
        zwaan_seq_id_t,
        zwaan_pos_t,
        *mut zwaan_pos_t,
    ) -> i32,
    pub spec_reset_seq: unsafe extern "C" fn(*mut zwaan_spec_context_t, zwaan_seq_id_t) -> i32,
    pub spec_ngram_default_params: unsafe extern "C" fn() -> zwaan_spec_ngram_params_t,
    pub spec_ngram_draft: unsafe extern "C" fn(
        *const zwaan_token_t,
        usize,
        *const zwaan_spec_ngram_params_t,
        *mut zwaan_token_t,
        usize,
        *mut usize,
    ) -> i32,
    pub spec_ngram_generate: unsafe extern "C" fn(
        *mut zwaan_context_t,
        zwaan_seq_id_t,
        *const zwaan_token_t,
        usize,
        usize,
        *const zwaan_token_t,
        usize,
        *const zwaan_spec_ngram_params_t,
        *mut zwaan_token_t,
        usize,
        *mut usize,
        *mut zwaan_spec_ngram_stats_t,
    ) -> i32,
    pub spec_probe_capabilities: unsafe extern "C" fn(
        *mut zwaan_context_t,
        *const c_char,
        usize,
        usize,
        *mut zwaan_spec_method_caps_t,
        usize,
        *mut usize,
    ) -> i32,
    pub spec_session_default_params: unsafe extern "C" fn() -> zwaan_spec_session_params_t,
    pub spec_session_create: unsafe extern "C" fn(
        *mut zwaan_context_t,
        *const c_char,
        *const zwaan_spec_session_params_t,
        *mut *mut zwaan_spec_session_t,
    ) -> i32,
    pub spec_session_free: unsafe extern "C" fn(*mut zwaan_spec_session_t),
    pub spec_session_generate: unsafe extern "C" fn(
        *mut zwaan_spec_session_t,
        zwaan_seq_id_t,
        *const zwaan_token_t,
        usize,
        usize,
        *const zwaan_token_t,
        usize,
        *mut zwaan_token_t,
        usize,
        *mut usize,
        *mut zwaan_spec_session_stats_t,
    ) -> i32,
    pub spec_session_get_stats:
        unsafe extern "C" fn(*const zwaan_spec_session_t, *mut zwaan_spec_session_stats_t) -> i32,

    pub loaded_path: PathBuf,
    _lib: Library,
}

// SAFETY: Resolved function pointers stay valid while `_lib` lives inside `Arc<ExtSymbols>`.
unsafe impl Send for ExtSymbols {}
// SAFETY: Function pointers are immutable after load; mutable context calls take `&mut self`.
unsafe impl Sync for ExtSymbols {}

pub(super) fn read_last_error(
    getter: unsafe extern "C" fn() -> *const c_char,
    fallback: &str,
) -> String {
    // SAFETY: Returns thread-local NUL-terminated C string or NULL.
    let p = unsafe { getter() };
    if p.is_null() {
        return fallback.to_string();
    }
    // SAFETY: Non-null pointer returned by `zwaan_*_last_error_message` is NUL-terminated.
    unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
}

pub fn candidate_ext_library_paths(explicit_path: Option<&Path>) -> Vec<PathBuf> {
    if let Some(p) = explicit_path {
        return vec![p.to_path_buf()];
    }
    #[cfg(windows)]
    let names: &[&str] = &["zwaan_native_ext.dll"];
    #[cfg(target_os = "macos")]
    let names: &[&str] = &["libzwaan_native_ext.dylib", "libzwaan_native_ext.1.dylib"];
    #[cfg(not(any(windows, target_os = "macos")))]
    let names: &[&str] = &["libzwaan_native_ext.so", "libzwaan_native_ext.so.1"];

    let mut out = Vec::new();
    if let Ok(env_p) = std::env::var("ZWAAN_NATIVE_EXT_LIB") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in names {
                out.push(dir.join(n));
            }
            if let Some(pkg_dir) = dir.parent() {
                for n in names {
                    out.push(pkg_dir.join("_lib").join(n));
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for base in cwd.ancestors().take(6) {
            for rel in [
                "build-native/out",
                "build-native-cuda/out",
                "build/out",
                "build",
            ] {
                for n in names {
                    let p = base.join(rel).join(n);
                    if p.exists() && !out.contains(&p) {
                        out.push(p);
                    }
                }
            }
        }
    }
    for n in names {
        out.push(PathBuf::from(n));
    }
    out
}

#[derive(Clone)]
pub struct ZwaanExtLibrary {
    pub(super) syms: Arc<ExtSymbols>,
}

impl ZwaanExtLibrary {
    pub fn open() -> EngineResult<Self> {
        Self::open_internal(None)
    }

    pub fn open_from_path(path: &Path) -> EngineResult<Self> {
        Self::open_internal(Some(path))
    }

    fn open_internal(explicit: Option<&Path>) -> EngineResult<Self> {
        let mut last_err = String::from("no candidate paths found for libzwaan_native_ext");
        for path in candidate_ext_library_paths(explicit) {
            // SAFETY: Dynamically loading optional `libzwaan_native_ext` shared object.
            let lib = match unsafe { Library::new(&path) } {
                Ok(l) => l,
                Err(e) => {
                    last_err = format!("{}: {e}", path.display());
                    continue;
                }
            };
            macro_rules! load_sym {
                ($name:literal) => {
                    // SAFETY: Symbol signature matches the frozen C99 extension headers verbatim.
                    unsafe {
                        *lib.get($name).map_err(|e| {
                            EngineError::LibraryLoad(format!(
                                "missing symbol {} in {}: {e}",
                                String::from_utf8_lossy($name),
                                path.display()
                            ))
                        })?
                    }
                };
            }
            let syms = ExtSymbols {
                encode_abi_version: load_sym!(b"zwaan_encode_abi_version\0"),
                encode_default_params: load_sym!(b"zwaan_encode_default_params\0"),
                encode_last_error_message: load_sym!(b"zwaan_encode_last_error_message\0"),
                encode_load: load_sym!(b"zwaan_encode_load\0"),
                encode_free: load_sym!(b"zwaan_encode_free\0"),
                encode_get_info: load_sym!(b"zwaan_encode_get_info\0"),
                encode_set_task_lora: load_sym!(b"zwaan_encode_set_task_lora\0"),
                encode_run: load_sym!(b"zwaan_encode_run\0"),
                encdec_abi_version: load_sym!(b"zwaan_encdec_abi_version\0"),
                encdec_default_params: load_sym!(b"zwaan_encdec_default_params\0"),
                encdec_last_error_message: load_sym!(b"zwaan_encdec_last_error_message\0"),
                encdec_load: load_sym!(b"zwaan_encdec_load\0"),
                encdec_free: load_sym!(b"zwaan_encdec_free\0"),
                encdec_get_info: load_sym!(b"zwaan_encdec_get_info\0"),
                encdec_encode: load_sym!(b"zwaan_encdec_encode\0"),
                encdec_decode: load_sym!(b"zwaan_encdec_decode\0"),
                encdec_rollback_decoder: load_sym!(b"zwaan_encdec_rollback_decoder\0"),
                encdec_clear_encoder_state: load_sym!(b"zwaan_encdec_clear_encoder_state\0"),
                diffusion_abi_version: load_sym!(b"zwaan_diffusion_abi_version\0"),
                diffusion_default_params: load_sym!(b"zwaan_diffusion_default_params\0"),
                diffusion_last_error_message: load_sym!(b"zwaan_diffusion_last_error_message\0"),
                diffusion_load: load_sym!(b"zwaan_diffusion_load\0"),
                diffusion_free: load_sym!(b"zwaan_diffusion_free\0"),
                diffusion_get_info: load_sym!(b"zwaan_diffusion_get_info\0"),
                diffusion_logits: load_sym!(b"zwaan_diffusion_logits\0"),
                diffusion_step: load_sym!(b"zwaan_diffusion_step\0"),
                mm_abi_version: load_sym!(b"zwaan_mm_abi_version\0"),
                mm_default_params: load_sym!(b"zwaan_mm_default_params\0"),
                mm_last_error_message: load_sym!(b"zwaan_mm_last_error_message\0"),
                mm_load: load_sym!(b"zwaan_mm_load\0"),
                mm_free: load_sym!(b"zwaan_mm_free\0"),
                mm_get_info: load_sym!(b"zwaan_mm_get_info\0"),
                mm_encode_media: load_sym!(b"zwaan_mm_encode_media\0"),
                media_embd_free: load_sym!(b"zwaan_media_embd_free\0"),
                media_embd_get_view: load_sym!(b"zwaan_media_embd_get_view\0"),
                eval_mixed_batch: load_sym!(b"zwaan_eval_mixed_batch\0"),
                mm_rollback_media_spans: load_sym!(b"zwaan_mm_rollback_media_spans\0"),
                spec_abi_version: load_sym!(b"zwaan_spec_abi_version\0"),
                spec_default_params: load_sym!(b"zwaan_spec_default_params\0"),
                spec_last_error_message: load_sym!(b"zwaan_spec_last_error_message\0"),
                spec_load: load_sym!(b"zwaan_spec_load\0"),
                spec_free: load_sym!(b"zwaan_spec_free\0"),
                spec_get_info: load_sym!(b"zwaan_spec_get_info\0"),
                spec_encode_features: load_sym!(b"zwaan_spec_encode_features\0"),
                spec_draft_step: load_sym!(b"zwaan_spec_draft_step\0"),
                spec_draft_from_target: load_sym!(b"zwaan_spec_draft_from_target\0"),
                spec_rollback: load_sym!(b"zwaan_spec_rollback\0"),
                spec_reset_seq: load_sym!(b"zwaan_spec_reset_seq\0"),
                spec_ngram_default_params: load_sym!(b"zwaan_spec_ngram_default_params\0"),
                spec_ngram_draft: load_sym!(b"zwaan_spec_ngram_draft\0"),
                spec_ngram_generate: load_sym!(b"zwaan_spec_ngram_generate\0"),
                spec_probe_capabilities: load_sym!(b"zwaan_spec_probe_capabilities\0"),
                spec_session_default_params: load_sym!(b"zwaan_spec_session_default_params\0"),
                spec_session_create: load_sym!(b"zwaan_spec_session_create\0"),
                spec_session_free: load_sym!(b"zwaan_spec_session_free\0"),
                spec_session_generate: load_sym!(b"zwaan_spec_session_generate\0"),
                spec_session_get_stats: load_sym!(b"zwaan_spec_session_get_stats\0"),
                loaded_path: path,
                _lib: lib,
            };
            return Ok(Self {
                syms: Arc::new(syms),
            });
        }
        Err(EngineError::LibraryLoad(last_err))
    }

    pub fn loaded_path(&self) -> &Path {
        &self.syms.loaded_path
    }

    pub fn abi_versions(&self) -> (u32, u32, u32, u32, u32) {
        // SAFETY: Zero-argument pure version getters exported by `libzwaan_native_ext`.
        unsafe {
            (
                (self.syms.encode_abi_version)(),
                (self.syms.encdec_abi_version)(),
                (self.syms.diffusion_abi_version)(),
                (self.syms.mm_abi_version)(),
                (self.syms.spec_abi_version)(),
            )
        }
    }
}

#[cfg(test)]
mod tests;
