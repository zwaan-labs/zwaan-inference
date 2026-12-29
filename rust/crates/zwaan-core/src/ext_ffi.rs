//! Optional dynamic Rust bindings over unified `libzwaan_native_ext`.
//!
//! Zero breakage when `libzwaan_native_ext` is absent: `ZwaanExtLibrary::open()` returns
//! `Err(EngineError::LibraryLoad(_))`. Full safe RAII bindings cover `zwaan_encode.h`
//! alongside ABI version checks for `encdec`, `diffusion`, `mm`, and `spec`.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, CStr, CString};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::Arc;

use libloading::Library;

use crate::engine::{EngineError, EngineResult, EngineStatus};

pub const ZWAAN_EXT_ABI_VERSION: u32 = 1;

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

pub struct ExtSymbols {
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
    pub encdec_abi_version: unsafe extern "C" fn() -> u32,
    pub diffusion_abi_version: unsafe extern "C" fn() -> u32,
    pub mm_abi_version: unsafe extern "C" fn() -> u32,
    pub spec_abi_version: unsafe extern "C" fn() -> u32,
    pub loaded_path: PathBuf,
    _lib: Library,
}

// SAFETY: Resolved function pointers stay valid while `_lib` lives inside `Arc<ExtSymbols>`.
unsafe impl Send for ExtSymbols {}
// SAFETY: Function pointers are immutable after load; mutable context calls take `&mut self`.
unsafe impl Sync for ExtSymbols {}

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
    syms: Arc<ExtSymbols>,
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
                    // SAFETY: Symbol signature matches the frozen v1 C99 extension header.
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
                diffusion_abi_version: load_sym!(b"zwaan_diffusion_abi_version\0"),
                mm_abi_version: load_sym!(b"zwaan_mm_abi_version\0"),
                spec_abi_version: load_sym!(b"zwaan_spec_abi_version\0"),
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

    pub fn load_encoder(
        &self,
        model_path: &Path,
        n_threads: i32,
        max_memory_bytes: usize,
    ) -> EngineResult<EncodeContext> {
        let c_path = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::InvalidString(model_path.display().to_string()))?;
        // SAFETY: Pure POD default initializer matching `zwaan_encode.h` v1 layout.
        let mut params = unsafe { (self.syms.encode_default_params)() };
        params.n_threads = n_threads;
        params.max_memory_bytes = max_memory_bytes;
        let mut out_ptr: *mut zwaan_encode_context_t = ptr::null_mut();
        // SAFETY: All pointers remain valid for the duration of `zwaan_encode_load`.
        let st = unsafe { (self.syms.encode_load)(c_path.as_ptr(), &params, &mut out_ptr) };
        if st != 0 || out_ptr.is_null() {
            return Err(EngineError::Native {
                status: EngineStatus::from_raw(st),
                message: read_last_error(self.syms.encode_last_error_message),
            });
        }
        let raw = NonNull::new(out_ptr).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_encode_load returned null handle".into(),
        })?;
        Ok(EncodeContext {
            raw,
            syms: Arc::clone(&self.syms),
        })
    }
}

fn read_last_error(getter: unsafe extern "C" fn() -> *const c_char) -> String {
    // SAFETY: Returns thread-local NUL-terminated C string or NULL.
    let p = unsafe { getter() };
    if p.is_null() {
        return "unknown encoder error".into();
    }
    // SAFETY: Non-null pointer returned by `zwaan_encode_last_error_message` is NUL-terminated.
    unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
}

pub struct EncodeContext {
    raw: NonNull<zwaan_encode_context_t>,
    syms: Arc<ExtSymbols>,
}

// SAFETY: `EncodeContext` owns `raw` exclusively and takes `&mut self` for inference calls.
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
                message: read_last_error(self.syms.encode_last_error_message),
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
                message: read_last_error(self.syms.encode_last_error_message),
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
                message: read_last_error(self.syms.encode_last_error_message),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn encode_pod_sizes_match_c99_header() {
        assert_eq!(size_of::<zwaan_encode_params_t>(), 40);
        assert_eq!(size_of::<zwaan_encode_info_t>(), 56);
        assert_eq!(size_of::<zwaan_encode_input_t>(), 56);
        assert_eq!(size_of::<zwaan_encode_view_t>(), 32);
    }

    #[test]
    fn missing_ext_lib_fails_gracefully() {
        let err = ZwaanExtLibrary::open_from_path(Path::new("/nonexistent/libzwaan_native_ext.so"))
            .err()
            .expect("missing lib must fail cleanly");
        assert!(matches!(err, EngineError::LibraryLoad(_)));
    }
}
