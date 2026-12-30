//! Safe RAII Rust bindings over `include/zwaan_engine.h` (`libzwaan_native_engine.so`).
//!
//! Ownership & Lifetime Guarantees:
//! - Drop order enforced via `Arc`: `NativeContext` -> `NativeModel` -> `NativeEngine` -> `_lib`.
//! - `NativeEngine` and `NativeModel` are `Send + Sync`.
//! - `NativeContext` is `Send` and explicitly `!Sync` (single-owner execution per context).
//! - `LogitsView<'ctx>` borrows `&'ctx NativeContext`, so Rust's borrow checker statically
//!   prevents calling any `&mut self` eval/reset/rollback/drop while logits are borrowed.
//! - `CancelToken` is `Clone + Send + Sync` and clears its context pointer under a mutex on
//!   `NativeContext::drop`, eliminating cancel/drop use-after-free races.

mod context;
pub mod ffi;
mod model;
pub mod types;

use std::ffi::{c_char, CStr, CString};
use std::mem::size_of;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::policy::config_policy::resolve_internal_policy_from_process_env;
use crate::policy::internal_abi::ZwaanInternalPolicyV1;
pub use context::{LogitsView, NativeContext};
use ffi::{InternalPolicyBridge, ZwaanEngineSymbols, ZWAAN_ENGINE_ABI_VERSION};
pub use model::NativeModel;
pub use types::{
    BackendKind, ChatMessage, ContextParams, DeviceInfo, DeviceKind, EngineCapabilities,
    EngineError, EngineImplementation, EngineParams, EngineStatus, EngineTelemetry, KvDtype,
    LazyMode, LoadMode, ModelInfo, ModelParams, NativeExecStats, PagedKvParams, PagedKvStats,
    PrefillMode, SamplingExParams, SamplingParams, StreamTextFilter,
};

pub type EngineResult<T> = std::result::Result<T, EngineError>;

pub(super) struct EngineInner {
    raw: NonNull<ffi::zwaan_engine_t>,
    syms: ZwaanEngineSymbols,
    pub(super) internal_policy: Option<InternalPolicyBridge>,
}

// SAFETY: `zwaan_engine_t` is documented thread-safe for concurrent discovery and model loads.
unsafe impl Send for EngineInner {}
// SAFETY: `zwaan_engine_t` is documented thread-safe for concurrent discovery and model loads.
unsafe impl Sync for EngineInner {}

impl Drop for EngineInner {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned exclusively by `EngineInner`, freed before `self.syms._lib`.
        unsafe { (self.syms.engine_free)(self.raw.as_ptr()) };
    }
}

pub(super) struct ModelInner {
    raw: NonNull<ffi::zwaan_model_t>,
    engine: Arc<EngineInner>,
}

// SAFETY: `zwaan_model_t` is immutable after load and safe for read-sharing across contexts.
unsafe impl Send for ModelInner {}
// SAFETY: `zwaan_model_t` is immutable after load and safe for read-sharing across contexts.
unsafe impl Sync for ModelInner {}

impl Drop for ModelInner {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is freed while `self.engine` (and `_lib`) is still alive.
        unsafe { (self.engine.syms.model_free)(self.raw.as_ptr()) };
    }
}

pub(super) struct CancelState {
    cancelled: AtomicBool,
    handle: Mutex<Option<NonNull<ffi::zwaan_context_t>>>,
    engine: Arc<EngineInner>,
}

// SAFETY: `zwaan_context_cancel` and `zwaan_context_reset_cancel` are lock-free atomic operations
// safe from any thread while `handle` is still `Some` (cleared before `zwaan_context_free`).
unsafe impl Send for CancelState {}
// SAFETY: `zwaan_context_cancel` and `zwaan_context_reset_cancel` are lock-free atomic operations
// safe from any thread while `handle` is still `Some` (cleared before `zwaan_context_free`).
unsafe impl Sync for CancelState {}

/// Thread-safe, UAF-proof cancellation handle for an active `NativeContext`.
#[derive(Clone)]
pub struct CancelToken {
    state: Arc<CancelState>,
}

impl CancelToken {
    pub fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::Release);
        let guard = self.state.handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ptr) = *guard {
            // SAFETY: `self.state.handle` holds a live context pointer while locked (`NativeContext::drop` clears it under this mutex before freeing).
            unsafe { (self.state.engine.syms.context_cancel)(ptr.as_ptr()) };
        }
    }

    pub fn reset(&self) {
        self.state.cancelled.store(false, Ordering::Release);
        let guard = self.state.handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ptr) = *guard {
            // SAFETY: `self.state.handle` holds a live context pointer while locked (`NativeContext::drop` clears it under this mutex before freeing).
            unsafe { (self.state.engine.syms.context_reset_cancel)(ptr.as_ptr()) };
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::Acquire)
    }
}

/// Top-level native engine runtime handle (`Send + Sync`).
#[derive(Clone)]
pub struct NativeEngine {
    inner: Arc<EngineInner>,
}

impl NativeEngine {
    pub fn open(params: &EngineParams) -> EngineResult<Self> {
        Self::open_internal(EngineImplementation::Native, None, params)
    }

    pub fn open_with_implementation(
        impl_kind: EngineImplementation,
        params: &EngineParams,
    ) -> EngineResult<Self> {
        Self::open_internal(impl_kind, None, params)
    }

    pub fn open_from_path(lib_path: &Path, params: &EngineParams) -> EngineResult<Self> {
        Self::open_internal(EngineImplementation::Native, Some(lib_path), params)
    }

    pub fn open_reference_from_path(lib_path: &Path, params: &EngineParams) -> EngineResult<Self> {
        Self::open_internal(EngineImplementation::Reference, Some(lib_path), params)
    }

    fn open_internal(
        impl_kind: EngineImplementation,
        lib_path: Option<&Path>,
        params: &EngineParams,
    ) -> EngineResult<Self> {
        let syms =
            ZwaanEngineSymbols::load_for(impl_kind, lib_path).map_err(EngineError::LibraryLoad)?;
        let internal_policy = InternalPolicyBridge::try_load_sibling(&syms.loaded_path);
        // SAFETY: `engine_default_params` takes no pointers and returns a POD default struct by value.
        let mut raw_params = unsafe { (syms.engine_default_params)() };
        raw_params.quiet_logs = params.quiet_logs;
        raw_params.enable_timing = params.enable_timing;

        let mut raw: *mut ffi::zwaan_engine_t = ptr::null_mut();
        // SAFETY: `raw_params` and `raw` are valid stack locals for the synchronous C99 ABI call.
        let st = unsafe { (syms.engine_create)(&raw_params, &mut raw) };
        check_status(&syms, st)?;
        let raw = NonNull::new(raw).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_engine_create returned NULL handle with OK status".to_string(),
        })?;
        Ok(Self {
            inner: Arc::new(EngineInner {
                raw,
                syms,
                internal_policy,
            }),
        })
    }

    pub fn library_path(&self) -> &Path {
        &self.inner.syms.loaded_path
    }

    pub fn abi_version(&self) -> u32 {
        // SAFETY: Pure C99 ABI getter returning `u32`.
        unsafe { (self.inner.syms.engine_abi_version)() }
    }

    pub(crate) fn raw_ptr(&self) -> *mut ffi::zwaan_engine_t {
        self.inner.raw.as_ptr()
    }

    pub fn capabilities(&self) -> EngineResult<EngineCapabilities> {
        let mut caps = ffi::zwaan_engine_capabilities_t {
            struct_size: size_of::<ffi::zwaan_engine_capabilities_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            capability_flags: 0,
            _pad: 0,
            implementation_name: [0; 64],
            backend_name: [0; 32],
        };
        // SAFETY: `self.inner.raw` is a live engine handle and `caps` is an initialized versioned out-struct.
        let st = unsafe {
            (self.inner.syms.engine_get_capabilities)(self.inner.raw.as_ptr(), &mut caps)
        };
        check_status(&self.inner.syms, st)?;
        Ok(EngineCapabilities {
            capability_flags: caps.capability_flags,
            implementation_name: cstr_buf(&caps.implementation_name),
            backend_name: cstr_buf(&caps.backend_name),
        })
    }

    pub fn discover_devices(&self) -> EngineResult<Vec<DeviceInfo>> {
        let mut count: usize = 0;
        // SAFETY: Null array with cap 0 queries required device count into `count` per C99 ABI.
        let st = unsafe {
            (self.inner.syms.engine_discover_devices)(
                self.inner.raw.as_ptr(),
                ptr::null_mut(),
                0,
                &mut count,
            )
        };
        check_status(&self.inner.syms, st)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut raw_devs = vec![
            ffi::zwaan_device_info_t {
                struct_size: size_of::<ffi::zwaan_device_info_t>() as u32,
                abi_version: ZWAAN_ENGINE_ABI_VERSION,
                device_kind: 0,
                backend_kind: 0,
                supports_async: false,
                supports_events: false,
                supports_pinned_host: false,
                supports_p3_async_dma: false,
                free_vram_bytes: 0,
                total_vram_bytes: 0,
                pci_bus_id: [0; 32],
                name: [0; 128],
            };
            count
        ];
        let mut written = count;
        // SAFETY: `raw_devs` holds `raw_devs.len()` initialized elements and `written` is a valid stack local.
        let st = unsafe {
            (self.inner.syms.engine_discover_devices)(
                self.inner.raw.as_ptr(),
                raw_devs.as_mut_ptr(),
                raw_devs.len(),
                &mut written,
            )
        };
        check_status(&self.inner.syms, st)?;
        let n = written.min(raw_devs.len());
        Ok(raw_devs[..n]
            .iter()
            .map(|d| DeviceInfo {
                device_kind: match d.device_kind {
                    1 => DeviceKind::DiscreteGpu,
                    2 => DeviceKind::IntegratedUma,
                    _ => DeviceKind::Cpu,
                },
                backend_kind: match d.backend_kind {
                    0 => BackendKind::Cpu,
                    1 => BackendKind::Cuda,
                    2 => BackendKind::Rocm,
                    3 => BackendKind::Vulkan,
                    4 => BackendKind::Metal,
                    _ => BackendKind::Unknown,
                },
                supports_async: d.supports_async,
                supports_events: d.supports_events,
                supports_pinned_host: d.supports_pinned_host,
                supports_p3_async_dma: d.supports_p3_async_dma,
                free_vram_bytes: d.free_vram_bytes,
                total_vram_bytes: d.total_vram_bytes,
                pci_bus_id: cstr_buf(&d.pci_bus_id),
                name: cstr_buf(&d.name),
            })
            .collect())
    }

    pub fn internal_policy_bridge(&self) -> Option<&InternalPolicyBridge> {
        self.inner.internal_policy.as_ref()
    }

    pub fn load_model(&self, path: &Path, params: &ModelParams) -> EngineResult<NativeModel> {
        let policy = resolve_internal_policy_from_process_env();
        self.load_model_with_policy(path, params, &policy)
    }

    pub fn load_model_with_policy(
        &self,
        path: &Path,
        params: &ModelParams,
        policy: &ZwaanInternalPolicyV1,
    ) -> EngineResult<NativeModel> {
        let _policy_guard = match &self.inner.internal_policy {
            Some(bridge) => Some(
                bridge
                    .push_scoped(policy)
                    .map_err(|e| EngineError::Native {
                        status: EngineStatus::InvalidArgument,
                        message: e,
                    })?,
            ),
            None => None,
        };
        let c_path = to_cstring(&path.to_string_lossy())?;
        let c_pci = match &params.pci_bus_id {
            Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
            _ => None,
        };
        let c_overrides: Vec<CString> = params
            .tensor_overrides
            .iter()
            .map(|s| to_cstring(s))
            .collect::<EngineResult<_>>()?;
        let override_ptrs: Vec<*const c_char> = c_overrides.iter().map(|s| s.as_ptr()).collect();

        // SAFETY: `model_default_params` takes no pointers and returns a POD default struct by value.
        let mut raw_params = unsafe { (self.inner.syms.model_default_params)() };
        raw_params.n_gpu_layers = params.n_gpu_layers;
        raw_params.n_cpu_moe = params.n_cpu_moe;
        raw_params.load_mode = params.load_mode as u32;
        raw_params.lazy_mode = params.lazy_mode as u32;
        raw_params.no_host = params.no_host;
        raw_params.use_mlock = params.use_mlock;
        raw_params.pci_bus_id = c_pci.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        raw_params.tensor_overrides = if override_ptrs.is_empty() {
            ptr::null()
        } else {
            override_ptrs.as_ptr()
        };
        raw_params.n_tensor_overrides = override_ptrs.len();

        let mut raw_model: *mut ffi::zwaan_model_t = ptr::null_mut();
        // SAFETY: `c_path`, `c_pci`, `c_overrides`/`override_ptrs`, `raw_params`, and `raw_model` outlive this synchronous C99 ABI call.
        let st = unsafe {
            (self.inner.syms.model_load)(
                self.inner.raw.as_ptr(),
                c_path.as_ptr(),
                &raw_params,
                &mut raw_model,
            )
        };
        check_status(&self.inner.syms, st)?;
        let raw = NonNull::new(raw_model).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_model_load returned NULL handle with OK status".to_string(),
        })?;
        Ok(NativeModel {
            inner: Arc::new(ModelInner {
                raw,
                engine: Arc::clone(&self.inner),
            }),
        })
    }
}

pub(super) fn check_status(
    syms: &ZwaanEngineSymbols,
    raw_status: ffi::zwaan_status_t,
) -> EngineResult<()> {
    let status = EngineStatus::from_raw(raw_status);
    if status == EngineStatus::Ok {
        return Ok(());
    }
    // SAFETY: `last_error_message` returns a thread-local NUL-terminated static/owned string pointer (or null).
    let msg_ptr = unsafe { (syms.last_error_message)() };
    let message = if !msg_ptr.is_null() {
        // SAFETY: Verified non-null NUL-terminated thread-local C string from `last_error_message`.
        unsafe { CStr::from_ptr(msg_ptr) }
            .to_string_lossy()
            .into_owned()
    } else {
        format!("{:?}", status)
    };
    Err(EngineError::Native { status, message })
}

pub(super) fn to_cstring(s: &str) -> EngineResult<CString> {
    CString::new(s).map_err(|_| EngineError::InvalidString(s.to_string()))
}

pub(super) fn cstr_buf(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests;
