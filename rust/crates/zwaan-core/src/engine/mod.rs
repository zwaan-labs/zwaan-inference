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

pub mod ffi;
pub mod types;

use std::cell::Cell;
use std::ffi::{c_char, CStr, CString};
use std::marker::PhantomData;
use std::mem::size_of;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ffi::{ZwaanEngineSymbols, ZWAAN_ENGINE_ABI_VERSION};
pub use types::{
    BackendKind, ChatMessage, ContextParams, DeviceInfo, DeviceKind, EngineCapabilities,
    EngineError, EngineImplementation, EngineParams, EngineStatus, EngineTelemetry, KvDtype,
    LazyMode, LoadMode, ModelInfo, ModelParams, NativeExecStats, PagedKvParams, PagedKvStats,
    PrefillMode, SamplingExParams, SamplingParams, StreamTextFilter,
};

pub type EngineResult<T> = std::result::Result<T, EngineError>;

struct EngineInner {
    raw: NonNull<ffi::zwaan_engine_t>,
    syms: ZwaanEngineSymbols,
}

// SAFETY: `zwaan_engine_t` is documented thread-safe for concurrent discovery and model loads.
unsafe impl Send for EngineInner {}
unsafe impl Sync for EngineInner {}

impl Drop for EngineInner {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned exclusively by `EngineInner`, freed before `self.syms._lib`.
        unsafe { (self.syms.engine_free)(self.raw.as_ptr()) };
    }
}

struct ModelInner {
    raw: NonNull<ffi::zwaan_model_t>,
    engine: Arc<EngineInner>,
}

// SAFETY: `zwaan_model_t` is immutable after load and safe for read-sharing across contexts.
unsafe impl Send for ModelInner {}
unsafe impl Sync for ModelInner {}

impl Drop for ModelInner {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is freed while `self.engine` (and `_lib`) is still alive.
        unsafe { (self.engine.syms.model_free)(self.raw.as_ptr()) };
    }
}

struct CancelState {
    cancelled: AtomicBool,
    handle: Mutex<Option<NonNull<ffi::zwaan_context_t>>>,
    engine: Arc<EngineInner>,
}

// SAFETY: `zwaan_context_cancel` and `zwaan_context_reset_cancel` are lock-free atomic operations
// safe from any thread while `handle` is still `Some` (cleared before `zwaan_context_free`).
unsafe impl Send for CancelState {}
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
            unsafe { (self.state.engine.syms.context_cancel)(ptr.as_ptr()) };
        }
    }

    pub fn reset(&self) {
        self.state.cancelled.store(false, Ordering::Release);
        let guard = self.state.handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ptr) = *guard {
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
        let mut raw_params = unsafe { (syms.engine_default_params)() };
        raw_params.quiet_logs = params.quiet_logs;
        raw_params.enable_timing = params.enable_timing;

        let mut raw: *mut ffi::zwaan_engine_t = ptr::null_mut();
        let st = unsafe { (syms.engine_create)(&raw_params, &mut raw) };
        check_status(&syms, st)?;
        let raw = NonNull::new(raw).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "zwaan_engine_create returned NULL handle with OK status".to_string(),
        })?;
        Ok(Self {
            inner: Arc::new(EngineInner { raw, syms }),
        })
    }

    pub fn library_path(&self) -> &Path {
        &self.inner.syms.loaded_path
    }

    pub fn abi_version(&self) -> u32 {
        unsafe { (self.inner.syms.engine_abi_version)() }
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

    pub fn load_model(&self, path: &Path, params: &ModelParams) -> EngineResult<NativeModel> {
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

/// Immutable loaded model handle (`Send + Sync`), shareable across independent contexts.
#[derive(Clone)]
pub struct NativeModel {
    inner: Arc<ModelInner>,
}

impl NativeModel {
    fn syms(&self) -> &ZwaanEngineSymbols {
        &self.inner.engine.syms
    }

    pub fn info(&self) -> EngineResult<ModelInfo> {
        let mut raw = ffi::zwaan_model_info_t {
            struct_size: size_of::<ffi::zwaan_model_info_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            vocab_size: 0,
            n_layers: 0,
            n_embd: 0,
            n_ctx_train: 0,
            n_experts: 0,
            n_experts_used: 0,
            bos_token: -1,
            eos_token: -1,
            has_chat_template: false,
            has_recurrent_state: false,
            has_sparse_indexer: false,
            has_per_layer_embd: false,
            model_size_bytes: 0,
            arch_name: [0; 64],
        };
        let st = unsafe { (self.syms().model_get_info)(self.inner.raw.as_ptr(), &mut raw) };
        check_status(self.syms(), st)?;
        Ok(ModelInfo {
            vocab_size: raw.vocab_size,
            n_layers: raw.n_layers,
            n_embd: raw.n_embd,
            n_ctx_train: raw.n_ctx_train,
            n_experts: raw.n_experts,
            n_experts_used: raw.n_experts_used,
            bos_token: raw.bos_token,
            eos_token: raw.eos_token,
            has_chat_template: raw.has_chat_template,
            has_recurrent_state: raw.has_recurrent_state,
            has_sparse_indexer: raw.has_sparse_indexer,
            has_per_layer_embd: raw.has_per_layer_embd,
            model_size_bytes: raw.model_size_bytes,
            arch_name: cstr_buf(&raw.arch_name),
        })
    }

    pub fn create_context(&self, params: &ContextParams) -> EngineResult<NativeContext> {
        self.create_context_inner(params, None)
    }

    pub fn create_context_paged(
        &self,
        params: &ContextParams,
        paged: &PagedKvParams,
    ) -> EngineResult<NativeContext> {
        self.create_context_inner(params, Some(paged))
    }

    fn create_context_inner(
        &self,
        params: &ContextParams,
        paged: Option<&PagedKvParams>,
    ) -> EngineResult<NativeContext> {
        let c_pci = match &params.pci_bus_id {
            Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
            _ => None,
        };
        let c_curve = match &params.p3_min_tokens_by_k {
            Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
            _ => None,
        };

        let mut raw_params = unsafe { (self.syms().context_default_params)() };
        raw_params.n_ctx = params.n_ctx;
        raw_params.n_batch = params.n_batch;
        raw_params.n_ubatch = params.n_ubatch;
        raw_params.n_seq_max = params.n_seq_max;
        raw_params.n_threads = params.n_threads;
        raw_params.n_threads_batch = params.n_threads_batch;
        raw_params.kv_offload = params.kv_offload;
        raw_params.flash_attn = params.flash_attn;
        raw_params.force_ubatch = params.force_ubatch;
        raw_params.p3_log = params.p3_log;
        raw_params.kv_type_k = params.kv_type_k as u32;
        raw_params.kv_type_v = params.kv_type_v as u32;
        raw_params.prefill_mode = params.prefill_mode as u32;
        raw_params.p3_buffers = params.p3_buffers;
        raw_params.p3_min_tokens = params.p3_min_tokens;
        raw_params.p3_chunk_mib = params.p3_chunk_mib;
        raw_params.vram_margin_bytes = params.vram_margin_bytes;
        raw_params.ram_reserve_bytes = params.ram_reserve_bytes;
        raw_params.auto_policy = params.auto_policy;
        raw_params.dynamic_ram = params.dynamic_ram;
        raw_params.rs_gpu_opt = params.rs_gpu_opt;
        raw_params.idx_gpu_opt = params.idx_gpu_opt;
        raw_params.moe_split_opt = params.moe_split_opt;
        raw_params.adaptive_mtp = params.adaptive_mtp;
        raw_params.pci_bus_id = c_pci.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        raw_params.p3_min_tokens_by_k = c_curve.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        let mut raw_ctx: *mut ffi::zwaan_context_t = ptr::null_mut();
        let st = if let Some(pkv) = paged {
            let create_paged =
                self.syms()
                    .context_create_paged
                    .ok_or_else(|| EngineError::Native {
                        status: EngineStatus::Unsupported,
                        message: "loaded engine library does not export zwaan_context_create_paged"
                            .to_string(),
                    })?;
            let def_fn =
                self.syms()
                    .paged_kv_default_params
                    .ok_or_else(|| EngineError::Native {
                        status: EngineStatus::Unsupported,
                        message:
                            "loaded engine library does not export zwaan_paged_kv_default_params"
                                .to_string(),
                    })?;
            let c_rev = match &pkv.model_revision {
                Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
                _ => None,
            };
            let c_adp = match &pkv.adapter_id {
                Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
                _ => None,
            };
            let mut raw_pkv = unsafe { def_fn() };
            if pkv.block_size > 0 {
                raw_pkv.block_size = pkv.block_size;
            }
            raw_pkv.gpu_blocks = pkv.gpu_blocks;
            raw_pkv.host_blocks = pkv.host_blocks;
            raw_pkv.enable_prefix_cache = pkv.enable_prefix_cache;
            raw_pkv.use_pinned_host = pkv.use_pinned_host;
            raw_pkv.enable_checksums = pkv.enable_checksums;
            raw_pkv.max_cached_blocks = pkv.max_cached_blocks;
            raw_pkv.model_revision = c_rev.as_ref().map_or(ptr::null(), |s| s.as_ptr());
            raw_pkv.adapter_id = c_adp.as_ref().map_or(ptr::null(), |s| s.as_ptr());
            unsafe { create_paged(self.inner.raw.as_ptr(), &raw_params, &raw_pkv, &mut raw_ctx) }
        } else {
            unsafe {
                (self.syms().context_create)(self.inner.raw.as_ptr(), &raw_params, &mut raw_ctx)
            }
        };
        check_status(self.syms(), st)?;
        let raw = NonNull::new(raw_ctx).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "context create returned NULL handle with OK status".to_string(),
        })?;
        let cancel = Arc::new(CancelState {
            cancelled: AtomicBool::new(false),
            handle: Mutex::new(Some(raw)),
            engine: Arc::clone(&self.inner.engine),
        });
        Ok(NativeContext {
            raw,
            model: Arc::clone(&self.inner),
            cancel,
            _not_sync: PhantomData,
        })
    }

    pub fn tokenize(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> EngineResult<Vec<i32>> {
        let mut needed: usize = 0;
        let st = unsafe {
            (self.syms().tokenize)(
                self.inner.raw.as_ptr(),
                text.as_ptr() as *const c_char,
                text.len(),
                add_special,
                parse_special,
                ptr::null_mut(),
                0,
                &mut needed,
            )
        };
        if EngineStatus::from_raw(st) == EngineStatus::Ok && needed == 0 {
            return Ok(Vec::new());
        }
        if EngineStatus::from_raw(st) != EngineStatus::BufferTooSmall {
            check_status(self.syms(), st)?;
        }
        let mut out = vec![0i32; needed];
        let mut written: usize = 0;
        let st = unsafe {
            (self.syms().tokenize)(
                self.inner.raw.as_ptr(),
                text.as_ptr() as *const c_char,
                text.len(),
                add_special,
                parse_special,
                out.as_mut_ptr(),
                out.len(),
                &mut written,
            )
        };
        check_status(self.syms(), st)?;
        out.truncate(written);
        Ok(out)
    }

    pub fn token_to_piece_bytes(&self, token: i32, special: bool) -> EngineResult<Vec<u8>> {
        let mut stack_buf = [0u8; 64];
        let mut len: usize = 0;
        let st = unsafe {
            (self.syms().token_to_piece)(
                self.inner.raw.as_ptr(),
                token,
                special,
                stack_buf.as_mut_ptr() as *mut c_char,
                stack_buf.len(),
                &mut len,
            )
        };
        if EngineStatus::from_raw(st) == EngineStatus::Ok {
            return Ok(stack_buf[..len].to_vec());
        }
        if EngineStatus::from_raw(st) != EngineStatus::BufferTooSmall {
            check_status(self.syms(), st)?;
        }
        let mut heap_buf = vec![0u8; len];
        let mut written: usize = 0;
        let st = unsafe {
            (self.syms().token_to_piece)(
                self.inner.raw.as_ptr(),
                token,
                special,
                heap_buf.as_mut_ptr() as *mut c_char,
                heap_buf.len(),
                &mut written,
            )
        };
        check_status(self.syms(), st)?;
        heap_buf.truncate(written);
        Ok(heap_buf)
    }

    pub fn detokenize(
        &self,
        tokens: &[i32],
        remove_special: bool,
        unparse_special: bool,
    ) -> EngineResult<String> {
        let mut needed: usize = 0;
        let st = unsafe {
            (self.syms().detokenize)(
                self.inner.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                remove_special,
                unparse_special,
                ptr::null_mut(),
                0,
                &mut needed,
            )
        };
        if EngineStatus::from_raw(st) == EngineStatus::Ok && needed == 0 {
            return Ok(String::new());
        }
        if EngineStatus::from_raw(st) != EngineStatus::BufferTooSmall {
            check_status(self.syms(), st)?;
        }
        let mut buf = vec![0u8; needed];
        let mut written: usize = 0;
        let st = unsafe {
            (self.syms().detokenize)(
                self.inner.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                remove_special,
                unparse_special,
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                &mut written,
            )
        };
        check_status(self.syms(), st)?;
        buf.truncate(written);
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    pub fn is_eog(&self, token: i32) -> bool {
        unsafe { (self.syms().token_is_eog)(self.inner.raw.as_ptr(), token) }
    }

    pub fn apply_chat_template(
        &self,
        tmpl_override: Option<&str>,
        messages: &[ChatMessage],
        add_assistant: bool,
    ) -> EngineResult<String> {
        let c_tmpl = match tmpl_override {
            Some(s) if !s.is_empty() => Some(to_cstring(s)?),
            _ => None,
        };
        let c_msgs: Vec<(CString, CString)> = messages
            .iter()
            .map(|m| Ok((to_cstring(&m.role)?, to_cstring(&m.content)?)))
            .collect::<EngineResult<_>>()?;
        let raw_msgs: Vec<ffi::zwaan_chat_message_t> = c_msgs
            .iter()
            .map(|(r, c)| ffi::zwaan_chat_message_t {
                role: r.as_ptr(),
                content: c.as_ptr(),
            })
            .collect();

        let mut needed: usize = 0;
        let st = unsafe {
            (self.syms().apply_chat_template)(
                self.inner.raw.as_ptr(),
                c_tmpl.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                raw_msgs.as_ptr(),
                raw_msgs.len(),
                add_assistant,
                ptr::null_mut(),
                0,
                &mut needed,
            )
        };
        if EngineStatus::from_raw(st) != EngineStatus::BufferTooSmall
            && EngineStatus::from_raw(st) != EngineStatus::Ok
        {
            check_status(self.syms(), st)?;
        }
        let mut buf = vec![0u8; needed + 1];
        let mut written: usize = 0;
        let st = unsafe {
            (self.syms().apply_chat_template)(
                self.inner.raw.as_ptr(),
                c_tmpl.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                raw_msgs.as_ptr(),
                raw_msgs.len(),
                add_assistant,
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                &mut written,
            )
        };
        check_status(self.syms(), st)?;
        buf.truncate(written);
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
}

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
    raw: NonNull<ffi::zwaan_context_t>,
    model: Arc<ModelInner>,
    cancel: Arc<CancelState>,
    // Prevents `Sync` so concurrent threads cannot alias mutable context operations.
    _not_sync: PhantomData<Cell<()>>,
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
        unsafe { (self.model.engine.syms.context_free)(self.raw.as_ptr()) };
    }
}

impl NativeContext {
    fn syms(&self) -> &ZwaanEngineSymbols {
        &self.model.engine.syms
    }

    pub fn cancel_token(&self) -> CancelToken {
        CancelToken {
            state: Arc::clone(&self.cancel),
        }
    }

    pub fn is_invalid(&self) -> bool {
        unsafe { (self.syms().context_is_invalid)(self.raw.as_ptr()) }
    }

    pub fn reset(&mut self) -> EngineResult<()> {
        self.cancel.cancelled.store(false, Ordering::Release);
        let st = unsafe { (self.syms().context_reset)(self.raw.as_ptr()) };
        check_status(self.syms(), st)
    }

    pub fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, pos_max: i32) -> EngineResult<()> {
        let st = unsafe { (self.syms().kv_rollback)(self.raw.as_ptr(), seq_id, pos_min, pos_max) };
        check_status(self.syms(), st)
    }

    pub fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32> {
        let mut out_pos: i32 = -1;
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
        let st = unsafe { f(self.raw.as_ptr(), seq_id) };
        check_status(self.syms(), st)
    }

    pub fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()> {
        let f = self.syms().seq_reset.ok_or_else(|| EngineError::Native {
            status: EngineStatus::Unsupported,
            message: "loaded engine library does not export zwaan_seq_reset".to_string(),
        })?;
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

fn check_status(syms: &ZwaanEngineSymbols, raw_status: ffi::zwaan_status_t) -> EngineResult<()> {
    let status = EngineStatus::from_raw(raw_status);
    if status == EngineStatus::Ok {
        return Ok(());
    }
    let msg_ptr = unsafe { (syms.last_error_message)() };
    let message = if !msg_ptr.is_null() {
        unsafe { CStr::from_ptr(msg_ptr) }
            .to_string_lossy()
            .into_owned()
    } else {
        format!("{:?}", status)
    };
    Err(EngineError::Native { status, message })
}

fn to_cstring(s: &str) -> EngineResult<CString> {
    CString::new(s).map_err(|_| EngineError::InvalidString(s.to_string()))
}

fn cstr_buf(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests;
