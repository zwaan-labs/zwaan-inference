//! Raw `#[repr(C)]` FFI bindings and dynamic loader for `include/zwaan_engine.h`.
//! Zero `llama_*` or `ggml_*` types exist anywhere in this module.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_void};
use std::path::{Path, PathBuf};

use libloading::Library;

use super::types::EngineImplementation;

pub const ZWAAN_ENGINE_ABI_VERSION: u32 = 1;

pub const ZWAAN_CAP_P3_LAYER_MAJOR: u32 = 1 << 0;
pub const ZWAAN_CAP_P3_ASYNC_DMA: u32 = 1 << 1;
pub const ZWAAN_CAP_KV_HOST_MIRROR: u32 = 1 << 2;
pub const ZWAAN_CAP_FLASH_ATTN: u32 = 1 << 3;
pub const ZWAAN_CAP_TOKENIZER: u32 = 1 << 4;
pub const ZWAAN_CAP_CHAT_TEMPLATE: u32 = 1 << 5;
pub const ZWAAN_CAP_ADAPTIVE_MTP: u32 = 1 << 6;
pub const ZWAAN_CAP_VOC_GATE: u32 = 1 << 7;
pub const ZWAAN_CAP_MID_PREFILL_ABORT: u32 = 1 << 8;

#[repr(C)]
pub struct zwaan_engine_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct zwaan_model_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct zwaan_context_t {
    _private: [u8; 0],
}

pub type zwaan_token_t = i32;
pub type zwaan_pos_t = i32;
pub type zwaan_seq_id_t = i32;
pub type zwaan_status_t = i32;
pub type zwaan_abort_callback_fn = Option<unsafe extern "C" fn(*mut c_void) -> bool>;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_engine_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub quiet_logs: bool,
    pub enable_timing: bool,
    pub _pad: [u8; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_engine_capabilities_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub capability_flags: u32,
    pub _pad: u32,
    pub implementation_name: [c_char; 64],
    pub backend_name: [c_char; 32],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_device_info_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub device_kind: u32,
    pub backend_kind: u32,
    pub supports_async: bool,
    pub supports_events: bool,
    pub supports_pinned_host: bool,
    pub supports_p3_async_dma: bool,
    pub free_vram_bytes: u64,
    pub total_vram_bytes: u64,
    pub pci_bus_id: [c_char; 32],
    pub name: [c_char; 128],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_model_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub n_gpu_layers: i32,
    pub n_cpu_moe: i32,
    pub load_mode: u32,
    pub lazy_mode: u32,
    pub no_host: bool,
    pub use_mlock: bool,
    pub _pad: [u8; 2],
    pub pci_bus_id: *const c_char,
    pub tensor_overrides: *const *const c_char,
    pub n_tensor_overrides: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_model_info_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub vocab_size: i32,
    pub n_layers: i32,
    pub n_embd: i32,
    pub n_ctx_train: i32,
    pub n_experts: i32,
    pub n_experts_used: i32,
    pub bos_token: i32,
    pub eos_token: i32,
    pub has_chat_template: bool,
    pub has_recurrent_state: bool,
    pub has_sparse_indexer: bool,
    pub has_per_layer_embd: bool,
    pub model_size_bytes: u64,
    pub arch_name: [c_char; 64],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_context_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub kv_offload: bool,
    pub flash_attn: bool,
    pub force_ubatch: bool,
    pub p3_log: bool,
    pub kv_type_k: u32,
    pub kv_type_v: u32,
    pub prefill_mode: u32,
    pub p3_buffers: u32,
    pub p3_min_tokens: u32,
    pub p3_chunk_mib: u32,
    pub vram_margin_bytes: u64,
    pub ram_reserve_bytes: u64,
    pub auto_policy: bool,
    pub dynamic_ram: bool,
    pub rs_gpu_opt: bool,
    pub idx_gpu_opt: bool,
    pub moe_split_opt: bool,
    pub adaptive_mtp: bool,
    pub _pad: [u8; 2],
    pub pci_bus_id: *const c_char,
    pub p3_min_tokens_by_k: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_batch_view_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub tokens: *const zwaan_token_t,
    pub positions: *const zwaan_pos_t,
    pub seq_ids: *const zwaan_seq_id_t,
    pub logits_mask: *const u8,
    pub n_tokens: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_logits_view_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub data: *const f32,
    pub vocab_size: i32,
    pub _pad: u32,
    pub generation: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_sampling_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub seed: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_sampling_ex_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub base: zwaan_sampling_params_t,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub stop_tokens: *const zwaan_token_t,
    pub n_stop_tokens: usize,
    pub out_stopped: *mut bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_chat_message_t {
    pub role: *const c_char,
    pub content: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_telemetry_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub eval_prefill_calls: u64,
    pub eval_decode_calls: u64,
    pub tokens_prefilled: u64,
    pub tokens_decoded: u64,
    pub last_eval_us: u64,
    pub last_logits_view_us: u64,
    pub last_cancel_us: u64,
    pub kv_mirror_cells: u64,
    pub kv_total_cells: u64,
    pub p3_calls: u64,
    pub p3_arena_bytes: u64,
    pub p3_buffers_active: i32,
    pub p3_ready: bool,
    pub context_invalid: bool,
    pub _pad: [u8; 2],
    pub vram_free_bytes: u64,
    pub vram_total_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_paged_kv_params_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub block_size: u32,
    pub gpu_blocks: u32,
    pub host_blocks: u32,
    pub enable_prefix_cache: bool,
    pub use_pinned_host: bool,
    pub enable_checksums: bool,
    pub _pad: u8,
    pub max_cached_blocks: u32,
    pub _pad2: u32,
    pub model_revision: *const c_char,
    pub adapter_id: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_paged_kv_stats_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub block_size: u32,
    pub gpu_blocks_total: u32,
    pub gpu_blocks_used: u32,
    pub gpu_blocks_pinned: u32,
    pub host_blocks_total: u32,
    pub host_blocks_used: u32,
    pub host_blocks_pinned: u32,
    pub shared_blocks: u32,
    pub cached_unreferenced: u32,
    pub migrating_blocks: u32,
    pub _pad: u32,
    pub gpu_bytes_total: u64,
    pub host_bytes_total: u64,
    pub logical_kv_bytes: u64,
    pub physical_kv_bytes_used: u64,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub cow_copies: u64,
    pub cow_bytes: u64,
    pub mig_h2d_count: u64,
    pub mig_d2h_count: u64,
    pub mig_bytes: u64,
    pub evictions: u64,
    pub reclaims: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zwaan_exec_stats_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub graph_builds: u64,
    pub graph_allocs: u64,
    pub graph_reuses: u64,
    pub sync_calls: u64,
    pub last_graph_build_us: u64,
    pub last_graph_alloc_us: u64,
    pub last_compute_us: u64,
    pub last_logits_d2h_us: u64,
    pub compute_workspace_gpu: u64,
    pub compute_workspace_cpu: u64,
    pub kv_cache_bytes: u64,
    pub last_sched_splits: i32,
    pub last_n_outputs: u32,
    pub using_flash_attn: bool,
    pub using_gpu_argmax: bool,
    pub using_pinned_host: bool,
    pub paged_kv_active: bool,
    pub _pad: [u8; 4],
}

/// Resolved raw C ABI function pointers kept alive alongside `_lib`.
pub struct ZwaanEngineSymbols {
    pub engine_default_params: unsafe extern "C" fn() -> zwaan_engine_params_t,
    pub model_default_params: unsafe extern "C" fn() -> zwaan_model_params_t,
    pub context_default_params: unsafe extern "C" fn() -> zwaan_context_params_t,
    pub sampling_default_params: unsafe extern "C" fn() -> zwaan_sampling_params_t,
    pub engine_abi_version: unsafe extern "C" fn() -> u32,
    pub status_name: unsafe extern "C" fn(zwaan_status_t) -> *const c_char,
    pub last_error_message: unsafe extern "C" fn() -> *const c_char,
    pub clear_last_error: unsafe extern "C" fn(),
    pub engine_create: unsafe extern "C" fn(
        *const zwaan_engine_params_t,
        *mut *mut zwaan_engine_t,
    ) -> zwaan_status_t,
    pub engine_free: unsafe extern "C" fn(*mut zwaan_engine_t),
    pub engine_get_capabilities: unsafe extern "C" fn(
        *const zwaan_engine_t,
        *mut zwaan_engine_capabilities_t,
    ) -> zwaan_status_t,
    pub engine_discover_devices: unsafe extern "C" fn(
        *const zwaan_engine_t,
        *mut zwaan_device_info_t,
        usize,
        *mut usize,
    ) -> zwaan_status_t,
    pub model_load: unsafe extern "C" fn(
        *mut zwaan_engine_t,
        *const c_char,
        *const zwaan_model_params_t,
        *mut *mut zwaan_model_t,
    ) -> zwaan_status_t,
    pub model_free: unsafe extern "C" fn(*mut zwaan_model_t),
    pub model_get_info:
        unsafe extern "C" fn(*const zwaan_model_t, *mut zwaan_model_info_t) -> zwaan_status_t,
    pub context_create: unsafe extern "C" fn(
        *mut zwaan_model_t,
        *const zwaan_context_params_t,
        *mut *mut zwaan_context_t,
    ) -> zwaan_status_t,
    pub context_free: unsafe extern "C" fn(*mut zwaan_context_t),
    pub context_is_invalid: unsafe extern "C" fn(*const zwaan_context_t) -> bool,
    pub context_reset: unsafe extern "C" fn(*mut zwaan_context_t) -> zwaan_status_t,
    pub context_cancel: unsafe extern "C" fn(*mut zwaan_context_t),
    pub context_reset_cancel: unsafe extern "C" fn(*mut zwaan_context_t),
    pub context_set_abort_callback: unsafe extern "C" fn(
        *mut zwaan_context_t,
        zwaan_abort_callback_fn,
        *mut c_void,
    ) -> zwaan_status_t,
    pub kv_rollback: unsafe extern "C" fn(
        *mut zwaan_context_t,
        zwaan_seq_id_t,
        zwaan_pos_t,
        zwaan_pos_t,
    ) -> zwaan_status_t,
    pub kv_seq_pos_max: unsafe extern "C" fn(
        *const zwaan_context_t,
        zwaan_seq_id_t,
        *mut zwaan_pos_t,
    ) -> zwaan_status_t,
    pub eval_prefill: unsafe extern "C" fn(
        *mut zwaan_context_t,
        zwaan_seq_id_t,
        *const zwaan_token_t,
        usize,
        zwaan_pos_t,
        bool,
    ) -> zwaan_status_t,
    pub eval_decode: unsafe extern "C" fn(
        *mut zwaan_context_t,
        zwaan_seq_id_t,
        zwaan_token_t,
        zwaan_pos_t,
        bool,
    ) -> zwaan_status_t,
    pub eval_batch:
        unsafe extern "C" fn(*mut zwaan_context_t, *const zwaan_batch_view_t) -> zwaan_status_t,
    pub context_get_logits_view: unsafe extern "C" fn(
        *const zwaan_context_t,
        i32,
        *mut zwaan_logits_view_t,
    ) -> zwaan_status_t,
    pub sample_next: unsafe extern "C" fn(
        *mut zwaan_context_t,
        i32,
        *const zwaan_sampling_params_t,
        *const zwaan_token_t,
        usize,
        *mut zwaan_token_t,
    ) -> zwaan_status_t,
    pub sampling_ex_default_params: Option<unsafe extern "C" fn() -> zwaan_sampling_ex_params_t>,
    pub sample_next_ex: Option<
        unsafe extern "C" fn(
            *mut zwaan_context_t,
            i32,
            *const zwaan_sampling_ex_params_t,
            *const zwaan_token_t,
            usize,
            *mut zwaan_token_t,
        ) -> zwaan_status_t,
    >,
    pub seq_create: Option<
        unsafe extern "C" fn(
            *mut zwaan_context_t,
            zwaan_seq_id_t,
            *mut zwaan_seq_id_t,
        ) -> zwaan_status_t,
    >,
    pub seq_destroy:
        Option<unsafe extern "C" fn(*mut zwaan_context_t, zwaan_seq_id_t) -> zwaan_status_t>,
    pub seq_reset:
        Option<unsafe extern "C" fn(*mut zwaan_context_t, zwaan_seq_id_t) -> zwaan_status_t>,
    pub seq_set_seed:
        Option<unsafe extern "C" fn(*mut zwaan_context_t, zwaan_seq_id_t, u32) -> zwaan_status_t>,
    pub context_get_telemetry:
        unsafe extern "C" fn(*const zwaan_context_t, *mut zwaan_telemetry_t) -> zwaan_status_t,
    pub paged_kv_default_params: Option<unsafe extern "C" fn() -> zwaan_paged_kv_params_t>,
    pub context_create_paged: Option<
        unsafe extern "C" fn(
            *mut zwaan_model_t,
            *const zwaan_context_params_t,
            *const zwaan_paged_kv_params_t,
            *mut *mut zwaan_context_t,
        ) -> zwaan_status_t,
    >,
    pub seq_fork_prefix: Option<
        unsafe extern "C" fn(
            *mut zwaan_context_t,
            zwaan_seq_id_t,
            zwaan_seq_id_t,
            i32,
            *mut i32,
        ) -> zwaan_status_t,
    >,
    pub kv_get_paged_stats: Option<
        unsafe extern "C" fn(*const zwaan_context_t, *mut zwaan_paged_kv_stats_t) -> zwaan_status_t,
    >,
    pub kv_migrate_seq:
        Option<unsafe extern "C" fn(*mut zwaan_context_t, zwaan_seq_id_t, u32) -> zwaan_status_t>,
    pub context_get_exec_stats: Option<
        unsafe extern "C" fn(*const zwaan_context_t, *mut zwaan_exec_stats_t) -> zwaan_status_t,
    >,
    pub tokenize: unsafe extern "C" fn(
        *const zwaan_model_t,
        *const c_char,
        usize,
        bool,
        bool,
        *mut zwaan_token_t,
        usize,
        *mut usize,
    ) -> zwaan_status_t,
    pub token_to_piece: unsafe extern "C" fn(
        *const zwaan_model_t,
        zwaan_token_t,
        bool,
        *mut c_char,
        usize,
        *mut usize,
    ) -> zwaan_status_t,
    pub detokenize: unsafe extern "C" fn(
        *const zwaan_model_t,
        *const zwaan_token_t,
        usize,
        bool,
        bool,
        *mut c_char,
        usize,
        *mut usize,
    ) -> zwaan_status_t,
    pub token_is_eog: unsafe extern "C" fn(*const zwaan_model_t, zwaan_token_t) -> bool,
    pub apply_chat_template: unsafe extern "C" fn(
        *const zwaan_model_t,
        *const c_char,
        *const zwaan_chat_message_t,
        usize,
        bool,
        *mut c_char,
        usize,
        *mut usize,
    ) -> zwaan_status_t,
    pub loaded_path: PathBuf,
    // Kept last so `_lib` is dropped only after parent struct drop calls `zwaan_engine_free`.
    _lib: Library,
}

// SAFETY: `ZwaanEngineSymbols` holds immutable function pointers into a loaded shared library.
unsafe impl Send for ZwaanEngineSymbols {}
// SAFETY: `ZwaanEngineSymbols` holds immutable function pointers into a loaded shared library.
unsafe impl Sync for ZwaanEngineSymbols {}

impl ZwaanEngineSymbols {
    pub fn load(explicit_path: Option<&Path>) -> Result<Self, String> {
        Self::load_for(EngineImplementation::Native, explicit_path)
    }

    pub fn load_for(
        impl_kind: EngineImplementation,
        explicit_path: Option<&Path>,
    ) -> Result<Self, String> {
        let candidates = candidate_library_paths_for(impl_kind, explicit_path);
        let (lib_label, env_hint) = match impl_kind {
            EngineImplementation::Native => ("libzwaan_native_engine", "ZWAAN_NATIVE_ENGINE_LIB"),
            EngineImplementation::Reference => (
                "libzwaan_engine (optional legacy reference adapter)",
                "ZWAAN_ENGINE_LIB",
            ),
        };
        let mut errors = Vec::new();
        for cand in candidates {
            // SAFETY: loading shared library whose exported symbols strictly match
            // `include/zwaan_engine.h` (verified against `zwaan_engine_abi_version()` below).
            match unsafe { Library::new(&cand) } {
                Ok(lib) => match Self::resolve(lib, cand.clone(), impl_kind) {
                    Ok(syms) => return Ok(syms),
                    Err(e) => errors.push(format!("{}: {}", cand.display(), e)),
                },
                Err(e) => errors.push(format!("{}: {}", cand.display(), e)),
            }
        }
        Err(format!(
            "failed to load {lib_label} (set {env_hint} to override; no silent fallback): {}",
            errors.join(" | ")
        ))
    }

    fn resolve(
        lib: Library,
        loaded_path: PathBuf,
        _impl_kind: EngineImplementation,
    ) -> Result<Self, String> {
        macro_rules! sym {
            ($zwaan:literal) => {{
                // SAFETY: Both `Native` and `Reference` libraries export canonical `zwaan_*` symbols;
                // legacy `argus_*` fallback lookups were removed in R0.
                let found = unsafe { lib.get($zwaan) };
                *found.map_err(|e| {
                    format!(
                        "missing canonical symbol {}: {}",
                        String::from_utf8_lossy($zwaan),
                        e
                    )
                })?
            }};
        }
        macro_rules! opt_sym {
            ($zwaan:literal) => {
                // SAFETY: Symbol signature matches the frozen C99 ABI declaration in `include/zwaan_engine.h`.
                unsafe { lib.get($zwaan) }.ok().map(|s| *s)
            };
        }
        let engine_abi_version: unsafe extern "C" fn() -> u32 = sym!(b"zwaan_engine_abi_version\0");
        // SAFETY: `engine_abi_version` is a pure symbol resolved from the loaded Zwaan shared library returning `u32`.
        let abi = unsafe { engine_abi_version() };
        if abi != ZWAAN_ENGINE_ABI_VERSION {
            return Err(format!(
                "ABI version mismatch: library reports v{}, Rust expects v{}",
                abi, ZWAAN_ENGINE_ABI_VERSION
            ));
        }

        Ok(Self {
            engine_default_params: sym!(b"zwaan_engine_default_params\0"),
            model_default_params: sym!(b"zwaan_model_default_params\0"),
            context_default_params: sym!(b"zwaan_context_default_params\0"),
            sampling_default_params: sym!(b"zwaan_sampling_default_params\0"),
            engine_abi_version,
            status_name: sym!(b"zwaan_status_name\0"),
            last_error_message: sym!(b"zwaan_last_error_message\0"),
            clear_last_error: sym!(b"zwaan_clear_last_error\0"),
            engine_create: sym!(b"zwaan_engine_create\0"),
            engine_free: sym!(b"zwaan_engine_free\0"),
            engine_get_capabilities: sym!(b"zwaan_engine_get_capabilities\0"),
            engine_discover_devices: sym!(b"zwaan_engine_discover_devices\0"),
            model_load: sym!(b"zwaan_model_load\0"),
            model_free: sym!(b"zwaan_model_free\0"),
            model_get_info: sym!(b"zwaan_model_get_info\0"),
            context_create: sym!(b"zwaan_context_create\0"),
            context_free: sym!(b"zwaan_context_free\0"),
            context_is_invalid: sym!(b"zwaan_context_is_invalid\0"),
            context_reset: sym!(b"zwaan_context_reset\0"),
            context_cancel: sym!(b"zwaan_context_cancel\0"),
            context_reset_cancel: sym!(b"zwaan_context_reset_cancel\0"),
            context_set_abort_callback: sym!(b"zwaan_context_set_abort_callback\0"),
            kv_rollback: sym!(b"zwaan_kv_rollback\0"),
            kv_seq_pos_max: sym!(b"zwaan_kv_seq_pos_max\0"),
            eval_prefill: sym!(b"zwaan_eval_prefill\0"),
            eval_decode: sym!(b"zwaan_eval_decode\0"),
            eval_batch: sym!(b"zwaan_eval_batch\0"),
            context_get_logits_view: sym!(b"zwaan_context_get_logits_view\0"),
            sample_next: sym!(b"zwaan_sample_next\0"),
            sampling_ex_default_params: opt_sym!(b"zwaan_sampling_ex_default_params\0"),
            sample_next_ex: opt_sym!(b"zwaan_sample_next_ex\0"),
            seq_create: opt_sym!(b"zwaan_seq_create\0"),
            seq_destroy: opt_sym!(b"zwaan_seq_destroy\0"),
            seq_reset: opt_sym!(b"zwaan_seq_reset\0"),
            seq_set_seed: opt_sym!(b"zwaan_seq_set_seed\0"),
            context_get_telemetry: sym!(b"zwaan_context_get_telemetry\0"),
            paged_kv_default_params: opt_sym!(b"zwaan_paged_kv_default_params\0"),
            context_create_paged: opt_sym!(b"zwaan_context_create_paged\0"),
            seq_fork_prefix: opt_sym!(b"zwaan_seq_fork_prefix\0"),
            kv_get_paged_stats: opt_sym!(b"zwaan_kv_get_paged_stats\0"),
            kv_migrate_seq: opt_sym!(b"zwaan_kv_migrate_seq\0"),
            context_get_exec_stats: opt_sym!(b"zwaan_context_get_exec_stats\0"),
            tokenize: sym!(b"zwaan_tokenize\0"),
            token_to_piece: sym!(b"zwaan_token_to_piece\0"),
            detokenize: sym!(b"zwaan_detokenize\0"),
            token_is_eog: sym!(b"zwaan_token_is_eog\0"),
            apply_chat_template: sym!(b"zwaan_apply_chat_template\0"),
            loaded_path,
            _lib: lib,
        })
    }
}

pub fn candidate_library_paths(explicit_path: Option<&Path>) -> Vec<PathBuf> {
    candidate_library_paths_for(EngineImplementation::Native, explicit_path)
}

pub fn candidate_library_paths_for(
    impl_kind: EngineImplementation,
    explicit_path: Option<&Path>,
) -> Vec<PathBuf> {
    if let Some(p) = explicit_path {
        return vec![p.to_path_buf()];
    }
    let (so_names, env_vars, dev_dirs): (&[&str], &[&str], &[&str]) = match impl_kind {
        EngineImplementation::Native => (
            #[cfg(windows)]
            &["zwaan_native_engine.dll"],
            #[cfg(target_os = "macos")]
            &[
                "libzwaan_native_engine.dylib",
                "libzwaan_native_engine.1.dylib",
            ],
            #[cfg(not(any(windows, target_os = "macos")))]
            &["libzwaan_native_engine.so", "libzwaan_native_engine.so.1"],
            &["ZWAAN_NATIVE_ENGINE_LIB"],
            &[
                "build-native/out",
                "build-native-cuda/out",
                "build/out",
                "build",
            ],
        ),
        EngineImplementation::Reference => (
            #[cfg(windows)]
            &["zwaan_engine.dll"],
            #[cfg(target_os = "macos")]
            &["libzwaan_engine.dylib", "libzwaan_engine.1.dylib"],
            #[cfg(not(any(windows, target_os = "macos")))]
            &["libzwaan_engine.so", "libzwaan_engine.so.1"],
            &["ZWAAN_ENGINE_LIB"],
            &[
                "scratch/llama.cpp-v240/build-cuda/bin",
                "scratch/llama.cpp-v240/build/bin",
                "build",
            ],
        ),
    };
    let mut out = Vec::new();
    for env_var in env_vars {
        if let Ok(env_path) = std::env::var(env_var) {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                out.push(PathBuf::from(trimmed));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in so_names {
                out.push(dir.join(name));
            }
            // Bundled Python wheel layout: zwaan/_bin/{zwaan,zwaand} -> zwaan/_lib/libzwaan_native_engine.so
            if let Some(pkg_dir) = dir.parent() {
                let bundled_lib = pkg_dir.join("_lib");
                for name in so_names {
                    out.push(bundled_lib.join(name));
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for base in cwd.ancestors().take(6) {
            for rel_dir in dev_dirs {
                for name in so_names {
                    let p = base.join(rel_dir).join(name);
                    if p.exists() && !out.contains(&p) {
                        out.push(p);
                    }
                }
            }
        }
    }
    for name in so_names {
        out.push(PathBuf::from(name));
    }
    out
}

#[cfg(test)]
mod load_order_tests {
    use super::*;

    #[test]
    fn native_candidates_exclude_legacy_and_reference_paths() {
        let cands = candidate_library_paths_for(EngineImplementation::Native, None);
        assert!(
            cands.iter().any(|p| p
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains("zwaan_native_engine"))),
            "Native candidate list must include canonical zwaan_native_engine: {cands:?}"
        );
        for p in &cands {
            let s = p.to_string_lossy().to_ascii_lowercase();
            assert!(
                !s.contains("argus"),
                "Native candidate leaked legacy argus path: {s}"
            );
            assert!(
                !s.contains("llama.cpp"),
                "Native candidate leaked llama.cpp path: {s}"
            );
            assert!(
                !s.contains("libzwaan_engine.") && !s.contains("zwaan_engine.dll"),
                "Native candidate leaked reference library: {s}"
            );
        }
        assert_eq!(
            candidate_library_paths(None),
            cands,
            "Default candidate_library_paths must resolve Native"
        );
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn pod_struct_sizes_match_c_abi() {
        assert_eq!(size_of::<zwaan_engine_params_t>(), 12);
        assert_eq!(size_of::<zwaan_engine_capabilities_t>(), 112);
        assert_eq!(size_of::<zwaan_device_info_t>(), 200);
        assert_eq!(size_of::<zwaan_model_params_t>(), 56);
        assert_eq!(size_of::<zwaan_model_info_t>(), 120);
        assert_eq!(size_of::<zwaan_context_params_t>(), 104);
        assert_eq!(size_of::<zwaan_batch_view_t>(), 48);
        assert_eq!(size_of::<zwaan_logits_view_t>(), 32);
        assert_eq!(size_of::<zwaan_sampling_params_t>(), 40);
        assert_eq!(size_of::<zwaan_sampling_ex_params_t>(), 80);
        assert_eq!(size_of::<zwaan_chat_message_t>(), 16);
        assert_eq!(size_of::<zwaan_telemetry_t>(), 120);
        assert_eq!(size_of::<zwaan_paged_kv_params_t>(), 48);
        assert_eq!(size_of::<zwaan_paged_kv_stats_t>(), 160);
        assert_eq!(size_of::<zwaan_exec_stats_t>(), 112);

        assert_eq!(std::mem::offset_of!(zwaan_model_params_t, pci_bus_id), 32);
        assert_eq!(
            std::mem::offset_of!(zwaan_model_params_t, tensor_overrides),
            40
        );
        assert_eq!(
            std::mem::offset_of!(zwaan_model_params_t, n_tensor_overrides),
            48
        );

        assert_eq!(
            std::mem::offset_of!(zwaan_context_params_t, vram_margin_bytes),
            64
        );
        assert_eq!(std::mem::offset_of!(zwaan_context_params_t, pci_bus_id), 88);
        assert_eq!(
            std::mem::offset_of!(zwaan_context_params_t, p3_min_tokens_by_k),
            96
        );

        assert_eq!(
            std::mem::offset_of!(zwaan_telemetry_t, p3_buffers_active),
            96
        );
        assert_eq!(
            std::mem::offset_of!(zwaan_telemetry_t, vram_free_bytes),
            104
        );
        assert_eq!(
            std::mem::offset_of!(zwaan_telemetry_t, vram_total_bytes),
            112
        );

        assert_eq!(
            std::mem::offset_of!(zwaan_paged_kv_stats_t, gpu_bytes_total),
            56
        );
        assert_eq!(std::mem::offset_of!(zwaan_paged_kv_stats_t, reclaims), 152);

        assert_eq!(
            std::mem::offset_of!(zwaan_exec_stats_t, last_sched_splits),
            96
        );
        assert_eq!(
            std::mem::offset_of!(zwaan_exec_stats_t, using_flash_attn),
            104
        );
        assert_eq!(
            std::mem::offset_of!(zwaan_exec_stats_t, paged_kv_active),
            107
        );
    }
}

/// Optional internal bridge to sibling `libzwaan_native_core` policy ABI (never in public C99 ABI v1).
pub struct InternalPolicyBridge {
    defaults_fn: unsafe extern "C" fn() -> crate::policy::internal_abi::ZwaanInternalPolicyV1,
    push_fn: unsafe extern "C" fn(*const crate::policy::internal_abi::ZwaanInternalPolicyV1) -> i32,
    pop_fn: unsafe extern "C" fn() -> i32,
    resolve_fn:
        unsafe extern "C" fn(*mut crate::policy::internal_abi::ZwaanInternalPolicyV1) -> i32,
    _lib: Library,
}

// SAFETY: Resolved symbols are stateless C entry points manipulating a thread-local stack;
// keeping `_lib` alive guarantees symbol pointers remain valid across threads.
unsafe impl Send for InternalPolicyBridge {}
// SAFETY: Resolved symbols are stateless C entry points manipulating a thread-local stack;
// keeping `_lib` alive guarantees symbol pointers remain valid across threads.
unsafe impl Sync for InternalPolicyBridge {}

impl InternalPolicyBridge {
    /// Load sibling `libzwaan_native_core` next to `engine_lib_path`.
    /// Returns `None` gracefully when absent on older or external engine libraries.
    pub fn try_load_sibling(engine_lib_path: &Path) -> Option<Self> {
        let dir = engine_lib_path.parent()?;
        #[cfg(windows)]
        let names: &[&str] = &["zwaan_native_core.dll"];
        #[cfg(target_os = "macos")]
        let names: &[&str] = &["libzwaan_native_core.dylib", "libzwaan_native_core.1.dylib"];
        #[cfg(not(any(windows, target_os = "macos")))]
        let names: &[&str] = &["libzwaan_native_core.so", "libzwaan_native_core.so.1"];

        for name in names {
            let cand = dir.join(name);
            if !cand.is_file() {
                continue;
            }
            // SAFETY: Loading sibling first-party `zwaan_native_core` shared library matching the engine.
            let Ok(lib) = (unsafe { Library::new(&cand) }) else {
                continue;
            };
            // SAFETY: Signatures match `engine/include_internal/zwaan_internal_policy_abi.h`.
            let (Ok(defaults_fn), Ok(push_fn), Ok(pop_fn), Ok(resolve_fn)) = (
                unsafe {
                    lib.get::<unsafe extern "C" fn() -> crate::policy::internal_abi::ZwaanInternalPolicyV1>(
                        b"zwaan_internal_policy_defaults\0",
                    )
                },
                unsafe {
                    lib.get::<unsafe extern "C" fn(
                        *const crate::policy::internal_abi::ZwaanInternalPolicyV1,
                    ) -> i32>(b"zwaan_internal_policy_push_thread\0")
                },
                unsafe {
                    lib.get::<unsafe extern "C" fn() -> i32>(b"zwaan_internal_policy_pop_thread\0")
                },
                unsafe {
                    lib.get::<unsafe extern "C" fn(
                        *mut crate::policy::internal_abi::ZwaanInternalPolicyV1,
                    ) -> i32>(b"zwaan_internal_policy_resolve_effective\0")
                },
            ) else {
                continue;
            };
            let defaults_fn = *defaults_fn;
            let push_fn = *push_fn;
            let pop_fn = *pop_fn;
            let resolve_fn = *resolve_fn;
            // SAFETY: Pure symbol returning POD `ZwaanInternalPolicyV1` by value.
            let def = unsafe { defaults_fn() };
            if def.abi_version != crate::policy::internal_abi::ZWAAN_INTERNAL_POLICY_ABI_VERSION
                || def.struct_size as usize
                    != std::mem::size_of::<crate::policy::internal_abi::ZwaanInternalPolicyV1>()
            {
                continue;
            }
            return Some(Self {
                defaults_fn,
                push_fn,
                pop_fn,
                resolve_fn,
                _lib: lib,
            });
        }
        None
    }

    pub fn defaults(&self) -> crate::policy::internal_abi::ZwaanInternalPolicyV1 {
        // SAFETY: Pure symbol returning POD `ZwaanInternalPolicyV1` by value.
        unsafe { (self.defaults_fn)() }
    }

    pub fn resolve_effective(
        &self,
    ) -> Result<crate::policy::internal_abi::ZwaanInternalPolicyV1, String> {
        let mut out = self.defaults();
        // SAFETY: `out` is a valid initialized stack local matching `ZwaanInternalPolicyV1`.
        let rc = unsafe { (self.resolve_fn)(&mut out) };
        if rc == 0 {
            Ok(out)
        } else {
            Err(format!(
                "zwaan_internal_policy_resolve_effective failed: {rc}"
            ))
        }
    }

    pub fn push_scoped<'a>(
        &'a self,
        policy: &crate::policy::internal_abi::ZwaanInternalPolicyV1,
    ) -> Result<ScopedInternalPolicy<'a>, String> {
        ScopedInternalPolicy::push(self, policy)
    }
}

/// RAII thread-local policy frame guard ensuring balanced push/pop even on error unwind.
pub struct ScopedInternalPolicy<'a> {
    bridge: &'a InternalPolicyBridge,
}

impl<'a> ScopedInternalPolicy<'a> {
    pub fn push(
        bridge: &'a InternalPolicyBridge,
        policy: &crate::policy::internal_abi::ZwaanInternalPolicyV1,
    ) -> Result<Self, String> {
        crate::policy::config_policy::validate_internal_policy(policy)?;
        // SAFETY: `policy` is validated and borrowed synchronously by `zwaan_internal_policy_push_thread`.
        let rc = unsafe { (bridge.push_fn)(policy) };
        if rc == 0 {
            Ok(Self { bridge })
        } else {
            Err(format!("zwaan_internal_policy_push_thread failed: {rc}"))
        }
    }
}

impl Drop for ScopedInternalPolicy<'_> {
    fn drop(&mut self) {
        // SAFETY: Balanced pop matching the successful push in `ScopedInternalPolicy::push`.
        let _ = unsafe { (self.bridge.pop_fn)() };
    }
}
