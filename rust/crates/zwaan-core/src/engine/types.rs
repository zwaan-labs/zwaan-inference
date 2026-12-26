//! Safe Rust types, errors, configs, and streaming stop-sequence helper for `argus_engine`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Inference engine implementation selection — strictly orthogonal to execution transport
/// (`subprocess` vs `inprocess`). Selecting `Native` loads `libargus_native_engine.so`
/// (zero `libllama.so`) with NO silent fallback to `Reference`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineImplementation {
    #[default]
    Native,
    Reference,
}

impl EngineImplementation {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "native" | "zwaan_native" => Ok(Self::Native),
            "reference" | "ref" | "llama_ref" => Ok(Self::Reference),
            other => Err(format!(
                "invalid engine implementation {other:?}; expected \"native\" or \"reference\""
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Reference => "reference",
        }
    }

    pub fn lib_label(self) -> &'static str {
        match self {
            Self::Native => "libzwaan_native_engine",
            Self::Reference => "libzwaan_engine",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineStatus {
    Ok = 0,
    InvalidArgument = 1,
    InvalidHandle = 2,
    AbiMismatch = 3,
    OutOfMemory = 4,
    AdmissionRejected = 5,
    Cancelled = 6,
    ContextInvalid = 7,
    Unsupported = 8,
    BufferTooSmall = 9,
    InternalError = 10,
}

impl EngineStatus {
    pub fn from_raw(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            1 => Self::InvalidArgument,
            2 => Self::InvalidHandle,
            3 => Self::AbiMismatch,
            4 => Self::OutOfMemory,
            5 => Self::AdmissionRejected,
            6 => Self::Cancelled,
            7 => Self::ContextInvalid,
            8 => Self::Unsupported,
            9 => Self::BufferTooSmall,
            _ => Self::InternalError,
        }
    }
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("native engine library load error: {0}")]
    LibraryLoad(String),

    #[error("native engine error ({status:?}): {message}")]
    Native {
        status: EngineStatus,
        message: String,
    },

    #[error("invalid string argument (contains interior NUL): {0}")]
    InvalidString(String),
}

impl EngineError {
    pub fn is_cancelled(&self) -> bool {
        matches!(
            self,
            Self::Native {
                status: EngineStatus::Cancelled,
                ..
            }
        )
    }

    pub fn is_context_invalid(&self) -> bool {
        matches!(
            self,
            Self::Native {
                status: EngineStatus::ContextInvalid,
                ..
            }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum KvDtype {
    Auto = 0,
    F32 = 1,
    F16 = 2,
    Bf16 = 3,
    Q8_0 = 4,
    Q5_0 = 5,
    Q5_1 = 6,
    Q4_0 = 7,
    Q4_1 = 8,
}

impl KvDtype {
    pub fn parse(name: &str) -> Self {
        Self::parse_strict(name).unwrap_or(Self::Auto)
    }

    /// Strict parser rejecting unknown KV cache dtype strings instead of coercing to `Auto`.
    pub fn parse_strict(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            "q8_0" => Ok(Self::Q8_0),
            "q5_0" => Ok(Self::Q5_0),
            "q5_1" => Ok(Self::Q5_1),
            "q4_0" => Ok(Self::Q4_0),
            "q4_1" => Ok(Self::Q4_1),
            other => Err(format!(
                "unsupported KV dtype {other:?} (supported on native: f16, q8_0, f32; experimental opt-in: q4_0)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum LoadMode {
    Auto = 0,
    Mmap = 1,
    None = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum LazyMode {
    Auto = 0,
    On = 1,
    Off = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum PrefillMode {
    Auto = 0,
    BatchMajor = 1,
    LayerMajorP3 = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceKind {
    Cpu,
    DiscreteGpu,
    IntegratedUma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendKind {
    Cpu,
    Cuda,
    Rocm,
    Vulkan,
    Metal,
    Unknown,
}

#[derive(Debug, Clone, Default)]
pub struct EngineParams {
    pub quiet_logs: bool,
    pub enable_timing: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub capability_flags: u32,
    pub implementation_name: String,
    pub backend_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub device_kind: DeviceKind,
    pub backend_kind: BackendKind,
    pub supports_async: bool,
    pub supports_events: bool,
    pub supports_pinned_host: bool,
    pub supports_p3_async_dma: bool,
    pub free_vram_bytes: u64,
    pub total_vram_bytes: u64,
    pub pci_bus_id: String,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct ModelParams {
    pub n_gpu_layers: i32,
    pub n_cpu_moe: i32,
    pub load_mode: LoadMode,
    pub lazy_mode: LazyMode,
    pub no_host: bool,
    pub use_mlock: bool,
    pub pci_bus_id: Option<String>,
    pub tensor_overrides: Vec<String>,
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            n_gpu_layers: 99,
            n_cpu_moe: -1,
            load_mode: LoadMode::Mmap,
            lazy_mode: LazyMode::Auto,
            no_host: false,
            use_mlock: false,
            pci_bus_id: None,
            tensor_overrides: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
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
    pub arch_name: String,
}

#[derive(Debug, Clone)]
pub struct ContextParams {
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
    pub kv_type_k: KvDtype,
    pub kv_type_v: KvDtype,
    pub prefill_mode: PrefillMode,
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
    pub pci_bus_id: Option<String>,
    pub p3_min_tokens_by_k: Option<String>,
}

impl Default for ContextParams {
    fn default() -> Self {
        let (n_threads, n_threads_batch) = crate::planner::default_cpu_threads();
        Self {
            n_ctx: 4096,
            n_batch: 0,
            n_ubatch: 512,
            n_seq_max: 1,
            n_threads: n_threads.clamp(1, i32::MAX as usize) as i32,
            n_threads_batch: n_threads_batch.clamp(1, i32::MAX as usize) as i32,
            kv_offload: true,
            flash_attn: true,
            force_ubatch: false,
            p3_log: false,
            kv_type_k: KvDtype::F16,
            kv_type_v: KvDtype::F16,
            prefill_mode: PrefillMode::Auto,
            p3_buffers: 0,
            p3_min_tokens: 0,
            p3_chunk_mib: 0,
            vram_margin_bytes: 0,
            ram_reserve_bytes: 0,
            auto_policy: true,
            dynamic_ram: true,
            rs_gpu_opt: true,
            idx_gpu_opt: true,
            moe_split_opt: true,
            adaptive_mtp: false,
            pci_bus_id: None,
            p3_min_tokens_by_k: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub seed: u32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SamplingExParams {
    pub base: SamplingParams,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub stop_tokens: Vec<i32>,
}

impl Default for SamplingExParams {
    fn default() -> Self {
        Self {
            base: SamplingParams::default(),
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            stop_tokens: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Default)]
pub struct PagedKvParams {
    pub block_size: u32,
    pub gpu_blocks: u32,
    pub host_blocks: u32,
    pub enable_prefix_cache: bool,
    pub use_pinned_host: bool,
    pub enable_checksums: bool,
    pub max_cached_blocks: u32,
    pub model_revision: Option<String>,
    pub adapter_id: Option<String>,
}

impl PagedKvParams {
    pub fn with_block_size(block_size: u32) -> Self {
        Self {
            block_size,
            enable_prefix_cache: true,
            use_pinned_host: true,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PagedKvStats {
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

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeExecStats {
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
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct EngineTelemetry {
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
    pub vram_free_bytes: u64,
    pub vram_total_bytes: u64,
}

/// Incremental UTF-8 & stop-sequence stream filter that holds back only the minimal
/// trailing bytes needed to avoid emitting partial UTF-8 codepoints or stop strings.
#[derive(Debug, Default)]
pub struct StreamTextFilter {
    stops: Vec<String>,
    raw_pending: Vec<u8>,
    text_pending: String,
    stopped: bool,
}

impl StreamTextFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops,
            raw_pending: Vec::new(),
            text_pending: String::new(),
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Push raw token piece bytes and return the safe UTF-8 prefix ready to emit.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if self.stopped {
            return String::new();
        }
        self.raw_pending.extend_from_slice(bytes);
        let valid_len = longest_valid_utf8_prefix(&self.raw_pending);
        if valid_len > 0 {
            let chunk = String::from_utf8_lossy(&self.raw_pending[..valid_len]);
            self.text_pending.push_str(&chunk);
            self.raw_pending.drain(..valid_len);
        }

        if let Some(hit_pos) = self
            .stops
            .iter()
            .filter_map(|s| self.text_pending.find(s.as_str()))
            .min()
        {
            self.stopped = true;
            let emit = self.text_pending[..hit_pos].to_string();
            self.text_pending.clear();
            return emit;
        }

        let hold = self.longest_partial_stop_suffix();
        let safe_end = self.text_pending.len().saturating_sub(hold);
        if safe_end == 0 {
            return String::new();
        }
        // Align to UTF-8 char boundary.
        let mut split = safe_end;
        while split > 0 && !self.text_pending.is_char_boundary(split) {
            split -= 1;
        }
        if split == 0 {
            return String::new();
        }
        let emit = self.text_pending[..split].to_string();
        self.text_pending.drain(..split);
        emit
    }

    /// Flush remaining buffered text at normal end-of-stream (never emits matched stop text).
    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        if !self.raw_pending.is_empty() {
            self.text_pending
                .push_str(&String::from_utf8_lossy(&self.raw_pending));
            self.raw_pending.clear();
        }
        std::mem::take(&mut self.text_pending)
    }

    fn longest_partial_stop_suffix(&self) -> usize {
        let mut max_hold = 0usize;
        for stop in &self.stops {
            let sb = stop.as_bytes();
            let tb = self.text_pending.as_bytes();
            let lim = sb.len().saturating_sub(1).min(tb.len());
            for k in (1..=lim).rev() {
                if tb.ends_with(&sb[..k]) {
                    max_hold = max_hold.max(k);
                    break;
                }
            }
        }
        max_hold
    }
}

fn longest_valid_utf8_prefix(buf: &[u8]) -> usize {
    match std::str::from_utf8(buf) {
        Ok(_) => buf.len(),
        Err(e) => {
            if e.error_len().is_some() {
                // Invalid byte sequence (not merely truncated); flush through bad byte via lossy.
                e.valid_up_to() + e.error_len().unwrap_or(1)
            } else {
                // Incomplete multi-byte UTF-8 sequence at end; wait for next token piece.
                e.valid_up_to()
            }
        }
    }
}
