use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Result, ZwaanError};

pub const CONFIG_SCHEMA_VERSION: u32 = 3;
pub const DEFAULT_GATEWAY_PORT: u16 = 8090;
pub const DEFAULT_BACKEND_PORT: u16 = 8080;
pub const DEFAULT_NUM_CTX: u32 = 131_072;
/// Reserved internal value for the opt-in `"auto"` context setting.
pub const AUTO_NUM_CTX: u32 = u32::MAX;

pub fn parse_num_ctx(value: &str) -> std::result::Result<u32, String> {
    if value == "auto" {
        return Ok(AUTO_NUM_CTX);
    }
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| n != AUTO_NUM_CTX)
        .ok_or_else(|| format!("expected context size as an integer or 'auto'; got {value:?}"))
}

mod num_ctx_setting {
    use super::AUTO_NUM_CTX;
    use serde::{de::Error, Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(n: &u32, serializer: S) -> Result<S::Ok, S::Error> {
        if *n == AUTO_NUM_CTX {
            serializer.serialize_str("auto")
        } else {
            serializer.serialize_u32(*n)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Setting {
            Number(u32),
            Name(String),
        }
        match Setting::deserialize(deserializer)? {
            Setting::Number(n) if n != AUTO_NUM_CTX => Ok(n),
            Setting::Name(name) if name == "auto" => Ok(AUTO_NUM_CTX),
            _ => Err(D::Error::custom("num_ctx must be an integer or 'auto'")),
        }
    }
}
pub const DEFAULT_KV_CACHE_TYPE: &str = "q4_0";
pub const DEFAULT_VRAM_PROFILE: &str = "balanced";

pub const LLAMA_KV_CACHE_TYPES: &[&str] = &[
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1",
];

pub const VRAM_PROFILES: &[&str] = &["balanced", "decode", "prefill", "coexist"];
pub const DYNAMIC_K_POLICIES: &[&str] = &["auto", "fast", "balanced", "deep", "hourglass"];
pub const DEVICE_MODES: &[&str] = &["auto", "gpu", "cpu", "cuda", "rocm", "vulkan", "metal"];
pub const LAZY_MODES: &[&str] = &["auto", "on", "off"];
pub const TUNING_MODES: &[&str] = &["safe", "fast", "comprehensive"];
pub const QUALITY_MODES: &[&str] = &["exact", "balanced_kv", "fast_k"];
pub const NUMA_POLICIES: &[&str] = &["distribute", "isolate", "numactl"];
pub const ENGINE_MODES: &[&str] = &["subprocess", "inprocess"];
pub const ENGINE_BACKENDS: &[&str] = &["reference", "native"];

fn default_engine_backend() -> String {
    "reference".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum AutoOrBool {
    Bool(bool),
    Text(String),
    Int(i64),
}

impl AutoOrBool {
    pub fn resolve_explicit(&self) -> Option<bool> {
        match self {
            AutoOrBool::Bool(b) => Some(*b),
            AutoOrBool::Int(i) => Some(*i != 0),
            AutoOrBool::Text(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "on" | "gpu" | "1" => Some(true),
                "false" | "off" | "host" | "0" => Some(false),
                _ => None,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum P3BuffersSetting {
    Num(u8),
    Text(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum AutoOrU32 {
    Num(u32),
    Text(String),
}

impl AutoOrU32 {
    pub fn as_env_string(&self) -> Option<String> {
        match self {
            AutoOrU32::Num(n) => Some(n.to_string()),
            AutoOrU32::Text(s) => {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            }
        }
    }
}

impl P3BuffersSetting {
    pub fn explicit(&self) -> Option<u8> {
        match self {
            P3BuffersSetting::Num(1) => Some(1),
            P3BuffersSetting::Num(2) => Some(2),
            P3BuffersSetting::Text(s) => match s.trim() {
                "1" => Some(1),
                "2" => Some(2),
                _ => None,
            },
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum LoraScaleEntry {
    Pair(String, f64),
    Obj { path: String, scale: f64 },
}

impl LoraScaleEntry {
    pub fn as_pair(&self) -> (&str, f64) {
        match self {
            LoraScaleEntry::Pair(p, s) => (p.as_str(), *s),
            LoraScaleEntry::Obj { path, scale } => (path.as_str(), *scale),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ZwaanConfig {
    pub schema_version: u32,
    pub host: String,
    pub port: u16,
    pub allow_remote: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_token: Option<String>,
    pub llama_server_bin: Option<String>,
    pub llama_server_model: Option<String>,
    pub llama_server_port: u16,
    #[serde(with = "num_ctx_setting")]
    pub num_ctx: u32,
    /// Opt-in conservative weight-budget check before handing unknown layouts to upstream fit.
    pub memory_fit_preflight: bool,
    pub kv_cache_type: String,
    /// Tracks whether `kv_cache_type` was explicitly provided by config, env, or CLI
    /// (distinguishes absent legacy schema-v3 defaults from explicit experimental `q4_0` opt-in).
    #[serde(skip)]
    pub kv_cache_type_explicit: bool,
    pub kv_offload: AutoOrBool,
    pub spec_type: Option<String>,
    pub spec_draft_n_max: u32,
    pub draft_model: Option<String>,
    pub flash_attn: String,
    pub load_mode: Option<String>,
    pub spec_draft_p_min: Option<f64>,
    pub n_cpu_moe: Option<usize>,
    pub tensor_overrides: Option<Vec<String>>,
    pub threads: Option<usize>,
    pub threads_batch: Option<usize>,
    pub batch_size: Option<u32>,
    pub ubatch_size: Option<u32>,
    pub cache_ram: Option<i64>,
    pub mmproj: Option<String>,
    pub no_mmproj_offload: AutoOrBool,
    pub voc_dir: Option<String>,
    pub cuda_graph_ext: bool,
    pub decode_profile: u8,
    pub p3_unrepack_threads: Option<u32>,
    pub dynamic_k_policy: Option<String>,
    pub lora_paths: Option<Vec<String>>,
    pub lora_scales: Option<Vec<LoraScaleEntry>>,
    pub lora_dirs: Option<Vec<String>>,
    pub lora_max_adapters: usize,
    pub lora_auto_discover: bool,
    pub lora_init_without_apply: bool,
    pub model_dirs: Option<Vec<String>>,
    pub embeddings: bool,
    pub pooling: String,
    pub no_warmup: bool,
    pub p3_coalesce: Option<bool>,
    pub p3_min_tokens: Option<AutoOrU32>,
    pub p3_profiles_path: Option<String>,
    pub p3_buffers: P3BuffersSetting,
    pub vram_profile: String,
    pub vram_reserve_mib: Option<f64>,
    pub ram_reserve: Option<u32>,
    pub no_host: Option<bool>,
    pub mmap_policy: Option<String>,
    pub slot_cache_enabled: bool,
    pub slot_save_path: Option<String>,
    pub sleep_idle_seconds: u32,
    pub metrics: bool,
    pub webui: bool,
    pub nice_level: i32,
    pub telemetry_poll_secs: u64,
    pub max_queue_depth: usize,
    pub request_timeout_secs: u64,
    pub max_restarts: u32,
    pub backoff_initial_ms: u64,
    pub backoff_max_ms: u64,
    /// Execution device policy (`auto`, `gpu`, `cpu`, `cuda`, `rocm`, or `vulkan`).
    pub device_mode: String,
    /// Optional explicit backend device selector passed to `llama-server --device` (e.g. `CUDA0`, `ROCm0`, `Vulkan0`).
    pub gpu_device: Option<String>,
    /// Lazy tensor loading policy for large PLE/N-gram tables (`auto`, `on`, or `off`).
    pub lazy_mode: Option<String>,
    /// Opt-in closed-loop Adaptive MTP draft-length controller (`ARGUS_ADAPTIVE_MTP=1`, default OFF).
    pub adaptive_mtp: bool,
    /// Optional P3 H2D chunk size override in MiB (`1..=16`, forwarded as `ARGUS_P3_CHUNK_MIB`).
    pub p3_chunk_mib: Option<u32>,
    /// Optional explicit `-ngl` override (`0` forces CPU-only).
    pub n_gpu_layers: Option<i32>,
    /// Enable/disable multimodal vision projector loading (`false` = `--no-vision`).
    pub vision_enabled: bool,
    /// Calibration mode (`safe`, `fast`, or `comprehensive`).
    pub tuning_mode: String,
    /// Quality preservation mode (`exact`, `balanced_kv`, or `fast_k`).
    pub quality_mode: String,
    /// Optional CPU affinity mask passed to `--cpu-mask`.
    pub cpu_affinity: Option<String>,
    /// Optional NUMA policy (`distribute`, `isolate`, `numactl`).
    pub numa_policy: Option<String>,
    /// Optional custom path for universal `calibration_store.json`.
    pub calibration_store_path: Option<String>,
    /// Execution engine transport (`subprocess` = managed `llama-server` [default], `inprocess` = direct C ABI).
    pub engine_mode: String,
    /// Inference engine implementation (`reference` = `libargus_engine` [default], `native` = zero-`libllama` `libargus_native_engine`).
    #[serde(default = "default_engine_backend")]
    pub engine_backend: String,
    /// Opt-in Z2 heterogeneous paged KV for in-process continuous batching (default `false`).
    #[serde(default)]
    pub inprocess_paged_kv: bool,
    /// Optional logical block size for in-process paged KV (default `16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inprocess_paged_block_size: Option<u32>,
    /// Optional max concurrent sequences for in-process continuous batching (default derived from hardware).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inprocess_max_active_seqs: Option<usize>,
    /// Optional max tokens per scheduled native `eval_batch` (clamped to `n_ubatch`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inprocess_max_batch_tokens: Option<usize>,
    /// Optional chunked prefill budget per sequence per step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inprocess_prefill_chunk_size: Option<usize>,
    /// Optional toggle for mixed prefill+decode in a single native graph (default `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inprocess_mixed_batch: Option<bool>,
}

impl Default for ZwaanConfig {
    fn default() -> Self {
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            host: "127.0.0.1".into(),
            port: DEFAULT_GATEWAY_PORT,
            allow_remote: false,
            api_token: None,
            llama_server_bin: None,
            llama_server_model: None,
            llama_server_port: DEFAULT_BACKEND_PORT,
            num_ctx: DEFAULT_NUM_CTX,
            memory_fit_preflight: false,
            kv_cache_type: DEFAULT_KV_CACHE_TYPE.into(),
            kv_cache_type_explicit: false,
            kv_offload: AutoOrBool::Text("auto".into()),
            spec_type: None,
            spec_draft_n_max: 4,
            draft_model: None,
            flash_attn: "on".into(),
            load_mode: Some("auto".into()),
            spec_draft_p_min: None,
            n_cpu_moe: None,
            tensor_overrides: None,
            threads: None,
            threads_batch: None,
            batch_size: None,
            ubatch_size: None,
            cache_ram: None,
            mmproj: None,
            no_mmproj_offload: AutoOrBool::Text("auto".into()),
            voc_dir: None,
            cuda_graph_ext: false,
            decode_profile: 0,
            p3_unrepack_threads: None,
            dynamic_k_policy: None,
            lora_paths: None,
            lora_scales: None,
            lora_dirs: None,
            lora_max_adapters: 4,
            lora_auto_discover: true,
            lora_init_without_apply: false,
            model_dirs: None,
            embeddings: false,
            pooling: "last".into(),
            no_warmup: true,
            p3_coalesce: None,
            p3_min_tokens: None,
            p3_profiles_path: None,
            p3_buffers: P3BuffersSetting::Text("auto".into()),
            vram_profile: DEFAULT_VRAM_PROFILE.into(),
            vram_reserve_mib: None,
            ram_reserve: None,
            no_host: None,
            mmap_policy: None,
            slot_cache_enabled: true,
            slot_save_path: None,
            sleep_idle_seconds: 0,
            metrics: true,
            webui: false,
            nice_level: 5,
            telemetry_poll_secs: 5,
            max_queue_depth: 4,
            request_timeout_secs: 600,
            max_restarts: 5,
            backoff_initial_ms: 1000,
            backoff_max_ms: 30_000,
            device_mode: "auto".into(),
            gpu_device: None,
            lazy_mode: None,
            adaptive_mtp: false,
            p3_chunk_mib: None,
            n_gpu_layers: None,
            vision_enabled: true,
            tuning_mode: "safe".into(),
            quality_mode: "exact".into(),
            cpu_affinity: None,
            numa_policy: None,
            calibration_store_path: None,
            engine_mode: "subprocess".into(),
            engine_backend: "reference".into(),
            inprocess_paged_kv: false,
            inprocess_paged_block_size: None,
            inprocess_max_active_seqs: None,
            inprocess_max_batch_tokens: None,
            inprocess_prefill_chunk_size: None,
            inprocess_mixed_batch: None,
        }
    }
}

pub fn resolve_runtime_dir_with<F>(get: F) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    for key in ["ZWAAN_RUNTIME_DIR", "ARGUS_RUNTIME_DIR"] {
        if let Some(explicit) = get(key) {
            if !explicit.trim().is_empty() {
                return PathBuf::from(explicit);
            }
        }
    }
    if cfg!(windows) {
        let base = get("LOCALAPPDATA")
            .filter(|v| !v.trim().is_empty())
            .or_else(|| get("USERPROFILE").filter(|v| !v.trim().is_empty()))
            .or_else(|| get("HOME").filter(|v| !v.trim().is_empty()))
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        return base.join("zwaan");
    }
    let home = get("HOME")
        .filter(|h| !h.trim().is_empty())
        .or_else(|| get("USERPROFILE").filter(|u| !u.trim().is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let zwaan_dir = get("XDG_CONFIG_HOME")
        .filter(|x| !x.trim().is_empty())
        .map(|x| PathBuf::from(x).join("zwaan"))
        .unwrap_or_else(|| home.join(".config").join("zwaan"));
    if zwaan_dir.is_dir() {
        return zwaan_dir;
    }
    let legacy_dir = home.join(".argus_runtime");
    if legacy_dir.is_dir() {
        return legacy_dir;
    }
    zwaan_dir
}

pub fn runtime_dir() -> PathBuf {
    resolve_runtime_dir_with(|k| std::env::var(k).ok())
}

pub fn cache_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("ZWAAN_CACHE_DIR") {
        if !explicit.trim().is_empty() {
            return PathBuf::from(explicit);
        }
    }
    if cfg!(windows) {
        if let Some(base) = std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()))
        {
            return PathBuf::from(base).join("zwaan").join("cache");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("zwaan");
        }
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(".cache")
        .join("zwaan")
}

pub fn default_config_path() -> PathBuf {
    runtime_dir().join("config.json")
}

pub fn is_loopback_host(host: &str) -> bool {
    matches!(host.trim(), "127.0.0.1" | "::1" | "localhost")
}

/// Validate a filesystem path string against NUL/control characters and flag injection.
pub fn validate_safe_path_str(raw: &str, label: &str, forbid_parent_dir: bool) -> Result<()> {
    if raw.is_empty() {
        return Err(ZwaanError::Validation(format!("{label} must not be empty")));
    }
    if raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err(ZwaanError::Validation(format!(
            "{label} contains control characters"
        )));
    }
    if raw.starts_with('-') {
        return Err(ZwaanError::Validation(format!(
            "{label} must not start with '-'"
        )));
    }
    if forbid_parent_dir {
        for comp in Path::new(raw).components() {
            if matches!(comp, Component::ParentDir) {
                return Err(ZwaanError::Validation(format!(
                    "{label} must not contain '..' path traversal"
                )));
            }
        }
    }
    Ok(())
}

impl ZwaanConfig {
    pub fn uses_auto_memory_config(&self) -> bool {
        self.num_ctx == AUTO_NUM_CTX || self.kv_cache_type == "auto"
    }

    /// Resolve effective KV dtype for the native engine: absent legacy schema-v3 defaults
    /// (`q4_0`) coerce to `f16` so experimental `q4_0` KV is never enabled implicitly.
    pub fn effective_native_kv_cache_type(&self) -> &str {
        if !self.kv_cache_type_explicit
            && self
                .kv_cache_type
                .eq_ignore_ascii_case(DEFAULT_KV_CACHE_TYPE)
        {
            "f16"
        } else {
            self.kv_cache_type.as_str()
        }
    }

    pub fn load_or_default(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)?;
        let raw_val: serde_json::Value = serde_json::from_str(&raw)?;
        let kv_explicit = raw_val
            .as_object()
            .is_some_and(|obj| obj.contains_key("kv_cache_type"));
        let mut cfg: Self = serde_json::from_value(raw_val)?;
        cfg.kv_cache_type_explicit = kv_explicit;
        if cfg.schema_version == 0 {
            cfg.schema_version = 1;
        }
        if cfg.schema_version > CONFIG_SCHEMA_VERSION {
            return Err(ZwaanError::InvalidConfig(format!(
                "config schema_version {} is newer than supported {}",
                cfg.schema_version, CONFIG_SCHEMA_VERSION
            )));
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.kv_cache_type != "auto"
            && !LLAMA_KV_CACHE_TYPES.contains(&self.kv_cache_type.as_str())
        {
            return Err(ZwaanError::InvalidConfig(format!(
                "kv_cache_type must be auto or one of {}; got {:?}",
                LLAMA_KV_CACHE_TYPES.join(", "),
                self.kv_cache_type
            )));
        }
        if !VRAM_PROFILES.contains(&self.vram_profile.as_str()) {
            return Err(ZwaanError::InvalidConfig(format!(
                "vram_profile must be one of {}; got {:?}",
                VRAM_PROFILES.join(", "),
                self.vram_profile
            )));
        }
        if self.port == 0 || self.llama_server_port == 0 {
            return Err(ZwaanError::InvalidConfig("ports must be 1..=65535".into()));
        }
        if self.port == self.llama_server_port {
            return Err(ZwaanError::InvalidConfig(
                "gateway port and llama_server_port must differ".into(),
            ));
        }
        if !is_loopback_host(&self.host) {
            if !self.allow_remote {
                return Err(ZwaanError::InvalidConfig(format!(
                    "binding non-loopback host {:?} requires allow_remote=true",
                    self.host
                )));
            }
            if self
                .api_token
                .as_deref()
                .map(|t| t.trim().len() < 16)
                .unwrap_or(true)
            {
                return Err(ZwaanError::InvalidConfig(
                    "remote access requires api_token with at least 16 characters".into(),
                ));
            }
        }
        if let Some(m) = &self.llama_server_model {
            validate_safe_path_str(m, "llama_server_model", false)?;
        }
        if let Some(b) = &self.llama_server_bin {
            validate_safe_path_str(b, "llama_server_bin", false)?;
        }
        if let Some(mm) = &self.mmproj {
            validate_safe_path_str(mm, "mmproj", false)?;
        }
        if let Some(sp) = &self.slot_save_path {
            validate_safe_path_str(sp, "slot_save_path", false)?;
        }
        if let Some(paths) = &self.lora_paths {
            for p in paths {
                validate_safe_path_str(p, "lora_paths[]", false)?;
            }
        }
        if let Some(scales) = &self.lora_scales {
            for entry in scales {
                let (p, s) = entry.as_pair();
                validate_safe_path_str(p, "lora_scales[].path", false)?;
                if !s.is_finite() || !(0.0..=10.0).contains(&s) {
                    return Err(ZwaanError::InvalidConfig(format!(
                        "invalid LoRA scale {s} for {p:?}"
                    )));
                }
            }
        }
        if self.telemetry_poll_secs == 0 || self.telemetry_poll_secs > 300 {
            return Err(ZwaanError::InvalidConfig(
                "telemetry_poll_secs must be in 1..=300".into(),
            ));
        }
        if self.max_queue_depth == 0 || self.max_queue_depth > 64 {
            return Err(ZwaanError::InvalidConfig(
                "max_queue_depth must be in 1..=64".into(),
            ));
        }
        if self.request_timeout_secs < 5 || self.request_timeout_secs > 7200 {
            return Err(ZwaanError::InvalidConfig(
                "request_timeout_secs must be in 5..=7200".into(),
            ));
        }
        if let Some(res) = self.vram_reserve_mib {
            if !res.is_finite() || res < 0.0 {
                return Err(ZwaanError::InvalidConfig(
                    "vram_reserve_mib must be a non-negative finite number".into(),
                ));
            }
        }
        if let Some(ub) = self.ubatch_size {
            if !(32..=4096).contains(&ub) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "ubatch_size must be in 32..=4096; got {ub}"
                )));
            }
        }
        if let Some(ref vd) = self.voc_dir {
            validate_safe_path_str(vd, "voc_dir", false)?;
        }
        if self.decode_profile > 2 {
            return Err(ZwaanError::InvalidConfig(format!(
                "decode_profile must be 0, 1, or 2; got {}",
                self.decode_profile
            )));
        }
        if let Some(ut) = self.p3_unrepack_threads {
            if !(1..=64).contains(&ut) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "p3_unrepack_threads must be in 1..=64; got {ut}"
                )));
            }
        }
        if let Some(ref dk) = self.dynamic_k_policy {
            if !DYNAMIC_K_POLICIES.contains(&dk.as_str()) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "dynamic_k_policy must be one of {}; got {dk:?}",
                    DYNAMIC_K_POLICIES.join(", ")
                )));
            }
        }
        if !DEVICE_MODES.contains(&self.device_mode.as_str()) {
            return Err(ZwaanError::InvalidConfig(format!(
                "device_mode must be one of {}; got {:?}",
                DEVICE_MODES.join(", "),
                self.device_mode
            )));
        }
        if let Some(ref gd) = self.gpu_device {
            validate_safe_path_str(gd, "gpu_device", true)?;
        }
        if let Some(ref lm) = self.lazy_mode {
            if !LAZY_MODES.contains(&lm.as_str()) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "lazy_mode must be one of {}; got {lm:?}",
                    LAZY_MODES.join(", ")
                )));
            }
        }
        if let Some(cm) = self.p3_chunk_mib {
            if !(1..=16).contains(&cm) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "p3_chunk_mib must be in 1..=16; got {cm}"
                )));
            }
        }
        if let Some(ngl) = self.n_gpu_layers {
            if !(-1..=1024).contains(&ngl) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "n_gpu_layers must be in -1..=1024; got {ngl}"
                )));
            }
        }
        if !TUNING_MODES.contains(&self.tuning_mode.as_str()) {
            return Err(ZwaanError::InvalidConfig(format!(
                "tuning_mode must be one of {}; got {:?}",
                TUNING_MODES.join(", "),
                self.tuning_mode
            )));
        }
        if !QUALITY_MODES.contains(&self.quality_mode.as_str()) {
            return Err(ZwaanError::InvalidConfig(format!(
                "quality_mode must be one of {}; got {:?}",
                QUALITY_MODES.join(", "),
                self.quality_mode
            )));
        }
        if let Some(ref np) = self.numa_policy {
            if !NUMA_POLICIES.contains(&np.as_str()) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "numa_policy must be one of {}; got {np:?}",
                    NUMA_POLICIES.join(", ")
                )));
            }
        }
        if let Some(ref cs) = self.calibration_store_path {
            validate_safe_path_str(cs, "calibration_store_path", false)?;
        }
        if !ENGINE_MODES.contains(&self.engine_mode.as_str()) {
            return Err(ZwaanError::InvalidConfig(format!(
                "engine_mode must be one of {}; got {:?}",
                ENGINE_MODES.join(", "),
                self.engine_mode
            )));
        }
        if !ENGINE_BACKENDS.contains(&self.engine_backend.as_str()) {
            return Err(ZwaanError::InvalidConfig(format!(
                "engine_backend must be one of {}; got {:?}",
                ENGINE_BACKENDS.join(", "),
                self.engine_backend
            )));
        }
        if self.engine_mode == "subprocess" && self.engine_backend == "native" {
            return Err(ZwaanError::InvalidConfig(
                "engine_backend=\"native\" requires engine_mode=\"inprocess\" (subprocess transport spawns llama-server; no silent fallback)"
                    .into(),
            ));
        }
        if let Some(bs) = self.inprocess_paged_block_size {
            if !(1..=1024).contains(&bs) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "inprocess_paged_block_size must be in 1..=1024; got {bs}"
                )));
            }
        }
        if let Some(ms) = self.inprocess_max_active_seqs {
            if !(1..=64).contains(&ms) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "inprocess_max_active_seqs must be in 1..=64; got {ms}"
                )));
            }
        }
        if let Some(mb) = self.inprocess_max_batch_tokens {
            if !(1..=8192).contains(&mb) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "inprocess_max_batch_tokens must be in 1..=8192; got {mb}"
                )));
            }
        }
        if let Some(pc) = self.inprocess_prefill_chunk_size {
            if !(1..=8192).contains(&pc) {
                return Err(ZwaanError::InvalidConfig(format!(
                    "inprocess_prefill_chunk_size must be in 1..=8192; got {pc}"
                )));
            }
        }
        Ok(())
    }

    /// Apply environment overrides onto loaded config with strict validation.
    /// Intended precedence: `CLI flag > Environment variable > config.json > Default`.
    pub fn apply_env_overrides(&mut self) -> Result<()> {
        self.apply_env_lookup(|k| std::env::var(k).ok())
    }

    pub fn apply_env_lookup<F>(&mut self, get: F) -> Result<()>
    where
        F: Fn(&str) -> Option<String>,
    {
        let non_empty = |suffix: &str| {
            let zwaan_key = format!("ZWAAN_{suffix}");
            let argus_key = format!("ARGUS_{suffix}");
            get(&zwaan_key)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    get(&argus_key)
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                })
        };
        let parse_bool = |name: &str, raw: &str| -> Result<bool> {
            match raw.to_ascii_lowercase().as_str() {
                "1" | "true" | "on" => Ok(true),
                "0" | "false" | "off" => Ok(false),
                _ => Err(ZwaanError::InvalidConfig(format!(
                    "{name} must be 0/1/true/false/on/off; got {raw:?}"
                ))),
            }
        };

        if let Some(v) = non_empty("HOST") {
            self.host = v;
        }
        if let Some(v) = non_empty("PORT") {
            self.port = v
                .parse::<u16>()
                .map_err(|_| ZwaanError::InvalidConfig(format!("invalid ZWAAN_PORT: {v:?}")))?;
        }
        if let Some(v) = non_empty("BACKEND_PORT") {
            self.llama_server_port = v.parse::<u16>().map_err(|_| {
                ZwaanError::InvalidConfig(format!("invalid ZWAAN_BACKEND_PORT: {v:?}"))
            })?;
        }
        if let Some(v) = non_empty("ALLOW_REMOTE") {
            self.allow_remote = parse_bool("ZWAAN_ALLOW_REMOTE", &v)?;
        }
        if let Some(v) = non_empty("API_TOKEN") {
            self.api_token = Some(v);
        }
        if let Some(v) = non_empty("NUM_CTX") {
            self.num_ctx = parse_num_ctx(&v).map_err(ZwaanError::InvalidConfig)?;
        }
        if let Some(v) = non_empty("KV_CACHE_TYPE") {
            self.kv_cache_type = v;
            self.kv_cache_type_explicit = true;
        }
        if let Some(v) = non_empty("VRAM_PROFILE") {
            self.vram_profile = v;
        }
        if let Some(v) = non_empty("ENGINE_MODE") {
            self.engine_mode = v.to_ascii_lowercase();
        }
        if let Some(v) = non_empty("ENGINE_BACKEND") {
            self.engine_backend = v.to_ascii_lowercase();
        }
        if let Some(v) = non_empty("UBATCH_SIZE") {
            self.ubatch_size = Some(v.parse::<u32>().map_err(|_| {
                ZwaanError::InvalidConfig(format!("invalid ZWAAN_UBATCH_SIZE: {v:?}"))
            })?);
        }
        if let Some(v) = non_empty("VOC_DIR") {
            self.voc_dir = Some(v);
        }
        if let Some(v) = non_empty("CUDA_GRAPH_EXT") {
            self.cuda_graph_ext = parse_bool("ZWAAN_CUDA_GRAPH_EXT", &v)?;
        }
        if let Some(v) = non_empty("DECODE_PROFILE") {
            self.decode_profile = v.parse::<u8>().map_err(|_| {
                ZwaanError::InvalidConfig(format!("invalid ZWAAN_DECODE_PROFILE: {v:?}"))
            })?;
        }
        if let Some(v) = non_empty("P3_UNREPACK_THREADS") {
            self.p3_unrepack_threads = Some(v.parse::<u32>().map_err(|_| {
                ZwaanError::InvalidConfig(format!("invalid ZWAAN_P3_UNREPACK_THREADS: {v:?}"))
            })?);
        }
        if let Some(v) = non_empty("P3_COALESCE") {
            self.p3_coalesce = Some(parse_bool("ZWAAN_P3_COALESCE", &v)?);
        }
        if let Some(v) = non_empty("DYNAMIC_K_POLICY") {
            self.dynamic_k_policy = Some(v);
        }
        if let Some(v) = non_empty("DEVICE_MODE") {
            self.device_mode = v.to_ascii_lowercase();
        }
        if let Some(v) = non_empty("GPU_DEVICE") {
            self.gpu_device = Some(v);
        }
        if let Some(v) = non_empty("LAZY_MODE") {
            self.lazy_mode = Some(v.to_ascii_lowercase());
        }
        if let Some(v) = non_empty("ADAPTIVE_MTP") {
            self.adaptive_mtp = parse_bool("ZWAAN_ADAPTIVE_MTP", &v)?;
        }
        if let Some(v) = non_empty("P3_CHUNK_MIB") {
            self.p3_chunk_mib = Some(v.parse::<u32>().map_err(|_| {
                ZwaanError::InvalidConfig(format!("invalid ZWAAN_P3_CHUNK_MIB: {v:?}"))
            })?);
        }
        if let Some(v) = non_empty("N_GPU_LAYERS") {
            self.n_gpu_layers = Some(v.parse::<i32>().map_err(|_| {
                ZwaanError::InvalidConfig(format!("invalid ZWAAN_N_GPU_LAYERS: {v:?}"))
            })?);
        }
        if let Some(v) = non_empty("VISION_ENABLED") {
            self.vision_enabled = parse_bool("ZWAAN_VISION_ENABLED", &v)?;
        }
        if let Some(v) = non_empty("TUNING_MODE") {
            self.tuning_mode = v.to_ascii_lowercase();
        }
        if let Some(v) = non_empty("QUALITY_MODE") {
            self.quality_mode = v.to_ascii_lowercase();
        }
        if let Some(v) = non_empty("CPU_AFFINITY") {
            self.cpu_affinity = Some(v);
        }
        if let Some(v) = non_empty("NUMA_POLICY") {
            self.numa_policy = Some(v.to_ascii_lowercase());
        }
        if let Some(v) = non_empty("CALIBRATION_STORE_PATH") {
            self.calibration_store_path = Some(v);
        }
        if let Some(v) = get("ZWAAN_INPROCESS_PAGED_KV")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            self.inprocess_paged_kv = parse_bool("ZWAAN_INPROCESS_PAGED_KV", &v)?;
        }
        if let Some(v) = get("ZWAAN_INPROCESS_PAGED_BLOCK_SIZE")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            self.inprocess_paged_block_size = Some(v.parse::<u32>().map_err(|_| {
                ZwaanError::InvalidConfig(format!(
                    "invalid ZWAAN_INPROCESS_PAGED_BLOCK_SIZE: {v:?}"
                ))
            })?);
        }
        if let Some(v) = get("ZWAAN_INPROCESS_MAX_ACTIVE_SEQS")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            self.inprocess_max_active_seqs = Some(v.parse::<usize>().map_err(|_| {
                ZwaanError::InvalidConfig(format!("invalid ZWAAN_INPROCESS_MAX_ACTIVE_SEQS: {v:?}"))
            })?);
        }
        if let Some(v) = get("ZWAAN_INPROCESS_MAX_BATCH_TOKENS")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            self.inprocess_max_batch_tokens = Some(v.parse::<usize>().map_err(|_| {
                ZwaanError::InvalidConfig(format!(
                    "invalid ZWAAN_INPROCESS_MAX_BATCH_TOKENS: {v:?}"
                ))
            })?);
        }
        if let Some(v) = get("ZWAAN_INPROCESS_PREFILL_CHUNK_SIZE")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            self.inprocess_prefill_chunk_size = Some(v.parse::<usize>().map_err(|_| {
                ZwaanError::InvalidConfig(format!(
                    "invalid ZWAAN_INPROCESS_PREFILL_CHUNK_SIZE: {v:?}"
                ))
            })?);
        }
        if let Some(v) = get("ZWAAN_INPROCESS_MIXED_BATCH")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            self.inprocess_mixed_batch = Some(parse_bool("ZWAAN_INPROCESS_MIXED_BATCH", &v)?);
        }
        self.validate()
    }

    /// Persist config atomically using a PID-scoped temporary file + `sync_all()` + rename.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        let mut to_save = self.clone();
        to_save.schema_version = CONFIG_SCHEMA_VERSION;
        to_save.validate()?;

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_name = format!(
            ".{}.tmp.{}",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("config.json"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let mut val = serde_json::to_value(&to_save)?;
        // Never materialize the absent legacy q4_0 default into config.json as an explicit opt-in.
        if !to_save.kv_cache_type_explicit
            && to_save
                .kv_cache_type
                .eq_ignore_ascii_case(DEFAULT_KV_CACHE_TYPE)
        {
            if let Some(obj) = val.as_object_mut() {
                obj.remove("kv_cache_type");
            }
        }
        let json = serde_json::to_string_pretty(&val)? + "\n";
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        if let Some(parent) = path.parent() {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
