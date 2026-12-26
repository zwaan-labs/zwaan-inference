use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Result, ZwaanError};

mod env;
mod validate;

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
    "native".into()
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
    /// Explicit host RAM reserve in GiB (enforced by admission and closed-loop control).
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
    /// Opt-in closed-loop Adaptive MTP draft-length controller (reference backend only, default OFF).
    pub adaptive_mtp: bool,
    /// Optional P3 H2D chunk size override in MiB (`1..=16`, reference backend only).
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
    /// Execution engine transport (`inprocess` = direct native C ABI [default], `subprocess` = explicit legacy `llama-server`).
    pub engine_mode: String,
    /// Inference engine implementation (`native` = zero-`libllama` `libzwaan_native_engine` [default], `reference` = explicit legacy adapter).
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
            engine_mode: "inprocess".into(),
            engine_backend: "native".into(),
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
    if let Some(explicit) = get("ZWAAN_RUNTIME_DIR") {
        if !explicit.trim().is_empty() {
            return PathBuf::from(explicit);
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

    /// Convert explicit `ram_reserve` (GiB) to MiB for admission planning.
    pub fn ram_reserve_mib(&self) -> Option<f64> {
        self.ram_reserve.map(|g| f64::from(g) * 1024.0)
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
#[path = "../config_tests.rs"]
mod tests;
