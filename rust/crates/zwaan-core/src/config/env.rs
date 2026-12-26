//! Environment variable override parsing for `ZwaanConfig`.

use super::{parse_num_ctx, ZwaanConfig};
use crate::error::{Result, ZwaanError};

impl ZwaanConfig {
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
            get(&zwaan_key)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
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
        if let Some(v) = non_empty("INPROCESS_PAGED_KV") {
            self.inprocess_paged_kv = parse_bool("ZWAAN_INPROCESS_PAGED_KV", &v)?;
        }
        if let Some(v) = non_empty("INPROCESS_PAGED_BLOCK_SIZE") {
            self.inprocess_paged_block_size = Some(v.parse::<u32>().map_err(|_| {
                ZwaanError::InvalidConfig(format!(
                    "invalid ZWAAN_INPROCESS_PAGED_BLOCK_SIZE: {v:?}"
                ))
            })?);
        }
        if let Some(v) = non_empty("INPROCESS_MAX_ACTIVE_SEQS") {
            self.inprocess_max_active_seqs = Some(v.parse::<usize>().map_err(|_| {
                ZwaanError::InvalidConfig(format!("invalid ZWAAN_INPROCESS_MAX_ACTIVE_SEQS: {v:?}"))
            })?);
        }
        if let Some(v) = non_empty("INPROCESS_MAX_BATCH_TOKENS") {
            self.inprocess_max_batch_tokens = Some(v.parse::<usize>().map_err(|_| {
                ZwaanError::InvalidConfig(format!(
                    "invalid ZWAAN_INPROCESS_MAX_BATCH_TOKENS: {v:?}"
                ))
            })?);
        }
        if let Some(v) = non_empty("INPROCESS_PREFILL_CHUNK_SIZE") {
            self.inprocess_prefill_chunk_size = Some(v.parse::<usize>().map_err(|_| {
                ZwaanError::InvalidConfig(format!(
                    "invalid ZWAAN_INPROCESS_PREFILL_CHUNK_SIZE: {v:?}"
                ))
            })?);
        }
        if let Some(v) = non_empty("INPROCESS_MIXED_BATCH") {
            self.inprocess_mixed_batch = Some(parse_bool("ZWAAN_INPROCESS_MIXED_BATCH", &v)?);
        }
        self.validate()
    }
}
