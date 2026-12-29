//! Validation rules for `ZwaanConfig`.

use super::{
    is_loopback_host, validate_safe_path_str, ZwaanConfig, DEVICE_MODES, DYNAMIC_K_POLICIES,
    ENGINE_BACKENDS, ENGINE_MODES, LAZY_MODES, LLAMA_KV_CACHE_TYPES, NUMA_POLICIES, QUALITY_MODES,
    TUNING_MODES, VRAM_PROFILES,
};
use crate::error::{Result, ZwaanError};

impl ZwaanConfig {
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
}
