//! Fingerprint-keyed P3 adaptive prefill crossover calibration profiles.
//!
//! Thresholds are NEVER hardcoded as universal machine-specific constants in source code.
//! Instead, measured K2/K4/K8 crossover thresholds are stored in a versioned JSON profile store
//! (`~/.config/zwaan/p3_profiles.json`, legacy read-only `~/.argus_runtime/p3_profiles.json`, or `ZWAAN_P3_PROFILES_PATH`) keyed by:
//!   - model fingerprint (`architecture`, layers, experts, default K, exact file size)
//!   - quantization fingerprint (sorted MoE tensor GGML type IDs + repack eligibility)
//!   - hardware fingerprint (GPU model, VRAM GiB bucket, CPU model, SIMD ISA tag)
//!   - load mode (`repack`, `mmap`, or `none`)
//!
//! When no exact fingerprint match exists, `resolve_p3_min_tokens_by_k` returns `None` and
//! the reference backend falls back to its separate hardware-agnostic `CPU_REPACK` vs `mmap` policies.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::runtime_dir;
use crate::error::Result;
use crate::gguf::GgufLayout;
use crate::telemetry::HostTelemetry;

pub const P3_PROFILES_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct P3Fingerprint {
    pub model_fingerprint: String,
    pub quant_fingerprint: String,
    pub hw_fingerprint: String,
    pub load_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct P3CalibrationProfile {
    pub fingerprint: P3Fingerprint,
    /// Map of active `moe_top_k` (e.g. `2`, `4`, `8`) -> calibrated `min_tokens` crossover.
    pub min_tokens_by_k: BTreeMap<u32, u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct P3ProfileStore {
    pub schema_version: u32,
    #[serde(default)]
    pub profiles: Vec<P3CalibrationProfile>,
}

impl Default for P3ProfileStore {
    fn default() -> Self {
        Self {
            schema_version: P3_PROFILES_SCHEMA_VERSION,
            profiles: Vec::new(),
        }
    }
}

pub fn default_p3_profiles_path() -> PathBuf {
    if let Ok(p) = std::env::var("ZWAAN_P3_PROFILES_PATH") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    runtime_dir().join("p3_profiles.json")
}

pub fn ggml_type_name(id: u32) -> String {
    match crate::capabilities::ggml_type_name(id) {
        "OTHER" => format!("T{id}"),
        known => known.to_string(),
    }
}

pub fn normalize_load_mode(
    load_mode: Option<&str>,
    no_host: bool,
    repack_supported: bool,
) -> String {
    let lm = load_mode
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("mmap")
        .to_ascii_lowercase();
    if lm == "none" && (no_host || repack_supported) {
        "repack".into()
    } else if lm == "mmap" {
        "mmap".into()
    } else {
        lm
    }
}

pub fn build_p3_fingerprint(
    layout: &GgufLayout,
    file_size_bytes: u64,
    host: &HostTelemetry,
    load_mode: Option<&str>,
    no_host: bool,
) -> P3Fingerprint {
    let model_fingerprint = format!(
        "{}|L{}|E{}|K{}|{}",
        layout.architecture.to_ascii_lowercase(),
        layout.block_count,
        layout.expert_count,
        layout.expert_used_count,
        file_size_bytes
    );

    let mut types = layout.moe_weight_types.clone();
    types.sort_unstable();
    types.dedup();
    let quant_names: Vec<String> = types.into_iter().map(ggml_type_name).collect();
    let is_neon_only = host.cpu.neon && !host.cpu.avx2 && !host.cpu.avx512f;
    let repack_ok = layout.moe_repack_supported(is_neon_only);
    let quant_fingerprint = format!(
        "{}|repack={}",
        if quant_names.is_empty() {
            "none".into()
        } else {
            quant_names.join("+")
        },
        if repack_ok { 1 } else { 0 }
    );

    let vram_gib = (host.gpu.total_mib / 1024.0).round() as u64;
    let isa = if host.cpu.avx512vnni {
        "avx512vnni"
    } else if host.cpu.avx512f {
        "avx512f"
    } else if host.cpu.avx2 {
        "avx2"
    } else if host.cpu.neon {
        "neon"
    } else {
        "scalar"
    };
    let gpu_norm = host.gpu.gpu_name.trim().to_ascii_lowercase();
    let cpu_norm = host.cpu.model_name.trim().to_ascii_lowercase();
    let hw_fingerprint = format!("{gpu_norm}|{vram_gib}g|{cpu_norm}|{isa}");

    let mode_tag = normalize_load_mode(load_mode, no_host, repack_ok);

    P3Fingerprint {
        model_fingerprint,
        quant_fingerprint,
        hw_fingerprint,
        load_mode: mode_tag,
    }
}

pub fn format_min_tokens_by_k_env(curve: &BTreeMap<u32, u32>) -> Option<String> {
    if curve.is_empty() {
        return None;
    }
    let parts: Vec<String> = curve
        .iter()
        .filter(|(&k, &v)| k > 0 && v > 0)
        .map(|(k, v)| format!("{k}:{v}"))
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(","))
    }
}

impl P3ProfileStore {
    pub fn load_optional(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(store) if store.schema_version == P3_PROFILES_SCHEMA_VERSION => store,
            _ => Self::default(),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, body)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn lookup(&self, fp: &P3Fingerprint) -> Option<&P3CalibrationProfile> {
        self.profiles
            .iter()
            .find(|p| &p.fingerprint == fp && !p.min_tokens_by_k.is_empty())
    }

    pub fn upsert(&mut self, profile: P3CalibrationProfile) {
        if let Some(existing) = self
            .profiles
            .iter_mut()
            .find(|p| p.fingerprint == profile.fingerprint)
        {
            *existing = profile;
        } else {
            self.profiles.push(profile);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::{CpuFeatures, GpuTelemetry, RamMetrics};

    fn sample_layout(arch: &str, types: Vec<u32>) -> GgufLayout {
        GgufLayout {
            architecture: arch.into(),
            is_lora: false,
            block_count: 30,
            has_mtp: false,
            has_output_weight: true,
            moe_q4_0: types == vec![2],
            moe_weight_types: types,
            moe_repack_bytes_ratio: 1.0,
            moe_total_mib: 12251.0,
            non_moe_mib: 1500.0,
            gpu_non_moe_mib: 1500.0,
            ple_mib: 0.0,
            mtp_non_moe_mib: 0.0,
            mtp_moe_mib: 0.0,
            shard_count: 1,
            moe_layers_mib: vec![408.4; 30],
            p3_arena_mib: 408.4,
            kv_elems_per_token: 4096,
            swa_kv_elems_fixed: 0,
            sliding_window: 1024,
            loop_start: -1,
            loop_end: -1,
            loop_count: 1,
            layer_exec_weights: vec![1; 30],
            expert_count: 128,
            expert_used_count: 8,
            general_name: None,
            general_basename: None,
            base_model_name: None,
            base_model_repo_url: None,
            tensor_shapes: None,
            capabilities: Default::default(),
        }
    }

    fn sample_host(gpu_name: &str, vram_mib: f64) -> HostTelemetry {
        HostTelemetry {
            gpu: GpuTelemetry {
                available: true,
                all_suspended: false,
                source: "nvml".into(),
                gpus: vec![],
                used_mib: 100.0,
                free_mib: vram_mib - 100.0,
                total_mib: vram_mib,
                utilization_pct: 0.0,
                gpu_name: gpu_name.into(),
            },
            ram: Some(RamMetrics {
                total_mib: 32768.0,
                available_mib: 24000.0,
                used_mib: 8768.0,
                total_gib: 32.0,
                used_gib: 8.5,
                ..Default::default()
            }),
            cpu: CpuFeatures {
                logical_cores: 8,
                physical_cores_est: 4,
                avx2: true,
                avx512f: true,
                avx512vnni: true,
                neon: false,
                supports_repack_q4_0: true,
                model_name: "Intel i5-11300H".into(),
            },
        }
    }

    #[test]
    fn fingerprint_separates_load_mode_quant_and_hw() {
        let l1 = sample_layout("gemma4", vec![2]);
        let l2 = sample_layout("gemma4", vec![12, 13]);
        let h1 = sample_host("NVIDIA GeForce RTX 3050 Ti Laptop GPU", 4096.0);
        let h2 = sample_host("NVIDIA L40S", 49152.0);

        let fp_repack = build_p3_fingerprint(&l1, 14423538808, &h1, Some("none"), true);
        let fp_mmap = build_p3_fingerprint(&l1, 14423538808, &h1, Some("mmap"), false);
        let fp_quant = build_p3_fingerprint(&l2, 14423538808, &h1, Some("none"), true);
        let fp_hw = build_p3_fingerprint(&l1, 14423538808, &h2, Some("none"), true);

        assert_ne!(fp_repack, fp_mmap);
        assert_ne!(fp_repack, fp_quant);
        assert_ne!(fp_repack, fp_hw);
        assert_eq!(fp_repack.load_mode, "repack");
        assert_eq!(fp_mmap.load_mode, "mmap");
    }

    #[test]
    fn store_roundtrip_lookup_and_safe_fallback_on_miss() {
        let dir = std::env::temp_dir().join(format!("argus_p3_prof_{}", std::process::id()));
        let path = dir.join("p3_profiles.json");
        let _ = fs::remove_dir_all(&dir);

        let l = sample_layout("gemma4", vec![2]);
        let h = sample_host("NVIDIA GeForce RTX 3050 Ti Laptop GPU", 4096.0);
        let fp = build_p3_fingerprint(&l, 14423538808, &h, Some("none"), true);
        let fp_other = build_p3_fingerprint(&l, 14423538808, &h, Some("mmap"), false);

        let mut store = P3ProfileStore::default();
        store.upsert(P3CalibrationProfile {
            fingerprint: fp.clone(),
            min_tokens_by_k: BTreeMap::from([(2, 900), (4, 768), (8, 640)]),
            measured_at: Some("2026-12-03".into()),
            notes: Some("test".into()),
        });
        store.save(&path).expect("save store");

        let loaded = P3ProfileStore::load_optional(&path);
        let found = loaded.lookup(&fp).expect("exact match");
        assert_eq!(
            format_min_tokens_by_k_env(&found.min_tokens_by_k).as_deref(),
            Some("2:900,4:768,8:640")
        );
        assert!(loaded.lookup(&fp_other).is_none());

        // Missing or corrupt file yields empty store safely.
        assert!(P3ProfileStore::load_optional(&dir.join("missing.json"))
            .profiles
            .is_empty());
        fs::write(&path, "{not valid json").unwrap();
        assert!(P3ProfileStore::load_optional(&path).profiles.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
