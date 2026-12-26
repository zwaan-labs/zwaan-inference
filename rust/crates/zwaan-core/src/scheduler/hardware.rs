//! Hardware-aware execution snapshot & conservative scheduler default derivation (Z3.8).
//!
//! Reuses `zwaan_core::hw_discovery` and `zwaan_core::telemetry` directly.
//! Unavailable metrics (e.g., host DRAM bandwidth, H2D BW, power telemetry) are explicitly
//! represented as `None` — never fabricated.

use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::hw_discovery::{discover_hardware_profile, CpuIsaCapabilities, GpuBackendKind};
use crate::telemetry::collect_host_telemetry;

use super::types::SchedulerConfig;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareExecutionSnapshot {
    pub fingerprint: String,
    pub backend_name: String,
    pub cpu_model: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub numa_nodes: usize,
    pub cpu_isa: CpuIsaCapabilities,
    pub gpu_name: Option<String>,
    pub gpu_compute_capability: Option<String>,
    pub gpu_free_vram_bytes: Option<u64>,
    pub gpu_total_vram_bytes: Option<u64>,
    pub gpu_temperature_c: Option<u32>,
    pub gpu_power_watts: Option<f64>,
    pub pcie_link_max_bw_gbs: Option<f64>,
    pub host_memory_available_bytes: Option<u64>,
    pub host_memory_bandwidth_gbs: Option<f64>,
    pub h2d_transfer_bandwidth_gbs: Option<f64>,
    pub backend_supports_flash_attn: Option<bool>,
}

static CACHED_HW: OnceLock<Mutex<Option<HardwareExecutionSnapshot>>> = OnceLock::new();

/// Collect and cache dynamic hardware capabilities keyed by `HardwareProfile::fingerprint`.
/// Avoids running expensive probes before every request.
pub fn cached_hardware_snapshot(backend_name: &str, refresh: bool) -> HardwareExecutionSnapshot {
    let cell = CACHED_HW.get_or_init(|| Mutex::new(None));
    if !refresh {
        if let Ok(guard) = cell.lock() {
            if let Some(ref snap) = *guard {
                if snap.backend_name.eq_ignore_ascii_case(backend_name) {
                    return snap.clone();
                }
            }
        }
    }

    let profile = discover_hardware_profile(false);
    let tel = collect_host_telemetry(true);
    let primary_gpu = profile.primary_gpu();
    let gpu_metric = tel
        .gpu
        .select_gpu(primary_gpu.map(|g| g.bus_id.as_str()), None);
    let is_cpu_backend = backend_name.eq_ignore_ascii_case("cpu")
        || profile.primary_backend == GpuBackendKind::CpuOnly;

    let snap = HardwareExecutionSnapshot {
        fingerprint: profile.fingerprint.clone(),
        backend_name: backend_name.to_string(),
        cpu_model: profile.cpu.model_name.clone(),
        physical_cores: profile.cpu.physical_cores,
        logical_cores: profile.cpu.logical_cores,
        numa_nodes: profile.cpu.numa_nodes,
        cpu_isa: profile.cpu.isa.clone(),
        gpu_name: if is_cpu_backend {
            None
        } else {
            primary_gpu.map(|g| g.name.clone())
        },
        // Compute capability is not yet reported via `GpuProfile`; keep unavailable rather than guessing.
        gpu_compute_capability: None,
        gpu_free_vram_bytes: if is_cpu_backend {
            None
        } else {
            gpu_metric.map(|g| (g.free_mib.max(0.0) * 1_048_576.0) as u64)
        },
        gpu_total_vram_bytes: if is_cpu_backend {
            None
        } else {
            gpu_metric.map(|g| (g.total_mib.max(0.0) * 1_048_576.0) as u64)
        },
        gpu_temperature_c: if is_cpu_backend {
            None
        } else {
            gpu_metric.and_then(|g| g.temperature_c)
        },
        // Power draw / joules telemetry is not wired yet (NVML/RAPL future Z5 probe).
        gpu_power_watts: None,
        pcie_link_max_bw_gbs: if is_cpu_backend {
            None
        } else {
            gpu_metric.map(|g| g.pcie_max_bw_gbs).filter(|&bw| bw > 0.0)
        },
        host_memory_available_bytes: tel
            .ram
            .as_ref()
            .map(|r| (r.effective_available_mib().max(0.0) * 1_048_576.0) as u64),
        // Sustained L3-exceeding multi-thread DDR & H2D bandwidth calibration deferred to Z5.
        host_memory_bandwidth_gbs: None,
        h2d_transfer_bandwidth_gbs: None,
        backend_supports_flash_attn: None,
    };

    if let Ok(mut guard) = cell.lock() {
        *guard = Some(snap.clone());
    }
    snap
}

/// Derive safe, conservative scheduler defaults from discovered hardware without hardcoding
/// device names or indices.
pub fn conservative_defaults_for(
    backend_name: &str,
    n_ubatch: usize,
    n_seq_max: usize,
) -> SchedulerConfig {
    let eff_ubatch = n_ubatch.max(1);
    let is_cpu = backend_name.eq_ignore_ascii_case("cpu");
    let prefill_chunk = if is_cpu { 64 } else { 128 }.min(eff_ubatch);
    let max_active = if is_cpu { 2 } else { 4 }.min(n_seq_max.max(1));
    SchedulerConfig {
        max_active_seqs: max_active,
        max_batch_tokens: eff_ubatch.min(512),
        prefill_chunk_size: prefill_chunk,
        decode_priority: true,
        enable_mixed_batch: true,
        max_decode_consecutive_steps: 4,
        max_prefill_consecutive_steps: 2,
        max_queue_depth: 16,
        max_hol_skips: 2,
        output_buffer_capacity: 64,
        ..SchedulerConfig::default()
    }
}
