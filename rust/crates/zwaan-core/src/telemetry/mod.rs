//! Cross-vendor hardware discovery & telemetry:
//! - NVIDIA: sysfs D3cold guard -> dynamic `libnvidia-ml.so.1` -> `nvidia-smi` fallback
//! - AMD: D3cold-safe `amdgpu` sysfs (`mem_info_vram_*`, `gpu_busy_percent`, `hwmon`)
//! - Intel / Vulkan UMA: DRM sysfs + Vulkan ICD check + `/proc/meminfo` UMA budget
//! - Clean CPU-only fallback when no usable GPU backend exists.
//!
//! Zero-FFI rule applies to the inference backend boundary (`llama-server`). Dynamic loading of
//! `libnvidia-ml.so.1` via `libloading` is the documented telemetry-only native binding exception
//! and is NEVER invoked while discovered NVIDIA GPUs are in D3cold (`suspended`).

pub mod gpu;
pub mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

pub use gpu::{
    collect_gpu_telemetry_with_paths, collect_gpu_telemetry_with_pci, deduplicate_gpu_devices,
    discover_nvidia_pci_devices, GpuDeviceMetrics, GpuTelemetry, PciNvidiaDevice,
};
pub use linux::{
    parse_proc_io_read_bytes, parse_proc_stat_majflt, parse_psi_memory_text,
    read_cgroup_v2_memory_from, read_ram_metrics_from,
};

const DEFAULT_PCI_DEVICES_DIR: &str = "/sys/bus/pci/devices";

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct RamMetrics {
    pub total_mib: f64,
    pub available_mib: f64,
    pub used_mib: f64,
    pub total_gib: f64,
    pub used_gib: f64,
    #[serde(default)]
    pub swap_total_mib: f64,
    #[serde(default)]
    pub swap_free_mib: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cgroup_limit_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cgroup_available_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psi_some_avg10: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psi_full_avg10: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_is_estimated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_pressure_level: Option<String>,
    /// Darwin `kern.memorystatus_vm_pressure_level` numeric code (`1=normal, 2=warn, 4=critical`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memorystatus_pressure_level: Option<u32>,
    /// Windows `MEMORYSTATUSEX.ullTotalPageFile` (commit limit, distinct from Linux swap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_commit_total_mib: Option<f64>,
    /// Windows `MEMORYSTATUSEX.ullAvailPageFile` (available commit, distinct from Linux swap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub win_commit_avail_mib: Option<f64>,
    /// Linux process major page faults (`/proc/self/stat` field `majflt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub major_page_faults: Option<u64>,
    /// Linux process storage read bytes (`/proc/self/io` `read_bytes`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_read_bytes: Option<u64>,
}

impl RamMetrics {
    /// Effective available host RAM honoring both `/proc/meminfo` MemAvailable and cgroup v2 ceilings.
    pub fn effective_available_mib(&self) -> f64 {
        match self.cgroup_available_mib {
            Some(cg) if cg >= 0.0 => self.available_mib.min(cg),
            _ => self.available_mib,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CpuFeatures {
    pub logical_cores: usize,
    pub physical_cores_est: usize,
    pub avx2: bool,
    pub avx512f: bool,
    pub avx512vnni: bool,
    pub neon: bool,
    pub supports_repack_q4_0: bool,
    pub model_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HostTelemetry {
    pub gpu: GpuTelemetry,
    pub ram: Option<RamMetrics>,
    pub cpu: CpuFeatures,
}

pub(crate) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn read_ram_metrics() -> Option<RamMetrics> {
    #[cfg(windows)]
    {
        windows::read_ram_metrics_windows()
    }
    #[cfg(target_os = "macos")]
    {
        macos::read_ram_metrics_macos()
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        linux::read_ram_metrics_linux()
    }
}

pub fn read_available_ram_mib() -> Option<f64> {
    read_ram_metrics().map(|m| m.effective_available_mib())
}

pub fn detect_cpu_features() -> CpuFeatures {
    let topo = crate::hw_discovery::discover_cpu_topology();
    CpuFeatures {
        logical_cores: topo.logical_cores,
        physical_cores_est: topo.physical_cores.max(1),
        avx2: topo.isa.avx2,
        avx512f: topo.isa.avx512f,
        avx512vnni: topo.isa.avx512vnni,
        neon: topo.isa.neon,
        supports_repack_q4_0: topo.isa.supports_cpu_repack(),
        model_name: topo.model_name,
    }
}

pub fn collect_host_telemetry(allow_wake: bool) -> HostTelemetry {
    HostTelemetry {
        gpu: collect_gpu_telemetry_with_pci(
            std::path::Path::new(DEFAULT_PCI_DEVICES_DIR),
            allow_wake,
        ),
        ram: read_ram_metrics(),
        cpu: detect_cpu_features(),
    }
}
