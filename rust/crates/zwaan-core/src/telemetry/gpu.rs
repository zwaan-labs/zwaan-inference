//! Cross-vendor GPU device metrics, deduplication, PCI discovery, and telemetry collection.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tracing::debug;

use super::round1;
use crate::hw_discovery::gpu::{discover_gpus_with_nvml_paths, GpuBackendKind, GpuProfile};
use crate::hw_discovery::providers::{
    normalize_pci_bus_id, query_nvidia_smi_fallback, NvmlDeviceInfo,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PciNvidiaDevice {
    pub bus_id: String,
    pub pci_class: String,
    pub runtime_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuDeviceMetrics {
    pub index: usize,
    pub bus_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
    pub name: String,
    #[serde(default)]
    pub backend: GpuBackendKind,
    #[serde(default)]
    pub supported_backends: Vec<GpuBackendKind>,
    #[serde(default)]
    pub is_unified_memory: bool,
    pub runtime_status: String,
    pub used_mib: f64,
    pub free_mib: f64,
    pub total_mib: f64,
    pub utilization_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<u32>,
    #[serde(default)]
    pub pcie_max_bw_gbs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuTelemetry {
    pub available: bool,
    pub all_suspended: bool,
    pub source: String,
    pub gpus: Vec<GpuDeviceMetrics>,
    pub used_mib: f64,
    pub free_mib: f64,
    pub total_mib: f64,
    pub utilization_pct: f64,
    pub gpu_name: String,
}

impl GpuTelemetry {
    pub fn cpu_only() -> Self {
        Self {
            available: false,
            all_suspended: false,
            source: "cpu-only".into(),
            gpus: Vec::new(),
            used_mib: 0.0,
            free_mib: 0.0,
            total_mib: 0.0,
            utilization_pct: 0.0,
            gpu_name: "CPU".into(),
        }
    }

    pub fn simulated(free_mib: f64, backend: GpuBackendKind, is_unified_memory: bool) -> Self {
        if free_mib <= 0.0 || backend == GpuBackendKind::CpuOnly {
            return Self::cpu_only();
        }
        let dev = GpuDeviceMetrics {
            index: 0,
            bus_id: "0000:00:00.0".into(),
            uuid: None,
            name: format!("Simulated {} GPU", backend.display_label()),
            backend,
            supported_backends: vec![backend],
            is_unified_memory,
            runtime_status: "active".into(),
            used_mib: 0.0,
            free_mib: round1(free_mib),
            total_mib: round1(free_mib),
            utilization_pct: 0.0,
            temperature_c: None,
            pcie_max_bw_gbs: 0.0,
        };
        Self {
            available: true,
            all_suspended: false,
            source: "simulated".into(),
            used_mib: 0.0,
            free_mib: dev.free_mib,
            total_mib: dev.total_mib,
            utilization_pct: 0.0,
            gpu_name: dev.name.clone(),
            gpus: vec![dev],
        }
    }

    pub fn suspended(pci_devs: &[PciNvidiaDevice]) -> Self {
        let gpus = pci_devs
            .iter()
            .enumerate()
            .map(|(idx, d)| GpuDeviceMetrics {
                index: idx,
                bus_id: normalize_pci_bus_id(&d.bus_id),
                uuid: None,
                name: format!("NVIDIA GPU ({}) [D3cold]", d.bus_id),
                backend: GpuBackendKind::Cuda,
                supported_backends: Vec::new(),
                is_unified_memory: false,
                runtime_status: d.runtime_status.clone(),
                used_mib: 0.0,
                free_mib: 0.0,
                total_mib: 0.0,
                utilization_pct: 0.0,
                temperature_c: None,
                pcie_max_bw_gbs: 0.0,
            })
            .collect();
        Self {
            available: false,
            all_suspended: true,
            source: "sysfs-d3cold".into(),
            gpus,
            used_mib: 0.0,
            free_mib: 0.0,
            total_mib: 0.0,
            utilization_pct: 0.0,
            gpu_name: "GPU (uyku)".into(),
        }
    }

    pub fn primary_backend(&self) -> GpuBackendKind {
        if let Some(primary) = self.select_gpu(None, None) {
            return primary.backend;
        }
        if !self.available {
            return GpuBackendKind::CpuOnly;
        }
        match self.source.as_str() {
            "amdgpu-sysfs" => GpuBackendKind::Rocm,
            "vulkan-uma" | "vulkan" => GpuBackendKind::Vulkan,
            _ => GpuBackendKind::Cuda,
        }
    }

    pub fn is_unified_memory(&self) -> bool {
        !self.gpus.is_empty() && self.gpus.iter().all(|g| g.is_unified_memory)
    }

    pub fn gpu_for_backend(&self, kind: GpuBackendKind) -> Option<&GpuDeviceMetrics> {
        self.gpus
            .iter()
            .filter(|g| {
                g.total_mib > 0.0 && (g.backend == kind || g.supported_backends.contains(&kind))
            })
            .max_by(|a, b| {
                (!a.is_unified_memory)
                    .cmp(&(!b.is_unified_memory))
                    .then_with(|| a.free_mib.total_cmp(&b.free_mib))
            })
    }

    /// Select a physical GPU by hardware identity (UUID or canonical PCI bus ID) first,
    /// then by backend capability and free VRAM — never by fixed index 0.
    pub fn select_gpu(
        &self,
        identity_hint: Option<&str>,
        backend: Option<GpuBackendKind>,
    ) -> Option<&GpuDeviceMetrics> {
        if let Some(raw) = identity_hint.map(str::trim).filter(|s| !s.is_empty()) {
            let norm_bus = normalize_pci_bus_id(raw);
            if let Some(found) = self.gpus.iter().find(|g| {
                g.uuid
                    .as_deref()
                    .is_some_and(|u| u.eq_ignore_ascii_case(raw))
                    || normalize_pci_bus_id(&g.bus_id) == norm_bus
            }) {
                return Some(found);
            }
        }
        if let Some(kind) = backend {
            return self.gpu_for_backend(kind);
        }
        self.gpus
            .iter()
            .filter(|g| g.total_mib > 0.0 && g.backend != GpuBackendKind::CpuOnly)
            .max_by(|a, b| {
                (!a.is_unified_memory)
                    .cmp(&(!b.is_unified_memory))
                    .then_with(|| b.backend.cmp(&a.backend))
                    .then_with(|| a.free_mib.total_cmp(&b.free_mib))
            })
    }
}

/// Deduplicate multi-backend views of the same physical GPU (matched by hardware UUID or canonical
/// PCI bus ID) so VRAM is never double-budgeted across CUDA/ROCm/Vulkan aliases.
pub fn deduplicate_gpu_devices(devices: Vec<GpuDeviceMetrics>) -> Vec<GpuDeviceMetrics> {
    let mut out: Vec<GpuDeviceMetrics> = Vec::with_capacity(devices.len());
    for mut dev in devices {
        dev.bus_id = normalize_pci_bus_id(&dev.bus_id);
        let existing = out.iter_mut().find(|prev| {
            let uuid_match = match (&prev.uuid, &dev.uuid) {
                (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() => a.eq_ignore_ascii_case(b),
                _ => false,
            };
            let bus_match = !prev.bus_id.is_empty()
                && !dev.bus_id.is_empty()
                && prev.bus_id != "unknown"
                && prev.bus_id == dev.bus_id;
            uuid_match || bus_match
        });
        if let Some(prev) = existing {
            for b in dev.supported_backends {
                if !prev.supported_backends.contains(&b) {
                    prev.supported_backends.push(b);
                }
            }
            if dev.backend != GpuBackendKind::CpuOnly
                && !prev.supported_backends.contains(&dev.backend)
            {
                prev.supported_backends.push(dev.backend);
            }
            // Prefer the richer backend (Cuda < Rocm < Vulkan in enum order) and live VRAM numbers.
            if dev.backend < prev.backend && dev.total_mib > 0.0 {
                prev.backend = dev.backend;
            }
            if prev.uuid.is_none() {
                prev.uuid = dev.uuid;
            }
            if dev.total_mib > prev.total_mib {
                prev.total_mib = dev.total_mib;
                prev.free_mib = dev.free_mib;
                prev.used_mib = dev.used_mib;
            }
            if dev.pcie_max_bw_gbs > prev.pcie_max_bw_gbs {
                prev.pcie_max_bw_gbs = dev.pcie_max_bw_gbs;
            }
            prev.is_unified_memory = prev.is_unified_memory && dev.is_unified_memory;
        } else {
            out.push(dev);
        }
    }
    for (idx, g) in out.iter_mut().enumerate() {
        g.index = idx;
    }
    out
}

/// Scan Linux PCI sysfs for all NVIDIA display/3D accelerators (`vendor == 0x10de`).
pub fn discover_nvidia_pci_devices(pci_root: &Path) -> Vec<PciNvidiaDevice> {
    let Ok(entries) = fs::read_dir(pci_root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    dirs.sort();

    let mut out = Vec::new();
    for dev in dirs {
        let Ok(vendor) = fs::read_to_string(dev.join("vendor")) else {
            continue;
        };
        if !vendor.trim().eq_ignore_ascii_case("0x10de") {
            continue;
        }
        let Ok(pci_class) = fs::read_to_string(dev.join("class")) else {
            continue;
        };
        let cls = pci_class.trim().to_ascii_lowercase();
        if !crate::hw_discovery::providers::is_gpu_pci_class(&cls) {
            continue;
        }
        let status = fs::read_to_string(dev.join("power/runtime_status"))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".into());
        let bus_id = dev
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        out.push(PciNvidiaDevice {
            bus_id,
            pci_class: cls,
            runtime_status: status,
        });
    }
    out
}

fn metrics_from_nvml(idx: usize, d: &NvmlDeviceInfo) -> GpuDeviceMetrics {
    GpuDeviceMetrics {
        index: idx,
        bus_id: normalize_pci_bus_id(&d.bus_id),
        uuid: d.uuid.clone(),
        name: d.name.clone(),
        backend: GpuBackendKind::Cuda,
        supported_backends: vec![GpuBackendKind::Cuda],
        is_unified_memory: false,
        runtime_status: "active".into(),
        used_mib: d.used_mib,
        free_mib: d.free_mib,
        total_mib: d.total_mib,
        utilization_pct: d.utilization_pct,
        temperature_c: d.temperature_c,
        pcie_max_bw_gbs: d.pcie_max_bw_gbs,
    }
}

fn metrics_from_profile(
    idx: usize,
    g: &GpuProfile,
    util_override: Option<f64>,
) -> GpuDeviceMetrics {
    let util = util_override.unwrap_or_else(|| {
        if g.total_vram_mib > 0.0 {
            round1((g.used_vram_mib / g.total_vram_mib) * 100.0)
        } else {
            0.0
        }
    });
    GpuDeviceMetrics {
        index: idx,
        bus_id: normalize_pci_bus_id(&g.bus_id),
        uuid: g.uuid.clone(),
        name: g.name.clone(),
        backend: g.backend,
        supported_backends: g.supported_backends.clone(),
        is_unified_memory: g.is_unified_memory,
        runtime_status: g.runtime_status.clone(),
        used_mib: g.used_vram_mib,
        free_mib: g.free_vram_mib,
        total_mib: g.total_vram_mib,
        utilization_pct: util,
        temperature_c: g.temperature_c,
        pcie_max_bw_gbs: g.pcie_max_bw_gbs,
    }
}

fn summarize_gpu_devices(
    source: &str,
    mut active: Vec<GpuDeviceMetrics>,
    pci_devs: &[PciNvidiaDevice],
) -> GpuTelemetry {
    for d in pci_devs {
        let canon_bus = normalize_pci_bus_id(&d.bus_id);
        if d.runtime_status != "active"
            && !active
                .iter()
                .any(|g| normalize_pci_bus_id(&g.bus_id) == canon_bus)
        {
            let idx = active.len();
            active.push(GpuDeviceMetrics {
                index: idx,
                bus_id: canon_bus,
                uuid: None,
                name: format!("NVIDIA GPU ({}) [D3cold]", d.bus_id),
                backend: GpuBackendKind::Cuda,
                supported_backends: Vec::new(),
                is_unified_memory: false,
                runtime_status: d.runtime_status.clone(),
                used_mib: 0.0,
                free_mib: 0.0,
                total_mib: 0.0,
                utilization_pct: 0.0,
                temperature_c: None,
                pcie_max_bw_gbs: 0.0,
            });
        }
    }
    let active = deduplicate_gpu_devices(active);
    let primary = active
        .iter()
        .filter(|g| g.total_mib > 0.0 && g.backend != GpuBackendKind::CpuOnly)
        .max_by(|a, b| {
            (!a.is_unified_memory)
                .cmp(&(!b.is_unified_memory))
                .then_with(|| b.backend.cmp(&a.backend))
                .then_with(|| a.free_mib.total_cmp(&b.free_mib))
        })
        .or_else(|| active.first());
    GpuTelemetry {
        available: primary.map(|p| p.total_mib > 0.0).unwrap_or(false),
        all_suspended: false,
        source: source.into(),
        used_mib: primary.map(|p| p.used_mib).unwrap_or(0.0),
        free_mib: primary.map(|p| p.free_mib).unwrap_or(0.0),
        total_mib: primary.map(|p| p.total_mib).unwrap_or(0.0),
        utilization_pct: primary.map(|p| p.utilization_pct).unwrap_or(0.0),
        gpu_name: primary
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "CPU".into()),
        gpus: active,
    }
}

/// Collect cross-vendor GPU telemetry with explicit host path injection (testable without waking hardware).
#[allow(clippy::too_many_arguments)]
pub fn collect_gpu_telemetry_with_paths(
    pci_root: &Path,
    meminfo_path: &Path,
    vulkan_icd_dirs: &[&Path],
    rocm_version_file: &Path,
    amdgpu_mod_ver: &Path,
    kfd_dev_path: &Path,
    allow_wake: bool,
) -> GpuTelemetry {
    let nv_pci_devs = discover_nvidia_pci_devices(pci_root);
    let (profiles, nvml_map) = discover_gpus_with_nvml_paths(
        pci_root,
        meminfo_path,
        vulkan_icd_dirs,
        rocm_version_file,
        amdgpu_mod_ver,
        kfd_dev_path,
        allow_wake,
    );

    let usable_profiles: Vec<&GpuProfile> = profiles.iter().filter(|g| g.usable).collect();

    if !usable_profiles.is_empty() {
        // Reuse the NVML map collected by `discover_gpus_with_nvml_paths` (zero duplicate NVML poll).
        let mut devices: Vec<GpuDeviceMetrics> = Vec::with_capacity(profiles.len());
        for g in &usable_profiles {
            let idx = devices.len();
            if g.cuda_usable {
                if let Some(nv) = nvml_map.get(&normalize_pci_bus_id(&g.bus_id)) {
                    let mut m = metrics_from_nvml(idx, nv);
                    m.supported_backends = g.supported_backends.clone();
                    if g.pcie_max_bw_gbs > 0.0 {
                        m.pcie_max_bw_gbs = g.pcie_max_bw_gbs;
                    }
                    devices.push(m);
                    continue;
                }
            }
            let amd_busy = if g.vendor_id == "0x1002" {
                fs::read_to_string(pci_root.join(&g.bus_id).join("gpu_busy_percent"))
                    .ok()
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .map(round1)
            } else {
                None
            };
            devices.push(metrics_from_profile(idx, g, amd_busy));
        }

        let primary = usable_profiles[0];
        let source = if primary.cuda_usable {
            "nvml"
        } else if primary.vendor_id == "0x1002" {
            "amdgpu-sysfs"
        } else if primary.is_unified_memory {
            "vulkan-uma"
        } else {
            "vulkan"
        };
        return summarize_gpu_devices(source, devices, &nv_pci_devs);
    }

    // No usable profile from NVML/amdgpu/Vulkan ICD. Check NVIDIA D3cold or nvidia-smi fallback.
    if !nv_pci_devs.is_empty() {
        let any_suspended = nv_pci_devs.iter().any(|d| d.runtime_status == "suspended");
        let queryable = nv_pci_devs
            .iter()
            .any(|d| d.runtime_status == "active" || allow_wake);
        if !queryable {
            debug!(
                "all discovered NVIDIA GPUs are suspended (D3cold); skipping NVML and nvidia-smi"
            );
            return GpuTelemetry::suspended(&nv_pci_devs);
        }
        if !any_suspended || allow_wake {
            if let Some(smi_devs) = query_nvidia_smi_fallback() {
                let metrics: Vec<GpuDeviceMetrics> = smi_devs
                    .iter()
                    .enumerate()
                    .map(|(i, d)| {
                        let mut m = metrics_from_nvml(i, d);
                        let bus = normalize_pci_bus_id(&d.bus_id);
                        if let Some(p) = profiles
                            .iter()
                            .find(|g| normalize_pci_bus_id(&g.bus_id) == bus)
                        {
                            if p.pcie_max_bw_gbs > 0.0 {
                                m.pcie_max_bw_gbs = p.pcie_max_bw_gbs;
                            }
                        }
                        m
                    })
                    .collect();
                return summarize_gpu_devices("nvidia-smi", metrics, &nv_pci_devs);
            }
        }
        return GpuTelemetry::cpu_only();
    }

    if pci_root.is_dir() {
        return GpuTelemetry::cpu_only();
    }

    // Non-sysfs fallback (e.g. containerized cloud GPU without /sys/bus/pci/devices).
    // Preserve strict D3cold no-wake gating on Unix; on Windows, /sys/bus/pci/devices never
    // exists, so align telemetry with hw_discovery's nvidia-smi discovery.
    if allow_wake || cfg!(windows) {
        if let Some(smi_devs) = query_nvidia_smi_fallback() {
            let metrics: Vec<GpuDeviceMetrics> = smi_devs
                .iter()
                .enumerate()
                .map(|(i, d)| metrics_from_nvml(i, d))
                .collect();
            return summarize_gpu_devices("nvidia-smi", metrics, &[]);
        }
    }
    GpuTelemetry::cpu_only()
}

/// Collect GPU telemetry from a custom PCI sysfs root (testable without waking hardware).
pub fn collect_gpu_telemetry_with_pci(pci_root: &Path, allow_wake: bool) -> GpuTelemetry {
    collect_gpu_telemetry_with_paths(
        pci_root,
        Path::new("/proc/meminfo"),
        &[
            Path::new("/usr/share/vulkan/icd.d"),
            Path::new("/etc/vulkan/icd.d"),
        ],
        Path::new("/opt/rocm/.info/version"),
        Path::new("/sys/module/amdgpu/version"),
        Path::new("/dev/kfd"),
        allow_wake,
    )
}

#[cfg(test)]
mod optimus_tests {
    use super::*;

    #[test]
    fn hybrid_igpu_first_picks_discrete_cuda_gpu() {
        let igpu = GpuDeviceMetrics {
            index: 0,
            bus_id: "0000:00:02.0".into(),
            uuid: None,
            name: "iGPU".into(),
            backend: GpuBackendKind::Vulkan,
            supported_backends: vec![GpuBackendKind::Vulkan],
            is_unified_memory: true,
            runtime_status: "active".into(),
            used_mib: 0.0,
            free_mib: 8192.0,
            total_mib: 16_384.0,
            utilization_pct: 0.0,
            temperature_c: None,
            pcie_max_bw_gbs: 0.0,
        };
        let dgpu = GpuDeviceMetrics {
            index: 1,
            bus_id: "0000:01:00.0".into(),
            uuid: Some("GPU-1".into()),
            name: "dGPU".into(),
            backend: GpuBackendKind::Cuda,
            supported_backends: vec![GpuBackendKind::Cuda],
            is_unified_memory: false,
            runtime_status: "active".into(),
            used_mib: 100.0,
            free_mib: 3900.0,
            total_mib: 4000.0,
            utilization_pct: 2.5,
            temperature_c: Some(45),
            pcie_max_bw_gbs: 3.1,
        };
        let tel = summarize_gpu_devices("hybrid", vec![igpu, dgpu], &[]);
        assert_eq!(tel.primary_backend(), GpuBackendKind::Cuda);
        assert!(!tel.is_unified_memory());
        assert_eq!(tel.free_mib, 3900.0);
        assert_eq!(tel.gpu_name, "dGPU");
    }
}
