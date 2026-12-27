//! Multi-vendor PCIe, NVML, AMD sysfs/ROCm, and Intel/Vulkan iGPU/dGPU discovery
//! with strict D3cold protection.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::providers::{
    detect_vulkan_icds_from, estimate_uma_vram_from_meminfo, is_gpu_pci_class,
    normalize_pci_bus_id, query_nvml_by_bus_ids, read_amd_sysfs_info, read_pci_hwmon_metrics,
    NvmlDeviceInfo,
};

fn classify_integrated_gpu(
    dev_dir: &Path,
    bus_id: &str,
    vendor_id: &str,
    dedicated_vram_mib: f64,
    max_speed_gts: f64,
    max_width: u32,
) -> bool {
    // 1. Explicit discrete PCIe link + dedicated VRAM overrides bus numbering (e.g. VM passthrough on bus 00).
    if max_speed_gts > 0.0
        && max_width >= 4
        && ((vendor_id == "0x1002" && dedicated_vram_mib >= 4096.0)
            || (vendor_id == "0x8086" && max_width >= 8))
    {
        return false;
    }
    // 2. AMD APUs often live off bus 00 (e.g. 0000:c4:00.0) and expose GTT with small/absent VRAM carve-out.
    if vendor_id == "0x1002" && dedicated_vram_mib <= 512.0 {
        let gtt_bytes = fs::read_to_string(dev_dir.join("mem_info_gtt_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        if gtt_bytes > 0 {
            return true;
        }
    }
    // 3. Fallback: root-complex bus 00 across any PCI domain (0000:00:, 0001:00:, etc.).
    // Do not treat missing max_link_speed alone as integrated because containers/VMs hide link sysfs.
    normalize_pci_bus_id(bus_id).split(':').nth(1) == Some("00")
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackendKind {
    Cuda,
    Rocm,
    Vulkan,
    Metal,
    Sycl,
    #[default]
    CpuOnly,
    Unknown,
}

impl GpuBackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuBackendKind::Cuda => "cuda",
            GpuBackendKind::Rocm => "rocm",
            GpuBackendKind::Vulkan => "vulkan",
            GpuBackendKind::Metal => "metal",
            GpuBackendKind::Sycl => "sycl",
            GpuBackendKind::CpuOnly => "cpu",
            GpuBackendKind::Unknown => "unknown",
        }
    }

    pub fn display_label(&self) -> &'static str {
        match self {
            GpuBackendKind::Cuda => "CUDA",
            GpuBackendKind::Rocm => "ROCm",
            GpuBackendKind::Vulkan => "Vulkan",
            GpuBackendKind::Metal => "Metal",
            GpuBackendKind::Sycl => "SYCL",
            GpuBackendKind::CpuOnly => "CPU",
            GpuBackendKind::Unknown => "Unknown",
        }
    }

    pub fn parse_device_mode(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cuda" => Some(GpuBackendKind::Cuda),
            "rocm" | "hip" => Some(GpuBackendKind::Rocm),
            "vulkan" | "vk" => Some(GpuBackendKind::Vulkan),
            "metal" | "mtl" => Some(GpuBackendKind::Metal),
            "sycl" => Some(GpuBackendKind::Sycl),
            "cpu" => Some(GpuBackendKind::CpuOnly),
            _ => None,
        }
    }

    fn priority_rank(&self) -> u8 {
        match self {
            GpuBackendKind::Cuda => 0,
            GpuBackendKind::Rocm => 1,
            GpuBackendKind::Vulkan => 2,
            GpuBackendKind::Metal => 3,
            GpuBackendKind::Sycl => 4,
            GpuBackendKind::Unknown => 5,
            GpuBackendKind::CpuOnly => 6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuProfile {
    pub index: usize,
    pub bus_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
    pub vendor_id: String,
    pub device_id: String,
    pub vendor_name: String,
    pub name: String,
    pub backend: GpuBackendKind,
    /// True when this GPU is usable by at least one supported `llama-server` GPU backend.
    #[serde(default)]
    pub usable: bool,
    /// True ONLY when this GPU is a verified NVIDIA CUDA-capable device usable by `llama-server` CUDA.
    pub cuda_usable: bool,
    /// All backends available for this device on the current host (e.g. `[Cuda, Vulkan]`, `[Rocm, Vulkan]`, `[Vulkan]`).
    #[serde(default)]
    pub supported_backends: Vec<GpuBackendKind>,
    pub is_unified_memory: bool,
    pub runtime_status: String,
    pub total_vram_mib: f64,
    pub free_vram_mib: f64,
    pub used_vram_mib: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_draw_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_limit_w: Option<f64>,
    pub pcie_max_speed_gts: f64,
    pub pcie_max_width: u32,
    pub pcie_current_speed_gts: f64,
    pub pcie_current_width: u32,
    /// Conservative effective unidirectional H2D ceiling estimated from `max_link_speed * max_link_width`.
    pub pcie_max_bw_gbs: f64,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn parse_pcie_speed_gts(raw: &str) -> f64 {
    raw.split_whitespace()
        .next()
        .and_then(|tok| tok.parse::<f64>().ok())
        .unwrap_or(0.0)
}

/// Convert PCIe GT/s + lane width into conservative effective unidirectional bandwidth (GB/s),
/// accounting for 8b/10b (Gen1/2) vs 128b/130b (Gen3+) encoding and ~82% practical DMA efficiency.
pub fn estimate_pcie_bw_gbs(speed_gts: f64, width: u32) -> f64 {
    if speed_gts <= 0.0 || width == 0 {
        return 0.0;
    }
    let encoding_eff = if speed_gts < 7.0 { 0.80 } else { 128.0 / 130.0 };
    let raw_gbs = (speed_gts * f64::from(width) * encoding_eff) / 8.0;
    round1(raw_gbs * 0.82)
}

struct RawPciGpu {
    dev_dir: PathBuf,
    bus_id: String,
    vendor_id: String,
    device_id: String,
    runtime_status: String,
    max_speed: f64,
    max_width: u32,
    cur_speed: f64,
    cur_width: u32,
}

fn read_pcie_link(dev: &Path) -> (f64, u32, f64, u32) {
    let sanitize_width = |w: u32| if w > 0 && w <= 32 { w } else { 0 };
    let ep_max_speed = fs::read_to_string(dev.join("max_link_speed"))
        .map(|s| parse_pcie_speed_gts(&s))
        .unwrap_or(0.0);
    let ep_max_width = fs::read_to_string(dev.join("max_link_width"))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(sanitize_width)
        .unwrap_or(0);
    // Clamp endpoint link capabilities against parent PCIe root port / bridge wiring
    // (e.g., an x16 Gen4 laptop dGPU wired into an x4 Gen3 CPU/PCH slot).
    let parent_dir = fs::canonicalize(dev)
        .ok()
        .and_then(|c| c.parent().map(Path::to_path_buf));
    let parent_max_speed = parent_dir
        .as_deref()
        .and_then(|p| fs::read_to_string(p.join("max_link_speed")).ok())
        .map(|s| parse_pcie_speed_gts(&s))
        .unwrap_or(0.0);
    let parent_max_width = parent_dir
        .as_deref()
        .and_then(|p| fs::read_to_string(p.join("max_link_width")).ok())
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(sanitize_width)
        .unwrap_or(0);
    let max_speed = if ep_max_speed > 0.0 && parent_max_speed > 0.0 {
        ep_max_speed.min(parent_max_speed)
    } else {
        ep_max_speed
    };
    let max_width = if ep_max_width > 0 && parent_max_width > 0 {
        ep_max_width.min(parent_max_width)
    } else {
        ep_max_width
    };
    let cur_speed = fs::read_to_string(dev.join("current_link_speed"))
        .map(|s| parse_pcie_speed_gts(&s))
        .unwrap_or(0.0);
    let cur_width = fs::read_to_string(dev.join("current_link_width"))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(sanitize_width)
        .unwrap_or(0);
    (max_speed, max_width, cur_speed, cur_width)
}

/// Discover GPUs and return the single NVML query map from the same pass so callers
/// (e.g. `telemetry::gpu`) never run `nvmlInit_v2`/`nvmlShutdown` twice per poll (Z10B-06).
#[allow(clippy::too_many_arguments)]
pub fn discover_gpus_with_nvml_paths(
    pci_root: &Path,
    meminfo_path: &Path,
    vulkan_icd_dirs: &[&Path],
    rocm_version_file: &Path,
    amdgpu_mod_ver: &Path,
    kfd_dev_path: &Path,
    allow_wake: bool,
) -> (Vec<GpuProfile>, BTreeMap<String, NvmlDeviceInfo>) {
    let Ok(entries) = fs::read_dir(pci_root) else {
        return (Vec::new(), BTreeMap::new());
    };
    let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    dirs.sort();

    let mut raw_gpus = Vec::new();
    let mut queryable_nv_buses = Vec::new();

    for dev in dirs {
        let Ok(class_raw) = fs::read_to_string(dev.join("class")) else {
            continue;
        };
        let cls = class_raw.trim().to_ascii_lowercase();
        if !is_gpu_pci_class(&cls) {
            continue;
        }
        let vendor_id = fs::read_to_string(dev.join("vendor"))
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let device_id = fs::read_to_string(dev.join("device"))
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let bus_id = dev
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let runtime_status = fs::read_to_string(dev.join("power/runtime_status"))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".into());
        let (max_speed, max_width, cur_speed, cur_width) = read_pcie_link(&dev);

        if vendor_id == "0x10de" && (runtime_status == "active" || allow_wake) {
            queryable_nv_buses.push(bus_id.clone());
        }
        raw_gpus.push(RawPciGpu {
            dev_dir: dev,
            bus_id,
            vendor_id,
            device_id,
            runtime_status,
            max_speed,
            max_width,
            cur_speed,
            cur_width,
        });
    }

    let nvml_map = query_nvml_by_bus_ids(&queryable_nv_buses);
    let vk_icds = detect_vulkan_icds_from(vulkan_icd_dirs);
    let uma_budget = estimate_uma_vram_from_meminfo(meminfo_path);
    let mut out = Vec::with_capacity(raw_gpus.len());

    for (idx, g) in raw_gpus.into_iter().enumerate() {
        let pcie_max_bw_gbs = estimate_pcie_bw_gbs(g.max_speed, g.max_width);
        let profile = match g.vendor_id.as_str() {
            "0x10de" => {
                let canon_bus = normalize_pci_bus_id(&g.bus_id);
                if let Some(nv) = nvml_map.get(&canon_bus) {
                    let cuda_ok = nv.total_mib > 0.0;
                    let mut backends = Vec::new();
                    if cuda_ok {
                        backends.push(GpuBackendKind::Cuda);
                    }
                    if cuda_ok && vk_icds.has_nvidia_icd {
                        backends.push(GpuBackendKind::Vulkan);
                    }
                    GpuProfile {
                        index: idx,
                        bus_id: canon_bus,
                        uuid: nv.uuid.clone(),
                        vendor_id: g.vendor_id,
                        device_id: g.device_id,
                        vendor_name: "NVIDIA".into(),
                        name: nv.name.clone(),
                        backend: GpuBackendKind::Cuda,
                        usable: cuda_ok,
                        cuda_usable: cuda_ok,
                        supported_backends: backends,
                        is_unified_memory: false,
                        runtime_status: g.runtime_status,
                        total_vram_mib: nv.total_mib,
                        free_vram_mib: nv.free_mib,
                        used_vram_mib: nv.used_mib,
                        driver_version: nv.driver_version.clone(),
                        temperature_c: nv.temperature_c,
                        power_draw_w: nv.power_draw_w,
                        power_limit_w: nv.power_limit_w,
                        pcie_max_speed_gts: g.max_speed,
                        pcie_max_width: g.max_width,
                        pcie_current_speed_gts: g.cur_speed,
                        pcie_current_width: g.cur_width,
                        pcie_max_bw_gbs,
                    }
                } else {
                    let suffix = if g.runtime_status == "suspended" {
                        " [D3cold]"
                    } else {
                        " [NVML unavailable]"
                    };
                    GpuProfile {
                        index: idx,
                        bus_id: canon_bus,
                        uuid: None,
                        vendor_id: g.vendor_id,
                        device_id: g.device_id,
                        vendor_name: "NVIDIA".into(),
                        name: format!("NVIDIA GPU ({}){suffix}", g.bus_id),
                        backend: GpuBackendKind::Cuda,
                        usable: false,
                        cuda_usable: false,
                        supported_backends: Vec::new(),
                        is_unified_memory: false,
                        runtime_status: g.runtime_status,
                        total_vram_mib: 0.0,
                        free_vram_mib: 0.0,
                        used_vram_mib: 0.0,
                        driver_version: None,
                        temperature_c: None,
                        power_draw_w: None,
                        power_limit_w: None,
                        pcie_max_speed_gts: g.max_speed,
                        pcie_max_width: g.max_width,
                        pcie_current_speed_gts: g.cur_speed,
                        pcie_current_width: g.cur_width,
                        pcie_max_bw_gbs,
                    }
                }
            }
            "0x1002" => {
                let amd = read_amd_sysfs_info(
                    &g.dev_dir,
                    &g.bus_id,
                    &g.device_id,
                    rocm_version_file,
                    amdgpu_mod_ver,
                    kfd_dev_path,
                );
                let is_integrated = classify_integrated_gpu(
                    &g.dev_dir,
                    &g.bus_id,
                    &g.vendor_id,
                    amd.total_mib,
                    g.max_speed,
                    g.max_width,
                );
                let (total_mib, free_mib, used_mib) = if amd.total_mib > 0.0 {
                    (amd.total_mib, amd.free_mib, amd.used_mib)
                } else if is_integrated {
                    uma_budget
                } else {
                    (0.0, 0.0, 0.0)
                };
                let active_ok = g.runtime_status != "suspended" && total_mib > 0.0;
                let mut backends = Vec::new();
                if active_ok && amd.rocm_runtime_present {
                    backends.push(GpuBackendKind::Rocm);
                }
                if active_ok && vk_icds.has_amd_icd {
                    backends.push(GpuBackendKind::Vulkan);
                }
                let primary = backends.first().copied().unwrap_or(GpuBackendKind::Rocm);
                GpuProfile {
                    index: idx,
                    bus_id: normalize_pci_bus_id(&g.bus_id),
                    uuid: None,
                    vendor_id: g.vendor_id,
                    device_id: g.device_id,
                    vendor_name: "AMD".into(),
                    name: amd.name,
                    backend: primary,
                    usable: !backends.is_empty(),
                    cuda_usable: false,
                    supported_backends: backends,
                    is_unified_memory: is_integrated,
                    runtime_status: g.runtime_status,
                    total_vram_mib: total_mib,
                    free_vram_mib: free_mib,
                    used_vram_mib: used_mib,
                    driver_version: amd.driver_version,
                    temperature_c: amd.temperature_c,
                    power_draw_w: amd.power_draw_w,
                    power_limit_w: amd.power_limit_w,
                    pcie_max_speed_gts: g.max_speed,
                    pcie_max_width: g.max_width,
                    pcie_current_speed_gts: g.cur_speed,
                    pcie_current_width: g.cur_width,
                    pcie_max_bw_gbs,
                }
            }
            "0x8086" => {
                let is_integrated = classify_integrated_gpu(
                    &g.dev_dir,
                    &g.bus_id,
                    &g.vendor_id,
                    0.0,
                    g.max_speed,
                    g.max_width,
                );
                let (temperature_c, power_draw_w, power_limit_w) =
                    read_pci_hwmon_metrics(&g.dev_dir);
                let (total_mib, free_mib, used_mib) = if is_integrated {
                    uma_budget
                } else {
                    (0.0, 0.0, 0.0)
                };
                let vk_usable =
                    vk_icds.has_intel_icd && g.runtime_status != "suspended" && total_mib > 0.0;
                let supported_backends = if vk_usable {
                    vec![GpuBackendKind::Vulkan]
                } else {
                    Vec::new()
                };
                let icd_note = if !vk_icds.has_intel_icd {
                    " [no vulkan-intel ICD]"
                } else {
                    ""
                };
                GpuProfile {
                    index: idx,
                    bus_id: normalize_pci_bus_id(&g.bus_id),
                    uuid: None,
                    vendor_id: g.vendor_id,
                    device_id: g.device_id.clone(),
                    vendor_name: "Intel".into(),
                    name: format!(
                        "Intel {}GPU ({} {}){icd_note}",
                        if is_integrated { "i" } else { "d" },
                        g.bus_id,
                        g.device_id
                    ),
                    backend: GpuBackendKind::Vulkan,
                    usable: vk_usable,
                    cuda_usable: false,
                    supported_backends,
                    is_unified_memory: is_integrated,
                    runtime_status: g.runtime_status,
                    total_vram_mib: total_mib,
                    free_vram_mib: free_mib,
                    used_vram_mib: used_mib,
                    driver_version: None,
                    temperature_c,
                    power_draw_w,
                    power_limit_w,
                    pcie_max_speed_gts: g.max_speed,
                    pcie_max_width: g.max_width,
                    pcie_current_speed_gts: g.cur_speed,
                    pcie_current_width: g.cur_width,
                    pcie_max_bw_gbs,
                }
            }
            _ => {
                let is_integrated = classify_integrated_gpu(
                    &g.dev_dir,
                    &g.bus_id,
                    &g.vendor_id,
                    0.0,
                    g.max_speed,
                    g.max_width,
                );
                GpuProfile {
                    index: idx,
                    bus_id: normalize_pci_bus_id(&g.bus_id),
                    uuid: None,
                    vendor_id: g.vendor_id,
                    device_id: g.device_id,
                    vendor_name: "Other".into(),
                    name: format!("PCI GPU ({})", g.bus_id),
                    backend: GpuBackendKind::Unknown,
                    usable: false,
                    cuda_usable: false,
                    supported_backends: Vec::new(),
                    is_unified_memory: is_integrated,
                    runtime_status: g.runtime_status,
                    total_vram_mib: 0.0,
                    free_vram_mib: 0.0,
                    used_vram_mib: 0.0,
                    driver_version: None,
                    temperature_c: None,
                    power_draw_w: None,
                    power_limit_w: None,
                    pcie_max_speed_gts: g.max_speed,
                    pcie_max_width: g.max_width,
                    pcie_current_speed_gts: g.cur_speed,
                    pcie_current_width: g.cur_width,
                    pcie_max_bw_gbs,
                }
            }
        };
        out.push(profile);
    }

    out.sort_by(cmp_gpu_profile_priority);
    for (idx, g) in out.iter_mut().enumerate() {
        g.index = idx;
    }
    (out, nvml_map)
}

/// Deterministic primary-GPU selection order: usable > discrete (non-UMA) > backend priority > VRAM > PCI bus ID.
pub(crate) fn cmp_gpu_profile_priority(a: &GpuProfile, b: &GpuProfile) -> std::cmp::Ordering {
    (!a.usable)
        .cmp(&(!b.usable))
        .then_with(|| a.is_unified_memory.cmp(&b.is_unified_memory))
        .then_with(|| a.backend.priority_rank().cmp(&b.backend.priority_rank()))
        .then_with(|| b.total_vram_mib.total_cmp(&a.total_vram_mib))
        .then_with(|| a.bus_id.cmp(&b.bus_id))
}

/// Discover all display/3D/compute PCIe GPUs across NVIDIA, AMD, and Intel with explicit
/// host path injection for deterministic cross-vendor tests.
#[allow(clippy::too_many_arguments)]
pub fn discover_gpus_with_paths(
    pci_root: &Path,
    meminfo_path: &Path,
    vulkan_icd_dirs: &[&Path],
    rocm_version_file: &Path,
    amdgpu_mod_ver: &Path,
    kfd_dev_path: &Path,
    allow_wake: bool,
) -> Vec<GpuProfile> {
    discover_gpus_with_nvml_paths(
        pci_root,
        meminfo_path,
        vulkan_icd_dirs,
        rocm_version_file,
        amdgpu_mod_ver,
        kfd_dev_path,
        allow_wake,
    )
    .0
}

/// Discover NVIDIA GPUs via `nvidia-smi` on Windows when Linux `/sys/bus/pci/devices` is absent.
#[cfg(windows)]
fn discover_nvidia_gpus_via_smi() -> Vec<GpuProfile> {
    let Some(devs) = super::providers::query_nvidia_smi_fallback() else {
        return Vec::new();
    };
    devs.into_iter()
        .enumerate()
        .map(|(idx, d)| {
            let cuda_ok = d.total_mib > 0.0;
            GpuProfile {
                index: idx,
                bus_id: d.bus_id,
                uuid: d.uuid,
                vendor_id: "0x10de".into(),
                device_id: d.pci_device_id.unwrap_or_else(|| "unknown".into()),
                vendor_name: "NVIDIA".into(),
                name: d.name,
                backend: GpuBackendKind::Cuda,
                usable: cuda_ok,
                cuda_usable: cuda_ok,
                supported_backends: if cuda_ok {
                    vec![GpuBackendKind::Cuda]
                } else {
                    Vec::new()
                },
                is_unified_memory: false,
                runtime_status: "active".into(),
                total_vram_mib: d.total_mib,
                free_vram_mib: d.free_mib,
                used_vram_mib: d.used_mib,
                driver_version: d.driver_version,
                temperature_c: d.temperature_c,
                power_draw_w: d.power_draw_w,
                power_limit_w: d.power_limit_w,
                pcie_max_speed_gts: d.pcie_max_speed_gts,
                pcie_max_width: d.pcie_max_width,
                pcie_current_speed_gts: d.pcie_max_speed_gts,
                pcie_current_width: d.pcie_max_width,
                pcie_max_bw_gbs: d.pcie_max_bw_gbs,
            }
        })
        .collect()
}

/// Discover all display/3D/compute PCIe GPUs across NVIDIA, AMD, and Intel with strict D3cold safety.
pub fn discover_gpus_from(pci_root: &Path, allow_wake: bool) -> Vec<GpuProfile> {
    let found = discover_gpus_with_paths(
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
    );
    #[cfg(windows)]
    if found.is_empty() {
        return discover_nvidia_gpus_via_smi();
    }
    found
}

pub fn gpu_vendor_summary(gpus: &[GpuProfile]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for g in gpus {
        set.insert(format!("{}:{:?}", g.vendor_name, g.backend));
    }
    set.into_iter().collect()
}

#[cfg(test)]
#[cfg(unix)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn separates_nvidia_d3cold_amd_rocm_and_intel_igpu_honestly_with_icd_checks() {
        let tmp = TempDir::new().unwrap();
        let pci = tmp.path().join("pci");
        let nv = pci.join("0000:01:00.0");
        fs::create_dir_all(nv.join("power")).unwrap();
        fs::write(nv.join("vendor"), "0x10de\n").unwrap();
        fs::write(nv.join("device"), "0x25a0\n").unwrap();
        fs::write(nv.join("class"), "0x030000\n").unwrap();
        fs::write(nv.join("power/runtime_status"), "suspended\n").unwrap();
        fs::write(nv.join("max_link_speed"), "16.0 GT/s PCIe\n").unwrap();
        fs::write(nv.join("max_link_width"), "4\n").unwrap();
        fs::write(nv.join("current_link_speed"), "2.5 GT/s PCIe\n").unwrap();
        fs::write(nv.join("current_link_width"), "4\n").unwrap();

        let igpu = pci.join("0000:00:02.0");
        fs::create_dir_all(igpu.join("power")).unwrap();
        fs::write(igpu.join("vendor"), "0x8086\n").unwrap();
        fs::write(igpu.join("device"), "0x9a49\n").unwrap();
        fs::write(igpu.join("class"), "0x030000\n").unwrap();
        fs::write(igpu.join("power/runtime_status"), "active\n").unwrap();

        // AMD Instinct MI300X (192 GiB VRAM, hwmon temp 48C, power 115.5W)
        let amd = pci.join("0000:03:00.0");
        fs::create_dir_all(amd.join("power")).unwrap();
        fs::create_dir_all(amd.join("hwmon/hwmon0")).unwrap();
        fs::write(amd.join("vendor"), "0x1002\n").unwrap();
        fs::write(amd.join("device"), "0x74a1\n").unwrap();
        fs::write(amd.join("class"), "0x038000\n").unwrap();
        fs::write(amd.join("product_name"), "AMD Instinct MI300X\n").unwrap();
        fs::write(amd.join("power/runtime_status"), "active\n").unwrap();
        fs::write(amd.join("mem_info_vram_total"), "206158430208\n").unwrap(); // 196608 MiB
        fs::write(amd.join("mem_info_vram_used"), "1073741824\n").unwrap(); // 1024 MiB
        fs::write(amd.join("gpu_busy_percent"), "12\n").unwrap();
        fs::write(amd.join("hwmon/hwmon0/temp1_input"), "48000\n").unwrap();
        fs::write(amd.join("hwmon/hwmon0/power1_average"), "115500000\n").unwrap();
        fs::write(amd.join("hwmon/hwmon0/power1_cap"), "750000000\n").unwrap();

        let meminfo = tmp.path().join("meminfo");
        fs::write(
            &meminfo,
            "MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\n",
        )
        .unwrap();
        let icd_dir = tmp.path().join("icd.d");
        fs::create_dir_all(&icd_dir).unwrap();
        let rocm_ver = tmp.path().join("rocm_ver");
        fs::write(&rocm_ver, "6.3.2\n").unwrap();
        let kfd = tmp.path().join("kfd");
        fs::write(&kfd, "").unwrap();

        // Without intel vulkan ICD: AMD MI300X is usable (ROCm), Intel iGPU is NOT usable, NVIDIA is D3cold
        let gpus = discover_gpus_with_paths(
            &pci,
            &meminfo,
            &[icd_dir.as_path()],
            &rocm_ver,
            &tmp.path().join("no_mod"),
            &kfd,
            false,
        );
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[0].vendor_id, "0x1002"); // usable discrete AMD sorts first
        assert_eq!(gpus[0].name, "AMD Instinct MI300X");
        assert_eq!(gpus[0].backend, GpuBackendKind::Rocm);
        assert!(gpus[0].usable);
        assert!(!gpus[0].cuda_usable);
        assert!((gpus[0].total_vram_mib - 196_608.0).abs() < 1.0);
        assert_eq!(gpus[0].temperature_c, Some(48));
        assert_eq!(gpus[0].power_draw_w, Some(115.5));
        assert_eq!(gpus[0].driver_version.as_deref(), Some("rocm-6.3.2"));

        let nv_g = gpus.iter().find(|g| g.vendor_id == "0x10de").unwrap();
        assert!(!nv_g.usable);
        assert!(!nv_g.cuda_usable);
        assert_eq!(nv_g.pcie_max_speed_gts, 16.0);
        assert!(nv_g.pcie_max_bw_gbs > 6.0);

        let intel_no_icd = gpus.iter().find(|g| g.vendor_id == "0x8086").unwrap();
        assert!(!intel_no_icd.usable);
        assert!(intel_no_icd.is_unified_memory);
        assert!(intel_no_icd.supported_backends.is_empty());

        // Now add intel_icd.x86_64.json pointing to an existing library -> Intel iGPU becomes usable!
        let fake_vk = tmp.path().join("libvulkan_intel.so");
        fs::write(&fake_vk, b"").unwrap();
        fs::write(
            icd_dir.join("intel_icd.x86_64.json"),
            format!(r#"{{"ICD":{{"library_path":"{}"}}}}"#, fake_vk.display()),
        )
        .unwrap();
        let gpus2 = discover_gpus_with_paths(
            &pci,
            &meminfo,
            &[icd_dir.as_path()],
            &rocm_ver,
            &tmp.path().join("no_mod"),
            &kfd,
            false,
        );
        let intel_ok = gpus2.iter().find(|g| g.vendor_id == "0x8086").unwrap();
        assert!(intel_ok.usable);
        assert_eq!(intel_ok.backend, GpuBackendKind::Vulkan);
        assert_eq!(intel_ok.supported_backends, vec![GpuBackendKind::Vulkan]);
        assert!(intel_ok.total_vram_mib > 15_000.0);
        assert!(intel_ok.free_vram_mib > 10_000.0);

        // AMD sysfs VRAM without /dev/kfd or ROCm version marker must NOT advertise ROCm as usable.
        let gpus_no_rocm = discover_gpus_with_paths(
            &pci,
            &meminfo,
            &[icd_dir.as_path()],
            &tmp.path().join("no_rocm"),
            &tmp.path().join("no_mod"),
            &tmp.path().join("no_kfd"),
            false,
        );
        let amd_no_rocm = gpus_no_rocm
            .iter()
            .find(|g| g.vendor_id == "0x1002")
            .unwrap();
        assert!(!amd_no_rocm.usable);
        assert!(amd_no_rocm.supported_backends.is_empty());

        // Multi-signal iGPU vs dGPU classification (must not rely solely on PCI bus 00).
        let no_gtt = tmp.path().join("no_gtt");
        fs::create_dir_all(&no_gtt).unwrap();
        let apu_dir = tmp.path().join("amd_apu");
        fs::create_dir_all(&apu_dir).unwrap();
        fs::write(apu_dir.join("mem_info_gtt_total"), "17179869184\n").unwrap();
        // AMD APU off bus 00 (e.g. Ryzen 0000:c4:00.0) -> integrated
        assert!(classify_integrated_gpu(
            &apu_dir,
            "0000:c4:00.0",
            "0x1002",
            512.0,
            0.0,
            0
        ));
        // Discrete AMD passed through on bus 00 in a VM (Gen4 x16, 24 GiB) -> discrete
        assert!(!classify_integrated_gpu(
            &no_gtt,
            "0000:00:04.0",
            "0x1002",
            24576.0,
            16.0,
            16
        ));
        // Discrete Intel Arc passed through on bus 00 (Gen4 x8) -> discrete
        assert!(!classify_integrated_gpu(
            &no_gtt,
            "0000:00:05.0",
            "0x8086",
            0.0,
            16.0,
            8
        ));
        // Non-zero domain Intel iGPU -> integrated
        assert!(classify_integrated_gpu(
            &no_gtt,
            "0001:00:02.0",
            "0x8086",
            0.0,
            0.0,
            0
        ));
        assert!(!classify_integrated_gpu(
            &no_gtt,
            "0001:03:00.0",
            "0x8086",
            0.0,
            16.0,
            8
        ));
    }
}
