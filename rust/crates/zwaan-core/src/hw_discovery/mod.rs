//! Universal hardware discovery across CPU topology, multi-vendor PCIe/NVML/UMA GPUs,
//! memory pressure (Linux PSI), swap, storage class, and desktop reserve estimation.

pub mod bandwidth;
pub mod gpu;
#[cfg(target_os = "macos")]
pub(crate) mod macos_cpu;
pub mod providers;
#[cfg(any(windows, test))]
mod windows_cpu;
pub use bandwidth::{
    build_thread_sweep, probe_ddr_bandwidth, summarize_curve, working_set_bytes_for_l3,
    DdrBandPoint, DdrBandwidthCurve,
};
pub use gpu::{
    discover_gpus_from, discover_gpus_with_paths, estimate_pcie_bw_gbs, gpu_vendor_summary,
    GpuBackendKind, GpuProfile,
};

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
#[cfg(target_os = "linux")]
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

const DEFAULT_CPU_SYSFS: &str = "/sys/devices/system/cpu";
const DEFAULT_NODE_SYSFS: &str = "/sys/devices/system/node";
const DEFAULT_PCI_SYSFS: &str = "/sys/bus/pci/devices";
const DEFAULT_MEMINFO: &str = "/proc/meminfo";
const DEFAULT_PSI_MEMORY: &str = "/proc/pressure/memory";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct CpuIsaCapabilities {
    pub avx2: bool,
    pub avx512f: bool,
    pub avx512vnni: bool,
    pub avx512bf16: bool,
    pub amx: bool,
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub sve: bool,
}

impl CpuIsaCapabilities {
    pub fn supports_cpu_repack(&self) -> bool {
        self.avx2 || self.avx512f || self.neon
    }

    pub fn is_neon_only(&self) -> bool {
        self.neon && !self.avx2 && !self.avx512f
    }

    pub fn summary_tag(&self) -> String {
        let mut tags = Vec::new();
        if self.avx512vnni {
            tags.push("avx512vnni");
        } else if self.avx512f {
            tags.push("avx512f");
        }
        if self.avx512bf16 {
            tags.push("avx512bf16");
        }
        if self.amx {
            tags.push("amx");
        }
        if self.avx2 {
            tags.push("avx2");
        }
        if self.sve {
            tags.push("sve");
        }
        if self.i8mm {
            tags.push("i8mm");
        }
        if self.dotprod {
            tags.push("dotprod");
        }
        if self.neon {
            tags.push("neon");
        }
        if tags.is_empty() {
            "scalar".into()
        } else {
            tags.join("+")
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct CpuCacheHierarchy {
    pub l1d_kib: u64,
    pub l1i_kib: u64,
    pub l2_kib: u64,
    pub l3_kib: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CpuTopology {
    pub model_name: String,
    pub arch: String,
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub smt_enabled: bool,
    pub is_hybrid_pe: bool,
    pub p_core_logical_ids: Vec<usize>,
    pub e_core_logical_ids: Vec<usize>,
    pub numa_nodes: usize,
    pub caches: CpuCacheHierarchy,
    pub isa: CpuIsaCapabilities,
    pub recommended_decode_threads: usize,
    pub recommended_batch_threads: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_core_cpu_mask: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct SystemHealth {
    pub ram_total_mib: f64,
    pub ram_available_mib: f64,
    pub ram_used_mib: f64,
    pub swap_total_mib: f64,
    pub swap_free_mib: f64,
    pub swap_used_mib: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psi_some_avg10: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psi_full_avg10: Option<f64>,
    pub desktop_session: bool,
    pub recommended_vram_reserve_mib: f64,
    pub recommended_ram_reserve_mib: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_available_is_estimated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_pressure_level: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HardwareProfile {
    pub os: String,
    pub cpu: CpuTopology,
    pub gpus: Vec<GpuProfile>,
    pub primary_backend: GpuBackendKind,
    pub cuda_gpu_count: usize,
    #[serde(default)]
    pub usable_gpu_count: usize,
    pub system: SystemHealth,
    pub fingerprint: String,
}

impl HardwareProfile {
    pub fn primary_gpu(&self) -> Option<&GpuProfile> {
        self.gpus
            .iter()
            .find(|g| g.usable)
            .or_else(|| self.primary_cuda_gpu())
    }

    pub fn gpu_for_backend(&self, kind: GpuBackendKind) -> Option<&GpuProfile> {
        self.gpus
            .iter()
            .find(|g| g.usable && (g.backend == kind || g.supported_backends.contains(&kind)))
    }

    pub fn primary_cuda_gpu(&self) -> Option<&GpuProfile> {
        self.gpus.iter().find(|g| g.cuda_usable)
    }

    pub fn primary_driver_version(&self) -> String {
        self.primary_gpu()
            .and_then(|g| g.driver_version.clone())
            .unwrap_or_else(|| "none".into())
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn parse_size_kib(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if let Some(v) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
        v.trim().parse::<u64>().ok()
    } else if let Some(v) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
        v.trim().parse::<u64>().ok().map(|m| m * 1024)
    } else if let Some(v) = s.strip_suffix('G').or_else(|| s.strip_suffix('g')) {
        v.trim().parse::<u64>().ok().map(|g| g * 1024 * 1024)
    } else {
        s.parse::<u64>().ok().map(|b| b / 1024)
    }
}

fn parse_cpu_list(raw: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in raw.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                for id in start..=end {
                    out.push(id);
                }
            }
        } else if let Ok(id) = p.parse::<usize>() {
            out.push(id);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub fn format_cpu_mask_hex(cpu_ids: &[usize]) -> Option<String> {
    let max_id = cpu_ids.iter().copied().max()?;
    if max_id >= 128 {
        return None;
    }
    let mut mask: u128 = 0;
    for &id in cpu_ids {
        mask |= 1u128 << id;
    }
    (mask != 0).then(|| format!("0x{mask:x}"))
}

pub fn detect_cpu_isa() -> CpuIsaCapabilities {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (avx2, avx512f, avx512vnni, avx512bf16, amx) = {
        let avx512f = std::arch::is_x86_feature_detected!("avx512f");
        #[cfg(target_os = "linux")]
        let (linux_bf16, amx) = {
            let flags = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
            let has_flag = |f: &str| {
                flags.lines().any(|l| {
                    l.starts_with("flags")
                        && l.split_once(':')
                            .map(|(_, v)| v.split_whitespace().any(|tok| tok == f))
                            .unwrap_or(false)
                })
            };
            (
                has_flag("avx512_bf16"),
                has_flag("amx_tile") || has_flag("amx_int8"),
            )
        };
        #[cfg(not(target_os = "linux"))]
        let (linux_bf16, amx) = (false, false);

        // AVX512_BF16 reuses ZMM state (already OS-enabled when avx512f is true).
        let cpuid_bf16 = if avx512f {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::__cpuid_count;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::__cpuid_count;
            // Older Rust toolchains mark __cpuid_count unsafe while newer ones make it safe.
            #[allow(unused_unsafe)]
            let max_leaf = unsafe { __cpuid_count(0, 0) }.eax;
            #[allow(unused_unsafe)]
            let leaf7_1_eax = if max_leaf >= 7 {
                unsafe { __cpuid_count(7, 1) }.eax
            } else {
                0
            };
            (leaf7_1_eax & (1 << 5)) != 0
        } else {
            false
        };
        (
            std::arch::is_x86_feature_detected!("avx2"),
            avx512f,
            std::arch::is_x86_feature_detected!("avx512vnni"),
            linux_bf16 || cpuid_bf16,
            amx,
        )
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let (avx2, avx512f, avx512vnni, avx512bf16, amx) = (false, false, false, false, false);

    #[cfg(target_arch = "aarch64")]
    let (neon, dotprod, i8mm, sve) = (
        std::arch::is_aarch64_feature_detected!("neon"),
        std::arch::is_aarch64_feature_detected!("dotprod"),
        std::arch::is_aarch64_feature_detected!("i8mm"),
        std::arch::is_aarch64_feature_detected!("sve"),
    );
    #[cfg(not(target_arch = "aarch64"))]
    let (neon, dotprod, i8mm, sve) = (false, false, false, false);

    CpuIsaCapabilities {
        avx2,
        avx512f,
        avx512vnni,
        avx512bf16,
        amx,
        neon,
        dotprod,
        i8mm,
        sve,
    }
}

/// Discover exact physical/logical CPU cores, SMT pairs, hybrid P/E cores, caches, and NUMA nodes.
pub fn discover_cpu_topology_from(
    cpu_sysfs: &Path,
    node_sysfs: &Path,
    cpuinfo_path: &Path,
) -> CpuTopology {
    let mut cpu_ids: Vec<usize> = Vec::new();
    if let Ok(entries) = fs::read_dir(cpu_sysfs) {
        for entry in entries.flatten() {
            if let Some(num) = entry
                .file_name()
                .to_str()
                .and_then(|n| n.strip_prefix("cpu"))
            {
                if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(id) = num.parse::<usize>() {
                        let online = fs::read_to_string(entry.path().join("online"))
                            .map(|s| s.trim() != "0")
                            .unwrap_or(true);
                        if online {
                            cpu_ids.push(id);
                        }
                    }
                }
            }
        }
    }
    cpu_ids.sort_unstable();

    let fallback_logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let logical_cores = if cpu_ids.is_empty() {
        fallback_logical
    } else {
        cpu_ids.len()
    };

    let mut core_groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    let mut per_cpu_perf: BTreeMap<usize, u64> = BTreeMap::new();

    for &id in &cpu_ids {
        let base = cpu_sysfs.join(format!("cpu{id}"));
        let pkg = fs::read_to_string(base.join("topology/physical_package_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let core = fs::read_to_string(base.join("topology/core_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(id as u32);
        core_groups.entry((pkg, core)).or_default().push(id);

        let perf_score = fs::read_to_string(base.join("cpu_capacity"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .or_else(|| {
                fs::read_to_string(base.join("cpufreq/cpuinfo_max_freq"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
            });
        if let Some(score) = perf_score {
            per_cpu_perf.insert(id, score);
        }
    }

    let physical_cores = if core_groups.is_empty() {
        (logical_cores / 2).max(1)
    } else {
        core_groups.len()
    };
    let smt_enabled = logical_cores > physical_cores;

    let mut p_core_logical_ids = Vec::new();
    let mut e_core_logical_ids = Vec::new();
    let mut is_hybrid_pe = false;
    if !per_cpu_perf.is_empty() {
        let max_p = per_cpu_perf.values().copied().max().unwrap_or(0);
        let min_p = per_cpu_perf.values().copied().min().unwrap_or(0);
        if max_p > 0 && min_p > 0 && ((max_p - min_p) as f64 / max_p as f64) >= 0.10 {
            is_hybrid_pe = true;
            let threshold = (max_p as f64 * 0.90) as u64;
            for (&id, &score) in &per_cpu_perf {
                if score >= threshold {
                    p_core_logical_ids.push(id);
                } else {
                    e_core_logical_ids.push(id);
                }
            }
        }
    }
    if !is_hybrid_pe {
        for siblings in core_groups.values() {
            if let Some(&first) = siblings.first() {
                p_core_logical_ids.push(first);
            }
        }
        if p_core_logical_ids.is_empty() {
            p_core_logical_ids = (0..physical_cores).collect();
        }
    }
    p_core_logical_ids.sort_unstable();
    e_core_logical_ids.sort_unstable();

    let mut caches = CpuCacheHierarchy::default();
    let cache_dir = cpu_ids
        .iter()
        .map(|id| cpu_sysfs.join(format!("cpu{id}/cache")))
        .find(|p| p.is_dir())
        .unwrap_or_else(|| cpu_sysfs.join("cpu0/cache"));
    if let Ok(entries) = fs::read_dir(cache_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            let level = fs::read_to_string(p.join("level"))
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok());
            let ctype = fs::read_to_string(p.join("type"))
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_default();
            let size_kib = fs::read_to_string(p.join("size"))
                .ok()
                .and_then(|s| parse_size_kib(&s))
                .unwrap_or(0);
            match (level, ctype.as_str()) {
                (Some(1), "data") => caches.l1d_kib = size_kib,
                (Some(1), "instruction") => caches.l1i_kib = size_kib,
                (Some(2), _) => caches.l2_kib = size_kib,
                (Some(3), _) => caches.l3_kib = size_kib,
                _ => {}
            }
        }
    }

    let mut numa_nodes = 0usize;
    if let Ok(entries) = fs::read_dir(node_sysfs) {
        for entry in entries.flatten() {
            if let Some(num) = entry
                .file_name()
                .to_str()
                .and_then(|n| n.strip_prefix("node"))
            {
                if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                    let has_cpus = fs::read_to_string(entry.path().join("cpulist"))
                        .map(|s| !parse_cpu_list(&s).is_empty())
                        .unwrap_or(true);
                    if has_cpus {
                        numa_nodes += 1;
                    }
                }
            }
        }
    }
    numa_nodes = numa_nodes.max(1);

    let model_name = fs::read_to_string(cpuinfo_path)
        .ok()
        .and_then(|txt| {
            txt.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                (k.trim() == "model name" || k.trim() == "Hardware").then(|| v.trim().to_string())
            })
        })
        .unwrap_or_else(|| std::env::consts::ARCH.to_string());

    let p_phys = if is_hybrid_pe {
        core_groups
            .values()
            .filter(|sibs| sibs.iter().any(|id| p_core_logical_ids.contains(id)))
            .count()
            .max(1)
    } else {
        physical_cores.max(1)
    };
    let recommended_decode_threads = p_phys;
    let recommended_batch_threads = if is_hybrid_pe {
        physical_cores.max(p_phys)
    } else {
        logical_cores.max(p_phys)
    };
    let p_core_cpu_mask = is_hybrid_pe
        .then(|| format_cpu_mask_hex(&p_core_logical_ids))
        .flatten();

    CpuTopology {
        model_name,
        arch: std::env::consts::ARCH.to_string(),
        logical_cores,
        physical_cores,
        smt_enabled,
        is_hybrid_pe,
        p_core_logical_ids,
        e_core_logical_ids,
        numa_nodes,
        caches,
        isa: detect_cpu_isa(),
        recommended_decode_threads,
        recommended_batch_threads,
        p_core_cpu_mask,
    }
}

pub fn discover_cpu_topology() -> CpuTopology {
    #[cfg(target_os = "macos")]
    {
        macos_cpu::discover_cpu_topology_macos()
    }
    #[cfg(windows)]
    {
        windows_cpu::discover_cpu_topology_windows()
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        discover_cpu_topology_from(
            Path::new(DEFAULT_CPU_SYSFS),
            Path::new(DEFAULT_NODE_SYSFS),
            Path::new("/proc/cpuinfo"),
        )
    }
}

pub fn read_system_health_from(meminfo_path: &Path, psi_path: &Path) -> SystemHealth {
    let (mut mem_total_kb, mut mem_avail_kb, mut swap_total_kb, mut swap_free_kb) =
        (0u64, 0u64, 0u64, 0u64);

    if let Ok(text) = fs::read_to_string(meminfo_path) {
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let Some(k) = it.next() else { continue };
            let Some(v) = it.next().and_then(|n| n.parse::<u64>().ok()) else {
                continue;
            };
            match k {
                "MemTotal:" => mem_total_kb = v,
                "MemAvailable:" => mem_avail_kb = v,
                "SwapTotal:" => swap_total_kb = v,
                "SwapFree:" => swap_free_kb = v,
                _ => {}
            }
        }
    }

    let (ram_total_mib, ram_available_mib, ram_available_is_estimated, memory_pressure_level) = {
        let total = round1(mem_total_kb as f64 / 1024.0);
        let avail = round1(mem_avail_kb as f64 / 1024.0);
        #[cfg(any(windows, target_os = "macos"))]
        {
            if mem_total_kb == 0 {
                if let Some(m) = crate::telemetry::read_ram_metrics() {
                    (
                        round1(m.total_mib),
                        round1(m.available_mib),
                        m.available_is_estimated,
                        m.memory_pressure_level,
                    )
                } else {
                    (total, avail, None, None)
                }
            } else {
                (total, avail, None, None)
            }
        }
        #[cfg(not(any(windows, target_os = "macos")))]
        {
            (total, avail, None, None)
        }
    };
    let ram_used_mib = round1((ram_total_mib - ram_available_mib).max(0.0));
    let swap_total_mib = round1(swap_total_kb as f64 / 1024.0);
    let swap_free_mib = round1(swap_free_kb as f64 / 1024.0);
    let swap_used_mib = round1((swap_total_mib - swap_free_mib).max(0.0));

    let (mut psi_some_avg10, mut psi_full_avg10) = (None, None);
    if let Ok(psi) = fs::read_to_string(psi_path) {
        for line in psi.lines() {
            let avg10 = line
                .split_whitespace()
                .find_map(|tok| tok.strip_prefix("avg10="))
                .and_then(|v| v.parse::<f64>().ok());
            if line.starts_with("some ") {
                psi_some_avg10 = avg10;
            } else if line.starts_with("full ") {
                psi_full_avg10 = avg10;
            }
        }
    }

    let desktop_session =
        std::env::var_os("WAYLAND_DISPLAY").is_some() || std::env::var_os("DISPLAY").is_some();
    let recommended_vram_reserve_mib = if desktop_session { 512.0 } else { 256.0 };
    let recommended_ram_reserve_mib = round1((ram_total_mib * 0.12).max(3584.0));

    SystemHealth {
        ram_total_mib,
        ram_available_mib,
        ram_used_mib,
        swap_total_mib,
        swap_free_mib,
        swap_used_mib,
        psi_some_avg10,
        psi_full_avg10,
        desktop_session,
        recommended_vram_reserve_mib,
        recommended_ram_reserve_mib,
        ram_available_is_estimated,
        memory_pressure_level,
    }
}

pub fn detect_storage_rotational(path: &Path) -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        use std::os::linux::fs::MetadataExt;
        let meta = fs::metadata(path).ok()?;
        let dev = meta.st_dev();
        let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
        let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
        for rel in [
            format!("/sys/dev/block/{major}:{minor}/queue/rotational"),
            format!("/sys/dev/block/{major}:{minor}/../queue/rotational"),
        ] {
            if let Ok(s) = fs::read_to_string(PathBuf::from(rel)) {
                return Some(s.trim() == "1");
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        None
    }
}

pub fn compute_hardware_fingerprint(
    cpu: &CpuTopology,
    gpus: &[GpuProfile],
    system: &SystemHealth,
) -> String {
    let ram_bucket_gib = ((system.ram_total_mib / 1024.0) / 4.0).round() as u64 * 4;
    let gpu_sig = gpus
        .first()
        .map(|g| {
            let vram_bucket = (g.total_vram_mib / 512.0).round() as u64 * 512;
            format!(
                "{:?}:{}:{}:{}m:pcie{}x{}:uma={}",
                g.backend,
                g.vendor_id,
                g.device_id,
                vram_bucket,
                g.pcie_max_speed_gts.round() as u64,
                g.pcie_max_width,
                g.is_unified_memory
            )
        })
        .unwrap_or_else(|| "cpu-only".into());
    let raw = format!(
        "os={}|cpu={}|p={}|l={}|numa={}|isa={}|ram={}g|gpu={}",
        std::env::consts::OS,
        cpu.model_name.trim(),
        cpu.physical_cores,
        cpu.logical_cores,
        cpu.numa_nodes,
        cpu.isa.summary_tag(),
        ram_bucket_gib,
        gpu_sig,
    );
    let mut h: u64 = 0xcbf29ce484222325;
    for b in raw.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("hw-{h:016x}")
}

pub fn discover_hardware_profile_from(
    cpu_sysfs: &Path,
    node_sysfs: &Path,
    cpuinfo_path: &Path,
    pci_root: &Path,
    meminfo_path: &Path,
    psi_path: &Path,
    allow_wake: bool,
) -> HardwareProfile {
    let cpu = discover_cpu_topology_from(cpu_sysfs, node_sysfs, cpuinfo_path);
    let gpus = discover_gpus_from(pci_root, allow_wake);
    let cuda_gpu_count = gpus.iter().filter(|g| g.cuda_usable).count();
    let usable_gpu_count = gpus.iter().filter(|g| g.usable).count();
    let primary_backend = gpus
        .iter()
        .find(|g| g.usable)
        .map(|g| g.backend)
        .unwrap_or(GpuBackendKind::CpuOnly);
    let system = read_system_health_from(meminfo_path, psi_path);
    let fingerprint = compute_hardware_fingerprint(&cpu, &gpus, &system);
    HardwareProfile {
        os: std::env::consts::OS.to_string(),
        cpu,
        gpus,
        primary_backend,
        cuda_gpu_count,
        usable_gpu_count,
        system,
        fingerprint,
    }
}

pub fn read_system_health_with_cgroup(
    meminfo_path: &Path,
    psi_path: &Path,
    proc_cgroup_path: &Path,
    cgroup_root: &Path,
) -> SystemHealth {
    let mut health = read_system_health_from(meminfo_path, psi_path);
    #[cfg(target_os = "linux")]
    {
        let (cg_lim, cg_avail) =
            crate::telemetry::read_cgroup_v2_memory_from(proc_cgroup_path, cgroup_root);
        if let Some(lim) = cg_lim {
            if health.ram_total_mib <= 0.0 || lim < health.ram_total_mib {
                health.ram_total_mib = round1(lim);
            }
        }
        if let Some(avail) = cg_avail {
            if health.ram_available_mib <= 0.0 || avail < health.ram_available_mib {
                health.ram_available_mib = round1(avail);
            }
        }
        health.ram_available_mib = health.ram_available_mib.min(health.ram_total_mib);
        health.ram_used_mib = round1((health.ram_total_mib - health.ram_available_mib).max(0.0));
        health.recommended_ram_reserve_mib = round1((health.ram_total_mib * 0.12).max(3584.0));
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (proc_cgroup_path, cgroup_root);
    }
    health
}

pub fn discover_hardware_profile(allow_wake: bool) -> HardwareProfile {
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(unused_mut))]
    let mut profile = discover_hardware_profile_from(
        Path::new(DEFAULT_CPU_SYSFS),
        Path::new(DEFAULT_NODE_SYSFS),
        Path::new("/proc/cpuinfo"),
        Path::new(DEFAULT_PCI_SYSFS),
        Path::new(DEFAULT_MEMINFO),
        Path::new(DEFAULT_PSI_MEMORY),
        allow_wake,
    );
    #[cfg(target_os = "linux")]
    {
        profile.system = read_system_health_with_cgroup(
            Path::new(DEFAULT_MEMINFO),
            Path::new(DEFAULT_PSI_MEMORY),
            Path::new("/proc/self/cgroup"),
            Path::new("/sys/fs/cgroup"),
        );
        profile.fingerprint =
            compute_hardware_fingerprint(&profile.cpu, &profile.gpus, &profile.system);
    }
    #[cfg(target_os = "macos")]
    {
        // Use macOS sysctl topology instead of missing Linux /sys/devices/system/cpu.
        profile.cpu = macos_cpu::discover_cpu_topology_macos();
        profile.fingerprint =
            compute_hardware_fingerprint(&profile.cpu, &profile.gpus, &profile.system);
    }
    profile
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn parses_real_sysfs_hybrid_pe_cpu_numa_caches_and_psi() {
        let tmp = TempDir::new().unwrap();
        let cpu_root = tmp.path().join("cpu");
        let node_root = tmp.path().join("node");

        for (id, core_id, freq) in [
            (0usize, 0u32, 5000000u64),
            (1, 0, 5000000),
            (2, 1, 5000000),
            (3, 1, 5000000),
            (4, 2, 3200000),
            (5, 3, 3200000),
        ] {
            let d = cpu_root.join(format!("cpu{id}"));
            fs::create_dir_all(d.join("topology")).unwrap();
            fs::create_dir_all(d.join("cpufreq")).unwrap();
            fs::write(d.join("topology/physical_package_id"), "0\n").unwrap();
            fs::write(d.join("topology/core_id"), format!("{core_id}\n")).unwrap();
            fs::write(d.join("cpufreq/cpuinfo_max_freq"), format!("{freq}\n")).unwrap();
        }
        for (idx, level, ctype, sz) in [
            (0, "1", "Data", "48K"),
            (1, "1", "Instruction", "32K"),
            (2, "2", "Unified", "1280K"),
            (3, "3", "Unified", "12M"),
        ] {
            let cd = cpu_root.join(format!("cpu0/cache/index{idx}"));
            fs::create_dir_all(&cd).unwrap();
            fs::write(cd.join("level"), format!("{level}\n")).unwrap();
            fs::write(cd.join("type"), format!("{ctype}\n")).unwrap();
            fs::write(cd.join("size"), format!("{sz}\n")).unwrap();
        }
        fs::create_dir_all(node_root.join("node0")).unwrap();
        fs::write(node_root.join("node0/cpulist"), "0-5\n").unwrap();
        let cpuinfo = tmp.path().join("cpuinfo");
        fs::write(&cpuinfo, "model name\t: Test Hybrid CPU\n").unwrap();

        let topo = discover_cpu_topology_from(&cpu_root, &node_root, &cpuinfo);
        assert_eq!(topo.logical_cores, 6);
        assert_eq!(topo.physical_cores, 4);
        assert!(topo.smt_enabled);
        assert!(topo.is_hybrid_pe);
        assert_eq!(topo.p_core_logical_ids, vec![0, 1, 2, 3]);
        assert_eq!(topo.e_core_logical_ids, vec![4, 5]);
        assert_eq!(topo.recommended_decode_threads, 2);
        assert_eq!(topo.p_core_cpu_mask.as_deref(), Some("0xf"));
        assert_eq!(topo.caches.l1d_kib, 48);
        assert_eq!(topo.caches.l3_kib, 12 * 1024);
        assert_eq!(topo.numa_nodes, 1);

        let meminfo = tmp.path().join("meminfo");
        fs::write(
            &meminfo,
            "MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\nSwapTotal: 4096000 kB\nSwapFree: 3072000 kB\n",
        )
        .unwrap();
        let psi = tmp.path().join("psi_mem");
        fs::write(
            &psi,
            "some avg10=1.25 avg60=0.50 avg300=0.10 total=100\nfull avg10=0.15 avg60=0.05 avg300=0.00 total=10\n",
        )
        .unwrap();
        let health = read_system_health_from(&meminfo, &psi);
        assert!((health.swap_used_mib - 1000.0).abs() < 0.2);
        assert_eq!(health.psi_some_avg10, Some(1.25));
        assert_eq!(health.psi_full_avg10, Some(0.15));
    }

    #[test]
    fn discovers_cache_when_cpu0_is_offline_and_caps_system_health_by_cgroup() {
        let tmp = TempDir::new().unwrap();
        let cpu_root = tmp.path().join("cpu");
        let node_root = tmp.path().join("node");

        let d0 = cpu_root.join("cpu0");
        fs::create_dir_all(&d0).unwrap();
        fs::write(d0.join("online"), "0\n").unwrap();

        let d1 = cpu_root.join("cpu1");
        fs::create_dir_all(d1.join("topology")).unwrap();
        fs::create_dir_all(d1.join("cache/index0")).unwrap();
        fs::write(d1.join("online"), "1\n").unwrap();
        fs::write(d1.join("topology/physical_package_id"), "0\n").unwrap();
        fs::write(d1.join("topology/core_id"), "1\n").unwrap();
        fs::write(d1.join("cache/index0/level"), "1\n").unwrap();
        fs::write(d1.join("cache/index0/type"), "Data\n").unwrap();
        fs::write(d1.join("cache/index0/size"), "64K\n").unwrap();

        let topo = discover_cpu_topology_from(&cpu_root, &node_root, &tmp.path().join("cpuinfo"));
        assert_eq!(topo.logical_cores, 1);
        assert_eq!(topo.caches.l1d_kib, 64);

        #[cfg(target_os = "linux")]
        {
            let meminfo = tmp.path().join("meminfo");
            fs::write(
                &meminfo,
                "MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\n",
            )
            .unwrap();
            let proc_cg = tmp.path().join("proc_cg");
            fs::write(&proc_cg, "0::/job\n").unwrap();
            let cg_root = tmp.path().join("cg");
            fs::create_dir_all(cg_root.join("job")).unwrap();
            fs::write(
                cg_root.join("job/memory.max"),
                format!("{}\n", 8u64 << 30),
            )
            .unwrap();
            fs::write(
                cg_root.join("job/memory.current"),
                format!("{}\n", 2u64 << 30),
            )
            .unwrap();
            let health = read_system_health_with_cgroup(
                &meminfo,
                &tmp.path().join("no_psi"),
                &proc_cg,
                &cg_root,
            );
            assert!((health.ram_total_mib - 8192.0).abs() < 0.2);
            assert!((health.ram_available_mib - 6144.0).abs() < 0.2);
        }
    }
}
