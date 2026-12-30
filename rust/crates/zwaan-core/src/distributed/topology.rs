//! Hardware topology model for single-GPU, UMA, CPU-only, and multi-GPU systems (Z9.1).
//!
//! Invariants:
//! - Measured vs theoretical bandwidths stay separated via [`BandwidthMetric`].
//! - `p2p_verified` and `nvlink_verified` are NEVER inferred from device names.
//! - Discrete VRAM is tracked per device and never pooled into one budget.
//! - Unified memory (iGPU / UMA SoC) is bounded by host DRAM to prevent double-counting.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::hw_discovery::{GpuBackendKind, GpuProfile, HardwareProfile};

pub const BYTES_PER_MIB: u64 = 1024 * 1024;
pub const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;

/// Conservative practical DMA efficiency applied to raw theoretical bandwidths
/// when unmeasured (mirrors `hw_discovery::gpu::estimate_pcie_bw_gbs`).
pub const DEFAULT_PCIE_DERATE_FACTOR: f64 = 0.82;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DeviceId(pub u32);

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dev{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceClass {
    DiscreteGpu,
    IntegratedGpu,
    UmaSoc,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BandwidthSource {
    Measured,
    TheoreticalDerated,
    Unknown,
}

/// Strictly separated theoretical vs measured bandwidth metric (GB/s).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct BandwidthMetric {
    pub theoretical_gbs: Option<f64>,
    pub measured_gbs: Option<f64>,
    /// True when `theoretical_gbs` already includes practical derating
    /// (e.g. `GpuProfile::pcie_max_bw_gbs` from `estimate_pcie_bw_gbs`).
    #[serde(default)]
    pub theoretical_already_derated: bool,
}

impl BandwidthMetric {
    pub const fn unknown() -> Self {
        Self {
            theoretical_gbs: None,
            measured_gbs: None,
            theoretical_already_derated: false,
        }
    }
    pub const fn measured(gbs: f64) -> Self {
        Self {
            theoretical_gbs: None,
            measured_gbs: Some(gbs),
            theoretical_already_derated: false,
        }
    }
    /// Raw theoretical GB/s; `effective_gbs()` multiplies by [`DEFAULT_PCIE_DERATE_FACTOR`].
    pub const fn theoretical_raw(gbs: f64) -> Self {
        Self {
            theoretical_gbs: Some(gbs),
            measured_gbs: None,
            theoretical_already_derated: false,
        }
    }
    /// Pre-derated theoretical GB/s; `effective_gbs()` does not apply a second derate.
    pub const fn theoretical_derated(gbs: f64) -> Self {
        Self {
            theoretical_gbs: Some(gbs),
            measured_gbs: None,
            theoretical_already_derated: true,
        }
    }

    pub fn effective_gbs(&self) -> (Option<f64>, BandwidthSource) {
        if let Some(m) = self.measured_gbs.filter(|v| v.is_finite() && *v > 0.0) {
            return (Some(m), BandwidthSource::Measured);
        }
        if let Some(t) = self.theoretical_gbs.filter(|v| v.is_finite() && *v > 0.0) {
            let eff = if self.theoretical_already_derated {
                t
            } else {
                t * DEFAULT_PCIE_DERATE_FACTOR
            };
            return (Some(eff), BandwidthSource::TheoreticalDerated);
        }
        (None, BandwidthSource::Unknown)
    }

    pub fn validate(&self, context: &str) -> Result<(), TopologyError> {
        for (field, val) in [
            ("theoretical_gbs", self.theoretical_gbs),
            ("measured_gbs", self.measured_gbs),
        ] {
            if let Some(v) = val.filter(|v| !v.is_finite() || *v < 0.0) {
                return Err(TopologyError::InvalidMetric {
                    context: format!("{context}.{field}"),
                    reason: format!("expected finite non-negative GB/s, got {v}"),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PcieLinkInfo {
    pub gen: u8,
    pub width: u8,
    pub max_bw: BandwidthMetric,
    pub current_bw: BandwidthMetric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerLinkKind {
    NvLink,
    Xgmi,
    PcieDirectP2p,
    PcieSwitch,
    PcieRootComplex,
    UmaZeroCopy,
    HostStagedFallback,
    Unavailable,
}

/// Directed interconnect edge; P2P/NVLink flags require explicit probes, never device names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerLink {
    pub src: DeviceId,
    pub dst: DeviceId,
    pub kind: PeerLinkKind,
    pub p2p_verified: bool,
    pub nvlink_verified: bool,
    pub bw: BandwidthMetric,
    pub latency_us: Option<f64>,
    pub numa_hops: u8,
}

impl PeerLink {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        src: DeviceId,
        dst: DeviceId,
        kind: PeerLinkKind,
        p2p_verified: bool,
        nvlink_verified: bool,
        bw: BandwidthMetric,
        latency_us: Option<f64>,
        numa_hops: u8,
    ) -> Result<Self, TopologyError> {
        let link = Self {
            src,
            dst,
            kind,
            p2p_verified,
            nvlink_verified,
            bw,
            latency_us,
            numa_hops,
        };
        link.validate_standalone()?;
        Ok(link)
    }

    pub fn has_verified_nvlink(&self) -> bool {
        self.kind == PeerLinkKind::NvLink && self.nvlink_verified && self.p2p_verified
    }

    pub fn bypasses_host_staging(&self) -> bool {
        self.kind == PeerLinkKind::UmaZeroCopy
            || (self.p2p_verified
                && !matches!(
                    self.kind,
                    PeerLinkKind::HostStagedFallback | PeerLinkKind::Unavailable
                ))
    }

    pub fn validate_standalone(&self) -> Result<(), TopologyError> {
        if self.src == self.dst {
            return Err(TopologyError::SelfLoopPeerLink(self.src));
        }
        let err = |reason: String| TopologyError::InvalidPeerLink {
            src: self.src,
            dst: self.dst,
            reason,
        };
        if self.nvlink_verified && (self.kind != PeerLinkKind::NvLink || !self.p2p_verified) {
            return Err(err(
                "nvlink_verified=true requires kind=nv_link and p2p_verified=true".into(),
            ));
        }
        if self.kind == PeerLinkKind::NvLink && (!self.nvlink_verified || !self.p2p_verified) {
            return Err(err(
                "kind=nv_link requires explicit nvlink_verified=true and p2p_verified=true".into(),
            ));
        }
        if matches!(self.kind, PeerLinkKind::PcieDirectP2p | PeerLinkKind::Xgmi)
            && !self.p2p_verified
        {
            return Err(err(format!(
                "kind={:?} requires explicit p2p_verified=true",
                self.kind
            )));
        }
        if matches!(
            self.kind,
            PeerLinkKind::HostStagedFallback | PeerLinkKind::Unavailable
        ) && (self.p2p_verified || self.nvlink_verified)
        {
            return Err(err(format!(
                "kind={:?} cannot claim p2p_verified or nvlink_verified",
                self.kind
            )));
        }
        self.bw
            .validate(&format!("peer_link({}->{})", self.src, self.dst))?;
        if let Some(lat) = self.latency_us.filter(|v| !v.is_finite() || *v < 0.0) {
            return Err(TopologyError::InvalidMetric {
                context: format!("peer_link({}->{}).latency_us", self.src, self.dst),
                reason: format!("expected finite non-negative microseconds, got {lat}"),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMemoryDomain {
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub local_reserve_bytes: u64,
    pub safety_floor_bytes: u64,
    pub is_unified_with_host: bool,
}

impl DeviceMemoryDomain {
    pub fn effective_reserve_bytes(&self) -> u64 {
        self.local_reserve_bytes.max(self.safety_floor_bytes)
    }
    pub fn usable_bytes(&self) -> u64 {
        self.free_bytes
            .saturating_sub(self.effective_reserve_bytes())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HostMemoryDomain {
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub reserve_bytes: u64,
    pub numa_nodes: u32,
    pub measured_bw: BandwidthMetric,
}

impl HostMemoryDomain {
    pub fn usable_bytes(&self) -> u64 {
        self.free_bytes.saturating_sub(self.reserve_bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceNode {
    pub id: DeviceId,
    /// Informational hardware label only; NEVER parsed to infer P2P/NVLink/capabilities.
    #[serde(default)]
    pub name: String,
    pub class: DeviceClass,
    pub backend: GpuBackendKind,
    pub pci_bus_id: Option<String>,
    pub numa_node: Option<u32>,
    pub compute_tflops_fp16: Option<f64>,
    pub mem_bw: BandwidthMetric,
    pub pcie: Option<PcieLinkInfo>,
    pub memory: DeviceMemoryDomain,
    pub supports_async: bool,
    pub supports_events: bool,
    pub supports_pinned_host: bool,
    pub available: bool,
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum TopologyError {
    #[error("duplicate device id {0}")]
    DuplicateDeviceId(DeviceId),
    #[error("invalid memory domain on {id}: {reason}")]
    InvalidDeviceMemory { id: DeviceId, reason: String },
    #[error("invalid host memory domain: {reason}")]
    InvalidHostMemory { reason: String },
    #[error("invalid metric at {context}: {reason}")]
    InvalidMetric { context: String, reason: String },
    #[error("self-loop peer link on {0}")]
    SelfLoopPeerLink(DeviceId),
    #[error("dangling peer link {src} -> {dst}")]
    DanglingPeerLink { src: DeviceId, dst: DeviceId },
    #[error("invalid peer link {src} -> {dst}: {reason}")]
    InvalidPeerLink {
        src: DeviceId,
        dst: DeviceId,
        reason: String,
    },
    #[error("UMA memory double-count risk on {id}: {reason}")]
    UmaDoubleCount { id: DeviceId, reason: String },
    #[error(
        "device {id} class {class:?} inconsistent with is_unified_with_host={is_unified_with_host}"
    )]
    DeviceClassMemoryMismatch {
        id: DeviceId,
        class: DeviceClass,
        is_unified_with_host: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareTopology {
    pub host: HostMemoryDomain,
    pub devices: Vec<DeviceNode>,
    pub peer_links: Vec<PeerLink>,
}

fn mib_to_bytes_sat(mib: f64) -> u64 {
    if !mib.is_finite() || mib <= 0.0 {
        return 0;
    }
    let bytes = mib * (BYTES_PER_MIB as f64);
    if bytes >= u64::MAX as f64 {
        u64::MAX
    } else {
        bytes.round() as u64
    }
}

fn pcie_gen_from_speed_gts(speed_gts: f64) -> u8 {
    match speed_gts {
        s if s >= 60.0 => 6,
        s if s >= 30.0 => 5,
        s if s >= 15.0 => 4,
        s if s >= 7.5 => 3,
        s if s >= 4.5 => 2,
        s if s >= 2.0 => 1,
        _ => 0,
    }
}

fn gpu_to_node(g: &GpuProfile, id: DeviceId, host: &HostMemoryDomain, vram_res: u64) -> DeviceNode {
    let is_uma = g.is_unified_memory;
    let class = if is_uma && g.backend == GpuBackendKind::Metal {
        DeviceClass::UmaSoc
    } else if is_uma {
        DeviceClass::IntegratedGpu
    } else {
        DeviceClass::DiscreteGpu
    };
    let raw_total = mib_to_bytes_sat(g.total_vram_mib);
    let raw_free = mib_to_bytes_sat(g.free_vram_mib).min(raw_total);
    let (total_bytes, free_bytes, reserve) = if is_uma {
        // Clamp UMA memory to host DRAM so unified memory is never double-counted or inflated.
        let total = raw_total.min(host.total_bytes);
        (
            total,
            raw_free.min(host.free_bytes).min(total),
            host.reserve_bytes.min(total),
        )
    } else {
        (raw_total, raw_free, vram_res.min(raw_total))
    };
    let pcie = (!is_uma && g.pcie_max_speed_gts > 0.0 && g.pcie_max_width > 0).then(|| {
        let max_bw = if g.pcie_max_bw_gbs > 0.0 {
            // `GpuProfile::pcie_max_bw_gbs` already includes 0.82 practical DMA efficiency.
            BandwidthMetric::theoretical_derated(g.pcie_max_bw_gbs)
        } else {
            BandwidthMetric::unknown()
        };
        let cur = crate::hw_discovery::estimate_pcie_bw_gbs(
            g.pcie_current_speed_gts,
            g.pcie_current_width,
        );
        let current_bw = if cur > 0.0 {
            BandwidthMetric::theoretical_derated(cur)
        } else {
            BandwidthMetric::unknown()
        };
        PcieLinkInfo {
            gen: pcie_gen_from_speed_gts(g.pcie_max_speed_gts),
            width: g.pcie_max_width.min(u8::MAX as u32) as u8,
            max_bw,
            current_bw,
        }
    });
    DeviceNode {
        id,
        name: g.name.clone(),
        class,
        backend: g.backend,
        pci_bus_id: (!g.bus_id.is_empty()).then(|| g.bus_id.clone()),
        numa_node: None,
        compute_tflops_fp16: None,
        mem_bw: BandwidthMetric::unknown(),
        pcie,
        memory: DeviceMemoryDomain {
            total_bytes,
            free_bytes,
            local_reserve_bytes: reserve,
            safety_floor_bytes: reserve,
            is_unified_with_host: is_uma,
        },
        supports_async: g.usable && g.backend != GpuBackendKind::CpuOnly,
        supports_events: g.usable && g.backend != GpuBackendKind::CpuOnly,
        supports_pinned_host: g.usable
            && matches!(g.backend, GpuBackendKind::Cuda | GpuBackendKind::Rocm),
        available: g.usable,
    }
}

impl HardwareTopology {
    /// Map a discovered [`HardwareProfile`] without inferring P2P/NVLink from names
    /// and without double-counting UMA memory with host RAM.
    pub fn from_hardware_profile(profile: &HardwareProfile) -> Self {
        let host_total = mib_to_bytes_sat(profile.system.ram_total_mib);
        let host = HostMemoryDomain {
            total_bytes: host_total,
            free_bytes: mib_to_bytes_sat(profile.system.ram_available_mib).min(host_total),
            reserve_bytes: mib_to_bytes_sat(profile.system.recommended_ram_reserve_mib)
                .min(host_total),
            numa_nodes: profile.cpu.numa_nodes.clamp(1, u32::MAX as usize) as u32,
            measured_bw: BandwidthMetric::unknown(),
        };
        let vram_res = mib_to_bytes_sat(profile.system.recommended_vram_reserve_mib);

        let mut devices = Vec::with_capacity(profile.gpus.len() + 1);
        let mut used = BTreeSet::new();
        let mut next_id = 0u32;
        for g in &profile.gpus {
            let pref = u32::try_from(g.index).unwrap_or(next_id);
            let id = if used.insert(pref) {
                DeviceId(pref)
            } else {
                while !used.insert(next_id) {
                    next_id = next_id.saturating_add(1);
                }
                DeviceId(next_id)
            };
            next_id = next_id.max(id.0.saturating_add(1));
            devices.push(gpu_to_node(g, id, &host, vram_res));
        }
        while !used.insert(next_id) {
            next_id = next_id.saturating_add(1);
        }
        let cpu_id = DeviceId(next_id);
        devices.push(DeviceNode {
            id: cpu_id,
            name: profile.cpu.model_name.clone(),
            class: DeviceClass::Cpu,
            backend: GpuBackendKind::CpuOnly,
            pci_bus_id: None,
            numa_node: Some(0),
            compute_tflops_fp16: None,
            mem_bw: BandwidthMetric::unknown(),
            pcie: None,
            memory: DeviceMemoryDomain {
                total_bytes: host.total_bytes,
                free_bytes: host.free_bytes,
                local_reserve_bytes: host.reserve_bytes,
                safety_floor_bytes: host.reserve_bytes,
                is_unified_with_host: true,
            },
            supports_async: false,
            supports_events: false,
            supports_pinned_host: false,
            available: true,
        });

        let gpu_ids: Vec<(DeviceId, DeviceClass, Option<PcieLinkInfo>)> = devices
            .iter()
            .filter(|d| d.class != DeviceClass::Cpu)
            .map(|d| (d.id, d.class, d.pcie))
            .collect();
        let mut peer_links = Vec::new();
        for &(gid, gclass, gpcie) in &gpu_ids {
            let (kind, bw) = if matches!(gclass, DeviceClass::IntegratedGpu | DeviceClass::UmaSoc) {
                (PeerLinkKind::UmaZeroCopy, BandwidthMetric::unknown())
            } else {
                (
                    PeerLinkKind::HostStagedFallback,
                    gpcie
                        .map(|p| p.max_bw)
                        .unwrap_or_else(BandwidthMetric::unknown),
                )
            };
            for (src, dst) in [(gid, cpu_id), (cpu_id, gid)] {
                peer_links.push(PeerLink {
                    src,
                    dst,
                    kind,
                    p2p_verified: false,
                    nvlink_verified: false,
                    bw,
                    latency_us: None,
                    numa_hops: 0,
                });
            }
        }
        for i in 0..gpu_ids.len() {
            for j in 0..gpu_ids.len() {
                if i != j {
                    peer_links.push(PeerLink {
                        src: gpu_ids[i].0,
                        dst: gpu_ids[j].0,
                        kind: PeerLinkKind::HostStagedFallback,
                        p2p_verified: false,
                        nvlink_verified: false,
                        bw: BandwidthMetric::unknown(),
                        latency_us: None,
                        numa_hops: 0,
                    });
                }
            }
        }
        Self {
            host,
            devices,
            peer_links,
        }
    }

    pub fn validate(&self) -> Result<(), TopologyError> {
        if self.host.free_bytes > self.host.total_bytes
            || self.host.reserve_bytes > self.host.total_bytes
            || self.host.numa_nodes == 0
        {
            return Err(TopologyError::InvalidHostMemory {
                reason: format!(
                    "host memory invalid (total={}, free={}, reserve={}, numa={})",
                    self.host.total_bytes,
                    self.host.free_bytes,
                    self.host.reserve_bytes,
                    self.host.numa_nodes
                ),
            });
        }
        self.host.measured_bw.validate("host.measured_bw")?;

        let mut seen_ids = BTreeMap::new();
        for d in &self.devices {
            if seen_ids.insert(d.id, d.class).is_some() {
                return Err(TopologyError::DuplicateDeviceId(d.id));
            }
            let expects_unified = !matches!(d.class, DeviceClass::DiscreteGpu);
            if d.memory.is_unified_with_host != expects_unified {
                return Err(TopologyError::DeviceClassMemoryMismatch {
                    id: d.id,
                    class: d.class,
                    is_unified_with_host: d.memory.is_unified_with_host,
                });
            }
            let m = &d.memory;
            if m.free_bytes > m.total_bytes
                || m.local_reserve_bytes > m.total_bytes
                || m.safety_floor_bytes > m.total_bytes
            {
                return Err(TopologyError::InvalidDeviceMemory {
                    id: d.id,
                    reason: format!(
                        "bounds violated (total={}, free={}, reserve={}, floor={})",
                        m.total_bytes, m.free_bytes, m.local_reserve_bytes, m.safety_floor_bytes
                    ),
                });
            }
            if m.is_unified_with_host
                && (m.total_bytes > self.host.total_bytes || m.free_bytes > self.host.free_bytes)
            {
                return Err(TopologyError::UmaDoubleCount {
                    id: d.id,
                    reason: format!(
                        "UMA (total={}, free={}) exceeds host RAM (total={}, free={})",
                        m.total_bytes, m.free_bytes, self.host.total_bytes, self.host.free_bytes
                    ),
                });
            }
            d.mem_bw.validate(&format!("device({}).mem_bw", d.id))?;
            if let Some(t) = d
                .compute_tflops_fp16
                .filter(|v| !v.is_finite() || *v <= 0.0)
            {
                return Err(TopologyError::InvalidMetric {
                    context: format!("device({}).compute_tflops_fp16", d.id),
                    reason: format!("expected finite positive TFLOPS, got {t}"),
                });
            }
            if let Some(pcie) = d.pcie {
                pcie.max_bw
                    .validate(&format!("device({}).pcie.max_bw", d.id))?;
                pcie.current_bw
                    .validate(&format!("device({}).pcie.current_bw", d.id))?;
            }
        }

        let mut seen_edges = BTreeSet::new();
        for link in &self.peer_links {
            link.validate_standalone()?;
            if !seen_ids.contains_key(&link.src) || !seen_ids.contains_key(&link.dst) {
                return Err(TopologyError::DanglingPeerLink {
                    src: link.src,
                    dst: link.dst,
                });
            }
            if !seen_edges.insert((link.src, link.dst)) {
                return Err(TopologyError::InvalidPeerLink {
                    src: link.src,
                    dst: link.dst,
                    reason: "duplicate directed peer link".into(),
                });
            }
        }
        Ok(())
    }

    pub fn device(&self, id: DeviceId) -> Option<&DeviceNode> {
        self.devices.iter().find(|d| d.id == id)
    }
    pub fn gpu_devices(&self) -> Vec<&DeviceNode> {
        self.devices
            .iter()
            .filter(|d| d.available && d.class != DeviceClass::Cpu)
            .collect()
    }
    pub fn cpu_device(&self) -> Option<&DeviceNode> {
        self.devices
            .iter()
            .find(|d| d.available && d.class == DeviceClass::Cpu)
    }
    pub fn peer_link(&self, src: DeviceId, dst: DeviceId) -> Option<&PeerLink> {
        self.peer_links
            .iter()
            .find(|l| l.src == src && l.dst == dst)
    }
    pub fn usable_device_bytes(&self, id: DeviceId) -> Option<u64> {
        self.device(id).map(|d| d.memory.usable_bytes())
    }

    /// Informational sum of usable VRAM across *available discrete* GPUs only.
    ///
    /// WARNING: NOT a unified allocatable memory pool! Every placement checks devices individually.
    pub fn total_usable_discrete_vram_sum_informational(&self) -> u64 {
        self.devices
            .iter()
            .filter(|d| d.available && d.class == DeviceClass::DiscreteGpu)
            .fold(0u64, |acc, d| acc.saturating_add(d.memory.usable_bytes()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw_discovery::providers::normalize_pci_bus_id;

    fn rank_backend(kind: GpuBackendKind) -> u8 {
        match kind {
            GpuBackendKind::Cuda => 3,
            GpuBackendKind::Rocm | GpuBackendKind::Metal => 2,
            GpuBackendKind::Vulkan => 1,
            GpuBackendKind::Sycl | GpuBackendKind::Unknown | GpuBackendKind::CpuOnly => 0,
        }
    }

    fn dedup_and_sort_gpus(
        mut gpus: Vec<(GpuBackendKind, &str, bool, u64, u64)>,
    ) -> Vec<(GpuBackendKind, String, bool, u64, u64)> {
        let mut by_pci: BTreeMap<String, (GpuBackendKind, String, bool, u64, u64)> =
            BTreeMap::new();
        for (kind, pci, is_uma, free, total) in gpus.drain(..) {
            if kind == GpuBackendKind::CpuOnly {
                continue;
            }
            let norm = normalize_pci_bus_id(pci);
            let entry = (kind, norm.clone(), is_uma, free, total);
            match by_pci.get(&norm) {
                Some(prev) if rank_backend(prev.0) >= rank_backend(kind) => {}
                _ => {
                    by_pci.insert(norm, entry);
                }
            }
        }
        let mut out: Vec<_> = by_pci.into_values().collect();
        out.sort_by(|a, b| {
            rank_backend(b.0)
                .cmp(&rank_backend(a.0))
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| b.4.cmp(&a.4))
                .then_with(|| a.1.cmp(&b.1))
        });
        out
    }

    #[test]
    fn topology_dedup_2_and_4_gpu_matches_z9_contract() {
        let d2 = dedup_and_sort_gpus(vec![
            (GpuBackendKind::Vulkan, "01:00.0", false, 3000, 4000),
            (GpuBackendKind::Cuda, "00000000:01:00.0", false, 3000, 4000),
            (GpuBackendKind::CpuOnly, "", false, 16000, 32000),
            (GpuBackendKind::Cuda, "0000:02:00.0", false, 6000, 8000),
            (GpuBackendKind::Vulkan, "02:00.0", false, 6000, 8000),
        ]);
        assert_eq!(d2.len(), 2);
        assert_eq!(d2[0].0, GpuBackendKind::Cuda);
        assert_eq!(d2[0].1, "0000:02:00.0");
        assert_eq!(d2[1].0, GpuBackendKind::Cuda);
        assert_eq!(d2[1].1, "0000:01:00.0");
        let mem0 = DeviceMemoryDomain {
            total_bytes: d2[0].4,
            free_bytes: d2[0].3,
            local_reserve_bytes: 512,
            safety_floor_bytes: 512,
            is_unified_with_host: false,
        };
        assert_eq!(mem0.usable_bytes(), 5488);
        let mem1 = DeviceMemoryDomain {
            total_bytes: d2[1].4,
            free_bytes: d2[1].3,
            local_reserve_bytes: 512,
            safety_floor_bytes: 512,
            is_unified_with_host: false,
        };
        assert_eq!(mem1.usable_bytes(), 2488);

        let d4 = dedup_and_sort_gpus(vec![
            (GpuBackendKind::Cuda, "0000:04:00.0", false, 200, 4000),
            (GpuBackendKind::Vulkan, "04:00.0", false, 200, 4000),
            (GpuBackendKind::Cuda, "0000:01:00.0", false, 8000, 8000),
            (GpuBackendKind::Cuda, "0000:02:00.0", false, 4000, 8000),
            (GpuBackendKind::Vulkan, "0000:05:00.0", true, 16000, 16000),
        ]);
        assert_eq!(d4.len(), 4);
        assert_eq!(d4[0].1, "0000:01:00.0");
        assert_eq!(d4[1].1, "0000:02:00.0");
        assert_eq!(d4[2].1, "0000:04:00.0");
        let mem_sat = DeviceMemoryDomain {
            total_bytes: d4[2].4,
            free_bytes: d4[2].3,
            local_reserve_bytes: 1000,
            safety_floor_bytes: 1000,
            is_unified_with_host: false,
        };
        assert_eq!(mem_sat.usable_bytes(), 0);
        assert!(d4[3].2);
    }
}
