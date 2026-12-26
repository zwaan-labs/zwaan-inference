//! Deterministic synthetic multi-GPU allocator simulator and 15-scenario validation suite (Z9.5).
//!
//! All results carry `workload_kind = "synthetic_test"`,
//! `throughput_basis = "analytical_estimate_not_measured"`, and
//! `physical_multi_gpu_verified = false`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::hw_discovery::GpuBackendKind;

use super::cost_model::{ModelWorkloadSpec, COST_MODEL_BASIS};
use super::placement::{
    plan_multi_device_placement, ExplicitPlacementOverrides, MultiDevicePlacementPlan,
    PlacementStrategy,
};
use super::topology::{
    BandwidthMetric, DeviceClass, DeviceId, DeviceMemoryDomain, DeviceNode, HardwareTopology,
    HostMemoryDomain, PcieLinkInfo, PeerLink, PeerLinkKind, BYTES_PER_GIB, BYTES_PER_MIB,
};

pub const SYNTHETIC_MATRIX_SCHEMA_VERSION: &str = "zwaan.z9.synthetic_matrix.v1";
pub const SYNTHETIC_WORKLOAD_KIND: &str = "synthetic_test";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationReceipt {
    pub allocated_per_device: Vec<(DeviceId, u64)>,
    pub host_shared_allocated_bytes: u64,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("allocation failed on {failed_device:?}: {reason} (leaked_bytes={leaked_bytes})")]
pub struct AllocSimError {
    pub reason: String,
    pub failed_device: Option<DeviceId>,
    pub leaked_bytes: u64,
}

/// Deterministic transactional per-device allocator enforcing reserves and atomic rollback.
pub struct DeviceAllocatorSim {
    device_budgets: BTreeMap<DeviceId, u64>,
    device_unified: BTreeMap<DeviceId, bool>,
    device_allocated: BTreeMap<DeviceId, u64>,
    host_shared_budget: u64,
    host_shared_allocated: u64,
}

impl DeviceAllocatorSim {
    pub fn new(topo: &HardwareTopology) -> Self {
        let mut device_budgets = BTreeMap::new();
        let mut device_unified = BTreeMap::new();
        let mut device_allocated = BTreeMap::new();
        for d in &topo.devices {
            device_budgets.insert(d.id, d.memory.usable_bytes());
            device_unified.insert(d.id, d.memory.is_unified_with_host);
            device_allocated.insert(d.id, 0);
        }
        Self {
            device_budgets,
            device_unified,
            device_allocated,
            host_shared_budget: topo.host.usable_bytes(),
            host_shared_allocated: 0,
        }
    }

    pub fn total_allocated_bytes(&self) -> u64 {
        self.device_allocated
            .values()
            .fold(0u64, |acc, &v| acc.saturating_add(v))
    }

    pub fn device_allocated_bytes(&self, id: DeviceId) -> u64 {
        self.device_allocated.get(&id).copied().unwrap_or(0)
    }

    pub fn release_all(&mut self) {
        self.device_allocated.values_mut().for_each(|v| *v = 0);
        self.host_shared_allocated = 0;
    }

    /// Transactionally allocate `plan`; rolls back atomically on error or injected failure (`leaked_bytes == 0`).
    pub fn allocate_plan(
        &mut self,
        plan: &MultiDevicePlacementPlan,
        fail_after_device: Option<DeviceId>,
    ) -> Result<AllocationReceipt, AllocSimError> {
        let baseline = self.total_allocated_bytes();
        let mut journal: Vec<(DeviceId, u64, bool)> = Vec::new();
        let mut spill = 0u64;
        let rollback = |sim: &mut Self, log: Vec<(DeviceId, u64, bool)>, sp: u64| -> u64 {
            for (id, bytes, unified) in log.into_iter().rev() {
                if let Some(slot) = sim.device_allocated.get_mut(&id) {
                    *slot = slot.saturating_sub(bytes);
                }
                if unified {
                    sim.host_shared_allocated = sim.host_shared_allocated.saturating_sub(bytes);
                }
            }
            sim.host_shared_allocated = sim.host_shared_allocated.saturating_sub(sp);
            sim.total_allocated_bytes().saturating_sub(baseline)
        };

        if plan.cost.host_spill_bytes > 0 {
            let next = self
                .host_shared_allocated
                .saturating_add(plan.cost.host_spill_bytes);
            if next > self.host_shared_budget {
                let leaked_bytes = rollback(self, journal, spill);
                return Err(AllocSimError {
                    reason: format!("host spill {next} > budget {}", self.host_shared_budget),
                    failed_device: None,
                    leaked_bytes,
                });
            }
            self.host_shared_allocated = next;
            spill = plan.cost.host_spill_bytes;
        }

        let mut allocated_per_device = Vec::with_capacity(plan.assignments.len());
        for a in &plan.assignments {
            let req = a
                .weight_bytes
                .saturating_add(a.kv_bytes)
                .saturating_add(a.workspace_bytes);
            let Some(&budget) = self.device_budgets.get(&a.device_id) else {
                let leaked_bytes = rollback(self, journal, spill);
                return Err(AllocSimError {
                    reason: format!("unknown device {}", a.device_id),
                    failed_device: Some(a.device_id),
                    leaked_bytes,
                });
            };
            let cur = self.device_allocated_bytes(a.device_id);
            if cur.saturating_add(req) > budget {
                let leaked_bytes = rollback(self, journal, spill);
                return Err(AllocSimError {
                    reason: format!("device budget exceeded: {cur} + {req} > {budget}"),
                    failed_device: Some(a.device_id),
                    leaked_bytes,
                });
            }
            let unified = self
                .device_unified
                .get(&a.device_id)
                .copied()
                .unwrap_or(false);
            if unified && self.host_shared_allocated.saturating_add(req) > self.host_shared_budget {
                let leaked_bytes = rollback(self, journal, spill);
                return Err(AllocSimError {
                    reason: format!(
                        "unified host budget exceeded: {} + {req} > {}",
                        self.host_shared_allocated, self.host_shared_budget
                    ),
                    failed_device: Some(a.device_id),
                    leaked_bytes,
                });
            }
            *self.device_allocated.entry(a.device_id).or_insert(0) = cur.saturating_add(req);
            if unified {
                self.host_shared_allocated = self.host_shared_allocated.saturating_add(req);
            }
            journal.push((a.device_id, req, unified));
            allocated_per_device.push((a.device_id, req));
            if fail_after_device == Some(a.device_id) {
                let leaked_bytes = rollback(self, journal, spill);
                return Err(AllocSimError {
                    reason: format!("injected mid-plan failure after {}", a.device_id),
                    failed_device: Some(a.device_id),
                    leaked_bytes,
                });
            }
        }
        Ok(AllocationReceipt {
            allocated_per_device,
            host_shared_allocated_bytes: self.host_shared_allocated,
        })
    }
}

#[derive(Debug, Clone)]
pub struct SyntheticScenario {
    pub name: &'static str,
    pub description: &'static str,
    pub topology: HardwareTopology,
    pub workload: ModelWorkloadSpec,
    pub overrides: ExplicitPlacementOverrides,
    pub inject_failure_after_device: Option<DeviceId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyntheticScenarioResult {
    pub name: String,
    pub description: String,
    pub selected_strategy: Option<PlacementStrategy>,
    pub assigned_devices: Vec<DeviceId>,
    pub single_gpu_fast_path: bool,
    pub estimated_total_ms: Option<f64>,
    pub cost_basis: String,
    pub memory_cap_passed: bool,
    pub uma_no_double_count_passed: bool,
    pub p2p_honesty_passed: bool,
    pub rollback_leaked_bytes: Option<u64>,
    pub all_checks_passed: bool,
    pub selected_reason: Option<String>,
    pub rejected_count: usize,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyntheticSimulationReport {
    pub schema_version: String,
    pub workload_kind: String,
    pub throughput_basis: String,
    pub physical_multi_gpu_verified: bool,
    pub scenario_count: usize,
    pub all_invariants_passed: bool,
    pub scenarios: Vec<SyntheticScenarioResult>,
}

fn host_domain(total_gib: u64, free_gib: u64, reserve_gib: u64, ddr_gbs: f64) -> HostMemoryDomain {
    HostMemoryDomain {
        total_bytes: total_gib * BYTES_PER_GIB,
        free_bytes: free_gib * BYTES_PER_GIB,
        reserve_bytes: reserve_gib * BYTES_PER_GIB,
        numa_nodes: 1,
        measured_bw: BandwidthMetric::measured(ddr_gbs),
    }
}

fn cpu_node(id: DeviceId, host: &HostMemoryDomain) -> DeviceNode {
    DeviceNode {
        id,
        name: "Synthetic Host CPU".into(),
        class: DeviceClass::Cpu,
        backend: GpuBackendKind::CpuOnly,
        pci_bus_id: None,
        numa_node: Some(0),
        compute_tflops_fp16: Some(1.0),
        mem_bw: host.measured_bw,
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
    }
}

#[allow(clippy::too_many_arguments)]
fn dgpu(
    id: u32,
    name: &str,
    total_gib: u64,
    free_gib: u64,
    res_mib: u64,
    bw: f64,
    tflops: f64,
    gen: u8,
    width: u8,
    pcie_bw: f64,
) -> DeviceNode {
    DeviceNode {
        id: DeviceId(id),
        name: name.into(),
        class: DeviceClass::DiscreteGpu,
        backend: GpuBackendKind::Cuda,
        pci_bus_id: Some(format!("0000:0{}:00.0", id + 1)),
        numa_node: Some(0),
        compute_tflops_fp16: Some(tflops),
        mem_bw: BandwidthMetric::measured(bw),
        pcie: Some(PcieLinkInfo {
            gen,
            width,
            max_bw: BandwidthMetric::theoretical_derated(pcie_bw),
            current_bw: BandwidthMetric::theoretical_derated(pcie_bw),
        }),
        memory: DeviceMemoryDomain {
            total_bytes: total_gib * BYTES_PER_GIB,
            free_bytes: free_gib * BYTES_PER_GIB,
            local_reserve_bytes: res_mib * BYTES_PER_MIB,
            safety_floor_bytes: res_mib * BYTES_PER_MIB,
            is_unified_with_host: false,
        },
        supports_async: true,
        supports_events: true,
        supports_pinned_host: true,
        available: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn uma_node(
    id: u32,
    name: &str,
    class: DeviceClass,
    backend: GpuBackendKind,
    total_gib: u64,
    free_gib: u64,
    res_gib: u64,
    bw: f64,
    tflops: f64,
) -> DeviceNode {
    DeviceNode {
        id: DeviceId(id),
        name: name.into(),
        class,
        backend,
        pci_bus_id: (class == DeviceClass::IntegratedGpu).then(|| "0000:00:02.0".into()),
        numa_node: Some(0),
        compute_tflops_fp16: Some(tflops),
        mem_bw: BandwidthMetric::measured(bw),
        pcie: None,
        memory: DeviceMemoryDomain {
            total_bytes: total_gib * BYTES_PER_GIB,
            free_bytes: free_gib * BYTES_PER_GIB,
            local_reserve_bytes: res_gib * BYTES_PER_GIB,
            safety_floor_bytes: res_gib * BYTES_PER_GIB,
            is_unified_with_host: true,
        },
        supports_async: true,
        supports_events: true,
        supports_pinned_host: false,
        available: true,
    }
}

fn dense(
    n_layers: usize,
    weight_mib: u64,
    hidden: usize,
    prompt: u32,
    gen: u32,
    batch: u32,
) -> ModelWorkloadSpec {
    ModelWorkloadSpec {
        n_layers,
        n_head_kv: 8,
        head_dim_k: 64,
        head_dim_v: 64,
        hidden_size: hidden,
        total_weight_bytes: weight_mib * BYTES_PER_MIB,
        per_layer_weight_bytes: Vec::new(),
        is_moe: false,
        n_experts: 0,
        active_experts: 0,
        expert_bytes_per_layer: 0,
        kv_bytes_per_token_per_layer: 0,
        prompt_tokens: prompt,
        gen_tokens: gen,
        batch_size: batch,
        concurrency: 1,
    }
}

fn mesh(
    ids: &[u32],
    kind: PeerLinkKind,
    p2p: bool,
    nvlink: bool,
    bw_gbs: f64,
    lat_us: f64,
) -> Vec<PeerLink> {
    let mut links = Vec::new();
    for &a in ids {
        for &b in ids {
            if a == b {
                continue;
            }
            links.push(PeerLink {
                src: DeviceId(a),
                dst: DeviceId(b),
                kind,
                p2p_verified: p2p,
                nvlink_verified: nvlink,
                bw: if kind == PeerLinkKind::Unavailable {
                    BandwidthMetric::unknown()
                } else {
                    BandwidthMetric::measured(bw_gbs)
                },
                latency_us: (kind != PeerLinkKind::Unavailable).then_some(lat_us),
                numa_hops: u8::from(kind == PeerLinkKind::PcieRootComplex),
            });
        }
    }
    links
}

fn scenario(
    name: &'static str,
    description: &'static str,
    host: HostMemoryDomain,
    mut devices: Vec<DeviceNode>,
    peer_links: Vec<PeerLink>,
    workload: ModelWorkloadSpec,
    fail_after: Option<DeviceId>,
) -> SyntheticScenario {
    devices.push(cpu_node(DeviceId(devices.len() as u32), &host));
    SyntheticScenario {
        name,
        description,
        topology: HardwareTopology {
            host,
            devices,
            peer_links,
        },
        workload,
        overrides: ExplicitPlacementOverrides::default(),
        inject_failure_after_device: fail_after,
    }
}

/// Canonical 15-scenario synthetic validation matrix (never claims physical multi-GPU proof).
pub fn canonical_synthetic_scenarios() -> Vec<SyntheticScenario> {
    let mut quad_moe = dense(48, 220_000, 8192, 512, 64, 2);
    quad_moe.is_moe = true;
    quad_moe.n_experts = 8;
    quad_moe.active_experts = 2;
    quad_moe.expert_bytes_per_layer = 3_800 * BYTES_PER_MIB;

    vec![
        scenario(
            "cpu_only",
            "CPU-only 32 GiB host running 4.5 GiB model",
            host_domain(32, 24, 4, 45.0),
            Vec::new(),
            Vec::new(),
            dense(32, 4608, 4096, 256, 64, 1),
            None,
        ),
        scenario(
            "single_4gb",
            "Single 4 GiB dGPU fast path on 2.0 GiB model",
            host_domain(16, 12, 2, 35.0),
            vec![dgpu(0, "Synth dGPU 4GB", 4, 4, 256, 192.0, 12.0, 4, 4, 6.4)],
            Vec::new(),
            dense(24, 2048, 2048, 256, 64, 1),
            None,
        ),
        scenario(
            "dual_4_4gb",
            "Dual 4 GiB dGPUs splitting 4.6 GiB model",
            host_domain(32, 24, 4, 45.0),
            vec![
                dgpu(0, "dGPU 4GB A", 4, 4, 256, 192.0, 12.0, 3, 8, 6.4),
                dgpu(1, "dGPU 4GB B", 4, 4, 256, 192.0, 12.0, 3, 8, 6.4),
            ],
            mesh(
                &[0, 1],
                PeerLinkKind::HostStagedFallback,
                false,
                false,
                5.5,
                22.0,
            ),
            dense(32, 4710, 4096, 256, 64, 1),
            None,
        ),
        scenario(
            "asym_4_8gb",
            "Asymmetric 4+8 GiB dGPUs splitting 8.5 GiB model",
            host_domain(32, 24, 4, 45.0),
            vec![
                dgpu(0, "dGPU 4GB", 4, 4, 256, 192.0, 12.0, 3, 8, 6.4),
                dgpu(1, "dGPU 8GB", 8, 8, 512, 320.0, 24.0, 4, 8, 12.8),
            ],
            mesh(
                &[0, 1],
                PeerLinkKind::PcieDirectP2p,
                true,
                false,
                11.0,
                12.0,
            ),
            dense(36, 8704, 4096, 256, 64, 1),
            None,
        ),
        scenario(
            "asym_8_12gb",
            "Asymmetric 8+12 GiB dGPUs splitting 15 GiB model",
            host_domain(64, 48, 6, 55.0),
            vec![
                dgpu(0, "dGPU 8GB", 8, 8, 512, 360.0, 28.0, 4, 8, 12.8),
                dgpu(1, "dGPU 12GB", 12, 12, 512, 504.0, 40.0, 4, 16, 25.6),
            ],
            mesh(
                &[0, 1],
                PeerLinkKind::PcieDirectP2p,
                true,
                false,
                18.0,
                10.0,
            ),
            dense(40, 15360, 5120, 256, 64, 1),
            None,
        ),
        scenario(
            "asym_12_24gb",
            "Asymmetric 12+24 GiB dGPUs splitting 26 GiB model",
            host_domain(64, 48, 6, 60.0),
            vec![
                dgpu(0, "dGPU 12GB", 12, 12, 512, 504.0, 40.0, 4, 16, 25.6),
                dgpu(1, "dGPU 24GB", 24, 24, 512, 936.0, 82.0, 4, 16, 25.6),
            ],
            mesh(&[0, 1], PeerLinkKind::PcieSwitch, true, false, 22.0, 7.0),
            dense(48, 26624, 6144, 512, 64, 1),
            None,
        ),
        scenario(
            "dual_24_24gb",
            "Dual 24 GiB dGPUs with verified NVLink on 32 GiB model",
            host_domain(128, 96, 8, 80.0),
            vec![
                dgpu(0, "dGPU 24GB A", 24, 24, 512, 936.0, 82.0, 4, 16, 25.6),
                dgpu(1, "dGPU 24GB B", 24, 24, 512, 936.0, 82.0, 4, 16, 25.6),
            ],
            mesh(&[0, 1], PeerLinkKind::NvLink, true, true, 450.0, 2.5),
            dense(48, 32768, 6144, 1024, 128, 2),
            None,
        ),
        scenario(
            "dual_48_48gb",
            "Dual 48 GiB dGPUs with verified NVLink on 64 GiB model",
            host_domain(256, 192, 16, 120.0),
            vec![
                dgpu(0, "dGPU 48GB A", 48, 48, 1024, 864.0, 91.0, 4, 16, 25.6),
                dgpu(1, "dGPU 48GB B", 48, 48, 1024, 864.0, 91.0, 4, 16, 25.6),
            ],
            mesh(&[0, 1], PeerLinkKind::NvLink, true, true, 600.0, 2.2),
            dense(64, 65536, 8192, 512, 64, 2),
            None,
        ),
        scenario(
            "quad_80_80gb",
            "Quad 80 GiB dGPUs with verified NVLink serving 220 GiB MoE",
            host_domain(512, 384, 32, 200.0),
            vec![
                dgpu(0, "dGPU 80GB 0", 80, 80, 1024, 2000.0, 312.0, 5, 16, 51.2),
                dgpu(1, "dGPU 80GB 1", 80, 80, 1024, 2000.0, 312.0, 5, 16, 51.2),
                dgpu(2, "dGPU 80GB 2", 80, 80, 1024, 2000.0, 312.0, 5, 16, 51.2),
                dgpu(3, "dGPU 80GB 3", 80, 80, 1024, 2000.0, 312.0, 5, 16, 51.2),
            ],
            mesh(&[0, 1, 2, 3], PeerLinkKind::NvLink, true, true, 900.0, 1.8),
            quad_moe,
            None,
        ),
        scenario(
            "uma_128gb",
            "128 GiB unified-memory SoC (never double-counted)",
            host_domain(128, 112, 16, 400.0),
            vec![uma_node(
                0,
                "Synth UMA SoC 128GB",
                DeviceClass::UmaSoc,
                GpuBackendKind::Metal,
                128,
                112,
                16,
                400.0,
                28.0,
            )],
            Vec::new(),
            dense(64, 44000, 8192, 512, 64, 1),
            None,
        ),
        scenario(
            "igpu_plus_dgpu",
            "8 GiB dGPU plus UMA iGPU (dGPU fast path, no pooling)",
            host_domain(32, 22, 4, 48.0),
            vec![
                dgpu(0, "dGPU 8GB", 8, 7, 512, 320.0, 22.0, 4, 8, 12.8),
                uma_node(
                    1,
                    "Synth iGPU",
                    DeviceClass::IntegratedGpu,
                    GpuBackendKind::Vulkan,
                    16,
                    12,
                    2,
                    42.0,
                    3.0,
                ),
            ],
            Vec::new(),
            dense(24, 2400, 2560, 256, 64, 1),
            None,
        ),
        scenario(
            "p2p_unavailable",
            "Dual 12 GiB GPUs with unavailable P2P and misleading NVLink names",
            host_domain(64, 48, 6, 55.0),
            vec![
                dgpu(
                    0,
                    "NVIDIA H100 NVLink",
                    12,
                    12,
                    512,
                    480.0,
                    40.0,
                    4,
                    8,
                    12.8,
                ),
                dgpu(
                    1,
                    "NVIDIA H100 NVLink",
                    12,
                    12,
                    512,
                    480.0,
                    40.0,
                    4,
                    8,
                    12.8,
                ),
            ],
            mesh(&[0, 1], PeerLinkKind::Unavailable, false, false, 0.0, 0.0),
            dense(40, 15360, 4096, 256, 64, 1),
            None,
        ),
        scenario(
            "unequal_bandwidth",
            "Equal 16 GiB GPUs with unequal memory BW and root-complex link",
            host_domain(64, 48, 6, 55.0),
            vec![
                dgpu(0, "dGPU 16GB Fast", 16, 16, 512, 600.0, 55.0, 4, 16, 25.6),
                dgpu(1, "dGPU 16GB Slow", 16, 16, 512, 180.0, 18.0, 3, 4, 3.2),
            ],
            mesh(
                &[0, 1],
                PeerLinkKind::PcieRootComplex,
                false,
                false,
                3.2,
                28.0,
            ),
            dense(44, 22528, 5120, 256, 64, 1),
            None,
        ),
        scenario(
            "device_memory_pressure",
            "8 GiB dGPU under heavy pressure (only 1 GiB free)",
            host_domain(32, 18, 4, 45.0),
            vec![dgpu(
                0,
                "dGPU 8GB Pressured",
                8,
                1,
                512,
                320.0,
                24.0,
                4,
                8,
                12.8,
            )],
            Vec::new(),
            dense(28, 4096, 3072, 256, 64, 1),
            None,
        ),
        scenario(
            "device_failure_and_rollback",
            "Mid-plan failure triggers atomic rollback with 0 leaked bytes",
            host_domain(64, 48, 6, 55.0),
            vec![
                dgpu(0, "dGPU 8GB A", 8, 8, 512, 320.0, 24.0, 4, 8, 12.8),
                dgpu(1, "dGPU 8GB B", 8, 8, 512, 320.0, 24.0, 4, 8, 12.8),
            ],
            mesh(
                &[0, 1],
                PeerLinkKind::PcieDirectP2p,
                true,
                false,
                11.0,
                12.0,
            ),
            dense(32, 10240, 4096, 256, 64, 1),
            Some(DeviceId(0)),
        ),
    ]
}

/// Run all 15 synthetic scenarios and verify memory-cap, UMA, P2P-honesty, and rollback invariants.
pub fn run_synthetic_matrix() -> SyntheticSimulationReport {
    let mut results = Vec::new();
    let mut all_ok = true;
    for sc in canonical_synthetic_scenarios() {
        let topo = &sc.topology;
        let uma_ok = topo.devices.iter().all(|d| {
            !d.memory.is_unified_with_host
                || (d.memory.total_bytes <= topo.host.total_bytes
                    && d.memory.free_bytes <= topo.host.free_bytes)
        }) && (topo
            .devices
            .iter()
            .any(|o| o.class == DeviceClass::DiscreteGpu)
            || topo.total_usable_discrete_vram_sum_informational() == 0);
        match plan_multi_device_placement(topo, &sc.workload, &sc.overrides) {
            Ok(plan) => {
                let assigned_devices: Vec<DeviceId> =
                    plan.assignments.iter().map(|a| a.device_id).collect();
                let mem_cap_ok = plan.assignments.iter().all(|a| {
                    let req = a
                        .weight_bytes
                        .saturating_add(a.kv_bytes)
                        .saturating_add(a.workspace_bytes);
                    topo.usable_device_bytes(a.device_id)
                        .is_some_and(|usable| req <= usable)
                });
                let mut p2p_honesty_ok = true;
                for &a in &assigned_devices {
                    for &b in &assigned_devices {
                        if a != b {
                            if let Some(l) = topo.peer_link(a, b) {
                                if l.kind == PeerLinkKind::Unavailable
                                    || (l.nvlink_verified && l.kind != PeerLinkKind::NvLink)
                                {
                                    p2p_honesty_ok = false;
                                }
                            }
                        }
                    }
                }
                let gpu_count = assigned_devices
                    .iter()
                    .filter(|&&id| topo.device(id).is_some_and(|d| d.class != DeviceClass::Cpu))
                    .count();
                if sc.name == "p2p_unavailable" && gpu_count > 1 {
                    p2p_honesty_ok = false;
                }
                let mut sim = DeviceAllocatorSim::new(topo);
                let (alloc_ok, rollback_leaked_bytes) =
                    if let Some(fail_dev) = sc.inject_failure_after_device {
                        match sim.allocate_plan(&plan, Some(fail_dev)) {
                            Ok(_) => (false, None),
                            Err(e) => (
                                e.leaked_bytes == 0 && sim.total_allocated_bytes() == 0,
                                Some(e.leaked_bytes),
                            ),
                        }
                    } else {
                        match sim.allocate_plan(&plan, None) {
                            Ok(_) => (true, None),
                            Err(e) => (false, Some(e.leaked_bytes)),
                        }
                    };
                let ok = mem_cap_ok
                    && uma_ok
                    && p2p_honesty_ok
                    && alloc_ok
                    && plan.cost.basis == COST_MODEL_BASIS;
                all_ok &= ok;
                results.push(SyntheticScenarioResult {
                    name: sc.name.into(),
                    description: sc.description.into(),
                    selected_strategy: Some(plan.strategy),
                    assigned_devices,
                    single_gpu_fast_path: plan.single_gpu_fast_path,
                    estimated_total_ms: Some(plan.cost.estimated_total_ms),
                    cost_basis: plan.cost.basis.into(),
                    memory_cap_passed: mem_cap_ok && alloc_ok,
                    uma_no_double_count_passed: uma_ok,
                    p2p_honesty_passed: p2p_honesty_ok,
                    rollback_leaked_bytes,
                    all_checks_passed: ok,
                    selected_reason: Some(plan.selected_reason),
                    rejected_count: plan.rejected_candidates.len(),
                    error: None,
                });
            }
            Err(err) => {
                all_ok = false;
                results.push(SyntheticScenarioResult {
                    name: sc.name.into(),
                    description: sc.description.into(),
                    selected_strategy: None,
                    assigned_devices: Vec::new(),
                    single_gpu_fast_path: false,
                    estimated_total_ms: None,
                    cost_basis: COST_MODEL_BASIS.into(),
                    memory_cap_passed: false,
                    uma_no_double_count_passed: uma_ok,
                    p2p_honesty_passed: false,
                    rollback_leaked_bytes: None,
                    all_checks_passed: false,
                    selected_reason: None,
                    rejected_count: 0,
                    error: Some(err.to_string()),
                });
            }
        }
    }
    SyntheticSimulationReport {
        schema_version: SYNTHETIC_MATRIX_SCHEMA_VERSION.into(),
        workload_kind: SYNTHETIC_WORKLOAD_KIND.into(),
        throughput_basis: COST_MODEL_BASIS.into(),
        physical_multi_gpu_verified: false,
        scenario_count: results.len(),
        all_invariants_passed: all_ok,
        scenarios: results,
    }
}
