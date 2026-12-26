//! Analytical multi-device cost model (Z9.2).
//!
//! All latency and throughput numbers emitted by this module are explicitly tagged
//! `basis = "analytical_estimate_not_measured"`. They are deterministic planning
//! estimates, NOT hardware benchmark measurements.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::topology::{DeviceClass, DeviceId, HardwareTopology, PeerLinkKind, BYTES_PER_MIB};

pub const COST_MODEL_BASIS: &str = "analytical_estimate_not_measured";

const DEFAULT_DISCRETE_VRAM_BW_GBS: f64 = 180.0;
const DEFAULT_IGPU_BW_GBS: f64 = 45.0;
const DEFAULT_HOST_DDR_BW_GBS: f64 = 32.0;
const DEFAULT_UNVERIFIED_LINK_BW_GBS: f64 = 6.0;
const DEFAULT_UNVERIFIED_LINK_LATENCY_US: f64 = 25.0;
const DEFAULT_VERIFIED_P2P_LATENCY_US: f64 = 8.0;
const DEFAULT_NVLINK_LATENCY_US: f64 = 3.0;
const DEFAULT_UMA_LATENCY_US: f64 = 5.0;
const DEFAULT_DISCRETE_TFLOPS_FP16: f64 = 25.0;
const DEFAULT_IGPU_TFLOPS_FP16: f64 = 4.0;
const DEFAULT_CPU_TFLOPS_FP16: f64 = 0.8;
const DEFAULT_STAGE_SYNC_US: f64 = 30.0;
const DEFAULT_ALLREDUCE_BARRIER_US: f64 = 12.0;
const PCIE_P2P_ALLREDUCE_BARRIER_US: f64 = 45.0;
const HOST_STAGED_ALLREDUCE_BARRIER_US: f64 = 150.0;
const HOST_STAGED_PENALTY_FACTOR: f64 = 2.0;
const NUMA_HOP_LATENCY_US: f64 = 4.0;
const BASE_GPU_WORKSPACE_BYTES: u64 = 64 * BYTES_PER_MIB;
const BASE_CPU_WORKSPACE_BYTES: u64 = 32 * BYTES_PER_MIB;
const ACTIVATION_ELEM_BYTES: u64 = 2;

fn default_cost_basis() -> &'static str {
    COST_MODEL_BASIS
}

/// Model geometry and serving load used to score candidate placements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelWorkloadSpec {
    pub n_layers: usize,
    pub n_head_kv: usize,
    pub head_dim_k: usize,
    pub head_dim_v: usize,
    pub hidden_size: usize,
    pub total_weight_bytes: u64,
    #[serde(default)]
    pub per_layer_weight_bytes: Vec<u64>,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub n_experts: usize,
    #[serde(default)]
    pub active_experts: usize,
    #[serde(default)]
    pub expert_bytes_per_layer: u64,
    #[serde(default)]
    pub kv_bytes_per_token_per_layer: u64,
    pub prompt_tokens: u32,
    pub gen_tokens: u32,
    pub batch_size: u32,
    pub concurrency: u32,
}

impl ModelWorkloadSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.n_layers == 0 {
            return Err("n_layers must be > 0".into());
        }
        if self.hidden_size == 0 {
            return Err("hidden_size must be > 0".into());
        }
        if self.total_weight_bytes == 0 {
            return Err("total_weight_bytes must be > 0".into());
        }
        if !self.per_layer_weight_bytes.is_empty()
            && self.per_layer_weight_bytes.len() != self.n_layers
        {
            return Err(format!(
                "per_layer_weight_bytes len ({}) != n_layers ({})",
                self.per_layer_weight_bytes.len(),
                self.n_layers
            ));
        }
        if self.is_moe {
            if self.n_experts == 0 {
                return Err("MoE workload requires n_experts > 0".into());
            }
            if self.active_experts == 0 || self.active_experts > self.n_experts {
                return Err(format!(
                    "MoE active_experts ({}) must be in 1..={}",
                    self.active_experts, self.n_experts
                ));
            }
        }
        if self.batch_size == 0 || self.concurrency == 0 {
            return Err("batch_size and concurrency must be >= 1".into());
        }
        Ok(())
    }

    pub fn effective_layer_weights(&self) -> Vec<u64> {
        if !self.per_layer_weight_bytes.is_empty() {
            return self.per_layer_weight_bytes.clone();
        }
        let base = self.total_weight_bytes / (self.n_layers as u64);
        let rem = self.total_weight_bytes % (self.n_layers as u64);
        let mut weights = vec![base; self.n_layers];
        if let Some(last) = weights.last_mut() {
            *last = last.saturating_add(rem);
        }
        weights
    }

    pub fn total_sequences(&self) -> u64 {
        u64::from(self.batch_size.max(1)).saturating_mul(u64::from(self.concurrency.max(1)))
    }

    pub fn max_seq_len(&self) -> u64 {
        u64::from(self.prompt_tokens).saturating_add(u64::from(self.gen_tokens))
    }

    pub fn effective_kv_bytes_per_token_per_layer(&self) -> u64 {
        if self.kv_bytes_per_token_per_layer > 0 {
            return self.kv_bytes_per_token_per_layer;
        }
        (self.n_head_kv as u64)
            .saturating_mul((self.head_dim_k as u64).saturating_add(self.head_dim_v as u64))
            .saturating_mul(ACTIVATION_ELEM_BYTES)
    }

    pub fn kv_bytes_per_layer(&self, tokens: u64) -> u64 {
        self.effective_kv_bytes_per_token_per_layer()
            .saturating_mul(tokens)
            .saturating_mul(self.total_sequences())
    }

    pub fn activation_bytes_per_token(&self) -> u64 {
        (self.hidden_size as u64)
            .saturating_mul(ACTIVATION_ELEM_BYTES)
            .max(ACTIVATION_ELEM_BYTES)
    }

    pub fn active_expert_bytes_per_layer(&self) -> u64 {
        if !self.is_moe || self.n_experts == 0 {
            return 0;
        }
        self.expert_bytes_per_layer
            .saturating_mul(self.active_experts as u64)
            / (self.n_experts as u64)
    }

    pub fn active_bytes_for_layer(&self, total_layer_bytes: u64) -> u64 {
        if !self.is_moe || self.n_experts == 0 {
            return total_layer_bytes;
        }
        let non_expert = total_layer_bytes.saturating_sub(self.expert_bytes_per_layer);
        non_expert.saturating_add(self.active_expert_bytes_per_layer())
    }

    pub fn workspace_bytes_for_device(&self, is_cpu: bool, has_layers: bool) -> u64 {
        if !has_layers {
            return 0;
        }
        let base = if is_cpu {
            BASE_CPU_WORKSPACE_BYTES
        } else {
            BASE_GPU_WORKSPACE_BYTES
        };
        let chunk = u64::from(self.prompt_tokens.clamp(1, 512));
        let act = self
            .activation_bytes_per_token()
            .saturating_mul(chunk)
            .saturating_mul(self.total_sequences())
            .saturating_mul(4);
        base.saturating_add(act)
    }
}

/// Policy controlling where each transformer layer's KV cache resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPlacementPolicy {
    ColocatedWithLayer,
    HostPinned,
    SplitByLayer,
    SingleDevice(DeviceId),
}

/// Execution regime used when estimating synchronization, pipeline bubbles, and collectives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Single,
    Pipeline { microbatches: usize },
    TensorParallel,
    ExpertParallel,
    Hybrid,
}

/// Minimal slice specification passed into [`estimate_placement_cost`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementSlice {
    pub device_id: DeviceId,
    pub layer_count: usize,
    pub weight_bytes: u64,
    pub active_weight_bytes_per_token: u64,
    pub kv_bytes_resident: u64,
    pub workspace_bytes: u64,
    pub expert_share_count: usize,
}

/// Breakdown of analytical prefill, decode, communication, and memory estimates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementCostBreakdown {
    pub prefill_compute_ms: f64,
    pub decode_compute_ms: f64,
    pub transfer_ms: f64,
    pub sync_and_bubble_ms: f64,
    pub total_prefill_ms: f64,
    pub total_decode_step_ms: f64,
    pub estimated_total_ms: f64,
    pub peak_device_residency_bytes: Vec<(DeviceId, u64)>,
    pub kv_growth_bytes_per_device: Vec<(DeviceId, u64)>,
    pub host_spill_bytes: u64,
    #[serde(default = "default_cost_basis", skip_deserializing)]
    pub basis: &'static str,
}

fn round3(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1000.0).round() / 1000.0
    } else {
        f64::INFINITY
    }
}

fn device_mem_bw_gbs(topo: &HardwareTopology, id: DeviceId) -> f64 {
    let Some(dev) = topo.device(id) else {
        return DEFAULT_HOST_DDR_BW_GBS;
    };
    if let (Some(bw), _) = dev.mem_bw.effective_gbs() {
        return bw;
    }
    match dev.class {
        DeviceClass::DiscreteGpu => DEFAULT_DISCRETE_VRAM_BW_GBS,
        DeviceClass::IntegratedGpu | DeviceClass::UmaSoc => topo
            .host
            .measured_bw
            .effective_gbs()
            .0
            .unwrap_or(DEFAULT_IGPU_BW_GBS),
        DeviceClass::Cpu => topo
            .host
            .measured_bw
            .effective_gbs()
            .0
            .unwrap_or(DEFAULT_HOST_DDR_BW_GBS),
    }
}

fn device_tflops_fp16(topo: &HardwareTopology, id: DeviceId) -> f64 {
    let Some(dev) = topo.device(id) else {
        return DEFAULT_CPU_TFLOPS_FP16;
    };
    if let Some(t) = dev
        .compute_tflops_fp16
        .filter(|&v| v.is_finite() && v > 0.0)
    {
        return t;
    }
    match dev.class {
        DeviceClass::DiscreteGpu => DEFAULT_DISCRETE_TFLOPS_FP16,
        DeviceClass::IntegratedGpu | DeviceClass::UmaSoc => DEFAULT_IGPU_TFLOPS_FP16,
        DeviceClass::Cpu => DEFAULT_CPU_TFLOPS_FP16,
    }
}

/// Estimate one-way transfer latency (ms) between `src` and `dst` for `bytes`.
///
/// Enforces the 2x host-staged penalty when `!link.p2p_verified` and not `UmaZeroCopy`.
/// Never inspects device names to infer NVLink or P2P.
pub fn estimate_link_transfer_ms(
    topo: &HardwareTopology,
    src: DeviceId,
    dst: DeviceId,
    bytes: u64,
) -> f64 {
    if src == dst || bytes == 0 {
        return 0.0;
    }
    let Some(link) = topo.peer_link(src, dst) else {
        let bw_gbs = DEFAULT_UNVERIFIED_LINK_BW_GBS;
        let payload_ms = ((bytes as f64) / (bw_gbs * 1e9)) * 1000.0 * HOST_STAGED_PENALTY_FACTOR;
        return payload_ms + (DEFAULT_UNVERIFIED_LINK_LATENCY_US / 1000.0);
    };
    if link.kind == PeerLinkKind::Unavailable {
        return 1e9;
    }
    let default_bw = match link.kind {
        PeerLinkKind::UmaZeroCopy => topo
            .host
            .measured_bw
            .effective_gbs()
            .0
            .unwrap_or(DEFAULT_IGPU_BW_GBS),
        _ => DEFAULT_UNVERIFIED_LINK_BW_GBS,
    };
    let bw_gbs = link.bw.effective_gbs().0.unwrap_or(default_bw).max(0.1);
    let base_lat_us = link.latency_us.unwrap_or_else(|| {
        if link.has_verified_nvlink() {
            DEFAULT_NVLINK_LATENCY_US
        } else if link.kind == PeerLinkKind::UmaZeroCopy {
            DEFAULT_UMA_LATENCY_US
        } else if link.bypasses_host_staging() {
            DEFAULT_VERIFIED_P2P_LATENCY_US
        } else {
            DEFAULT_UNVERIFIED_LINK_LATENCY_US
        }
    });
    let numa_us = f64::from(link.numa_hops) * NUMA_HOP_LATENCY_US;
    // Double payload transfer time when routing through host staging without verified P2P.
    let staged_penalty = if link.bypasses_host_staging() {
        1.0
    } else {
        HOST_STAGED_PENALTY_FACTOR
    };
    let payload_ms = ((bytes as f64) / (bw_gbs * 1e9)) * 1000.0 * staged_penalty;
    payload_ms + ((base_lat_us + numa_us) / 1000.0)
}

/// Deterministically estimate prefill, decode step, transfer, sync, and peak residency.
pub fn estimate_placement_cost(
    topo: &HardwareTopology,
    workload: &ModelWorkloadSpec,
    slices: &[PlacementSlice],
    kv_policy: KvPlacementPolicy,
    mode: ExecutionMode,
) -> PlacementCostBreakdown {
    let total_seq = workload.total_sequences().max(1);
    let prompt_tokens = u64::from(workload.prompt_tokens);
    let gen_tokens = u64::from(workload.gen_tokens);
    let prefill_tok_total = prompt_tokens.saturating_mul(total_seq);
    let act_per_tok = workload.activation_bytes_per_token();

    let mut stage_prefill_ms = Vec::with_capacity(slices.len());
    let mut stage_decode_ms = Vec::with_capacity(slices.len());
    let mut residency_map: BTreeMap<DeviceId, u64> = BTreeMap::new();
    let mut kv_growth_map: BTreeMap<DeviceId, u64> = BTreeMap::new();

    let avg_kv_tokens = prompt_tokens.saturating_add(gen_tokens / 2);
    let total_kv_growth = workload
        .kv_bytes_per_layer(gen_tokens)
        .saturating_mul(workload.n_layers as u64);

    let host_spill_bytes = if kv_policy == KvPlacementPolicy::HostPinned {
        workload
            .kv_bytes_per_layer(workload.max_seq_len())
            .saturating_mul(workload.n_layers as u64)
    } else {
        0
    };

    for s in slices {
        let bw_gbs = device_mem_bw_gbs(topo, s.device_id).max(0.5);
        let tflops = device_tflops_fp16(topo, s.device_id).max(0.05);
        // Compute FLOPs approximated as 2 FLOPs/token/active-byte (analytical ~1 byte/param model).
        let active_bytes = s.active_weight_bytes_per_token as f64;
        let pp_flops = 2.0 * active_bytes * (prefill_tok_total as f64);
        let pp_compute_ms = (pp_flops / (tflops * 1e12)) * 1000.0;
        let pp_mem_ms = (active_bytes / (bw_gbs * 1e9)) * 1000.0;
        stage_prefill_ms.push(pp_compute_ms.max(pp_mem_ms));

        let kv_frac = match mode {
            ExecutionMode::TensorParallel => 1.0 / (slices.len().max(1) as f64),
            _ if workload.n_layers > 0 => (s.layer_count as f64) / (workload.n_layers as f64),
            _ => 0.0,
        };
        let kv_read_bytes = (workload
            .kv_bytes_per_layer(avg_kv_tokens)
            .saturating_mul(workload.n_layers as u64) as f64)
            * kv_frac;
        let dec_mem_ms = ((active_bytes + kv_read_bytes) / (bw_gbs * 1e9)) * 1000.0;
        let dec_compute_ms = ((2.0 * active_bytes * (total_seq as f64)) / (tflops * 1e12)) * 1000.0;
        stage_decode_ms.push(dec_mem_ms.max(dec_compute_ms));

        let res = s
            .weight_bytes
            .saturating_add(s.kv_bytes_resident)
            .saturating_add(s.workspace_bytes);
        *residency_map.entry(s.device_id).or_insert(0) = residency_map
            .get(&s.device_id)
            .copied()
            .unwrap_or(0)
            .saturating_add(res);

        let dev_kv_growth = match kv_policy {
            KvPlacementPolicy::HostPinned => 0,
            KvPlacementPolicy::SingleDevice(target) => {
                if s.device_id == target {
                    total_kv_growth
                } else {
                    0
                }
            }
            KvPlacementPolicy::ColocatedWithLayer | KvPlacementPolicy::SplitByLayer => {
                if s.kv_bytes_resident > 0 && workload.n_layers > 0 {
                    workload
                        .kv_bytes_per_layer(gen_tokens)
                        .saturating_mul(s.layer_count as u64)
                } else {
                    0
                }
            }
        };
        kv_growth_map.insert(s.device_id, dev_kv_growth);
    }

    let mut prefill_transfer_ms = 0.0;
    let mut decode_transfer_ms = 0.0;
    let mut prefill_sync_ms = 0.0;
    let mut decode_sync_ms = 0.0;

    let (prefill_compute_ms, decode_compute_ms) = match mode {
        ExecutionMode::Single => (
            stage_prefill_ms.iter().copied().sum::<f64>(),
            stage_decode_ms.iter().copied().sum::<f64>(),
        ),
        mode @ (ExecutionMode::Pipeline { .. } | ExecutionMode::Hybrid) => {
            let stages = slices.len().max(1);
            let mb = match mode {
                ExecutionMode::Pipeline { microbatches } => microbatches.max(1),
                _ => 1,
            };
            let pp_max = stage_prefill_ms.iter().copied().fold(0.0f64, f64::max);
            let pp_sum = stage_prefill_ms.iter().copied().sum::<f64>();
            if stages > 1 {
                let bubble_frac = ((stages - 1) as f64) / ((mb + stages - 1) as f64);
                prefill_sync_ms +=
                    pp_max * bubble_frac + ((stages - 1) as f64) * (DEFAULT_STAGE_SYNC_US / 1000.0);
                decode_sync_ms += ((stages - 1) as f64) * (DEFAULT_STAGE_SYNC_US / 1000.0);
                let pp_act_bytes = act_per_tok.saturating_mul(prefill_tok_total);
                let dec_act_bytes = act_per_tok.saturating_mul(total_seq);
                for win in slices.windows(2) {
                    prefill_transfer_ms += estimate_link_transfer_ms(
                        topo,
                        win[0].device_id,
                        win[1].device_id,
                        pp_act_bytes,
                    );
                    decode_transfer_ms += estimate_link_transfer_ms(
                        topo,
                        win[0].device_id,
                        win[1].device_id,
                        dec_act_bytes,
                    );
                }
            }
            (pp_sum, stage_decode_ms.iter().copied().sum::<f64>())
        }
        ExecutionMode::TensorParallel => {
            let tp = slices.len().max(1);
            let pp_max = stage_prefill_ms.iter().copied().fold(0.0f64, f64::max);
            let dec_max = stage_decode_ms.iter().copied().fold(0.0f64, f64::max);
            if tp > 1 {
                // 2 ring allreduces per layer (attention + MLP): volume = 2*(tp-1)/tp * activation.
                let collectives = (workload.n_layers as u64).saturating_mul(2);
                let ring_factor = 2.0 * ((tp - 1) as f64) / (tp as f64);
                let pp_bytes =
                    ((act_per_tok.saturating_mul(prefill_tok_total) as f64) * ring_factor) as u64;
                let dec_bytes =
                    ((act_per_tok.saturating_mul(total_seq) as f64) * ring_factor) as u64;
                let mut worst_pp_hop = 0.0f64;
                let mut worst_dec_hop = 0.0f64;
                let mut worst_barrier_us = DEFAULT_ALLREDUCE_BARRIER_US;
                for i in 0..tp {
                    let next = (i + 1) % tp;
                    let (src, dst) = (slices[i].device_id, slices[next].device_id);
                    let hop_barrier = match topo.peer_link(src, dst) {
                        Some(l) if l.has_verified_nvlink() || l.kind == PeerLinkKind::Xgmi => {
                            DEFAULT_ALLREDUCE_BARRIER_US
                        }
                        Some(l) if l.bypasses_host_staging() => PCIE_P2P_ALLREDUCE_BARRIER_US,
                        _ => HOST_STAGED_ALLREDUCE_BARRIER_US,
                    };
                    worst_barrier_us = worst_barrier_us.max(hop_barrier);
                    worst_pp_hop =
                        worst_pp_hop.max(estimate_link_transfer_ms(topo, src, dst, pp_bytes));
                    worst_dec_hop =
                        worst_dec_hop.max(estimate_link_transfer_ms(topo, src, dst, dec_bytes));
                }
                prefill_transfer_ms += worst_pp_hop * (collectives as f64);
                decode_transfer_ms += worst_dec_hop * (collectives as f64);
                let barrier_ms = (collectives as f64) * (worst_barrier_us / 1000.0);
                prefill_sync_ms += barrier_ms;
                decode_sync_ms += barrier_ms;
            }
            (pp_max, dec_max)
        }
        ExecutionMode::ExpertParallel => {
            let ep = slices.len().max(1);
            let pp_max = stage_prefill_ms.iter().copied().fold(0.0f64, f64::max);
            let dec_max = stage_decode_ms.iter().copied().fold(0.0f64, f64::max);
            if ep > 1 {
                // Dispatch + combine routed tokens across devices for each MoE layer.
                let remote_frac = ((ep - 1) as f64) / (ep as f64);
                let routed_per_layer_pp = ((act_per_tok.saturating_mul(prefill_tok_total) as f64)
                    * (workload.active_experts.max(1) as f64)
                    * remote_frac) as u64;
                let routed_per_layer_dec = ((act_per_tok.saturating_mul(total_seq) as f64)
                    * (workload.active_experts.max(1) as f64)
                    * remote_frac) as u64;
                let mut worst_pp_hop = 0.0f64;
                let mut worst_dec_hop = 0.0f64;
                for i in 0..ep {
                    for j in 0..ep {
                        if i == j {
                            continue;
                        }
                        worst_pp_hop = worst_pp_hop.max(estimate_link_transfer_ms(
                            topo,
                            slices[i].device_id,
                            slices[j].device_id,
                            routed_per_layer_pp * 2,
                        ));
                        worst_dec_hop = worst_dec_hop.max(estimate_link_transfer_ms(
                            topo,
                            slices[i].device_id,
                            slices[j].device_id,
                            routed_per_layer_dec * 2,
                        ));
                    }
                }
                prefill_transfer_ms += worst_pp_hop * (workload.n_layers as f64);
                decode_transfer_ms += worst_dec_hop * (workload.n_layers as f64);
                let sync_ms = (workload.n_layers as f64) * 2.0 * (DEFAULT_STAGE_SYNC_US / 1000.0);
                prefill_sync_ms += sync_ms;
                decode_sync_ms += sync_ms;
            }
            (pp_max, dec_max)
        }
    };

    // HostPinned KV incurs host-to-device KV read traffic per decode step.
    if kv_policy == KvPlacementPolicy::HostPinned {
        if let Some(cpu) = topo.cpu_device() {
            let kv_read = workload
                .kv_bytes_per_layer(avg_kv_tokens)
                .saturating_mul(workload.n_layers as u64);
            let mut max_kv_ms = 0.0f64;
            for s in slices {
                if s.device_id != cpu.id {
                    max_kv_ms = max_kv_ms.max(estimate_link_transfer_ms(
                        topo,
                        cpu.id,
                        s.device_id,
                        kv_read / (slices.len().max(1) as u64),
                    ));
                }
            }
            decode_transfer_ms += max_kv_ms;
        }
    }

    // SingleDevice KV policy incurs cross-device KV transfer for slices not on the KV owner.
    if let KvPlacementPolicy::SingleDevice(kv_dev) = kv_policy {
        let kv_per_layer = workload.kv_bytes_per_layer(avg_kv_tokens);
        for s in slices {
            if s.device_id != kv_dev && s.layer_count > 0 {
                let bytes = kv_per_layer.saturating_mul(s.layer_count as u64);
                decode_transfer_ms += estimate_link_transfer_ms(topo, s.device_id, kv_dev, bytes);
            }
        }
    }

    let total_prefill_ms = prefill_compute_ms + prefill_transfer_ms + prefill_sync_ms;
    let total_decode_step_ms = decode_compute_ms + decode_transfer_ms + decode_sync_ms;
    let estimated_total_ms = total_prefill_ms + total_decode_step_ms * (gen_tokens as f64);

    PlacementCostBreakdown {
        prefill_compute_ms: round3(prefill_compute_ms),
        decode_compute_ms: round3(decode_compute_ms),
        transfer_ms: round3(prefill_transfer_ms + decode_transfer_ms * (gen_tokens as f64)),
        sync_and_bubble_ms: round3(prefill_sync_ms + decode_sync_ms * (gen_tokens as f64)),
        total_prefill_ms: round3(total_prefill_ms),
        total_decode_step_ms: round3(total_decode_step_ms),
        estimated_total_ms: round3(estimated_total_ms),
        peak_device_residency_bytes: residency_map.into_iter().collect(),
        kv_growth_bytes_per_device: kv_growth_map.into_iter().collect(),
        host_spill_bytes,
        basis: COST_MODEL_BASIS,
    }
}
