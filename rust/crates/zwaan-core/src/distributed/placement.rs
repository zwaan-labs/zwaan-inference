//! Device-aware multi-GPU placement planner (Z9.2).
//!
//! Enforces explicit override precedence (fail closed), single-GPU fast path, strict
//! per-device VRAM budgets (no pooling), UMA non-double-counting, and asymmetric splits.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::cost_model::{
    estimate_placement_cost, ExecutionMode, KvPlacementPolicy, ModelWorkloadSpec,
    PlacementCostBreakdown, PlacementSlice,
};
use super::topology::{DeviceClass, DeviceId, HardwareTopology, PeerLinkKind, TopologyError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementStrategy {
    CpuOnly,
    SingleGpu,
    HybridCpuGpu,
    LayerSplitPipeline,
    TensorParallel,
    ExpertParallel,
    AsymmetricLayerSplit,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ExplicitPlacementOverrides {
    pub strategy: Option<PlacementStrategy>,
    pub forced_devices: Option<Vec<DeviceId>>,
    pub layer_split_ratios: Option<Vec<f64>>,
    pub force_single_gpu: bool,
    pub allow_cpu_fallback: Option<bool>,
    pub allow_igpu: Option<bool>,
    pub kv_device_override: Option<KvPlacementPolicy>,
}

impl ExplicitPlacementOverrides {
    pub fn has_any(&self) -> bool {
        self.strategy.is_some()
            || self.forced_devices.is_some()
            || self.layer_split_ratios.is_some()
            || self.force_single_gpu
            || self.allow_cpu_fallback.is_some()
            || self.allow_igpu.is_some()
            || self.kv_device_override.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceAssignment {
    pub device_id: DeviceId,
    pub layer_indices: Vec<usize>,
    pub expert_indices: Vec<usize>,
    pub kv_layers: Vec<usize>,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub workspace_bytes: u64,
    pub remaining_headroom_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedCandidate {
    pub strategy: PlacementStrategy,
    pub devices: Vec<DeviceId>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiDevicePlacementPlan {
    pub strategy: PlacementStrategy,
    pub assignments: Vec<DeviceAssignment>,
    pub kv_policy: KvPlacementPolicy,
    pub cost: PlacementCostBreakdown,
    pub selected_reason: String,
    pub rejected_candidates: Vec<RejectedCandidate>,
    pub explicit_override_honored: bool,
    pub single_gpu_fast_path: bool,
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum PlacementError {
    #[error("invalid topology: {0}")]
    InvalidTopology(#[from] TopologyError),
    #[error("invalid workload: {0}")]
    InvalidWorkload(String),
    #[error("invalid override: {0}")]
    InvalidOverride(String),
    #[error("no feasible placement found: {0}")]
    NoFeasiblePlacement(String),
    #[error("explicit placement constraint cannot be satisfied: {0}")]
    ExplicitConstraintUnsatisfied(String),
}

struct CandidatePlan {
    strategy: PlacementStrategy,
    assignments: Vec<DeviceAssignment>,
    kv_policy: KvPlacementPolicy,
    cost: PlacementCostBreakdown,
}

type RawSlice = (DeviceId, Vec<usize>, Vec<usize>, u64, u64);

fn reject(
    out: &mut Vec<RejectedCandidate>,
    strategy: PlacementStrategy,
    devices: Vec<DeviceId>,
    reason: impl Into<String>,
) {
    out.push(RejectedCandidate {
        strategy,
        devices,
        reason: reason.into(),
    });
}

fn push_eval(
    res: Result<CandidatePlan, String>,
    bucket: &mut Vec<CandidatePlan>,
    rejected: &mut Vec<RejectedCandidate>,
    strategy: PlacementStrategy,
    devices: Vec<DeviceId>,
) {
    match res {
        Ok(c) => bucket.push(c),
        Err(r) => reject(rejected, strategy, devices, r),
    }
}

fn colocated_kv_per_layer(wl: &ModelWorkloadSpec, kv: KvPlacementPolicy) -> u64 {
    if matches!(
        kv,
        KvPlacementPolicy::ColocatedWithLayer | KvPlacementPolicy::SplitByLayer
    ) {
        wl.kv_bytes_per_layer(wl.max_seq_len())
    } else {
        0
    }
}

fn validate_overrides(
    topo: &HardwareTopology,
    ov: &ExplicitPlacementOverrides,
) -> Result<(), PlacementError> {
    let err = |msg: String| Err(PlacementError::InvalidOverride(msg));
    if let Some(ref devs) = ov.forced_devices {
        if devs.is_empty() {
            return err("forced_devices cannot be empty".into());
        }
        let mut seen = BTreeSet::new();
        for &id in devs {
            if !seen.insert(id) {
                return err(format!("duplicate device {id} in forced_devices"));
            }
            let Some(node) = topo.device(id) else {
                return err(format!("forced device {id} not in topology"));
            };
            if !node.available {
                return err(format!("forced device {id} is unavailable"));
            }
            if ov.allow_igpu == Some(false) && node.class == DeviceClass::IntegratedGpu {
                return err(format!(
                    "forced device {id} is an iGPU while allow_igpu=false"
                ));
            }
        }
    }
    if let Some(ref ratios) = ov.layer_split_ratios {
        if ratios.is_empty() || ratios.iter().any(|&r| !r.is_finite() || r <= 0.0) {
            return err("layer_split_ratios must be non-empty positive finite numbers".into());
        }
        if ov
            .forced_devices
            .as_ref()
            .is_some_and(|d| d.len() != ratios.len())
        {
            return err("layer_split_ratios len != forced_devices len".into());
        }
    }
    if ov.force_single_gpu
        && ov
            .strategy
            .is_some_and(|s| s != PlacementStrategy::SingleGpu)
    {
        return err("force_single_gpu conflicts with strategy override".into());
    }
    if ov.force_single_gpu && ov.forced_devices.as_ref().is_some_and(|d| d.len() > 1) {
        return err("force_single_gpu conflicts with forced_devices len > 1".into());
    }
    if ov.allow_cpu_fallback == Some(false)
        && matches!(
            ov.strategy,
            Some(PlacementStrategy::CpuOnly | PlacementStrategy::HybridCpuGpu)
        )
    {
        return err("allow_cpu_fallback=false conflicts with CPU/Hybrid strategy override".into());
    }
    if let Some(KvPlacementPolicy::SingleDevice(id)) = ov.kv_device_override {
        if !topo.device(id).is_some_and(|d| d.available) {
            return err(format!(
                "kv_device_override device {id} missing or unavailable"
            ));
        }
    }
    Ok(())
}

fn check_group_links(topo: &HardwareTopology, devs: &[DeviceId]) -> Result<(), String> {
    for &a in devs {
        for &b in devs {
            if a != b
                && topo
                    .peer_link(a, b)
                    .is_some_and(|l| l.kind == PeerLinkKind::Unavailable)
            {
                return Err(format!("peer link unavailable between {a} and {b}"));
            }
        }
    }
    Ok(())
}

fn is_heterogeneous(topo: &HardwareTopology, devs: &[DeviceId]) -> bool {
    let Some(first) = devs.first().and_then(|&id| topo.device(id)) else {
        return false;
    };
    let base_cap = first.memory.usable_bytes().max(1) as f64;
    let base_bw = first.mem_bw.effective_gbs().0;
    devs.iter()
        .skip(1)
        .filter_map(|&id| topo.device(id))
        .any(|d| {
            let cap = d.memory.usable_bytes().max(1) as f64;
            d.class != first.class
                || (cap - base_cap).abs() / base_cap.max(cap) > 0.10
                || base_bw
                    .zip(d.mem_bw.effective_gbs().0)
                    .is_some_and(|(b0, b1)| (b1 - b0).abs() / b0.max(b1).max(1.0) > 0.15)
        })
}

fn layer_counts_by_ratios(n_layers: usize, ratios: &[f64]) -> Vec<usize> {
    let sum: f64 = ratios.iter().sum();
    let mut counts = vec![0usize; ratios.len()];
    let mut fracs: Vec<(f64, usize)> = ratios
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let exact = (n_layers as f64) * (r / sum.max(1e-9));
            counts[i] = exact.floor() as usize;
            (exact - (counts[i] as f64), i)
        })
        .collect();
    let assigned: usize = counts.iter().sum();
    fracs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, idx) in fracs.into_iter().take(n_layers.saturating_sub(assigned)) {
        counts[idx] += 1;
    }
    counts
}

fn finalize_candidate(
    topo: &HardwareTopology,
    wl: &ModelWorkloadSpec,
    strategy: PlacementStrategy,
    raw: Vec<RawSlice>,
    kv_policy: KvPlacementPolicy,
    mode: ExecutionMode,
    kv_divisor: u64,
) -> Result<CandidatePlan, String> {
    if let KvPlacementPolicy::SingleDevice(target) = kv_policy {
        if !raw.iter().any(|(id, _, _, _, _)| *id == target) {
            return Err(format!(
                "kv_device_override target {target} not in candidate assignment"
            ));
        }
    }
    let kv_per_layer = wl.kv_bytes_per_layer(wl.max_seq_len());
    let total_kv_all = kv_per_layer.saturating_mul(wl.n_layers as u64);
    let mut unified_used = if kv_policy == KvPlacementPolicy::HostPinned {
        total_kv_all
    } else {
        0
    };
    if unified_used > topo.host.usable_bytes() {
        return Err(format!(
            "host_pinned KV ({unified_used} B) exceeds host usable ({} B)",
            topo.host.usable_bytes()
        ));
    }

    let mut assignments = Vec::with_capacity(raw.len());
    let mut slices = Vec::with_capacity(raw.len());
    let div = kv_divisor.max(1);
    for (dev_id, layer_indices, expert_indices, weight_bytes, active_w) in raw {
        let node = topo
            .device(dev_id)
            .ok_or_else(|| format!("device {dev_id} missing"))?;
        let has_work = !layer_indices.is_empty() || !expert_indices.is_empty();
        let (kv_layers, kv_bytes) = match kv_policy {
            KvPlacementPolicy::HostPinned => (Vec::new(), 0),
            KvPlacementPolicy::SingleDevice(t) if dev_id == t => {
                ((0..wl.n_layers).collect(), total_kv_all)
            }
            KvPlacementPolicy::SingleDevice(_) => (Vec::new(), 0),
            KvPlacementPolicy::ColocatedWithLayer | KvPlacementPolicy::SplitByLayer => {
                let bytes = kv_per_layer
                    .saturating_mul(layer_indices.len() as u64)
                    .div_ceil(div);
                (layer_indices.clone(), bytes)
            }
        };
        let workspace_bytes =
            wl.workspace_bytes_for_device(node.class == DeviceClass::Cpu, has_work);
        let needed = weight_bytes
            .saturating_add(kv_bytes)
            .saturating_add(workspace_bytes);
        let usable = node.memory.usable_bytes();
        if needed > usable {
            return Err(format!(
                "{dev_id} ({:?}) need {needed} B > usable {usable} B",
                node.class
            ));
        }
        if node.memory.is_unified_with_host {
            unified_used = unified_used.saturating_add(needed);
            if unified_used > topo.host.usable_bytes() {
                return Err(format!(
                    "shared host/UMA need {unified_used} B > host usable {} B",
                    topo.host.usable_bytes()
                ));
            }
        }
        slices.push(PlacementSlice {
            device_id: dev_id,
            layer_count: layer_indices.len(),
            weight_bytes,
            active_weight_bytes_per_token: active_w,
            kv_bytes_resident: kv_bytes,
            workspace_bytes,
            expert_share_count: expert_indices.len(),
        });
        assignments.push(DeviceAssignment {
            device_id: dev_id,
            layer_indices,
            expert_indices,
            kv_layers,
            weight_bytes,
            kv_bytes,
            workspace_bytes,
            remaining_headroom_bytes: usable.saturating_sub(needed),
        });
    }
    let cost = estimate_placement_cost(topo, wl, &slices, kv_policy, mode);
    Ok(CandidatePlan {
        strategy,
        assignments,
        kv_policy,
        cost,
    })
}

fn pipeline_mode(wl: &ModelWorkloadSpec) -> ExecutionMode {
    ExecutionMode::Pipeline {
        microbatches: (wl
            .prompt_tokens
            .saturating_mul(wl.batch_size)
            .max(1)
            .div_ceil(128) as usize)
            .clamp(1, 16),
    }
}

fn eval_single(
    topo: &HardwareTopology,
    wl: &ModelWorkloadSpec,
    dev: DeviceId,
    st: PlacementStrategy,
    kv: KvPlacementPolicy,
) -> Result<CandidatePlan, String> {
    let lw = wl.effective_layer_weights();
    let total_w: u64 = lw.iter().copied().sum();
    let active_w: u64 = lw.iter().map(|&w| wl.active_bytes_for_layer(w)).sum();
    let experts = if wl.is_moe {
        (0..wl.n_experts).collect()
    } else {
        Vec::new()
    };
    finalize_candidate(
        topo,
        wl,
        st,
        vec![(dev, (0..wl.n_layers).collect(), experts, total_w, active_w)],
        kv,
        ExecutionMode::Single,
        1,
    )
}

fn eval_split(
    topo: &HardwareTopology,
    wl: &ModelWorkloadSpec,
    devs: &[DeviceId],
    ratios: &[f64],
    st: PlacementStrategy,
    kv: KvPlacementPolicy,
) -> Result<CandidatePlan, String> {
    check_group_links(topo, devs)?;
    let counts = layer_counts_by_ratios(wl.n_layers, ratios);
    if counts.contains(&0) {
        return Err("proportional split left a device with 0 layers".into());
    }
    let lw = wl.effective_layer_weights();
    let mut cursor = 0usize;
    let raw = devs
        .iter()
        .zip(counts)
        .map(|(&id, cnt)| {
            let layers: Vec<usize> = (cursor..cursor + cnt).collect();
            cursor += cnt;
            let w: u64 = layers.iter().map(|&i| lw[i]).sum();
            let a: u64 = layers
                .iter()
                .map(|&i| wl.active_bytes_for_layer(lw[i]))
                .sum();
            (
                id,
                layers,
                if wl.is_moe {
                    (0..wl.n_experts).collect()
                } else {
                    Vec::new()
                },
                w,
                a,
            )
        })
        .collect();
    finalize_candidate(topo, wl, st, raw, kv, pipeline_mode(wl), 1)
}

fn eval_greedy_split(
    topo: &HardwareTopology,
    wl: &ModelWorkloadSpec,
    devs: &[DeviceId],
    st: PlacementStrategy,
    kv: KvPlacementPolicy,
) -> Result<CandidatePlan, String> {
    check_group_links(topo, devs)?;
    let lw = wl.effective_layer_weights();
    let kv_l = colocated_kv_per_layer(wl, kv);
    let (mut cursor, mut raw) = (0usize, Vec::with_capacity(devs.len()));
    for (idx, &id) in devs.iter().enumerate() {
        let node = topo.device(id).ok_or_else(|| format!("missing {id}"))?;
        let budget = node
            .memory
            .usable_bytes()
            .saturating_sub(wl.workspace_bytes_for_device(node.class == DeviceClass::Cpu, true));
        let max_take = wl
            .n_layers
            .saturating_sub(cursor)
            .saturating_sub(devs.len() - idx - 1);
        let (mut layers, mut w_sum, mut a_sum, mut kv_sum) = (Vec::new(), 0u64, 0u64, 0u64);
        while layers.len() < max_take {
            let li = cursor + layers.len();
            if idx + 1 == devs.len()
                || w_sum
                    .saturating_add(lw[li])
                    .saturating_add(kv_sum)
                    .saturating_add(kv_l)
                    <= budget
            {
                w_sum = w_sum.saturating_add(lw[li]);
                a_sum = a_sum.saturating_add(wl.active_bytes_for_layer(lw[li]));
                kv_sum = kv_sum.saturating_add(kv_l);
                layers.push(li);
            } else {
                break;
            }
        }
        if layers.is_empty() {
            return Err(format!("{id} cannot fit even 1 layer within usable budget"));
        }
        cursor += layers.len();
        raw.push((id, layers, Vec::new(), w_sum, a_sum));
    }
    finalize_candidate(topo, wl, st, raw, kv, pipeline_mode(wl), 1)
}

fn has_verified_fast_tp_links(topo: &HardwareTopology, devs: &[DeviceId]) -> bool {
    devs.iter().all(|&a| {
        devs.iter().all(|&b| {
            a == b
                || topo.peer_link(a, b).is_some_and(|l| {
                    l.bypasses_host_staging()
                        && matches!(
                            l.kind,
                            PeerLinkKind::NvLink
                                | PeerLinkKind::Xgmi
                                | PeerLinkKind::PcieDirectP2p
                                | PeerLinkKind::PcieSwitch
                        )
                })
        })
    })
}

fn eval_tp(
    topo: &HardwareTopology,
    wl: &ModelWorkloadSpec,
    devs: &[DeviceId],
    kv: KvPlacementPolicy,
) -> Result<CandidatePlan, String> {
    check_group_links(topo, devs)?;
    let tp = devs.len() as u64;
    let lw = wl.effective_layer_weights();
    let shard_w = lw.iter().copied().sum::<u64>().div_ceil(tp);
    let shard_a = lw
        .iter()
        .map(|&w| wl.active_bytes_for_layer(w))
        .sum::<u64>()
        .div_ceil(tp);
    let raw = devs
        .iter()
        .map(|&id| (id, (0..wl.n_layers).collect(), Vec::new(), shard_w, shard_a))
        .collect();
    finalize_candidate(
        topo,
        wl,
        PlacementStrategy::TensorParallel,
        raw,
        kv,
        ExecutionMode::TensorParallel,
        tp,
    )
}

fn eval_ep(
    topo: &HardwareTopology,
    wl: &ModelWorkloadSpec,
    devs: &[DeviceId],
    kv: KvPlacementPolicy,
) -> Result<CandidatePlan, String> {
    let ep = devs.len();
    if !wl.is_moe || wl.n_experts < 2 || ep < 2 || ep > wl.n_experts {
        return Err(format!(
            "expert parallel requires MoE and 2..={} devices, got {ep}",
            wl.n_experts
        ));
    }
    check_group_links(topo, devs)?;
    let total_ex = wl.expert_bytes_per_layer.saturating_mul(wl.n_layers as u64);
    let non_ex_dev = wl
        .effective_layer_weights()
        .into_iter()
        .sum::<u64>()
        .saturating_sub(total_ex)
        .div_ceil(ep as u64);
    let (base, rem) = (wl.n_experts / ep, wl.n_experts % ep);
    let mut cursor = 0usize;
    let raw = devs
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let cnt = base + usize::from(i < rem);
            let experts: Vec<usize> = (cursor..cursor + cnt).collect();
            cursor += cnt;
            let w = non_ex_dev.saturating_add(
                total_ex
                    .saturating_mul(cnt as u64)
                    .div_ceil(wl.n_experts as u64),
            );
            let a = non_ex_dev.saturating_add(
                wl.active_expert_bytes_per_layer()
                    .saturating_mul(wl.n_layers as u64)
                    .div_ceil(ep as u64),
            );
            let layers: Vec<usize> =
                ((wl.n_layers * i) / ep..(wl.n_layers * (i + 1)) / ep).collect();
            (id, layers, experts, w, a)
        })
        .collect();
    finalize_candidate(
        topo,
        wl,
        PlacementStrategy::ExpertParallel,
        raw,
        kv,
        ExecutionMode::ExpertParallel,
        1,
    )
}

fn eval_hybrid(
    topo: &HardwareTopology,
    wl: &ModelWorkloadSpec,
    gpu_id: DeviceId,
    cpu_id: DeviceId,
    kv: KvPlacementPolicy,
) -> Result<CandidatePlan, String> {
    let lw = wl.effective_layer_weights();
    let gpu = topo
        .device(gpu_id)
        .ok_or_else(|| format!("missing {gpu_id}"))?;
    let budget = gpu
        .memory
        .usable_bytes()
        .saturating_sub(wl.workspace_bytes_for_device(false, true));
    let kv_l = colocated_kv_per_layer(wl, kv);
    let (mut gpu_layers, mut gw, mut ga, mut gkv) = (Vec::new(), 0u64, 0u64, 0u64);
    for (i, &w) in lw.iter().enumerate() {
        if gw
            .saturating_add(w)
            .saturating_add(gkv)
            .saturating_add(kv_l)
            <= budget
        {
            gw = gw.saturating_add(w);
            ga = ga.saturating_add(wl.active_bytes_for_layer(w));
            gkv = gkv.saturating_add(kv_l);
            gpu_layers.push(i);
        } else {
            break;
        }
    }
    if gpu_layers.is_empty() || gpu_layers.len() == wl.n_layers {
        return Err(format!(
            "hybrid split invalid ({}/{} layers on {gpu_id})",
            gpu_layers.len(),
            wl.n_layers
        ));
    }
    let cpu_layers: Vec<usize> = (gpu_layers.len()..wl.n_layers).collect();
    let cw: u64 = cpu_layers.iter().map(|&i| lw[i]).sum();
    let ca: u64 = cpu_layers
        .iter()
        .map(|&i| wl.active_bytes_for_layer(lw[i]))
        .sum();
    finalize_candidate(
        topo,
        wl,
        PlacementStrategy::HybridCpuGpu,
        vec![
            (gpu_id, gpu_layers, Vec::new(), gw, ga),
            (cpu_id, cpu_layers, Vec::new(), cw, ca),
        ],
        kv,
        ExecutionMode::Hybrid,
        1,
    )
}

fn capacity_ratios(topo: &HardwareTopology, devs: &[DeviceId], include_bw: bool) -> Vec<f64> {
    devs.iter()
        .map(|&id| {
            let Some(d) = topo.device(id) else { return 1.0 };
            let cap = d.memory.usable_bytes().max(1) as f64;
            if include_bw {
                cap.powf(0.75)
                    * d.mem_bw
                        .effective_gbs()
                        .0
                        .unwrap_or(100.0)
                        .max(1.0)
                        .powf(0.25)
            } else {
                cap
            }
        })
        .collect()
}

pub fn plan_multi_device_placement(
    topo: &HardwareTopology,
    wl: &ModelWorkloadSpec,
    ov: &ExplicitPlacementOverrides,
) -> Result<MultiDevicePlacementPlan, PlacementError> {
    topo.validate()?;
    wl.validate().map_err(PlacementError::InvalidWorkload)?;
    validate_overrides(topo, ov)?;

    let has_override = ov.has_any();
    let kv = ov
        .kv_device_override
        .unwrap_or(KvPlacementPolicy::ColocatedWithLayer);
    let allow_cpu = ov.allow_cpu_fallback.unwrap_or(true);
    let allow_igpu = ov.allow_igpu.unwrap_or(true);
    let forced_cpu = ov.forced_devices.as_ref().is_some_and(|ds| {
        ds.iter()
            .any(|&id| topo.device(id).is_some_and(|d| d.class == DeviceClass::Cpu))
    });

    let mut gpus: Vec<DeviceId> = if let Some(ref forced) = ov.forced_devices {
        forced
            .iter()
            .copied()
            .filter(|&id| topo.device(id).is_some_and(|d| d.class != DeviceClass::Cpu))
            .collect()
    } else {
        topo.gpu_devices()
            .into_iter()
            .filter(|d| allow_igpu || d.class != DeviceClass::IntegratedGpu)
            .map(|d| d.id)
            .collect()
    };
    if ov.forced_devices.is_none() {
        gpus.sort_by(|&a, &b| {
            let (da, db) = (topo.device(a).unwrap(), topo.device(b).unwrap());
            (db.class == DeviceClass::DiscreteGpu)
                .cmp(&(da.class == DeviceClass::DiscreteGpu))
                .then_with(|| db.memory.usable_bytes().cmp(&da.memory.usable_bytes()))
                .then_with(|| {
                    db.mem_bw
                        .effective_gbs()
                        .0
                        .unwrap_or(0.0)
                        .total_cmp(&da.mem_bw.effective_gbs().0.unwrap_or(0.0))
                })
                .then_with(|| a.cmp(&b))
        });
    }
    let cpu_id = ov
        .forced_devices
        .as_ref()
        .and_then(|ds| {
            ds.iter()
                .copied()
                .find(|&id| topo.device(id).is_some_and(|d| d.class == DeviceClass::Cpu))
        })
        .or_else(|| {
            if ov.forced_devices.is_none() {
                topo.cpu_device().map(|d| d.id)
            } else {
                None
            }
        });

    let (mut rejected, mut singles, mut multis, mut fallbacks) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    // 1. Single-GPU fast path evaluated FIRST.
    if ov
        .strategy
        .is_none_or(|s| s == PlacementStrategy::SingleGpu)
        && !forced_cpu
        && ov.forced_devices.as_ref().is_none_or(|d| d.len() == 1)
    {
        for &gid in &gpus {
            push_eval(
                eval_single(topo, wl, gid, PlacementStrategy::SingleGpu, kv),
                &mut singles,
                &mut rejected,
                PlacementStrategy::SingleGpu,
                vec![gid],
            );
        }
    }

    // 2. Multi-GPU candidates.
    let multi_ok = !ov.force_single_gpu
        && !forced_cpu
        && gpus.len() >= 2
        && ov.strategy.is_none_or(|s| {
            matches!(
                s,
                PlacementStrategy::LayerSplitPipeline
                    | PlacementStrategy::AsymmetricLayerSplit
                    | PlacementStrategy::TensorParallel
                    | PlacementStrategy::ExpertParallel
            )
        });
    if multi_ok {
        let mut sets = Vec::new();
        if ov.forced_devices.is_some() {
            sets.push(gpus.clone());
        } else {
            let discrete: Vec<DeviceId> = gpus
                .iter()
                .copied()
                .filter(|&id| {
                    topo.device(id)
                        .is_some_and(|d| d.class == DeviceClass::DiscreteGpu)
                })
                .collect();
            if discrete.len() >= 2 {
                sets.push(discrete);
            }
            if sets.first() != Some(&gpus) {
                sets.push(gpus.clone());
            }
        }
        for set in sets {
            let hetero = is_heterogeneous(topo, &set);
            let split_kind = if hetero {
                PlacementStrategy::AsymmetricLayerSplit
            } else {
                PlacementStrategy::LayerSplitPipeline
            };
            if ov.strategy.is_none_or(|s| s == split_kind) {
                if let Some(er) = ov
                    .layer_split_ratios
                    .as_ref()
                    .filter(|r| r.len() != set.len())
                {
                    reject(
                        &mut rejected,
                        split_kind,
                        set.clone(),
                        format!(
                            "layer_split_ratios len ({}) != candidate len ({})",
                            er.len(),
                            set.len()
                        ),
                    );
                } else {
                    let ratios = ov
                        .layer_split_ratios
                        .clone()
                        .unwrap_or_else(|| capacity_ratios(topo, &set, hetero));
                    let res = eval_split(topo, wl, &set, &ratios, split_kind, kv).or_else(|r| {
                        if ov.layer_split_ratios.is_none() {
                            eval_greedy_split(topo, wl, &set, split_kind, kv)
                                .map_err(|gr| format!("{r}; greedy: {gr}"))
                        } else {
                            Err(r)
                        }
                    });
                    push_eval(res, &mut multis, &mut rejected, split_kind, set.clone());
                }
            }
            if ov
                .strategy
                .is_none_or(|s| s == PlacementStrategy::TensorParallel)
            {
                if ov.strategy != Some(PlacementStrategy::TensorParallel)
                    && (hetero || !has_verified_fast_tp_links(topo, &set))
                {
                    reject(&mut rejected, PlacementStrategy::TensorParallel, set.clone(), "auto TensorParallel requires homogeneous devices with verified direct P2P/NVLink/XGMI links");
                } else {
                    push_eval(
                        eval_tp(topo, wl, &set, kv),
                        &mut multis,
                        &mut rejected,
                        PlacementStrategy::TensorParallel,
                        set.clone(),
                    );
                }
            }
            if wl.is_moe
                && ov
                    .strategy
                    .is_none_or(|s| s == PlacementStrategy::ExpertParallel)
            {
                push_eval(
                    eval_ep(topo, wl, &set, kv),
                    &mut multis,
                    &mut rejected,
                    PlacementStrategy::ExpertParallel,
                    set.clone(),
                );
            }
        }
    }

    // 3. CPU / Hybrid fallbacks.
    if allow_cpu && !ov.force_single_gpu {
        if let Some(cid) = cpu_id {
            if ov
                .strategy
                .is_none_or(|s| s == PlacementStrategy::HybridCpuGpu)
            {
                for &gid in &gpus {
                    push_eval(
                        eval_hybrid(topo, wl, gid, cid, kv),
                        &mut fallbacks,
                        &mut rejected,
                        PlacementStrategy::HybridCpuGpu,
                        vec![gid, cid],
                    );
                }
            }
            if ov.strategy.is_none_or(|s| s == PlacementStrategy::CpuOnly)
                && (ov.forced_devices.is_none() || forced_cpu)
            {
                push_eval(
                    eval_single(topo, wl, cid, PlacementStrategy::CpuOnly, kv),
                    &mut fallbacks,
                    &mut rejected,
                    PlacementStrategy::CpuOnly,
                    vec![cid],
                );
            }
        }
    }

    for bucket in [&mut singles, &mut multis, &mut fallbacks] {
        bucket.sort_by(|a, b| {
            a.cost
                .estimated_total_ms
                .total_cmp(&b.cost.estimated_total_ms)
        });
    }
    let (chosen, reason, fast_path, dom_tag) = match (
        singles.first().map(|c| c.cost.estimated_total_ms),
        multis.first().map(|c| c.cost.estimated_total_ms),
    ) {
        (Some(s), Some(m)) if s <= m => (
            singles.remove(0),
            "single_gpu_faster_than_multi_gpu",
            true,
            "dominated by single_gpu fast path",
        ),
        (Some(_), Some(_)) => (
            multis.remove(0),
            "multi_gpu_lower_estimated_cost_than_single_gpu",
            false,
            "higher estimated total cost",
        ),
        (Some(_), None) => (
            singles.remove(0),
            "single_gpu_only_feasible",
            true,
            "single_gpu already fits",
        ),
        (None, Some(_)) => (
            multis.remove(0),
            "multi_gpu_required_or_fastest_feasible",
            false,
            "higher estimated total cost",
        ),
        (None, None) if !fallbacks.is_empty() => (
            fallbacks.remove(0),
            "cpu_or_hybrid_fallback_only_feasible",
            false,
            "higher estimated fallback cost",
        ),
        _ => {
            let summary = rejected
                .iter()
                .take(5)
                .map(|r| format!("{:?}({:?}): {}", r.strategy, r.devices, r.reason))
                .collect::<Vec<_>>()
                .join(" | ");
            return Err(if has_override {
                PlacementError::ExplicitConstraintUnsatisfied(summary)
            } else {
                PlacementError::NoFeasiblePlacement(summary)
            });
        }
    };
    let win_ms = chosen.cost.estimated_total_ms;
    for rem in singles.into_iter().chain(multis).chain(fallbacks) {
        reject(
            &mut rejected,
            rem.strategy,
            rem.assignments.iter().map(|a| a.device_id).collect(),
            format!(
                "{dom_tag} ({win_ms:.3} ms vs {:.3} ms)",
                rem.cost.estimated_total_ms
            ),
        );
    }

    Ok(MultiDevicePlacementPlan {
        strategy: chosen.strategy,
        assignments: chosen.assignments,
        kv_policy: chosen.kv_policy,
        cost: chosen.cost,
        selected_reason: reason.into(),
        rejected_candidates: rejected,
        explicit_override_honored: has_override,
        single_gpu_fast_path: fast_path,
    })
}
