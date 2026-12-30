//! Canonical KV/QSA memory estimation and PLE residency policy
//! (single owner across Rust and C++ engine).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use super::host_mem::{HostMemorySnapshot, HostPressureLevel, PleResidencyPolicy};

pub const DEFAULT_MIN_PLE_CACHE_BYTES: u64 = 64u64 << 20;
pub const DEFAULT_MAX_PLE_CACHE_BYTES: u64 = 512u64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct KvLayerSpec {
    pub is_recurrent: bool,
    pub kv_source_layer: i32,
    pub n_head_kv: u64,
    pub head_dim_k: u64,
    pub head_dim_v: u64,
}

fn sat_ceil_div(val: u64, div: u64) -> u64 {
    if div == 0 {
        return 0;
    }
    let q = val / div;
    if val % div == 0 {
        q
    } else {
        q.saturating_add(1)
    }
}

pub fn estimate_kv_cache_bytes(
    layers: &[KvLayerSpec],
    n_ctx: i32,
    k_block_size: u64,
    k_type_size: u64,
    v_block_size: u64,
    v_type_size: u64,
) -> u64 {
    let bsk = k_block_size.max(1);
    let bsv = v_block_size.max(1);
    let bk = if k_block_size > 0 { k_type_size } else { 0 };
    let bv = if v_block_size > 0 { v_type_size } else { 0 };
    let ctx = n_ctx.max(0) as u64;
    let mut total = 0u64;
    for l in layers {
        if l.is_recurrent || l.kv_source_layer >= 0 {
            continue;
        }
        let dk = l.head_dim_k.saturating_mul(l.n_head_kv);
        let dv = l.head_dim_v.saturating_mul(l.n_head_kv);
        let k_row = sat_ceil_div(dk, bsk).saturating_mul(bk);
        let v_row = sat_ceil_div(dv, bsv).saturating_mul(bv);
        total = total.saturating_add(ctx.saturating_mul(k_row.saturating_add(v_row)));
    }
    total
}

pub fn estimate_qsa_kpool_bytes(
    indexer_enabled: bool,
    kpool: i64,
    top_k: i64,
    head_size: i64,
    compress_ratios: &[i32],
    n_ctx: i32,
    qsa_row_capacity: i32,
) -> u64 {
    if !indexer_enabled || kpool <= 0 || i64::from(n_ctx) <= top_k {
        return 0;
    }
    let qsa_rows = n_ctx.max(0).max(qsa_row_capacity) as u64;
    let row_bytes = 2u64
        .saturating_mul(head_size.max(0) as u64)
        .saturating_mul(4);
    let mut total = 0u64;
    for &ratio in compress_ratios {
        if ratio > 0 {
            total = total.saturating_add(row_bytes.saturating_mul(qsa_rows));
        }
    }
    total
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct PleResidencyDecision {
    pub policy: PleResidencyPolicy,
    pub os_reserve_bytes: u64,
    pub spare_ram_bytes: u64,
    pub cache_budget_bytes: u64,
    pub reason: &'static str,
}

pub fn select_ple_residency_policy(
    host_mem: &HostMemorySnapshot,
    ple_table_bytes: u64,
    non_ple_host_bytes: u64,
    moe_expert_host_bytes: u64,
    explicit_cache_budget_bytes: u64,
    min_cache_bytes: u64,
    max_cache_bytes: u64,
) -> PleResidencyDecision {
    let os_reserve_bytes = host_mem.dynamic_os_reserve_bytes(0);
    let eff_avail = host_mem.effective_available_bytes();
    let base_req = non_ple_host_bytes
        .saturating_add(moe_expert_host_bytes)
        .saturating_add(os_reserve_bytes);
    let spare_ram_bytes = eff_avail.saturating_sub(base_req);

    if explicit_cache_budget_bytes > 0 {
        let cache_budget_bytes = if ple_table_bytes > 0 {
            explicit_cache_budget_bytes.min(ple_table_bytes)
        } else {
            explicit_cache_budget_bytes
        };
        return PleResidencyDecision {
            policy: PleResidencyPolicy::StorageBackedBoundedCache,
            os_reserve_bytes,
            spare_ram_bytes,
            cache_budget_bytes,
            reason: "explicit_cache_budget",
        };
    }
    if ple_table_bytes == 0 {
        return PleResidencyDecision {
            policy: PleResidencyPolicy::RamResident,
            os_reserve_bytes,
            spare_ram_bytes,
            cache_budget_bytes: 0,
            reason: "no_ple_table",
        };
    }
    if eff_avail == 0 {
        return PleResidencyDecision {
            policy: PleResidencyPolicy::StorageBackedBoundedCache,
            os_reserve_bytes,
            spare_ram_bytes,
            cache_budget_bytes: 0,
            reason: "ram_availability_unknown",
        };
    }
    let req_with_ple = base_req.saturating_add(ple_table_bytes);
    let pressure = host_mem.pressure_level(0);
    if pressure == HostPressureLevel::Normal
        && eff_avail > req_with_ple
        && (eff_avail - req_with_ple) >= os_reserve_bytes
    {
        return PleResidencyDecision {
            policy: PleResidencyPolicy::RamResident,
            os_reserve_bytes,
            spare_ram_bytes,
            cache_budget_bytes: 0,
            reason: "ram_rich_resident",
        };
    }

    let hi = min_cache_bytes.max(max_cache_bytes);
    let budget = if spare_ram_bytes >= min_cache_bytes {
        (spare_ram_bytes / 16).clamp(min_cache_bytes, hi)
    } else if spare_ram_bytes > 0 {
        hi.min(spare_ram_bytes / 2)
    } else {
        0
    };
    let reason = if spare_ram_bytes == 0 {
        "oversubscribed_uncached"
    } else if pressure != HostPressureLevel::Normal {
        "host_memory_pressure"
    } else {
        "ple_would_crowd_experts"
    };
    PleResidencyDecision {
        policy: PleResidencyPolicy::StorageBackedBoundedCache,
        os_reserve_bytes,
        spare_ram_bytes,
        cache_budget_bytes: budget.min(ple_table_bytes),
        reason,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct PleMemoryFootprint {
    pub decision: PleResidencyDecision,
    pub ple_table_bytes: u64,
    pub non_ple_ram_bytes: u64,
    pub moe_expert_ram_bytes: u64,
    pub ram_required_resident_bytes: u64,
    pub ram_required_storage_bytes: u64,
    pub effective_ram_required_bytes: u64,
}

pub fn compute_ple_memory_footprint(
    host_mem: &HostMemorySnapshot,
    ple_table_bytes: u64,
    non_ple_ram_bytes: u64,
    moe_expert_ram_bytes: u64,
    explicit_cache_budget_bytes: u64,
) -> PleMemoryFootprint {
    let decision = select_ple_residency_policy(
        host_mem,
        ple_table_bytes,
        non_ple_ram_bytes,
        moe_expert_ram_bytes,
        explicit_cache_budget_bytes,
        DEFAULT_MIN_PLE_CACHE_BYTES,
        DEFAULT_MAX_PLE_CACHE_BYTES,
    );
    let non_ple_total = non_ple_ram_bytes.saturating_add(moe_expert_ram_bytes);
    let ram_required_resident_bytes = non_ple_total.saturating_add(ple_table_bytes);
    let ram_required_storage_bytes = non_ple_total.saturating_add(decision.cache_budget_bytes);
    let effective_ram_required_bytes = if decision.policy == PleResidencyPolicy::RamResident {
        ram_required_resident_bytes
    } else {
        ram_required_storage_bytes
    };
    PleMemoryFootprint {
        decision,
        ple_table_bytes,
        non_ple_ram_bytes,
        moe_expert_ram_bytes,
        ram_required_resident_bytes,
        ram_required_storage_bytes,
        effective_ram_required_bytes,
    }
}
