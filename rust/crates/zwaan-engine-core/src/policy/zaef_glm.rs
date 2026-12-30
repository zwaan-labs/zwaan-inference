//! Canonical ZAEF R4.1 Bipolar GLM slab admission & budget policy
//! (single owner across Rust and C++ engine).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

fn align_up_u64(v: u64, a: u64) -> u64 {
    if a <= 1 {
        return v;
    }
    let rem = v % a;
    if rem == 0 {
        return v;
    }
    v.saturating_add(a - rem)
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_glm_sched_ws_bytes(
    n_embd: i64,
    n_head: i64,
    n_vocab: i64,
    head_dim_k: i64,
    head_dim_v: i64,
    n_ff: i64,
    n_ubatch: i32,
    est_max_kv: i32,
    n_seq_max: i32,
    use_flash_attn: bool,
) -> u64 {
    let ub = n_ubatch.max(1) as u64;
    let nkv = est_max_kv.max(256) as u64;
    let seqs = n_seq_max.max(1) as u64;
    let embd = n_embd.max(1) as u64;
    let head = n_head.max(1) as u64;
    let vocab = n_vocab.max(1) as u64;
    let hd_max = head_dim_k.max(1).max(head_dim_v.max(1)) as u64;
    let ff = (n_embd.saturating_mul(4)).max(n_ff).max(1) as u64;

    let mut ws = 1u64 << 20;
    ws = ws.saturating_add(embd.saturating_mul(ub).saturating_mul(16));
    ws = ws.saturating_add(ff.saturating_mul(ub).saturating_mul(8));
    ws = ws.saturating_add(vocab.saturating_mul(seqs).saturating_mul(4));
    ws = ws.saturating_add(
        head.saturating_mul(hd_max)
            .saturating_mul(ub.saturating_mul(8)),
    );
    if !use_flash_attn {
        ws = ws.saturating_add(
            head.saturating_mul(nkv)
                .saturating_mul(ub.saturating_mul(4)),
        );
    }
    align_up_u64(ws, 4096)
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GlmBipolarInput {
    pub requested: bool,
    pub has_kv: bool,
    pub paged_kv: bool,
    pub is_z10f_hybrid: bool,
    pub is_uma: bool,
    pub on_gpu: bool,
    pub kv_offload: bool,
    pub allow_host_slab_fallback: bool,
    pub expert_cache_enabled: bool,
    pub moe_enabled: bool,
    pub ec_group_count: usize,
    pub base_kv_blocks: u32,
    pub kv_reserved_min_chunks: u32,
    pub kv_block_bytes: u64,
    pub ec_total_experts: u32,
    pub ec_max_slots_cap: u32,
    pub ec_slot_bytes: u64,
    pub align_lcm: u64,
    pub rough_tail_bytes: u64,
    pub rough_scale_bytes: u64,
    pub max_slab_bytes: u64,
    pub avail_free_vram_bytes: u64,
    pub reserved_vram_bytes: u64,
    pub alloc_overhead_frac: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GlmBipolarPlan {
    pub admitted: bool,
    pub shared_bytes: u64,
    pub max_kv_blocks: u32,
    pub max_ec_slots: u32,
    pub init_ec_slots: u32,
    pub kv_reserved_min_blocks: u32,
    pub reason: &'static str,
}

pub fn plan_glm_bipolar_slab(input: &GlmBipolarInput) -> GlmBipolarPlan {
    let deny = |reason: &'static str| GlmBipolarPlan {
        admitted: false,
        shared_bytes: 0,
        max_kv_blocks: 0,
        max_ec_slots: 0,
        init_ec_slots: 0,
        kv_reserved_min_blocks: 0,
        reason,
    };
    if !input.requested {
        return deny("disabled");
    }
    if !input.has_kv || !input.paged_kv {
        return deny("paged_kv_disabled");
    }
    if input.is_z10f_hybrid {
        return deny("z10f_hybrid_declined");
    }
    if input.on_gpu && input.is_uma {
        return deny("uma_backend_declined");
    }
    if input.on_gpu && !input.kv_offload {
        return deny("hetero_cpu_kv_gpu_ec_declined");
    }
    if !input.on_gpu && !input.allow_host_slab_fallback {
        return deny("cpu_only_host_slab_disabled");
    }
    if !input.expert_cache_enabled || !input.moe_enabled {
        return deny("expert_cache_disabled_or_non_moe");
    }
    if input.ec_group_count == 0 {
        return deny("no_cpu_moe_layers");
    }
    if input.ec_group_count != 1 {
        return deny("multi_group_ec_declined");
    }
    if input.kv_block_bytes == 0 || input.ec_slot_bytes == 0 || input.align_lcm == 0 {
        return deny("bipolar_geometry_invalid");
    }

    let base_kv_blocks = input.base_kv_blocks.max(1);
    let kv_min_blocks = base_kv_blocks.min(if input.kv_reserved_min_chunks > 0 {
        input.kv_reserved_min_chunks
    } else {
        base_kv_blocks.min(4)
    });
    let ec_cap_hint = if input.ec_max_slots_cap > 0 {
        input.ec_total_experts.min(input.ec_max_slots_cap)
    } else {
        input.ec_total_experts
    };
    if ec_cap_hint == 0 {
        return deny("no_ec_slots_requested");
    }

    let Some(kv_base_bytes) = u64::from(base_kv_blocks).checked_mul(input.kv_block_bytes) else {
        return deny("bipolar_size_overflow");
    };
    let Some(ec_want_bytes) = u64::from(ec_cap_hint).checked_mul(input.ec_slot_bytes) else {
        return deny("bipolar_size_overflow");
    };
    let Some(kv_min_bytes) = u64::from(kv_min_blocks).checked_mul(input.kv_block_bytes) else {
        return deny("bipolar_size_overflow");
    };

    let mut budget_bytes = kv_base_bytes.saturating_add(ec_want_bytes).saturating_add(
        input
            .rough_tail_bytes
            .saturating_add(input.rough_scale_bytes),
    );
    if input.max_slab_bytes > 0 {
        budget_bytes = budget_bytes.min(input.max_slab_bytes);
    }
    if input.on_gpu || input.avail_free_vram_bytes > 0 {
        if input.avail_free_vram_bytes <= input.reserved_vram_bytes {
            return deny("insufficient_vram_for_bipolar_slab");
        }
        let gross = input.avail_free_vram_bytes - input.reserved_vram_bytes;
        let ov = input.alloc_overhead_frac.clamp(0.0, 0.50);
        let net = (gross as f64 * (1.0 - ov)).floor() as u64;
        budget_bytes = budget_bytes.min(net);
    }
    let min_overhead = input
        .rough_tail_bytes
        .saturating_add(input.rough_scale_bytes)
        .saturating_add(kv_min_bytes);
    if budget_bytes <= min_overhead {
        return deny("bipolar_budget_below_minimum");
    }

    let usable_for_shared = budget_bytes - input.rough_tail_bytes - input.rough_scale_bytes;
    let max_shared = align_up_u64(usable_for_shared, input.align_lcm);
    let shared_bytes = if max_shared > usable_for_shared && max_shared >= input.align_lcm {
        max_shared - input.align_lcm
    } else {
        max_shared
    };
    if shared_bytes < kv_min_bytes.saturating_add(input.ec_slot_bytes) {
        return deny("bipolar_budget_below_minimum");
    }

    let max_ec_slots = u64::from(ec_cap_hint).min(shared_bytes / input.ec_slot_bytes) as u32;
    let max_kv_blocks = (shared_bytes / input.kv_block_bytes).min(0x7FFF_FFFF) as u32;
    if max_ec_slots == 0 || max_kv_blocks < kv_min_blocks {
        return deny("bipolar_budget_below_minimum");
    }

    let init_ec_slots = if shared_bytes > kv_base_bytes {
        u64::from(max_ec_slots).min((shared_bytes - kv_base_bytes) / input.ec_slot_bytes) as u32
    } else {
        0
    };

    GlmBipolarPlan {
        admitted: true,
        shared_bytes,
        max_kv_blocks,
        max_ec_slots,
        init_ec_slots,
        kv_reserved_min_blocks: kv_min_blocks,
        reason: "admitted_bipolar_physical",
    }
}
