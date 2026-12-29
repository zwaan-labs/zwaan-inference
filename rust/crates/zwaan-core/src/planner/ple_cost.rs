//! Storage-backed PLE cost model and MoE strategy evaluators for the Z5/Z6.5 adaptive planner.

use crate::error::Result;

use super::adaptive::{
    add_checked, mul_checked, AdaptiveGpuCapability, AdaptiveHwSnapshot, AdaptivePlanRequest,
    CandidatePlanEvaluation, ExecutionStrategy, ImplementationStatus, ModelResourceProfile,
    BYTES_PER_MIB, DEFAULT_CPU_DISPATCH_US, DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES,
    DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES, DEFAULT_LAYER_SYNC_US, DEFAULT_PLE_COLD_BATCH_16_MS,
    DEFAULT_PLE_ROW_CACHE_MAX_BYTES, DEFAULT_PLE_ROW_CACHE_MIN_BYTES, DEFAULT_RING_SLOTS,
};
use super::adaptive_cost::{
    build_cost_summary, est_storage_penalty_ms, os_ram_reserve_bytes, resolve_moe_ddr_efficiency,
    CostInputs,
};

pub(super) struct PleStoragePlan {
    pub(super) storage_backed: bool,
    pub(super) ram_bytes: u64,
    pub(super) row_cache_bytes: u64,
    pub(super) decode_miss_io_ms: f64,
}

pub(super) fn resolve_ple_storage_plan(
    model: &ModelResourceProfile,
    hw: &AdaptiveHwSnapshot,
    non_ple_host_bytes: u64,
) -> Result<PleStoragePlan> {
    if model.ple_bytes == 0 {
        return Ok(PleStoragePlan {
            storage_backed: false,
            ram_bytes: 0,
            row_cache_bytes: 0,
            decode_miss_io_ms: 0.0,
        });
    }
    let os_res = os_ram_reserve_bytes(hw, non_ple_host_bytes)?;
    let req_with_ple = add_checked(
        add_checked(non_ple_host_bytes, os_res, "ple_base")?,
        model.ple_bytes,
        "ple_res_req",
    )?;
    if hw.ram_available_bytes > req_with_ple
        && (hw.ram_available_bytes - req_with_ple) >= os_res
        && !hw.memory_pressure_elevated()
    {
        return Ok(PleStoragePlan {
            storage_backed: false,
            ram_bytes: model.ple_bytes,
            row_cache_bytes: 0,
            decode_miss_io_ms: 0.0,
        });
    }
    let base_with_res = non_ple_host_bytes.saturating_add(os_res);
    let spare = hw.ram_available_bytes.saturating_sub(base_with_res);
    let cache_bytes = if spare >= DEFAULT_PLE_ROW_CACHE_MIN_BYTES {
        (spare / 16).clamp(
            DEFAULT_PLE_ROW_CACHE_MIN_BYTES,
            DEFAULT_PLE_ROW_CACHE_MAX_BYTES,
        )
    } else if spare > 0 {
        spare / 2
    } else {
        0
    }
    .min(model.ple_bytes);
    let hit_rate = if cache_bytes >= 32 * 1024 * 1024 {
        0.69
    } else if cache_bytes >= 16 * 1024 * 1024 {
        0.65
    } else if cache_bytes >= 8 * 1024 * 1024 {
        0.60
    } else if cache_bytes > 0 {
        0.50
    } else {
        0.0
    };
    let lat_scale = if hw.storage_is_rotational == Some(true) {
        10.0
    } else {
        (0.50 / hw.storage_seq_read_gbs.max(0.05)).clamp(0.15, 20.0)
    };
    Ok(PleStoragePlan {
        storage_backed: true,
        ram_bytes: cache_bytes,
        row_cache_bytes: cache_bytes,
        decode_miss_io_ms: DEFAULT_PLE_COLD_BATCH_16_MS * lat_scale * (1.0 - hit_rate),
    })
}

pub(super) fn evaluate_moe_cpu_experts(
    model: &ModelResourceProfile,
    hw: &AdaptiveHwSnapshot,
    gpu: &AdaptiveGpuCapability,
    req: &AdaptivePlanRequest,
    vram_reserve: u64,
) -> Result<CandidatePlanEvaluation> {
    let state_vram = add_checked(
        add_checked(
            model.kv_cache_bytes,
            add_checked(
                model.recurrent_state_bytes,
                model.recurrent_shadow_bytes,
                "mc_rs_shadow",
            )?,
            "mc_state",
        )?,
        model.qsa_kpool_bytes,
        "mc_qsa",
    )?;
    let vram_req = add_checked(
        add_checked(model.gpu_non_moe_bytes, state_vram, "mc_w")?,
        add_checked(
            add_checked(
                model.gpu_scratch_bytes,
                DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES,
                "mc_sc",
            )?,
            vram_reserve,
            "mc_res",
        )?,
        "mc_tot",
    )?;
    let cpu_rem = model.non_moe_bytes.saturating_sub(model.gpu_non_moe_bytes);
    let non_ple_host = model.moe_total_bytes.saturating_add(cpu_rem);
    let ple_plan = resolve_ple_storage_plan(model, hw, non_ple_host)?;
    // Lower-bound sparse MoE mmap working-set fraction (distinct from conservative admission `DEFAULT_FILE_RESIDENCY_FRAC = 0.85`).
    const MMAP_MOE_MIN_WS_FRAC: f64 = 0.45;
    let min_exp_ws = ((model.moe_total_bytes as f64) * MMAP_MOE_MIN_WS_FRAC).ceil() as u64;
    let ram_req = add_checked(
        add_checked(
            add_checked(min_exp_ws, cpu_rem, "mc_exp_rem")?,
            add_checked(
                ple_plan.ram_bytes,
                DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES,
                "mc_ple_rt",
            )?,
            "mc_ram",
        )?,
        os_ram_reserve_bytes(hw, non_ple_host.saturating_add(ple_plan.ram_bytes))?,
        "mc_ram_res",
    )?;

    let mut reasons = Vec::new();
    if vram_req > gpu.free_vram_bytes {
        reasons.push(format!(
            "VRAM infeasible for non-expert weights + KV/state: need {:.1} MiB, free {:.1} MiB",
            vram_req as f64 / BYTES_PER_MIB,
            gpu.free_vram_bytes as f64 / BYTES_PER_MIB
        ));
    }
    if hw.ram_available_bytes == 0 {
        reasons.push("Host RAM availability unknown (0 bytes); refusing unverified fit".into());
    } else if ram_req > hw.ram_available_bytes {
        reasons.push(format!(
            "RAM infeasible for zero-copy MoE experts: need >= {:.1} MiB, avail {:.1} MiB",
            ram_req as f64 / BYTES_PER_MIB,
            hw.ram_available_bytes as f64 / BYTES_PER_MIB
        ));
    }
    let feasible = reasons.is_empty();
    let vbw = gpu.est_vram_bw_gbs.max(10.0);
    let ddr = hw.ddr_peak_gbs.max(1.0);
    let host_mmap_total = non_ple_host.saturating_add(if ple_plan.storage_backed {
        0
    } else {
        model.ple_bytes
    });
    let dec_non_exp = ((model.gpu_non_moe_bytes as f64) / (vbw * 1e9)) * 1000.0
        + ((cpu_rem as f64) / (ddr * 1e9)) * 1000.0;
    let ddr_moe = (ddr * resolve_moe_ddr_efficiency(hw)?).max(0.5);
    let dec_exp = ((model.active_moe_bytes_per_token as f64) / (ddr_moe * 1e9)) * 1000.0;
    let dec_storage = est_storage_penalty_ms(
        host_mmap_total,
        hw.ram_available_bytes
            .saturating_sub(DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES)
            .saturating_sub(ple_plan.row_cache_bytes),
        hw.storage_seq_read_gbs,
        model.active_moe_bytes_per_token.saturating_add(cpu_rem),
    ) + ple_plan.decode_miss_io_ms;
    let dec_sync = (model.moe_layers as f64) * (DEFAULT_CPU_DISPATCH_US / 1000.0) * 0.35;
    let pp_chunk = req.prefill_chunk_tokens.max(1);
    let pp_exp_ms = ((model
        .moe_total_bytes
        .min(model.active_moe_bytes_per_token.saturating_mul(8)) as f64)
        / (ddr * 1e9)
        * 1000.0)
        / (pp_chunk.min(32) as f64);

    let cost = build_cost_summary(CostInputs {
        prefill_ms_tok: dec_non_exp / 16.0 + pp_exp_ms,
        non_exp_ms: dec_non_exp,
        exp_ddr_ms: dec_exp,
        xfer_ms: 0.0,
        sync_ms: dec_sync,
        storage_ms: dec_storage,
        overlap_credit_ms: 0.0,
        hit_rate: 0.0,
        feasible,
        target_tok_s: req.target_decode_tok_s,
    });
    Ok(CandidatePlanEvaluation {
        strategy: ExecutionStrategy::NativeMoeCpuExperts,
        implementation_status: ImplementationStatus::ImplementedExecutable,
        feasible,
        rejection_reasons: reasons,
        n_gpu_layers: model.n_layers,
        kv_placement: "gpu".into(),
        kv_type: model.kv_type.clone(),
        ring_slots: 0,
        pinned_host_bytes: 0,
        prefill_chunk_tokens: pp_chunk,
        max_concurrency: model.n_seq_max,
        est_vram_required_bytes: vram_req,
        est_ram_required_bytes: ram_req,
        hot_expert_cache_bytes: 0,
        ple_storage_backed: ple_plan.storage_backed,
        ple_row_cache_bytes: ple_plan.row_cache_bytes,
        cost,
        rationale: if ple_plan.storage_backed {
            format!(
                "Non-expert layers and KV resident on GPU; routed experts run from CPU DDR mmap with storage-backed PLE row cache ({:.0} MiB).",
                ple_plan.row_cache_bytes as f64 / BYTES_PER_MIB
            )
        } else {
            "Non-expert layers and KV resident on GPU; routed experts evaluated directly from CPU DDR mmap (avoids PCIe transfer).".into()
        },
    })
}

pub(super) fn evaluate_moe_stream_layer_major(
    model: &ModelResourceProfile,
    hw: &AdaptiveHwSnapshot,
    gpu: &AdaptiveGpuCapability,
    req: &AdaptivePlanRequest,
    vram_reserve: u64,
) -> Result<CandidatePlanEvaluation> {
    let mut reasons = Vec::new();
    if gpu.is_unified_memory {
        reasons.push(
            "PCIe layer-major streaming is unnecessary and rejected on unified UMA memory".into(),
        );
    }
    let ring_slots: u8 = DEFAULT_RING_SLOTS;
    let ring_bytes = mul_checked(
        model.max_moe_layer_bytes,
        u64::from(ring_slots),
        "moe_ring_bytes",
    )?;
    let state_vram = add_checked(
        add_checked(
            model.kv_cache_bytes,
            add_checked(
                model.recurrent_state_bytes,
                model.recurrent_shadow_bytes,
                "ms_rs_shadow",
            )?,
            "ms_state",
        )?,
        model.qsa_kpool_bytes,
        "ms_qsa",
    )?;
    let vram_req = add_checked(
        add_checked(model.gpu_non_moe_bytes, state_vram, "ms_w")?,
        add_checked(
            add_checked(ring_bytes, model.gpu_scratch_bytes, "ms_ring_sc")?,
            add_checked(
                DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES,
                vram_reserve,
                "ms_rt_res",
            )?,
            "ms_tail",
        )?,
        "ms_tot",
    )?;
    let pressure = hw.memory_pressure_elevated();
    let use_pinned = !pressure && hw.ram_available_bytes > ring_bytes.saturating_mul(4);
    let pinned_host_bytes = if use_pinned { ring_bytes } else { 0 };
    let ram_req = add_checked(
        add_checked(
            pinned_host_bytes,
            DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES,
            "ms_ram",
        )?,
        os_ram_reserve_bytes(hw, pinned_host_bytes)?,
        "ms_ram_res",
    )?;
    if vram_req > gpu.free_vram_bytes {
        reasons.push(format!(
            "VRAM infeasible for {ring_slots}-slot ring ({:.1} MiB) + non-experts/KV: need {:.1} MiB, free {:.1} MiB",
            ring_bytes as f64 / BYTES_PER_MIB,
            vram_req as f64 / BYTES_PER_MIB,
            gpu.free_vram_bytes as f64 / BYTES_PER_MIB
        ));
    }
    if hw.ram_available_bytes == 0 {
        reasons.push("Host RAM availability unknown (0 bytes); refusing unverified fit".into());
    } else if ram_req > hw.ram_available_bytes {
        reasons.push(format!(
            "RAM infeasible for streaming staging: need {:.1} MiB, avail {:.1} MiB",
            ram_req as f64 / BYTES_PER_MIB,
            hw.ram_available_bytes as f64 / BYTES_PER_MIB
        ));
    }
    let feasible = reasons.is_empty();
    let vbw = gpu.est_vram_bw_gbs.max(10.0);
    let pcie_bw = if use_pinned {
        gpu.pcie_h2d_pinned_gbs
    } else {
        gpu.pcie_h2d_pageable_gbs
    }
    .max(0.3);

    // Current layer-major streams ALL experts of each MoE layer per forward call.
    let dec_non_exp = ((model.gpu_non_moe_bytes as f64) / (vbw * 1e9)) * 1000.0;
    let dec_exp = ((model.active_moe_bytes_per_token as f64) / (vbw * 1e9)) * 1000.0;
    let dec_xfer = ((model.moe_total_bytes as f64) / (pcie_bw * 1e9)) * 1000.0;
    let dec_sync = (model.n_layers as f64) * (DEFAULT_LAYER_SYNC_US / 1000.0);
    let dec_storage = est_storage_penalty_ms(
        model.moe_total_bytes,
        hw.ram_available_bytes.saturating_sub(pinned_host_bytes),
        hw.storage_seq_read_gbs,
        model.moe_total_bytes,
    );
    let overlap_credit = if use_pinned {
        (dec_non_exp + dec_exp).min(dec_xfer) * 0.70
    } else {
        0.0
    };
    let pp_chunk = req.prefill_chunk_tokens.max(1);
    let pp_ms_tok = (dec_xfer + dec_non_exp + dec_exp + dec_sync + dec_storage - overlap_credit)
        / (pp_chunk as f64);

    let cost = build_cost_summary(CostInputs {
        prefill_ms_tok: pp_ms_tok,
        non_exp_ms: dec_non_exp,
        exp_ddr_ms: dec_exp,
        xfer_ms: dec_xfer,
        sync_ms: dec_sync,
        storage_ms: dec_storage,
        overlap_credit_ms: overlap_credit,
        hit_rate: 0.0,
        feasible,
        target_tok_s: req.target_decode_tok_s,
    });
    Ok(CandidatePlanEvaluation {
        strategy: ExecutionStrategy::NativeMoeStreamLayerMajor,
        implementation_status: ImplementationStatus::ImplementedExecutable,
        feasible,
        rejection_reasons: reasons,
        n_gpu_layers: model.n_layers,
        kv_placement: "gpu".into(),
        kv_type: model.kv_type.clone(),
        ring_slots,
        pinned_host_bytes,
        prefill_chunk_tokens: pp_chunk,
        max_concurrency: model.n_seq_max,
        est_vram_required_bytes: vram_req,
        est_ram_required_bytes: ram_req,
        hot_expert_cache_bytes: 0,
        ple_storage_backed: false,
        ple_row_cache_bytes: 0,
        cost,
        rationale: format!(
            "Double-buffered layer-major ring ({:.1} MiB, pinned={use_pinned}); amortizes PCIe across prefill chunk={pp_chunk} but reloads all experts on decode.",
            ring_bytes as f64 / BYTES_PER_MIB
        ),
    })
}

pub(super) fn evaluate_moe_hybrid_hot_cache(
    model: &ModelResourceProfile,
    hw: &AdaptiveHwSnapshot,
    gpu: &AdaptiveGpuCapability,
    req: &AdaptivePlanRequest,
    vram_reserve: u64,
) -> Result<CandidatePlanEvaluation> {
    let mut reasons = vec![if model.is_hybrid_recurrent {
        "not_implemented: hybrid MoE split-tier executor (zwaan_moe_split_hybrid) is scaffolded in C++ pending Z6.3/Z6.4 runner wiring and C ABI v1 exposure".into()
    } else {
        "not_implemented: Tier-0 VRAM hot-expert cache (zwaan_expert_cache) is implemented in C++ engine/ (Z6.2) but not yet exposed via C ABI v1 or executable from the Rust planner".into()
    }];
    let base_vram = add_checked(
        add_checked(model.gpu_non_moe_bytes, model.kv_cache_bytes, "mh_nb")?,
        add_checked(
            add_checked(
                add_checked(
                    model.recurrent_state_bytes,
                    model.recurrent_shadow_bytes,
                    "mh_rs_shadow",
                )?,
                model.qsa_kpool_bytes,
                "mh_rq",
            )?,
            add_checked(
                add_checked(
                    model.gpu_scratch_bytes,
                    DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES,
                    "mh_sc",
                )?,
                vram_reserve,
                "mh_res",
            )?,
            "mh_rqs",
        )?,
        "mh_tot",
    )?;
    let headroom = gpu.free_vram_bytes.saturating_sub(base_vram);
    let hot_cache_bytes = headroom.min(model.moe_total_bytes);
    if model.avg_single_expert_bytes == 0
        || hot_cache_bytes < model.avg_single_expert_bytes.saturating_mul(4)
    {
        reasons
            .push("Insufficient leftover VRAM headroom for at least 4 cached expert slots".into());
    } else if hot_cache_bytes >= model.moe_total_bytes {
        reasons.push(
            "100% of routed experts fit in VRAM; FullGpuResident strictly dominates hybrid hot cache"
                .into(),
        );
    }
    let cpu_rem = model.non_moe_bytes.saturating_sub(model.gpu_non_moe_bytes);
    let non_ple_host = model
        .moe_total_bytes
        .saturating_sub(hot_cache_bytes)
        .saturating_add(cpu_rem);
    let ple_plan = resolve_ple_storage_plan(model, hw, non_ple_host)?;
    let ram_req = add_checked(
        add_checked(
            add_checked(
                ((model.moe_total_bytes as f64) * 0.45).ceil() as u64, // matches MMAP_MOE_MIN_WS_FRAC lower bound
                ple_plan.ram_bytes,
                "mh_ple",
            )?,
            DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES,
            "mh_ram",
        )?,
        os_ram_reserve_bytes(hw, non_ple_host.saturating_add(ple_plan.ram_bytes))?,
        "mh_ram_res",
    )?;
    if hw.ram_available_bytes == 0 {
        reasons.push("Available RAM unknown; refusing to claim hot-cache feasibility".into());
    } else if ram_req > hw.ram_available_bytes {
        reasons.push(format!(
            "RAM infeasible for miss-tier CPU experts: need >= {:.1} MiB, avail {:.1} MiB",
            ram_req as f64 / BYTES_PER_MIB,
            hw.ram_available_bytes as f64 / BYTES_PER_MIB
        ));
    }
    let vram_frac = if model.moe_total_bytes > 0 {
        (hot_cache_bytes as f64 / model.moe_total_bytes as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Skew-aware hit rate estimate (conservative concave lift unless user supplies measured rate).
    let est_hit_rate = req
        .expected_expert_hit_rate
        .map(|h| h.clamp(0.0, 1.0))
        .unwrap_or_else(|| (vram_frac.powf(0.65)).clamp(0.0, 1.0));
    let feasible = reasons.is_empty();

    let vbw = gpu.est_vram_bw_gbs.max(10.0);
    let ddr = hw.ddr_peak_gbs.max(1.0);
    let host_mmap_total = non_ple_host.saturating_add(if ple_plan.storage_backed {
        0
    } else {
        model.ple_bytes
    });
    let dec_non_exp = ((model.gpu_non_moe_bytes as f64) / (vbw * 1e9)) * 1000.0
        + ((cpu_rem as f64) / (ddr * 1e9)) * 1000.0;
    let hot_active = (model.active_moe_bytes_per_token as f64) * est_hit_rate;
    let miss_active = (model.active_moe_bytes_per_token as f64) * (1.0 - est_hit_rate);
    // Split-tier hybrid: cached hot experts execute on GPU VRAM; misses compute in-place on CPU DDR (zero PCIe stall!).
    let dec_exp = (hot_active / (vbw * 1e9)) * 1000.0 + (miss_active / (ddr * 1e9)) * 1000.0;
    let dec_sync = (model.moe_layers as f64) * (DEFAULT_CPU_DISPATCH_US / 1000.0) * 0.25;
    let dec_storage = est_storage_penalty_ms(
        host_mmap_total,
        hw.ram_available_bytes
            .saturating_sub(DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES)
            .saturating_sub(ple_plan.row_cache_bytes),
        hw.storage_seq_read_gbs,
        (miss_active as u64).saturating_add(cpu_rem),
    ) + ple_plan.decode_miss_io_ms;
    let pp_chunk = req.prefill_chunk_tokens.max(1);
    let pp_ms_tok = (dec_non_exp + dec_exp) / (pp_chunk.min(32) as f64);

    let cost = build_cost_summary(CostInputs {
        prefill_ms_tok: pp_ms_tok,
        non_exp_ms: dec_non_exp,
        exp_ddr_ms: dec_exp,
        xfer_ms: 0.0,
        sync_ms: dec_sync,
        storage_ms: dec_storage,
        overlap_credit_ms: 0.0,
        hit_rate: est_hit_rate,
        feasible,
        target_tok_s: req.target_decode_tok_s,
    });
    Ok(CandidatePlanEvaluation {
        strategy: ExecutionStrategy::NativeMoeHybridHotCache,
        implementation_status: ImplementationStatus::EstimatedUnimplemented,
        feasible,
        rejection_reasons: reasons,
        n_gpu_layers: model.n_layers,
        kv_placement: "gpu".into(),
        kv_type: model.kv_type.clone(),
        ring_slots: 0,
        pinned_host_bytes: 0,
        prefill_chunk_tokens: pp_chunk,
        max_concurrency: model.n_seq_max,
        est_vram_required_bytes: add_checked(base_vram, hot_cache_bytes, "mh_vram_tot")?,
        est_ram_required_bytes: ram_req,
        hot_expert_cache_bytes: hot_cache_bytes,
        ple_storage_backed: ple_plan.storage_backed,
        ple_row_cache_bytes: ple_plan.row_cache_bytes,
        cost,
        rationale: format!(
            "Pins {:.1} MiB ({:.0}% of routed experts) as Tier-0 hot cache in VRAM; misses run in-place on CPU DDR without per-token PCIe stall (est. hit={:.0}%).",
            hot_cache_bytes as f64 / BYTES_PER_MIB,
            vram_frac * 100.0,
            est_hit_rate * 100.0
        ),
    })
}
