//! Analytical cost model and strategy evaluators for the Z5 adaptive planner (`adaptive.rs`).

use crate::error::{Result, ZwaanError};

use super::adaptive::{
    add_checked, mib_to_bytes_checked, mul_checked, round2, AdaptiveGpuCapability,
    AdaptiveHwSnapshot, AdaptivePlanRequest, BottleneckKind, CandidatePlanEvaluation, CostEstimate,
    ExecutionStrategy, ImplementationStatus, ModelResourceProfile, BYTES_PER_MIB,
    DEFAULT_CPU_DISPATCH_US, DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES, DEFAULT_GPU_DECODE_LAUNCH_US,
    DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES, DEFAULT_LAYER_SYNC_US, DEFAULT_MOE_DDR_EFFICIENCY,
    DEFAULT_PLE_COLD_BATCH_16_MS, DEFAULT_PLE_ROW_CACHE_MAX_BYTES, DEFAULT_PLE_ROW_CACHE_MIN_BYTES,
    DEFAULT_RING_SLOTS, EXPERIMENTAL_KV_TYPES, SUPPORTED_NATIVE_KV_TYPES,
};
use super::dynamic_os_ram_reserve_mib;

pub(super) fn validate_request_kv(req: &AdaptivePlanRequest) -> Result<()> {
    let kv = req.kv_type.trim().to_ascii_lowercase();
    if req.native_engine && !SUPPORTED_NATIVE_KV_TYPES.contains(&kv.as_str()) {
        return Err(ZwaanError::InvalidConfig(format!(
            "unsupported native KV cache type {kv:?}; supported: F16 (default), Q8_0, F32; experimental opt-in: Q4_0"
        )));
    }
    if EXPERIMENTAL_KV_TYPES.contains(&kv.as_str())
        && (!req.kv_type_explicit || !req.allow_experimental_kv)
    {
        return Err(ZwaanError::InvalidConfig(format!(
            "experimental KV cache type {kv:?} requires explicit user opt-in (never implicit default)"
        )));
    }
    Ok(())
}

fn resolve_moe_ddr_efficiency(hw: &AdaptiveHwSnapshot) -> Result<f64> {
    match hw.moe_ddr_efficiency {
        Some(v) if v.is_finite() && (0.05..=1.0).contains(&v) => Ok(v),
        Some(v) => Err(ZwaanError::InvalidConfig(format!(
            "invalid moe_ddr_efficiency {v:?}; expected finite value in [0.05, 1.0]"
        ))),
        None => Ok(DEFAULT_MOE_DDR_EFFICIENCY),
    }
}

fn est_storage_penalty_ms(
    working_set_bytes: u64,
    ram_avail_bytes: u64,
    storage_gbs: f64,
    bytes_read_per_tok: u64,
) -> f64 {
    if working_set_bytes <= ram_avail_bytes || storage_gbs <= 0.0 || bytes_read_per_tok == 0 {
        return 0.0;
    }
    // Fraction of file-backed weights unlikely to stay hot in OS page cache.
    let miss_frac = (1.0 - (ram_avail_bytes as f64 / working_set_bytes as f64)).clamp(0.0, 1.0);
    let cold_bytes = (bytes_read_per_tok as f64) * miss_frac;
    (cold_bytes / (storage_gbs * 1e9)) * 1000.0
}

struct PleStoragePlan {
    storage_backed: bool,
    ram_bytes: u64,
    row_cache_bytes: u64,
    decode_miss_io_ms: f64,
}

fn resolve_ple_storage_plan(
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
        (spare / 2).clamp((16 * 1024 * 1024).min(spare), DEFAULT_PLE_ROW_CACHE_MAX_BYTES)
    } else {
        DEFAULT_PLE_ROW_CACHE_MIN_BYTES
    }
    .min(model.ple_bytes);
    let hit_rate = if cache_bytes >= 32 * 1024 * 1024 {
        0.69
    } else if cache_bytes >= 16 * 1024 * 1024 {
        0.65
    } else if cache_bytes >= 8 * 1024 * 1024 {
        0.60
    } else {
        0.50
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

fn classify_bottleneck(cost: &CostEstimate, feasible: bool) -> BottleneckKind {
    if !feasible {
        return BottleneckKind::MemoryInfeasible;
    }
    let pairs = [
        (cost.decode_storage_ms, BottleneckKind::StorageIoBound),
        (
            cost.decode_transfer_ms - cost.dma_overlap_credit_ms,
            BottleneckKind::PcieTransferBound,
        ),
        (cost.decode_expert_ms, BottleneckKind::DdrBandwidthBound),
        (cost.decode_sync_ms, BottleneckKind::SyncOverheadBound),
        (
            cost.decode_non_expert_ms,
            BottleneckKind::VramBandwidthBound,
        ),
    ];
    pairs
        .into_iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, k)| k)
        .unwrap_or(BottleneckKind::ComputeBound)
}

fn finalize_target(cost: &mut CostEstimate, target_tok_s: Option<f64>) {
    if let Some(t) = target_tok_s.filter(|&v| v > 0.0) {
        let budget = 1000.0 / t;
        cost.target_budget_ms_per_tok = Some(round2(budget));
        cost.meets_target_decode_tok_s =
            Some(cost.decode_ms_per_tok > 0.0 && cost.decode_ms_per_tok <= budget);
    }
}

struct CostInputs {
    prefill_ms_tok: f64,
    non_exp_ms: f64,
    exp_ddr_ms: f64,
    xfer_ms: f64,
    sync_ms: f64,
    storage_ms: f64,
    overlap_credit_ms: f64,
    hit_rate: f64,
    feasible: bool,
    target_tok_s: Option<f64>,
}

fn build_cost_summary(inp: CostInputs) -> CostEstimate {
    // Do NOT sum overlapping DMA and compute: subtract overlap credit bounded by min(compute, dma).
    let raw_total = inp.non_exp_ms + inp.exp_ddr_ms + inp.xfer_ms + inp.sync_ms + inp.storage_ms
        - inp.overlap_credit_ms;
    let dec_ms = raw_total.max(0.01);
    let pp_ms = inp.prefill_ms_tok.max(0.001);
    let mut cost = CostEstimate {
        prefill_ms_per_tok: round2(pp_ms),
        prefill_tok_s: round2(1000.0 / pp_ms),
        decode_ms_per_tok: round2(dec_ms),
        decode_tok_s: round2(1000.0 / dec_ms),
        decode_non_expert_ms: round2(inp.non_exp_ms),
        decode_expert_ms: round2(inp.exp_ddr_ms),
        decode_transfer_ms: round2(inp.xfer_ms),
        decode_sync_ms: round2(inp.sync_ms),
        decode_storage_ms: round2(inp.storage_ms),
        dma_overlap_credit_ms: round2(inp.overlap_credit_ms),
        est_expert_cache_hit_rate: round2(inp.hit_rate),
        meets_target_decode_tok_s: None,
        target_budget_ms_per_tok: None,
        bottleneck: BottleneckKind::ComputeBound,
    };
    cost.bottleneck = classify_bottleneck(&cost, inp.feasible);
    finalize_target(&mut cost, inp.target_tok_s);
    cost
}

fn os_ram_reserve_bytes(hw: &AdaptiveHwSnapshot, resident_bytes: u64) -> Result<u64> {
    let total_mib = (hw.ram_total_bytes as f64) / BYTES_PER_MIB;
    let res_mib = (resident_bytes as f64) / BYTES_PER_MIB;
    mib_to_bytes_checked(dynamic_os_ram_reserve_mib(
        (total_mib > 0.0).then_some(total_mib),
        res_mib,
    ))
}

pub(super) fn evaluate_cpu_only(
    model: &ModelResourceProfile,
    hw: &AdaptiveHwSnapshot,
    req: &AdaptivePlanRequest,
) -> Result<CandidatePlanEvaluation> {
    let non_exp_and_active = model
        .non_moe_bytes
        .saturating_add(model.active_moe_bytes_per_token);
    let ram_base = add_checked(
        model.kv_cache_bytes,
        model.recurrent_state_bytes,
        "cpu_state",
    )?;
    let ram_base = add_checked(ram_base, model.qsa_kpool_bytes, "cpu_qsa")?;
    let ram_base = add_checked(ram_base, model.cpu_scratch_bytes, "cpu_scratch")?;
    let ram_base = add_checked(ram_base, DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES, "cpu_rt")?;
    let non_ple_model = model.non_moe_bytes.saturating_add(model.moe_total_bytes);
    let ple_plan = resolve_ple_storage_plan(model, hw, non_ple_model)?;
    let ram_reserve = os_ram_reserve_bytes(hw, non_ple_model.saturating_add(ple_plan.ram_bytes))?;
    // File-backed mmap requires at least active non-PLE working set + PLE (or bounded row cache) + OS margin.
    let min_mmap_ws = ((non_ple_model as f64) * 0.50).ceil() as u64;
    let ram_req = add_checked(
        add_checked(
            add_checked(ram_base, min_mmap_ws, "cpu_ws")?,
            ple_plan.ram_bytes,
            "cpu_ple",
        )?,
        ram_reserve,
        "cpu_res",
    )?;

    let mut reasons = Vec::new();
    if hw.ram_available_bytes == 0 {
        reasons.push("Host RAM availability unknown (0 bytes); refusing unverified fit".into());
    } else if ram_req > hw.ram_available_bytes {
        reasons.push(format!(
            "RAM infeasible: need >= {:.1} MiB (50% mmap ws + state + OS margin), avail {:.1} MiB",
            ram_req as f64 / BYTES_PER_MIB,
            hw.ram_available_bytes as f64 / BYTES_PER_MIB
        ));
    }
    let feasible = reasons.is_empty();
    let ddr = hw.ddr_peak_gbs.max(1.0);
    let dec_non_exp = ((model.non_moe_bytes as f64) / (ddr * 1e9)) * 1000.0;
    let ddr_moe = (ddr * resolve_moe_ddr_efficiency(hw)?).max(0.5);
    let dec_exp = ((model.active_moe_bytes_per_token as f64) / (ddr_moe * 1e9)) * 1000.0;
    let dec_storage = est_storage_penalty_ms(
        non_ple_model.saturating_add(if ple_plan.storage_backed {
            0
        } else {
            model.ple_bytes
        }),
        hw.ram_available_bytes
            .saturating_sub(ram_base)
            .saturating_sub(ple_plan.row_cache_bytes),
        hw.storage_seq_read_gbs,
        non_exp_and_active,
    ) + ple_plan.decode_miss_io_ms;
    let pp_chunk = req.prefill_chunk_tokens.max(1);
    let pp_bytes_per_tok = (non_exp_and_active as f64) / (pp_chunk.min(32) as f64);
    let pp_ms_tok = (pp_bytes_per_tok / (ddr * 1e9)) * 1000.0 + dec_storage * 0.15;
    let cost = build_cost_summary(CostInputs {
        prefill_ms_tok: pp_ms_tok,
        non_exp_ms: dec_non_exp,
        exp_ddr_ms: dec_exp,
        xfer_ms: 0.0,
        sync_ms: DEFAULT_CPU_DISPATCH_US / 1000.0,
        storage_ms: dec_storage,
        overlap_credit_ms: 0.0,
        hit_rate: 0.0,
        feasible,
        target_tok_s: req.target_decode_tok_s,
    });
    Ok(CandidatePlanEvaluation {
        strategy: ExecutionStrategy::CpuOnly,
        implementation_status: ImplementationStatus::ImplementedExecutable,
        feasible,
        rejection_reasons: reasons,
        n_gpu_layers: 0,
        kv_placement: "cpu".into(),
        kv_type: model.kv_type.clone(),
        ring_slots: 0,
        pinned_host_bytes: 0,
        prefill_chunk_tokens: pp_chunk,
        max_concurrency: model.n_seq_max,
        est_vram_required_bytes: 0,
        est_ram_required_bytes: ram_req,
        hot_expert_cache_bytes: 0,
        ple_storage_backed: ple_plan.storage_backed,
        ple_row_cache_bytes: ple_plan.row_cache_bytes,
        cost,
        rationale: "Pure CPU mmap execution; zero GPU/PCIe usage, bounded by host DDR bandwidth."
            .into(),
    })
}

pub(super) fn evaluate_full_gpu(
    model: &ModelResourceProfile,
    hw: &AdaptiveHwSnapshot,
    gpu: &AdaptiveGpuCapability,
    req: &AdaptivePlanRequest,
    vram_reserve: u64,
) -> Result<CandidatePlanEvaluation> {
    let weights_vram = add_checked(model.gpu_non_moe_bytes, model.moe_total_bytes, "full_gpu_w")?;
    let state_vram = add_checked(
        add_checked(
            model.kv_cache_bytes,
            add_checked(
                model.recurrent_state_bytes,
                model.recurrent_shadow_bytes,
                "fg_rs_shadow",
            )?,
            "fg_kv_rs",
        )?,
        model.qsa_kpool_bytes,
        "fg_qsa",
    )?;
    let vram_req = add_checked(
        add_checked(weights_vram, state_vram, "fg_ws")?,
        add_checked(
            model.gpu_scratch_bytes,
            DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES,
            "fg_sc",
        )?,
        "fg_tot",
    )?;
    let vram_total_with_reserve = add_checked(vram_req, vram_reserve, "fg_res")?;
    let cpu_rem = model.non_moe_bytes.saturating_sub(model.gpu_non_moe_bytes);
    let ram_req = add_checked(
        add_checked(cpu_rem, model.ple_bytes / 2, "fg_ram_w")?,
        DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES,
        "fg_ram_rt",
    )?;

    let mut reasons = Vec::new();
    if vram_total_with_reserve > gpu.free_vram_bytes {
        reasons.push(format!(
            "VRAM infeasible: need {:.1} MiB (incl. {:.1} MiB reserve), free {:.1} MiB",
            vram_total_with_reserve as f64 / BYTES_PER_MIB,
            vram_reserve as f64 / BYTES_PER_MIB,
            gpu.free_vram_bytes as f64 / BYTES_PER_MIB
        ));
    }
    if hw.ram_available_bytes == 0 {
        reasons.push("Host RAM availability unknown (0 bytes); refusing unverified fit".into());
    } else if ram_req > hw.ram_available_bytes {
        reasons.push(format!(
            "Host RAM infeasible for residual weights/runtime: need {:.1} MiB, avail {:.1} MiB",
            ram_req as f64 / BYTES_PER_MIB,
            hw.ram_available_bytes as f64 / BYTES_PER_MIB
        ));
    }
    let feasible = reasons.is_empty();
    let vbw = gpu.est_vram_bw_gbs.max(10.0);
    let dec_non_exp = ((model.gpu_non_moe_bytes as f64) / (vbw * 1e9)) * 1000.0;
    let dec_exp = ((model.active_moe_bytes_per_token as f64) / (vbw * 1e9)) * 1000.0;
    let dec_ddr_emb = ((cpu_rem as f64) / (hw.ddr_peak_gbs.max(1.0) * 1e9)) * 1000.0;
    let pp_chunk = req.prefill_chunk_tokens.max(1);
    let pp_ms_tok = ((model
        .gpu_non_moe_bytes
        .saturating_add(model.active_moe_bytes_per_token) as f64)
        / (vbw * 1e9)
        * 1000.0)
        / (pp_chunk.min(64) as f64);

    let cost = build_cost_summary(CostInputs {
        prefill_ms_tok: pp_ms_tok,
        non_exp_ms: dec_non_exp + dec_ddr_emb,
        exp_ddr_ms: dec_exp,
        xfer_ms: 0.0,
        sync_ms: DEFAULT_GPU_DECODE_LAUNCH_US / 1000.0,
        storage_ms: 0.0,
        overlap_credit_ms: 0.0,
        hit_rate: if model.is_moe { 1.0 } else { 0.0 },
        feasible,
        target_tok_s: req.target_decode_tok_s,
    });
    Ok(CandidatePlanEvaluation {
        strategy: ExecutionStrategy::FullGpuResident,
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
        est_vram_required_bytes: vram_total_with_reserve,
        est_ram_required_bytes: ram_req,
        hot_expert_cache_bytes: if model.is_moe {
            model.moe_total_bytes
        } else {
            0
        },
        ple_storage_backed: false,
        ple_row_cache_bytes: 0,
        cost,
        rationale:
            "All layers (and experts if MoE) resident in VRAM; avoids per-token PCIe streaming."
                .into(),
    })
}

pub(super) fn evaluate_partial_gpu_dense(
    model: &ModelResourceProfile,
    hw: &AdaptiveHwSnapshot,
    gpu: &AdaptiveGpuCapability,
    req: &AdaptivePlanRequest,
    vram_reserve: u64,
) -> Result<CandidatePlanEvaluation> {
    let fixed_vram = add_checked(
        add_checked(
            add_checked(model.kv_cache_bytes, model.qsa_kpool_bytes, "pg_kv_qsa")?,
            add_checked(
                model.recurrent_state_bytes,
                model.recurrent_shadow_bytes,
                "pg_rs_shadow",
            )?,
            "pg_state",
        )?,
        add_checked(
            model.gpu_scratch_bytes,
            DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES,
            "pg_sc",
        )?,
        "pg_fix",
    )?;
    let fixed_vram = add_checked(fixed_vram, vram_reserve, "pg_res")?;
    let per_layer_bytes = if model.n_layers > 0 {
        model.gpu_non_moe_bytes / (model.n_layers as u64)
    } else {
        0
    };
    let mut reasons = Vec::new();
    let avail_for_layers = gpu.free_vram_bytes.saturating_sub(fixed_vram);
    let n_gpu_layers = avail_for_layers
        .checked_div(per_layer_bytes)
        .map(|n| (n as usize).min(model.n_layers))
        .unwrap_or(0);
    if n_gpu_layers == 0 || n_gpu_layers == model.n_layers {
        reasons.push(if n_gpu_layers == 0 {
            "VRAM insufficient to hold even 1 dense layer plus KV/scratch/reserve".into()
        } else {
            "All layers fit in VRAM; FullGpuResident strictly dominates PartialGpuOffload".into()
        });
    }
    let gpu_w = (n_gpu_layers as u64).saturating_mul(per_layer_bytes);
    let cpu_w = model.total_model_bytes.saturating_sub(gpu_w);
    let vram_req = add_checked(fixed_vram, gpu_w, "pg_vram_tot")?;
    let ram_req = add_checked(
        add_checked(cpu_w / 2, DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES, "pg_ram")?,
        os_ram_reserve_bytes(hw, cpu_w)?,
        "pg_ram_res",
    )?;
    if hw.ram_available_bytes == 0 {
        reasons.push("Host RAM availability unknown (0 bytes); refusing unverified fit".into());
    } else if ram_req > hw.ram_available_bytes {
        reasons.push(format!(
            "RAM infeasible for CPU-side layers: need {:.1} MiB, avail {:.1} MiB",
            ram_req as f64 / BYTES_PER_MIB,
            hw.ram_available_bytes as f64 / BYTES_PER_MIB
        ));
    }
    let feasible = reasons.is_empty();
    let vbw = gpu.est_vram_bw_gbs.max(10.0);
    let ddr = hw.ddr_peak_gbs.max(1.0);
    let dec_non_exp = ((gpu_w as f64) / (vbw * 1e9)) * 1000.0;
    let dec_cpu = ((cpu_w as f64) / (ddr * 1e9)) * 1000.0;
    let dec_storage = est_storage_penalty_ms(
        cpu_w,
        hw.ram_available_bytes,
        hw.storage_seq_read_gbs,
        cpu_w,
    );
    let cost = build_cost_summary(CostInputs {
        prefill_ms_tok: (dec_non_exp + dec_cpu) / 16.0,
        non_exp_ms: dec_non_exp,
        exp_ddr_ms: dec_cpu,
        xfer_ms: 0.0,
        sync_ms: (DEFAULT_GPU_DECODE_LAUNCH_US + DEFAULT_CPU_DISPATCH_US) / 1000.0,
        storage_ms: dec_storage,
        overlap_credit_ms: 0.0,
        hit_rate: 0.0,
        feasible,
        target_tok_s: req.target_decode_tok_s,
    });
    Ok(CandidatePlanEvaluation {
        strategy: ExecutionStrategy::PartialGpuOffload,
        implementation_status: ImplementationStatus::ImplementedExecutable,
        feasible,
        rejection_reasons: reasons,
        n_gpu_layers,
        kv_placement: "gpu".into(),
        kv_type: model.kv_type.clone(),
        ring_slots: 0,
        pinned_host_bytes: 0,
        prefill_chunk_tokens: req.prefill_chunk_tokens.max(1),
        max_concurrency: model.n_seq_max,
        est_vram_required_bytes: vram_req,
        est_ram_required_bytes: ram_req,
        hot_expert_cache_bytes: 0,
        ple_storage_backed: false,
        ple_row_cache_bytes: 0,
        cost,
        rationale: format!(
            "Offloads {n_gpu_layers}/{} dense layers to VRAM; remainder streams from host DDR.",
            model.n_layers
        ),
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
    let min_exp_ws = ((model.moe_total_bytes as f64) * 0.45).ceil() as u64;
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
                ((model.moe_total_bytes as f64) * 0.45).ceil() as u64,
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
