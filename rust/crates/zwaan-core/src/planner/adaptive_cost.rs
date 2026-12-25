//! Analytical cost model and strategy evaluators for the Z5 adaptive planner (`adaptive.rs`).

use crate::error::{Result, ZwaanError};

use super::adaptive::{
    add_checked, mib_to_bytes_checked, round2, AdaptiveGpuCapability, AdaptiveHwSnapshot,
    AdaptivePlanRequest, BottleneckKind, CandidatePlanEvaluation, CostEstimate, ExecutionStrategy,
    ImplementationStatus, ModelResourceProfile, BYTES_PER_MIB, DEFAULT_CPU_DISPATCH_US,
    DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES, DEFAULT_GPU_DECODE_LAUNCH_US,
    DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES, DEFAULT_MOE_DDR_EFFICIENCY, EXPERIMENTAL_KV_TYPES,
    SUPPORTED_NATIVE_KV_TYPES,
};
use super::dynamic_os_ram_reserve_mib;
use super::ple_cost::resolve_ple_storage_plan;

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

pub(super) fn resolve_moe_ddr_efficiency(hw: &AdaptiveHwSnapshot) -> Result<f64> {
    match hw.moe_ddr_efficiency {
        Some(v) if v.is_finite() && (0.05..=1.0).contains(&v) => Ok(v),
        Some(v) => Err(ZwaanError::InvalidConfig(format!(
            "invalid moe_ddr_efficiency {v:?}; expected finite value in [0.05, 1.0]"
        ))),
        None => Ok(DEFAULT_MOE_DDR_EFFICIENCY),
    }
}

pub(super) fn est_storage_penalty_ms(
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

pub(super) struct CostInputs {
    pub(super) prefill_ms_tok: f64,
    pub(super) non_exp_ms: f64,
    pub(super) exp_ddr_ms: f64,
    pub(super) xfer_ms: f64,
    pub(super) sync_ms: f64,
    pub(super) storage_ms: f64,
    pub(super) overlap_credit_ms: f64,
    pub(super) hit_rate: f64,
    pub(super) feasible: bool,
    pub(super) target_tok_s: Option<f64>,
}

pub(super) fn build_cost_summary(inp: CostInputs) -> CostEstimate {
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

pub(super) fn os_ram_reserve_bytes(hw: &AdaptiveHwSnapshot, resident_bytes: u64) -> Result<u64> {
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
