//! Analytical cost model and strategy evaluators for the Z5 adaptive planner (`adaptive.rs`).

use crate::error::{Result, ZwaanError};

use super::adaptive::{
    add_checked, build_model_resource_profile, mib_to_bytes_checked, round2, AdaptiveGpuCapability,
    AdaptiveHwSnapshot, AdaptivePlanRequest, BottleneckKind, CandidatePlanEvaluation, CostEstimate,
    ExecutionStrategy, ImplementationStatus, ModelResourceProfile, BYTES_PER_MIB,
    DEFAULT_CPU_DISPATCH_US, DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES, DEFAULT_GPU_DECODE_LAUNCH_US,
    DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES, DEFAULT_LAYER_SYNC_US, DEFAULT_MOE_DDR_EFFICIENCY,
};
use super::candidates::{
    build_plan_explainability, cmp_candidates_multi_objective, estimate_partial_split_overhead_ms,
    signed_headroom, validate_explicit_kv_codec, CandidateGrid, CandidateRankMeta,
    DenseMemoryGeometry, PartialSplitInputs, PlanExplainability, RejectedCandidateSummary,
};
use super::dynamic_os_ram_reserve_mib;
use super::ple_cost::{
    evaluate_moe_cpu_experts, evaluate_moe_hybrid_hot_cache, evaluate_moe_stream_layer_major,
    resolve_ple_storage_plan,
};

pub(super) fn validate_request_kv(req: &AdaptivePlanRequest) -> Result<()> {
    let kv = req.kv_type.trim().to_ascii_lowercase();
    if req.auto_kv || kv == "auto" {
        return Ok(());
    }
    validate_explicit_kv_codec(
        &kv,
        req.native_engine,
        req.kv_type_explicit,
        req.allow_experimental_kv,
    )?;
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
    // Cost-model lower-bound dense working-set fraction (distinct from conservative admission `DEFAULT_FILE_RESIDENCY_FRAC = 0.85`).
    const MMAP_DENSE_MIN_WS_FRAC: f64 = 0.50;
    let min_mmap_ws = ((non_ple_model as f64) * MMAP_DENSE_MIN_WS_FRAC).ceil() as u64;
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
    if let Some(ex_ngl) = req.explicit_n_gpu_layers {
        if ex_ngl == 0 {
            reasons.push("Explicit n_gpu_layers=0 forces CPU-only execution".into());
        } else if ex_ngl > 0 && (ex_ngl as usize) < model.n_layers {
            reasons.push(format!(
                "Explicit n_gpu_layers={ex_ngl} limits offload below total layers={}",
                model.n_layers
            ));
        }
    }
    if req.kv_offload == Some(false) {
        reasons.push(
            "Explicit kv_offload=false keeps KV on host RAM; FullGpuResident requires GPU KV"
                .into(),
        );
    }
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
    let kv_on_gpu = req.kv_offload.unwrap_or(true);
    let kv_total_bytes = add_checked(model.kv_cache_bytes, model.qsa_kpool_bytes, "pg_kv_qsa")?;
    let (kv_vram_bytes, kv_ram_bytes) = if kv_on_gpu {
        (kv_total_bytes, 0)
    } else {
        (0, kv_total_bytes)
    };
    let layer_sizes_mib: Vec<f64> = model
        .layer_bytes
        .iter()
        .map(|&b| (b as f64) / BYTES_PER_MIB)
        .collect();
    let geom = DenseMemoryGeometry::from_totals(
        model.n_layers,
        (model.gpu_non_moe_bytes as f64) / BYTES_PER_MIB,
        (model.fixed_lm_head_bytes as f64) / BYTES_PER_MIB,
        (model.embd_host_bytes as f64) / BYTES_PER_MIB,
        &layer_sizes_mib,
    );
    let fixed_lm_head_bytes = mib_to_bytes_checked(geom.lm_head_gpu_mib)?;
    let embd_host_bytes = mib_to_bytes_checked(geom.embd_host_mib)?;
    let fixed_vram = add_checked(
        add_checked(
            add_checked(fixed_lm_head_bytes, kv_vram_bytes, "pg_lm_kv")?,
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
    let mut reasons = Vec::new();
    let (n_gpu_layers, gpu_layers_mib, cpu_layers_mib) = match req.explicit_n_gpu_layers {
        Some(0) => {
            reasons.push("Explicit n_gpu_layers=0 forces CPU-only execution".into());
            (0, 0.0, geom.all_layers_mib)
        }
        Some(ex_k) if ex_k > 0 => geom.split_tail_layers(ex_k as usize),
        _ => {
            let avail_for_layers_mib =
                (gpu.free_vram_bytes.saturating_sub(fixed_vram) as f64) / BYTES_PER_MIB;
            geom.pack_tail_layers(avail_for_layers_mib)
        }
    };
    if req.explicit_n_gpu_layers.is_none()
        || req
            .explicit_n_gpu_layers
            .is_some_and(|k| k >= model.n_layers as i32)
    {
        if n_gpu_layers == 0 {
            reasons.push(
                "VRAM insufficient to hold even 1 dense layer plus lm_head/KV/scratch/reserve"
                    .into(),
            );
        } else if n_gpu_layers == model.n_layers && kv_on_gpu {
            reasons.push(
                "All layers fit in VRAM; FullGpuResident strictly dominates PartialGpuOffload"
                    .into(),
            );
        }
    }
    let gpu_layers_bytes = mib_to_bytes_checked(gpu_layers_mib)?;
    let cpu_layers_bytes = mib_to_bytes_checked(cpu_layers_mib)?;
    let gpu_w = add_checked(fixed_lm_head_bytes, gpu_layers_bytes, "pg_gpu_w")?;
    let cpu_w = add_checked(cpu_layers_bytes, embd_host_bytes, "pg_cpu_w")?;
    let vram_req = add_checked(fixed_vram, gpu_layers_bytes, "pg_vram_tot")?;
    if vram_req > gpu.free_vram_bytes && reasons.is_empty() {
        reasons.push(format!(
            "VRAM infeasible for explicit n_gpu_layers={n_gpu_layers}: need {:.1} MiB (incl. {:.1} MiB reserve), free {:.1} MiB",
            vram_req as f64 / BYTES_PER_MIB,
            vram_reserve as f64 / BYTES_PER_MIB,
            gpu.free_vram_bytes as f64 / BYTES_PER_MIB
        ));
    }
    let ram_req = add_checked(
        add_checked(
            add_checked(cpu_w / 2, kv_ram_bytes, "pg_ram_kv")?,
            DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES,
            "pg_ram",
        )?,
        os_ram_reserve_bytes(hw, cpu_w.saturating_add(kv_ram_bytes))?,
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
    let n_cpu_layers = model.n_layers.saturating_sub(n_gpu_layers);
    let cpu_kv_write_bytes_per_tok = if kv_on_gpu && n_cpu_layers > 0 && model.n_layers > 0 {
        model
            .kv_cache_bytes
            .checked_div(u64::from(model.n_ctx.max(1)))
            .unwrap_or(0)
            .saturating_mul(n_cpu_layers as u64)
            / (model.n_layers as u64)
    } else {
        0
    };
    let pp_chunk = req.prefill_chunk_tokens.max(1);
    let (xfer_ms, sync_ms, pp_xfer_ms_tok) =
        estimate_partial_split_overhead_ms(&PartialSplitInputs {
            embd_dim: model.embd_dim,
            n_cpu_layers,
            kv_on_gpu,
            cpu_kv_write_bytes_per_tok,
            gpu,
            prefill_chunk_tokens: pp_chunk,
            default_gpu_launch_us: DEFAULT_GPU_DECODE_LAUNCH_US,
            default_cpu_dispatch_us: DEFAULT_CPU_DISPATCH_US,
            default_layer_sync_us: DEFAULT_LAYER_SYNC_US,
        });
    let dec_non_exp = ((gpu_w as f64) / (vbw * 1e9)) * 1000.0;
    let dec_cpu = ((cpu_layers_bytes as f64) / (ddr * 1e9)) * 1000.0;
    let dec_storage = est_storage_penalty_ms(
        cpu_w,
        hw.ram_available_bytes.saturating_sub(kv_ram_bytes),
        hw.storage_seq_read_gbs,
        cpu_layers_bytes,
    );
    let pp_ms_tok =
        dec_non_exp / 16.0 + dec_cpu / 12.0 + pp_xfer_ms_tok + sync_ms / (pp_chunk as f64);
    let cost = build_cost_summary(CostInputs {
        prefill_ms_tok: pp_ms_tok,
        non_exp_ms: dec_non_exp,
        exp_ddr_ms: dec_cpu,
        xfer_ms,
        sync_ms,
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
        kv_placement: if kv_on_gpu { "gpu" } else { "cpu" }.into(),
        kv_type: model.kv_type.clone(),
        ring_slots: 0,
        pinned_host_bytes: 0,
        prefill_chunk_tokens: pp_chunk,
        max_concurrency: model.n_seq_max,
        est_vram_required_bytes: vram_req,
        est_ram_required_bytes: ram_req,
        hot_expert_cache_bytes: 0,
        ple_storage_backed: false,
        ple_row_cache_bytes: 0,
        cost,
        rationale: format!(
            "Offloads {n_gpu_layers}/{} dense layers + lm_head to VRAM; {n_cpu_layers} layers stream from host DDR (xfer={xfer_ms:.2} ms/tok, sync={sync_ms:.2} ms/tok).",
            model.n_layers
        ),
    })
}

pub(super) struct AdaptiveGridOutcome {
    pub(super) model: ModelResourceProfile,
    pub(super) selected: Option<CandidatePlanEvaluation>,
    pub(super) rejected: Vec<CandidatePlanEvaluation>,
    pub(super) explainability: Option<PlanExplainability>,
}

/// Evaluate all bounded `(ctx, kv)` candidates in `grid` plus explain-only alternatives when needed.
pub(super) fn evaluate_adaptive_grid(
    layout: &crate::gguf::GgufLayout,
    hw: &AdaptiveHwSnapshot,
    req: &AdaptivePlanRequest,
    grid: &CandidateGrid,
    vram_reserve: u64,
) -> Result<AdaptiveGridOutcome> {
    let has_active_gpu = !req.cpu_only_requested && hw.gpu.is_some();
    let avail_vram = hw.gpu.as_ref().map(|g| g.free_vram_bytes).unwrap_or(0);
    let ctx_train = layout.capabilities.structure.context_length_train;
    let mut feasible: Vec<(ModelResourceProfile, CandidatePlanEvaluation)> = Vec::new();
    let mut rejected_primary: Vec<(u32, CandidatePlanEvaluation)> = Vec::new();
    let mut first_model: Option<ModelResourceProfile> = None;
    let mut evaluated_pairs = 0usize;
    let mut full_gpu_feasible_under_policy = false;

    for &ctx in &grid.selectable_contexts {
        for kv in &grid.selectable_kvs {
            evaluated_pairs += 1;
            let model = build_model_resource_profile(layout, ctx, req.n_seq_max, kv)?;
            if first_model.is_none() {
                first_model = Some(model.clone());
            }
            let mut pair_req = req.clone();
            pair_req.n_ctx = ctx;
            pair_req.kv_type = kv.clone();
            pair_req.auto_context = false;
            pair_req.auto_kv = false;
            if kv == "f16" || kv == "q8_0" {
                pair_req.kv_type_explicit = true;
            }
            let mut candidates = vec![evaluate_cpu_only(&model, hw, &pair_req)?];
            if !pair_req.cpu_only_requested {
                if let Some(ref gpu) = hw.gpu {
                    candidates.push(evaluate_full_gpu(&model, hw, gpu, &pair_req, vram_reserve)?);
                    if model.is_moe {
                        candidates.push(evaluate_moe_cpu_experts(
                            &model,
                            hw,
                            gpu,
                            &pair_req,
                            vram_reserve,
                        )?);
                        candidates.push(evaluate_moe_stream_layer_major(
                            &model,
                            hw,
                            gpu,
                            &pair_req,
                            vram_reserve,
                        )?);
                        candidates.push(evaluate_moe_hybrid_hot_cache(
                            &model,
                            hw,
                            gpu,
                            &pair_req,
                            vram_reserve,
                        )?);
                    } else {
                        candidates.push(evaluate_partial_gpu_dense(
                            &model,
                            hw,
                            gpu,
                            &pair_req,
                            vram_reserve,
                        )?);
                    }
                }
            }
            for c in candidates {
                if c.feasible
                    && c.implementation_status == ImplementationStatus::ImplementedExecutable
                {
                    if c.strategy == ExecutionStrategy::FullGpuResident {
                        full_gpu_feasible_under_policy = true;
                    }
                    feasible.push((model.clone(), c));
                } else {
                    rejected_primary.push((ctx, c));
                }
            }
        }
    }

    let multi_select = grid.selectable_contexts.len() > 1 || grid.selectable_kvs.len() > 1;
    feasible.sort_by(|(ma, a), (mb, b)| {
        if multi_select {
            let ra = CandidateRankMeta {
                ctx: ma.n_ctx,
                kv_type: a.kv_type.clone(),
                strategy: a.strategy,
                kv_offload: a.kv_placement == "gpu",
                p3_enabled: a.ring_slots > 0,
                decode_ms_per_tok: a.cost.decode_ms_per_tok,
                prefill_ms_per_tok: a.cost.prefill_ms_per_tok,
                headroom_bytes: signed_headroom(avail_vram, a.est_vram_required_bytes).min(
                    signed_headroom(hw.ram_available_bytes, a.est_ram_required_bytes),
                ),
            };
            let rb = CandidateRankMeta {
                ctx: mb.n_ctx,
                kv_type: b.kv_type.clone(),
                strategy: b.strategy,
                kv_offload: b.kv_placement == "gpu",
                p3_enabled: b.ring_slots > 0,
                decode_ms_per_tok: b.cost.decode_ms_per_tok,
                prefill_ms_per_tok: b.cost.prefill_ms_per_tok,
                headroom_bytes: signed_headroom(avail_vram, b.est_vram_required_bytes).min(
                    signed_headroom(hw.ram_available_bytes, b.est_ram_required_bytes),
                ),
            };
            cmp_candidates_multi_objective(&ra, &rb, ctx_train)
        } else {
            a.cost
                .decode_ms_per_tok
                .total_cmp(&b.cost.decode_ms_per_tok)
                .then_with(|| {
                    a.cost
                        .prefill_ms_per_tok
                        .total_cmp(&b.cost.prefill_ms_per_tok)
                })
                .then_with(|| b.est_vram_required_bytes.cmp(&a.est_vram_required_bytes))
        }
    });

    let (selected_model, selected, dominated) = if feasible.is_empty() {
        (first_model.unwrap(), None, Vec::new())
    } else {
        let (best_model, best) = feasible.remove(0);
        let mut dom = Vec::new();
        for (wm, mut worse) in feasible {
            let reason = if multi_select {
                format!(
                    "dominated (multi-objective ranking): ctx={} kv={} {} (est. decode {:.2} ms/tok) vs selected {} (ctx={} kv={}, {:.2} ms/tok)",
                    wm.n_ctx, worse.kv_type, worse.strategy.as_str(), worse.cost.decode_ms_per_tok,
                    best.strategy.as_str(), best_model.n_ctx, best.kv_type, best.cost.decode_ms_per_tok
                )
            } else {
                format!(
                    "dominated: ctx={} kv={} est. decode {:.2} ms/tok vs selected {} (ctx={} kv={}, {:.2} ms/tok)",
                    wm.n_ctx, worse.kv_type, worse.cost.decode_ms_per_tok,
                    best.strategy.as_str(), best_model.n_ctx, best.kv_type, best.cost.decode_ms_per_tok
                )
            };
            worse.rejection_reasons.push(reason);
            dom.push((wm.n_ctx, worse));
        }
        (best_model, Some(best), dom)
    };

    let summarize = |ctx: u32,
                     n_layers: usize,
                     c: &CandidatePlanEvaluation,
                     policy_eligible: bool,
                     extra: Option<String>| {
        let mut reasons = c.rejection_reasons.clone();
        if let Some(r) = extra {
            reasons.push(r);
        }
        RejectedCandidateSummary {
            ctx,
            kv_type: c.kv_type.clone(),
            placement: c.strategy.as_str().to_string(),
            n_gpu_layers: c.n_gpu_layers,
            total_layers: n_layers,
            policy_eligible,
            estimated_vram_required_bytes: c.est_vram_required_bytes,
            estimated_ram_required_bytes: c.est_ram_required_bytes,
            estimated_decode_tok_s: c.cost.decode_tok_s,
            estimated_prefill_tok_s: c.cost.prefill_tok_s,
            reasons,
        }
    };

    let mut full_gpu_feasible = full_gpu_feasible_under_policy;
    let mut explain_rejected = grid.policy_skipped_candidates.clone();
    for (ctx, c) in &rejected_primary {
        explain_rejected.push(summarize(*ctx, selected_model.n_layers, c, true, None));
    }
    for (ctx, c) in &dominated {
        explain_rejected.push(summarize(*ctx, selected_model.n_layers, c, true, None));
    }

    let needs_alts = has_active_gpu
        && req.explicit_n_gpu_layers.is_none()
        && req.kv_offload != Some(false)
        && selected
            .as_ref()
            .is_none_or(|s| s.strategy != ExecutionStrategy::FullGpuResident);
    if needs_alts {
        if let Some(ref gpu) = hw.gpu {
            let mut alt_pairs: Vec<(u32, String)> = Vec::new();
            for &c in &grid.selectable_contexts {
                for kv in &grid.explain_only_kvs {
                    alt_pairs.push((c, kv.clone()));
                }
            }
            for &c in &grid.explain_only_contexts {
                for kv in grid
                    .selectable_kvs
                    .iter()
                    .chain(grid.explain_only_kvs.iter())
                {
                    alt_pairs.push((c, kv.clone()));
                }
            }
            for (alt_ctx, alt_kv) in alt_pairs {
                evaluated_pairs += 1;
                let alt_model =
                    build_model_resource_profile(layout, alt_ctx, req.n_seq_max, &alt_kv)?;
                let mut alt_req = req.clone();
                alt_req.n_ctx = alt_ctx;
                alt_req.kv_type = alt_kv.clone();
                alt_req.auto_context = false;
                alt_req.auto_kv = false;
                alt_req.kv_type_explicit = true;
                let fg = evaluate_full_gpu(&alt_model, hw, gpu, &alt_req, vram_reserve)?;
                if fg.feasible {
                    full_gpu_feasible = true;
                }
                let reason = if alt_ctx < req.n_ctx && !grid.auto_context {
                    format!(
                        "explain_only: explicit num_ctx={} preserved (not silently lowered)",
                        req.n_ctx
                    )
                } else if grid.explain_only_kvs.contains(&alt_kv) {
                    format!(
                        "explain_only: {} forbids automatic {alt_kv} KV",
                        if grid.auto_kv {
                            format!("quality_mode={}", grid.quality_mode)
                        } else {
                            format!("explicit kv_cache_type={}", req.kv_type)
                        }
                    )
                } else {
                    "explain_only: alternative evaluated for diagnostics only".into()
                };
                explain_rejected.push(summarize(
                    alt_ctx,
                    alt_model.n_layers,
                    &fg,
                    false,
                    Some(reason),
                ));
            }
        }
    }

    let rejected: Vec<CandidatePlanEvaluation> = rejected_primary
        .into_iter()
        .chain(dominated)
        .map(|(_, c)| c)
        .collect();
    let req_kv_policy = if grid.auto_kv {
        "auto"
    } else {
        req.kv_type.as_str()
    };
    let explainability = Some(match &selected {
        Some(sel) => build_plan_explainability(
            req.n_ctx,
            grid.auto_context,
            req_kv_policy,
            &grid.quality_mode,
            grid.quality_policy_constraints.clone(),
            evaluated_pairs,
            selected_model.n_ctx,
            &sel.kv_type,
            sel.strategy.as_str(),
            sel.est_vram_required_bytes,
            sel.est_ram_required_bytes,
            sel.cost.decode_transfer_ms,
            sel.cost.decode_tok_s,
            sel.cost.prefill_tok_s,
            hw,
            full_gpu_feasible,
            full_gpu_feasible_under_policy,
            explain_rejected,
        ),
        None => build_plan_explainability(
            req.n_ctx,
            grid.auto_context,
            req_kv_policy,
            &grid.quality_mode,
            grid.quality_policy_constraints.clone(),
            evaluated_pairs,
            selected_model.n_ctx,
            &selected_model.kv_type,
            "none",
            0,
            0,
            0.0,
            0.0,
            0.0,
            hw,
            full_gpu_feasible,
            full_gpu_feasible_under_policy,
            explain_rejected,
        ),
    });
    Ok(AdaptiveGridOutcome {
        model: selected_model,
        selected,
        rejected,
        explainability,
    })
}

/// Evaluate analytical cost for an already-selected `PlacementPlan` so `plan_native_placement`
/// reuses the exact same decode/prefill/transfer cost equations as `plan_adaptive_execution`.
pub(super) fn estimate_native_placement_cost(
    layout: &crate::gguf::GgufLayout,
    plan: &super::PlacementPlan,
    hw: &AdaptiveHwSnapshot,
    num_ctx: u32,
    n_seq_max: u32,
    kv_type: &str,
) -> Result<CostEstimate> {
    let model = build_model_resource_profile(layout, num_ctx, n_seq_max, kv_type)?;
    let vram_reserve = mib_to_bytes_checked(plan.vram_reserve_mib.max(0.0))?;
    let eff_ngl = match plan.mode {
        super::PlacementMode::CpuOnly => Some(0),
        super::PlacementMode::FullGpu => Some(model.n_layers as i32),
        super::PlacementMode::PartialGpu => Some(plan.n_gpu_layers),
        _ => None,
    };
    let req = AdaptivePlanRequest {
        n_ctx: num_ctx,
        n_seq_max,
        kv_type: kv_type.to_string(),
        kv_type_explicit: true,
        allow_experimental_kv: true,
        vram_reserve_bytes: Some(vram_reserve),
        cpu_only_requested: plan.mode == super::PlacementMode::CpuOnly,
        explicit_n_gpu_layers: eff_ngl,
        kv_offload: Some(plan.kv_offload),
        native_engine: true,
        ..Default::default()
    };
    let eval = match (plan.mode, hw.gpu.as_ref()) {
        (super::PlacementMode::FullGpu, Some(gpu)) => {
            evaluate_full_gpu(&model, hw, gpu, &req, vram_reserve)?
        }
        (super::PlacementMode::PartialGpu, Some(gpu)) => {
            evaluate_partial_gpu_dense(&model, hw, gpu, &req, vram_reserve)?
        }
        (super::PlacementMode::HeteroMoe, Some(gpu)) => {
            super::ple_cost::evaluate_moe_cpu_experts(&model, hw, gpu, &req, vram_reserve)?
        }
        _ => evaluate_cpu_only(&model, hw, &req)?,
    };
    Ok(eval.cost)
}
