//! Backend-neutral native placement and memory-config planning.
//!
//! Used directly by native in-process production entrypoints (`zwaand::inprocess`,
//! `zwaan chat`, `zwaan plan`) without resolving `llama-server`, reading reference
//! binary fingerprints, discovering LoRAs/MTP sidecars, or building `ARGUS_*` env vars.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::capabilities::{DetectionConfidence, ModelKind};
use crate::config::{ZwaanConfig, AUTO_NUM_CTX};
use crate::engine::EngineStatus;
use crate::error::{Result, ZwaanError};
use crate::gguf::{inspect_gguf_layout, GgufLayout};
use crate::hw_discovery::{discover_cpu_topology, GpuBackendKind};
use crate::planner::adaptive::{
    mib_to_bytes_checked, AdaptiveGpuCapability, AdaptiveHwSnapshot, ExecutionStrategy,
    FALLBACK_DDR_GBS, FALLBACK_PCIE_PAGEABLE_FACTOR, FALLBACK_PCIE_PINNED_GBS,
    FALLBACK_SSD_SEQ_GBS, FALLBACK_VRAM_BW_DISCRETE_GBS, FALLBACK_VRAM_BW_UMA_GBS,
};
use crate::planner::adaptive_cost::estimate_native_placement_cost;
use crate::planner::candidates::{
    build_plan_explainability, cmp_candidates_multi_objective, resolve_candidate_grid,
    signed_headroom, CandidatePolicyInput, CandidateRankMeta, PlanExplainability,
    RejectedCandidateSummary,
};
use crate::planner::memory_config::EffectiveMemoryConfig;
use crate::planner::native_contract::{
    validate_native_runtime_support, NativeRuntimeCaps, VramHeadroomReconciliation,
    VramMeasurementPhase,
};
use crate::planner::{
    plan_universal_placement, required_host_ram_for_plan_mib, validate_explicit_ram_reserve,
    validate_host_ram_admission, MemoryRegime, PlacementMode, PlacementPlan, UniversalPlanRequest,
};
use crate::telemetry::{read_ram_metrics, GpuDeviceMetrics, GpuTelemetry, RamMetrics};
use crate::vram_planner::VramBudgetPlan;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeExecutionPlan {
    pub placement: PlacementPlan,
    pub budget_plan: VramBudgetPlan,
    pub effective_num_ctx: u32,
    pub effective_kv_cache_type: String,
    pub threads: usize,
    pub threads_batch: usize,
    pub selected_gpu_bus_id: Option<String>,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_memory_config: Option<EffectiveMemoryConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explainability: Option<PlanExplainability>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_measurement_phase: Option<VramMeasurementPhase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_free_vram_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_reconciliation: Option<VramHeadroomReconciliation>,
}

/// Recommended `(decode, batch)` CPU thread counts from host topology discovery.
pub fn default_cpu_threads() -> (usize, usize) {
    let topo = discover_cpu_topology();
    (
        topo.recommended_decode_threads.max(1),
        topo.recommended_batch_threads.max(1),
    )
}

/// Shared backend/device budget resolution with explicit D3cold refusal (never falls
/// through from an explicitly requested suspended dGPU to an unrelated UMA/iGPU).
pub(crate) fn resolve_target_gpu_budget<'a>(
    cfg: &ZwaanConfig,
    gpu: &'a GpuTelemetry,
) -> Result<(Option<&'a GpuDeviceMetrics>, GpuBackendKind, f64, bool)> {
    let explicit_backend = GpuBackendKind::parse_device_mode(&cfg.device_mode);
    let selected_gpu = if explicit_backend == Some(GpuBackendKind::CpuOnly) {
        None
    } else {
        gpu.select_gpu(cfg.gpu_device.as_deref(), explicit_backend)
    };
    let active_backend = match explicit_backend {
        Some(GpuBackendKind::CpuOnly) => GpuBackendKind::CpuOnly,
        Some(b) => b,
        None => selected_gpu
            .map(|g| g.backend)
            .unwrap_or_else(|| gpu.primary_backend()),
    };
    let (free_vram_mib, is_uma) = if active_backend == GpuBackendKind::CpuOnly {
        (0.0, false)
    } else if let Some(dev) = selected_gpu {
        if (explicit_backend.is_some() || cfg.gpu_device.is_some())
            && dev.runtime_status == "suspended"
        {
            return Err(ZwaanError::InvalidConfig(format!(
                "Requested backend '{}' GPU is suspended (D3cold) with no live VRAM telemetry; wake the GPU or pass --free-vram-mib.",
                active_backend.as_str()
            )));
        }
        (dev.free_mib, dev.is_unified_memory)
    } else if explicit_backend.is_some() {
        if gpu
            .gpus
            .iter()
            .any(|g| g.backend == active_backend && g.runtime_status == "suspended")
        {
            return Err(ZwaanError::InvalidConfig(format!(
                "Requested backend '{}' GPU is suspended (D3cold) with no live VRAM telemetry; wake the GPU or pass --free-vram-mib.",
                active_backend.as_str()
            )));
        }
        (0.0, false)
    } else if gpu.available {
        (gpu.free_mib, gpu.is_unified_memory())
    } else {
        (0.0, false)
    };
    Ok((selected_gpu, active_backend, free_vram_mib, is_uma))
}

/// Reject impossible resident-weight budgets before launching unverified fallback models.
pub(crate) fn preflight_upstream_weight_budget(
    weight_mib: f64,
    free_ram_mib: Option<f64>,
    free_vram_mib: f64,
    vram_reserve_mib: f64,
    is_uma: bool,
) -> Result<()> {
    let Some(ram) = free_ram_mib.filter(|v| v.is_finite() && *v > 0.0) else {
        return Err(ZwaanError::InvalidConfig(
            "Memory Fit preflight: available RAM is unknown; cannot verify a safe upstream fit. \
             Refresh host telemetry or use a supported model with a measured fit."
                .into(),
        ));
    };
    if !weight_mib.is_finite() || weight_mib <= 0.0 {
        return Err(ZwaanError::InvalidConfig(
            "Memory Fit preflight: model tensor size is unknown; cannot verify a safe upstream fit. \
             Check that all GGUF shards are present."
                .into(),
        ));
    }
    let gpu_for_weights = if is_uma {
        0.0
    } else {
        (free_vram_mib - vram_reserve_mib).max(0.0)
    };
    let host_weight_floor = (weight_mib - gpu_for_weights).max(0.0);
    let host_required = super::estimate_required_host_ram_mib(host_weight_floor, 0.0, 0.0);
    if host_required > ram {
        return Err(ZwaanError::InvalidConfig(format!(
            "Memory Fit preflight rejected before launch: {weight_mib:.0} MiB of model weights, \
             {gpu_for_weights:.0} MiB usable discrete VRAM, and at least {host_required:.0} MiB \
             required RAM (including runtime/OS reserve) versus {ram:.0} MiB available. \
             No validated streaming plan for this fallback. Try a smaller GGUF quantization."
        )));
    }
    Ok(())
}

fn build_native_hw_snapshot(
    selected_gpu: Option<&GpuDeviceMetrics>,
    active_backend: GpuBackendKind,
    free_vram_mib: f64,
    is_uma: bool,
    eff_free_ram_mib: Option<f64>,
    live_ram: Option<&RamMetrics>,
) -> (AdaptiveHwSnapshot, (usize, usize)) {
    let topo = discover_cpu_topology();
    let def_threads = (
        topo.recommended_decode_threads.max(1),
        topo.recommended_batch_threads.max(1),
    );
    let gpu = (active_backend != GpuBackendKind::CpuOnly && free_vram_mib > 0.0).then(|| {
        let pcie_pin = selected_gpu
            .map(|g| g.pcie_max_bw_gbs)
            .filter(|&bw| bw > 0.0)
            .unwrap_or(if is_uma {
                0.0
            } else {
                FALLBACK_PCIE_PINNED_GBS
            });
        let pcie_page = if is_uma {
            0.0
        } else {
            (pcie_pin * FALLBACK_PCIE_PAGEABLE_FACTOR).max(0.3)
        };
        AdaptiveGpuCapability {
            index: selected_gpu.map(|g| g.index).unwrap_or(0),
            name: selected_gpu
                .map(|g| g.name.clone())
                .unwrap_or_else(|| format!("{} GPU", active_backend.display_label())),
            bus_id: selected_gpu.map(|g| g.bus_id.clone()).unwrap_or_default(),
            backend: active_backend,
            is_unified_memory: is_uma,
            total_vram_bytes: mib_to_bytes_checked(
                selected_gpu
                    .map(|g| g.total_mib)
                    .unwrap_or(free_vram_mib)
                    .max(0.0),
            )
            .unwrap_or(0),
            free_vram_bytes: mib_to_bytes_checked(free_vram_mib.max(0.0)).unwrap_or(0),
            est_vram_bw_gbs: if is_uma {
                FALLBACK_VRAM_BW_UMA_GBS
            } else {
                FALLBACK_VRAM_BW_DISCRETE_GBS
            },
            pcie_h2d_pinned_gbs: pcie_pin,
            pcie_h2d_pageable_gbs: pcie_page,
            pcie_bw_measured: false,
        }
    });
    let avail_mib = eff_free_ram_mib.unwrap_or(0.0).max(0.0);
    let total_mib = live_ram.map(|r| r.total_mib).unwrap_or(avail_mib).max(0.0);
    let snap = AdaptiveHwSnapshot {
        os: std::env::consts::OS.to_string(),
        logical_cores: topo.logical_cores.max(1),
        physical_cores: topo.physical_cores.max(1),
        l3_kib: topo.caches.l3_kib,
        isa_summary: topo.isa.summary_tag(),
        ram_total_bytes: mib_to_bytes_checked(total_mib).unwrap_or(0),
        ram_available_bytes: mib_to_bytes_checked(avail_mib).unwrap_or(0),
        swap_used_bytes: 0,
        psi_some_avg10: live_ram.and_then(|r| r.psi_some_avg10),
        psi_full_avg10: live_ram.and_then(|r| r.psi_full_avg10),
        ddr_peak_gbs: FALLBACK_DDR_GBS,
        ddr_optimal_threads: def_threads.0,
        ddr_bw_measured: false,
        moe_ddr_efficiency: None,
        storage_seq_read_gbs: FALLBACK_SSD_SEQ_GBS,
        storage_is_rotational: None,
        storage_bw_measured: false,
        gpu,
    };
    (snap, def_threads)
}

fn native_strategy(mode: PlacementMode) -> ExecutionStrategy {
    match mode {
        PlacementMode::FullGpu => ExecutionStrategy::FullGpuResident,
        PlacementMode::PartialGpu => ExecutionStrategy::PartialGpuOffload,
        PlacementMode::HeteroMoe => ExecutionStrategy::NativeMoeCpuExperts,
        _ => ExecutionStrategy::CpuOnly,
    }
}

fn native_vram_req_bytes(plan: &PlacementPlan) -> u64 {
    if plan.mode == PlacementMode::CpuOnly {
        0
    } else {
        mib_to_bytes_checked(
            (plan.estimated_peak_prefill_vram_mib + plan.vram_reserve_mib).max(0.0),
        )
        .unwrap_or(u64::MAX)
    }
}

/// Compute a backend-neutral placement and memory plan for native in-process execution
/// using the current G3 dense native runtime capability contract and pre-CUDA-init VRAM phase.
/// Never touches `llama-server`, reference binaries, or `ARGUS_*` env vars.
pub fn plan_native_placement(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    model_path: &Path,
) -> Result<NativeExecutionPlan> {
    plan_native_placement_with_caps(
        cfg,
        gpu,
        free_ram_mib,
        model_path,
        NativeRuntimeCaps::g3_dense_native(),
        VramMeasurementPhase::PreCudaInit,
    )
}

/// Compute a native placement plan validated against explicit `NativeRuntimeCaps` and tagged
/// with `measurement_phase` (`pre_cuda_init` vs `post_cuda_init`).
pub fn plan_native_placement_with_caps(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    model_path: &Path,
    runtime_caps: NativeRuntimeCaps,
    measurement_phase: VramMeasurementPhase,
) -> Result<NativeExecutionPlan> {
    cfg.validate()?;
    let mut base_cfg = cfg.clone();
    // Coerce absent legacy schema-v3 `q4_0` default to `f16` on native paths (#68).
    let native_kv = cfg.effective_native_kv_cache_type().to_string();
    if native_kv != cfg.kv_cache_type {
        base_cfg.kv_cache_type = native_kv;
    }

    let layout = model_path
        .is_file()
        .then(|| inspect_gguf_layout(model_path, false).ok())
        .flatten();
    let uses_auto = base_cfg.uses_auto_memory_config();
    let Some(layout_ref) = layout.as_ref() else {
        if uses_auto {
            return Err(ZwaanError::InvalidConfig(
                "Auto Memory Config could not read the selected GGUF layout; native engine was not started. Check the file and its shards.".into(),
            ));
        }
        return plan_native_once(
            &base_cfg,
            gpu,
            free_ram_mib,
            None,
            runtime_caps,
            measurement_phase,
            default_cpu_threads(),
        );
    };
    let caps = &layout_ref.capabilities;
    if !uses_auto
        && (caps.detection_confidence != DetectionConfidence::Full
            || caps.model_kind != ModelKind::CausalLm)
    {
        return plan_native_once(
            &base_cfg,
            gpu,
            free_ram_mib,
            Some(layout_ref),
            runtime_caps,
            measurement_phase,
            default_cpu_threads(),
        );
    }

    let (selected_gpu, active_backend, free_vram_mib, is_uma) =
        resolve_target_gpu_budget(&base_cfg, gpu)?;
    let live_ram = free_ram_mib.is_none().then(read_ram_metrics).flatten();
    let eff_free_ram_mib =
        free_ram_mib.or_else(|| live_ram.as_ref().map(|r| r.effective_available_mib()));
    if uses_auto && !eff_free_ram_mib.is_some_and(|r| r.is_finite() && r > 0.0) {
        return Err(ZwaanError::InvalidConfig(
            "Auto Memory Config requires current available system RAM telemetry.".into(),
        ));
    }
    let has_active_gpu = active_backend != GpuBackendKind::CpuOnly && free_vram_mib > 0.0;
    let grid = resolve_candidate_grid(
        layout_ref,
        &CandidatePolicyInput {
            requested_ctx: base_cfg.num_ctx,
            auto_context: base_cfg.num_ctx == AUTO_NUM_CTX,
            requested_kv_policy: &base_cfg.kv_cache_type,
            kv_explicit: base_cfg.kv_cache_type_explicit,
            quality_mode: &base_cfg.quality_mode,
            flash_attn: &base_cfg.flash_attn,
            has_active_gpu,
            allow_experimental_kv: base_cfg.kv_cache_type_explicit
                && base_cfg.kv_cache_type.eq_ignore_ascii_case("q4_0"),
            native_engine: true,
            require_full_metadata_for_auto: uses_auto,
        },
    )?;

    let (hw_snap, def_threads) = build_native_hw_snapshot(
        selected_gpu,
        active_backend,
        free_vram_mib,
        is_uma,
        eff_free_ram_mib,
        live_ram.as_ref(),
    );
    let n_seq_max = base_cfg.inprocess_max_active_seqs.unwrap_or(1).max(1) as u32;
    let total_ram_mib = live_ram.as_ref().map(|r| r.total_mib);
    let avail_vram_bytes = hw_snap.gpu.as_ref().map(|g| g.free_vram_bytes).unwrap_or(0);
    let ctx_train = caps.structure.context_length_train;

    let mut feasible: Vec<(NativeExecutionPlan, crate::planner::adaptive::CostEstimate)> =
        Vec::new();
    let mut explain_rejected: Vec<RejectedCandidateSummary> =
        grid.policy_skipped_candidates.clone();
    let mut attempted_contexts: Vec<u32> = Vec::new();
    let mut evaluated_pairs = 0usize;
    let mut full_gpu_feasible_under_policy = false;
    let mut last_budget_err: Option<String> = None;
    let mut last_unsupported_err: Option<ZwaanError> = None;

    for &ctx in &grid.selectable_contexts {
        attempted_contexts.push(ctx);
        for kv in &grid.selectable_kvs {
            evaluated_pairs += 1;
            let mut eff_cfg = base_cfg.clone();
            eff_cfg.num_ctx = ctx;
            eff_cfg.kv_cache_type = kv.clone();
            if uses_auto {
                eff_cfg.memory_fit_preflight = true;
            }
            match plan_native_once(
                &eff_cfg,
                gpu,
                eff_free_ram_mib,
                Some(layout_ref),
                runtime_caps,
                measurement_phase,
                def_threads,
            ) {
                Ok(p) => {
                    if uses_auto && p.placement.use_upstream_fit {
                        return Err(ZwaanError::InvalidConfig(
                            "Auto Memory Config could not establish a validated placement. Choose explicit context and KV settings.".into(),
                        ));
                    }
                    let cost = estimate_native_placement_cost(
                        layout_ref,
                        &p.placement,
                        &hw_snap,
                        ctx,
                        n_seq_max,
                        kv,
                    )?;
                    if p.placement.mode == PlacementMode::FullGpu {
                        full_gpu_feasible_under_policy = true;
                    }
                    feasible.push((p, cost));
                }
                Err(ZwaanError::MemoryBudget(msg)) => {
                    last_budget_err = Some(msg.clone());
                    explain_rejected.push(RejectedCandidateSummary {
                        ctx,
                        kv_type: kv.clone(),
                        placement: "rejected".into(),
                        n_gpu_layers: 0,
                        total_layers: layout_ref.block_count,
                        policy_eligible: true,
                        estimated_vram_required_bytes: 0,
                        estimated_ram_required_bytes: 0,
                        estimated_decode_tok_s: 0.0,
                        estimated_prefill_tok_s: 0.0,
                        reasons: vec![msg],
                    });
                }
                Err(
                    err @ ZwaanError::Engine(crate::engine::EngineError::Native {
                        status: EngineStatus::Unsupported,
                        ..
                    }),
                ) => {
                    let msg = err.to_string();
                    last_unsupported_err = Some(err);
                    explain_rejected.push(RejectedCandidateSummary {
                        ctx,
                        kv_type: kv.clone(),
                        placement: "unsupported_runtime".into(),
                        n_gpu_layers: 0,
                        total_layers: layout_ref.block_count,
                        policy_eligible: true,
                        estimated_vram_required_bytes: 0,
                        estimated_ram_required_bytes: 0,
                        estimated_decode_tok_s: 0.0,
                        estimated_prefill_tok_s: 0.0,
                        reasons: vec![msg],
                    });
                }
                Err(e) => return Err(e),
            }
        }
    }

    if feasible.is_empty() {
        if let Some(unsup) = last_unsupported_err {
            return if let Some(budget_msg) = last_budget_err {
                Err(ZwaanError::Engine(crate::engine::EngineError::Native {
                    status: EngineStatus::Unsupported,
                    message: format!(
                        "{unsup}; other candidates failed memory budget: {budget_msg}"
                    ),
                }))
            } else {
                Err(unsup)
            };
        }
        let msg = last_budget_err.unwrap_or_else(|| "no feasible candidate".into());
        return Err(if grid.auto_context {
            ZwaanError::MemoryBudget(format!(
                "Auto Memory Config exhausted context candidates {attempted_contexts:?} without changing the KV codec. {msg}"
            ))
        } else {
            ZwaanError::MemoryBudget(msg)
        });
    }

    let multi_select = grid.selectable_contexts.len() > 1 || grid.selectable_kvs.len() > 1;
    if multi_select {
        feasible.sort_by(|(pa, ca), (pb, cb)| {
            let v_a = native_vram_req_bytes(&pa.placement);
            let v_b = native_vram_req_bytes(&pb.placement);
            let r_a =
                mib_to_bytes_checked(required_host_ram_for_plan_mib(&pa.placement, total_ram_mib))
                    .unwrap_or(0);
            let r_b =
                mib_to_bytes_checked(required_host_ram_for_plan_mib(&pb.placement, total_ram_mib))
                    .unwrap_or(0);
            let ra = CandidateRankMeta {
                ctx: pa.effective_num_ctx,
                kv_type: pa.effective_kv_cache_type.clone(),
                strategy: native_strategy(pa.placement.mode),
                kv_offload: pa.placement.kv_offload,
                p3_enabled: pa.placement.p3_enabled,
                decode_ms_per_tok: ca.decode_ms_per_tok,
                prefill_ms_per_tok: ca.prefill_ms_per_tok,
                headroom_bytes: signed_headroom(avail_vram_bytes, v_a)
                    .min(signed_headroom(hw_snap.ram_available_bytes, r_a)),
            };
            let rb = CandidateRankMeta {
                ctx: pb.effective_num_ctx,
                kv_type: pb.effective_kv_cache_type.clone(),
                strategy: native_strategy(pb.placement.mode),
                kv_offload: pb.placement.kv_offload,
                p3_enabled: pb.placement.p3_enabled,
                decode_ms_per_tok: cb.decode_ms_per_tok,
                prefill_ms_per_tok: cb.prefill_ms_per_tok,
                headroom_bytes: signed_headroom(avail_vram_bytes, v_b)
                    .min(signed_headroom(hw_snap.ram_available_bytes, r_b)),
            };
            cmp_candidates_multi_objective(&ra, &rb, ctx_train)
        });
    }

    let (mut best, best_cost) = feasible.remove(0);
    for (worse, wc) in feasible {
        explain_rejected.push(RejectedCandidateSummary {
            ctx: worse.effective_num_ctx,
            kv_type: worse.effective_kv_cache_type,
            placement: worse.placement.mode.as_str().to_string(),
            n_gpu_layers: worse.placement.n_gpu_layers.max(0) as usize,
            total_layers: worse.placement.total_layers,
            policy_eligible: true,
            estimated_vram_required_bytes: native_vram_req_bytes(&worse.placement),
            estimated_ram_required_bytes: mib_to_bytes_checked(required_host_ram_for_plan_mib(
                &worse.placement,
                total_ram_mib,
            ))
            .unwrap_or(0),
            estimated_decode_tok_s: wc.decode_tok_s,
            estimated_prefill_tok_s: wc.prefill_tok_s,
            reasons: vec![format!(
                "dominated by ctx={} kv={} ({})",
                best.effective_num_ctx,
                best.effective_kv_cache_type,
                best.placement.mode.as_str()
            )],
        });
    }

    let mut full_gpu_feasible = full_gpu_feasible_under_policy;
    let needs_alts = has_active_gpu
        && base_cfg.n_gpu_layers.is_none()
        && base_cfg.kv_offload.resolve_explicit() != Some(false)
        && best.placement.mode != PlacementMode::FullGpu;
    if needs_alts {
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
            let mut alt_cfg = base_cfg.clone();
            alt_cfg.num_ctx = alt_ctx;
            alt_cfg.kv_cache_type = alt_kv.clone();
            alt_cfg.kv_cache_type_explicit = true;
            if let Ok(ap) = plan_native_once(
                &alt_cfg,
                gpu,
                eff_free_ram_mib,
                Some(layout_ref),
                runtime_caps,
                measurement_phase,
                def_threads,
            ) {
                if ap.placement.mode == PlacementMode::FullGpu {
                    full_gpu_feasible = true;
                }
                let ac = estimate_native_placement_cost(
                    layout_ref,
                    &ap.placement,
                    &hw_snap,
                    alt_ctx,
                    n_seq_max,
                    &alt_kv,
                )?;
                let reason = if alt_ctx < base_cfg.num_ctx && !grid.auto_context {
                    format!(
                        "explain_only: explicit num_ctx={} preserved (not silently lowered)",
                        base_cfg.num_ctx
                    )
                } else if grid.explain_only_kvs.contains(&alt_kv) {
                    format!(
                        "explain_only: {} forbids automatic {alt_kv} KV",
                        if grid.auto_kv {
                            format!("quality_mode={}", grid.quality_mode)
                        } else {
                            format!("explicit kv_cache_type={}", base_cfg.kv_cache_type)
                        }
                    )
                } else {
                    "explain_only: alternative evaluated for diagnostics only".into()
                };
                explain_rejected.push(RejectedCandidateSummary {
                    ctx: alt_ctx,
                    kv_type: alt_kv,
                    placement: ap.placement.mode.as_str().to_string(),
                    n_gpu_layers: ap.placement.n_gpu_layers.max(0) as usize,
                    total_layers: ap.placement.total_layers,
                    policy_eligible: false,
                    estimated_vram_required_bytes: native_vram_req_bytes(&ap.placement),
                    estimated_ram_required_bytes: mib_to_bytes_checked(
                        required_host_ram_for_plan_mib(&ap.placement, total_ram_mib),
                    )
                    .unwrap_or(0),
                    estimated_decode_tok_s: ac.decode_tok_s,
                    estimated_prefill_tok_s: ac.prefill_tok_s,
                    reasons: vec![reason],
                });
            }
        }
    }

    let best_vram_req = native_vram_req_bytes(&best.placement);
    let best_ram_req = mib_to_bytes_checked(required_host_ram_for_plan_mib(
        &best.placement,
        total_ram_mib,
    ))
    .unwrap_or(0);
    best.explainability = Some(build_plan_explainability(
        base_cfg.num_ctx,
        grid.auto_context,
        &base_cfg.kv_cache_type,
        &grid.quality_mode,
        grid.quality_policy_constraints,
        evaluated_pairs,
        best.effective_num_ctx,
        &best.effective_kv_cache_type,
        best.placement.mode.as_str(),
        best_vram_req,
        best_ram_req,
        best_cost.decode_transfer_ms,
        best_cost.decode_tok_s,
        best_cost.prefill_tok_s,
        &hw_snap,
        full_gpu_feasible,
        full_gpu_feasible_under_policy,
        explain_rejected,
    ));

    if uses_auto {
        let ctx_reason = if !grid.auto_context {
            "explicit context preserved"
        } else if best.effective_num_ctx
            < attempted_contexts
                .first()
                .copied()
                .unwrap_or(best.effective_num_ctx)
        {
            "context optimized across bounded candidates for memory fit or Full-GPU/GPU-KV cliff"
        } else {
            "context bounded by model training metadata and the 32768-token ceiling"
        };
        let kv_reason = if grid.auto_kv && best.effective_kv_cache_type == "q8_0" {
            format!(
                "policy-gated q8_0 KV selected (quality_mode={}); experimental q4_0 excluded",
                grid.quality_mode
            )
        } else if grid.auto_kv {
            "unquantized f16 KV selected; no automatic lossy downgrade".into()
        } else {
            "explicit KV preserved".into()
        };
        let reason = format!("{ctx_reason}; {kv_reason}");
        best.summary
            .push_str(&format!(" [Auto Memory Config: {reason}]"));
        best.effective_memory_config = Some(EffectiveMemoryConfig {
            auto_context: grid.auto_context,
            auto_kv: grid.auto_kv,
            num_ctx: best.effective_num_ctx,
            kv_cache_type: best.effective_kv_cache_type.clone(),
            attempted_contexts,
            reason,
        });
    }
    Ok(best)
}

fn plan_native_once(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    layout: Option<&GgufLayout>,
    runtime_caps: NativeRuntimeCaps,
    measurement_phase: VramMeasurementPhase,
    precomputed_threads: (usize, usize),
) -> Result<NativeExecutionPlan> {
    let (selected_gpu, active_backend, free_vram_mib, is_uma) =
        resolve_target_gpu_budget(cfg, gpu)?;
    let gpu_usable = active_backend != GpuBackendKind::CpuOnly && free_vram_mib > 0.0;
    if cfg.memory_fit_preflight && layout.is_none() {
        return Err(ZwaanError::InvalidConfig(
            "Memory Fit preflight: GGUF layout could not be read; native engine was not started. Check the selected GGUF and its shards.".into(),
        ));
    }

    let (def_threads, def_threads_batch) = precomputed_threads;
    let threads = cfg.threads.unwrap_or(def_threads);
    let threads_batch = cfg.threads_batch.unwrap_or(def_threads_batch);
    let live_ram = free_ram_mib.is_none().then(read_ram_metrics).flatten();
    let eff_free_ram_mib =
        free_ram_mib.or_else(|| live_ram.as_ref().map(|r| r.effective_available_mib()));

    let mut placement = plan_universal_placement(
        layout,
        &UniversalPlanRequest {
            free_vram_mib,
            gpu_usable,
            device_mode: &cfg.device_mode,
            backend_kind: active_backend,
            is_unified_memory: is_uma,
            pcie_max_bw_gbs: selected_gpu
                .map(|g| g.pcie_max_bw_gbs)
                .filter(|&bw| bw > 0.0),
            explicit_n_gpu_layers: cfg.n_gpu_layers,
            free_ram_mib: eff_free_ram_mib,
            num_ctx: cfg.num_ctx,
            n_seq_max: cfg.inprocess_max_active_seqs.unwrap_or(1).max(1) as u32,
            kv_cache_type: &cfg.kv_cache_type,
            profile: &cfg.vram_profile,
            vram_reserve_mib: cfg.vram_reserve_mib,
            explicit_ram_reserve_mib: cfg.ram_reserve_mib(),
            kv_offload: cfg.kv_offload.resolve_explicit(),
            has_ref_extensions: false,
            prefer_p3_prefill: false,
            mmproj_size_mib: 0.0,
            vision_enabled: false,
            explicit_no_mmproj_offload: None,
            extra_vram_mib: 0.0,
            explicit_p3_buffers: cfg.p3_buffers.explicit(),
            explicit_load_mode: cfg.load_mode.as_deref(),
            explicit_lazy_mode: cfg.lazy_mode.as_deref(),
            explicit_no_host: cfg.no_host,
            mtp_requested: false,
            cpu_supports_repack: None,
            is_neon_only: None,
            allow_dense_repack_in_safe: false,
            total_ram_mib: live_ram.as_ref().map(|r| r.total_mib),
            ram_psi_some_avg10: live_ram.as_ref().and_then(|r| r.psi_some_avg10),
            ram_psi_full_avg10: live_ram.as_ref().and_then(|r| r.psi_full_avg10),
        },
    )?;

    if cfg.memory_fit_preflight && placement.use_upstream_fit {
        let weight_mib = layout
            .map(|l| l.capabilities.total_weight_mib)
            .unwrap_or_default();
        preflight_upstream_weight_budget(
            weight_mib,
            free_ram_mib,
            free_vram_mib,
            placement.vram_reserve_mib,
            is_uma,
        )?;
    }

    if cfg.n_cpu_moe.is_some() && cfg.tensor_overrides.as_deref().unwrap_or(&[]).is_empty() {
        if let (Some(explicit_ncmoe), Some(lay), Some(avail_ram)) =
            (cfg.n_cpu_moe, layout, eff_free_ram_mib)
        {
            let eff_host_moe: f64 = lay
                .moe_layers_mib
                .iter()
                .take(explicit_ncmoe.min(lay.moe_layers_mib.len()))
                .sum();
            let host_kv = if !placement.kv_offload {
                placement.kv_cache_mib
            } else {
                0.0
            };
            let uma_vram = if placement.memory_regime == MemoryRegime::R4UnifiedUma {
                placement.estimated_peak_prefill_vram_mib
            } else {
                0.0
            };
            validate_explicit_ram_reserve(
                Some(avail_ram),
                live_ram.as_ref().map(|r| r.total_mib),
                eff_host_moe + host_kv + uma_vram,
                cfg.ram_reserve_mib(),
            )?;
            validate_host_ram_admission(avail_ram, eff_host_moe, host_kv, uma_vram)?;
        }
        placement.n_cpu_moe = cfg.n_cpu_moe;
    }

    validate_native_runtime_support(
        &placement,
        cfg.n_cpu_moe,
        cfg.tensor_overrides.as_deref().unwrap_or(&[]),
        runtime_caps,
    )?;

    let selected_gpu_bus_id = selected_gpu
        .map(|g| g.bus_id.clone())
        .filter(|s| !s.is_empty());
    let mode_desc = match placement.mode {
        PlacementMode::FullGpu => format!("Full-GPU (ngl={})", placement.n_gpu_layers),
        PlacementMode::PartialGpu => format!(
            "Partial-GPU (ngl={}/{})",
            placement.n_gpu_layers, placement.total_layers
        ),
        PlacementMode::CpuOnly => "CPU-only (ngl=0)".into(),
        PlacementMode::UnknownUpstreamFit => "Unvalidated fit".into(),
        PlacementMode::HeteroMoe => match placement.n_cpu_moe {
            Some(n) => format!("Hetero-MoE (ncmoe={n})"),
            None => "Hetero-MoE".into(),
        },
    };
    let summary = format!(
        "Zwaan native {} [{}|{}], {mode_desc}, ctx {}, KV {}, t={threads}/{threads_batch}",
        if placement.mode == PlacementMode::CpuOnly {
            "CPU"
        } else {
            active_backend.display_label()
        },
        placement.architecture_class,
        placement.memory_regime.as_str(),
        cfg.num_ctx,
        cfg.kv_cache_type,
    );
    let budget_plan = VramBudgetPlan::from(&placement);

    Ok(NativeExecutionPlan {
        placement,
        budget_plan,
        effective_num_ctx: cfg.num_ctx,
        effective_kv_cache_type: cfg.kv_cache_type.clone(),
        threads,
        threads_batch,
        selected_gpu_bus_id,
        summary,
        effective_memory_config: None,
        explainability: None,
        vram_measurement_phase: Some(measurement_phase),
        planned_free_vram_mib: gpu_usable.then_some(super::round1(free_vram_mib)),
        vram_reconciliation: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DEFAULT_KV_CACHE_TYPE;

    #[test]
    fn native_plan_coerces_absent_legacy_kv_and_preserves_explicit() {
        let mut cfg = ZwaanConfig {
            engine_mode: "inprocess".into(),
            engine_backend: "native".into(),
            device_mode: "cpu".into(),
            num_ctx: 2048,
            kv_cache_type: DEFAULT_KV_CACHE_TYPE.into(),
            kv_cache_type_explicit: false,
            memory_fit_preflight: false,
            ..Default::default()
        };
        let gpu = GpuTelemetry::simulated(0.0, GpuBackendKind::CpuOnly, false);
        let plan_default =
            plan_native_placement(&cfg, &gpu, Some(16_384.0), Path::new("/nonexistent.gguf"))
                .unwrap();
        assert_eq!(plan_default.effective_kv_cache_type, "f16");
        assert!(plan_default.summary.starts_with("Zwaan native"));
        assert!(!plan_default.summary.contains("llama-server"));
        assert!(!plan_default.summary.contains("libargus"));

        cfg.kv_cache_type_explicit = true;
        let plan_opt_in =
            plan_native_placement(&cfg, &gpu, Some(16_384.0), Path::new("/nonexistent.gguf"))
                .unwrap();
        assert_eq!(plan_opt_in.effective_kv_cache_type, "q4_0");
    }

    #[test]
    fn native_plan_refuses_explicit_suspended_d3cold_gpu() {
        let cfg = ZwaanConfig {
            engine_mode: "inprocess".into(),
            engine_backend: "native".into(),
            device_mode: "cuda".into(),
            num_ctx: 2048,
            memory_fit_preflight: false,
            ..Default::default()
        };
        let gpu = GpuTelemetry {
            available: false,
            all_suspended: true,
            source: "sysfs-d3cold".into(),
            total_mib: 0.0,
            used_mib: 0.0,
            free_mib: 0.0,
            utilization_pct: 0.0,
            gpu_name: "Suspended RTX".into(),
            gpus: vec![GpuDeviceMetrics {
                index: 0,
                bus_id: "0000:01:00.0".into(),
                uuid: None,
                name: "Suspended RTX".into(),
                backend: GpuBackendKind::Cuda,
                supported_backends: vec![GpuBackendKind::Cuda],
                is_unified_memory: false,
                runtime_status: "suspended".into(),
                total_mib: 4096.0,
                used_mib: 0.0,
                free_mib: 0.0,
                utilization_pct: 0.0,
                temperature_c: None,
                pcie_max_bw_gbs: 3.2,
            }],
        };
        let err = plan_native_placement(&cfg, &gpu, Some(16_384.0), Path::new("/nonexistent.gguf"))
            .unwrap_err();
        assert!(err.to_string().contains("D3cold"));
    }
}
