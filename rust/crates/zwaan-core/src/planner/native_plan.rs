//! Backend-neutral native placement and memory-config planning.
//!
//! Used directly by native in-process production entrypoints (`zwaand::inprocess`,
//! `zwaan chat`, `zwaan plan`) without resolving `llama-server`, reading reference
//! binary fingerprints, discovering LoRAs/MTP sidecars, or building `ARGUS_*` env vars.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::{ZwaanConfig, AUTO_NUM_CTX};
use crate::error::{Result, ZwaanError};
use crate::gguf::{inspect_gguf_layout, GgufLayout};
use crate::hw_discovery::{discover_cpu_topology, GpuBackendKind};
use crate::planner::memory_config::{self, EffectiveMemoryConfig};
use crate::planner::{
    estimate_required_host_ram_mib, plan_universal_placement, validate_host_ram_admission,
    MemoryRegime, PlacementMode, PlacementPlan, UniversalPlanRequest,
};
use crate::telemetry::{read_ram_metrics, GpuDeviceMetrics, GpuTelemetry};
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
        None => gpu.primary_backend(),
    };
    let (free_vram_mib, is_uma) = if active_backend == GpuBackendKind::CpuOnly {
        (0.0, false)
    } else if let Some(dev) = selected_gpu {
        if explicit_backend.is_some() && dev.runtime_status == "suspended" {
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
    let host_required = estimate_required_host_ram_mib(host_weight_floor, 0.0, 0.0);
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

/// Compute a backend-neutral placement and memory plan for native in-process execution.
/// Never touches `llama-server`, reference binaries, or `ARGUS_*` env vars.
pub fn plan_native_placement(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    model_path: &Path,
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
    if !base_cfg.uses_auto_memory_config() {
        return plan_native_once(&base_cfg, gpu, free_ram_mib, layout.as_ref());
    }
    let layout = layout.as_ref().ok_or_else(|| {
        ZwaanError::InvalidConfig(
            "Auto Memory Config could not read the selected GGUF layout; native engine was not started. Check the file and its shards.".into(),
        )
    })?;
    let (mut effective, candidates) =
        memory_config::resolve_inputs(&base_cfg, &layout.capabilities, free_ram_mib)?;
    let auto_context = base_cfg.num_ctx == AUTO_NUM_CTX;
    let auto_kv = base_cfg.kv_cache_type == "auto";
    effective.memory_fit_preflight = true;
    let (mut plan, attempted_contexts) = memory_config::try_contexts(
        auto_context,
        candidates,
        |ctx| {
            effective.num_ctx = ctx;
            let p = plan_native_once(&effective, gpu, free_ram_mib, Some(layout))?;
            if p.placement.use_upstream_fit {
                return Err(ZwaanError::InvalidConfig(
                    "Auto Memory Config could not establish a validated placement. Choose explicit context and KV settings.".into(),
                ));
            }
            if auto_context
                && base_cfg.kv_offload.resolve_explicit().is_none()
                && ctx > 4096
                && p.placement.mode == PlacementMode::HeteroMoe
                && !p.placement.p3_enabled
                && !p.placement.kv_offload
            {
                return Err(ZwaanError::MemoryBudget(format!(
                    "Non-P3 MoE spilled KV to host at ctx={ctx}; reducing context to preserve GPU KV prefill speed."
                )));
            }
            Ok(p)
        },
    )?;
    let ctx_reason = if !auto_context {
        "explicit context preserved"
    } else if attempted_contexts.len() > 1 {
        "context reduced after typed RAM/VRAM budget rejection"
    } else {
        "context bounded by model training metadata and the 32768-token ceiling"
    };
    let kv_reason = if auto_kv {
        "unquantized f16 KV selected; no automatic lossy downgrade"
    } else {
        "explicit KV preserved"
    };
    let reason = format!("{ctx_reason}; {kv_reason}");
    plan.summary
        .push_str(&format!(" [Auto Memory Config: {reason}]"));
    plan.effective_memory_config = Some(EffectiveMemoryConfig {
        auto_context,
        auto_kv,
        num_ctx: effective.num_ctx,
        kv_cache_type: effective.kv_cache_type,
        attempted_contexts,
        reason,
    });
    Ok(plan)
}

fn plan_native_once(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    layout: Option<&GgufLayout>,
) -> Result<NativeExecutionPlan> {
    let (selected_gpu, active_backend, free_vram_mib, is_uma) =
        resolve_target_gpu_budget(cfg, gpu)?;
    let gpu_usable = active_backend != GpuBackendKind::CpuOnly && free_vram_mib > 0.0;
    if cfg.memory_fit_preflight && layout.is_none() {
        return Err(ZwaanError::InvalidConfig(
            "Memory Fit preflight: GGUF layout could not be read; native engine was not started. Check the selected GGUF and its shards.".into(),
        ));
    }

    let (def_threads, def_threads_batch) = default_cpu_threads();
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
            (cfg.n_cpu_moe, layout, free_ram_mib)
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
            validate_host_ram_admission(avail_ram, eff_host_moe, host_kv, uma_vram)?;
        }
        placement.n_cpu_moe = cfg.n_cpu_moe;
    }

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
