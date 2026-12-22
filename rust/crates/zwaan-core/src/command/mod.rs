//! Architecture- and hardware-aware `llama-server` launch planner across CUDA, ROCm,
//! Vulkan, and CPU-only backends.

pub mod argv;
pub mod binary;
mod memory_config;

pub use memory_config::EffectiveMemoryConfig;

pub use argv::{build_llama_server_command, sanitize_spec_type, ServerCommandParams};
pub use binary::{
    binary_build_fingerprint_matches_host, binary_has_ref_extensions,
    build_runtime_ld_library_path, default_ref_llama_server, default_ref_llama_server_for_backend,
    inspect_binary_backends, read_binary_build_fingerprint, resolve_llama_server_binary,
    resolve_llama_server_binary_for_backend, BinaryBackendInfo, BinaryBuildFingerprint,
    PINNED_UPSTREAM_LLAMA_REV,
};

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::calibration::lookup_calibration_for_config;
use crate::capabilities::ModelCapabilities;
use crate::config::{runtime_dir, ZwaanConfig, AUTO_NUM_CTX};
use crate::error::{Result, ZwaanError};
use crate::gguf::{inspect_gguf_layout, GgufLayout};
use crate::hw_discovery::{discover_cpu_topology, GpuBackendKind};
use crate::lora::{estimate_lora_vram_mib, plan_multi_lora_scales, MultiLoraPlanRequest};
use crate::model_registry::match_mtp_for_model;
use crate::p3_profiles::{
    build_p3_fingerprint, default_p3_profiles_path, format_min_tokens_by_k_env, P3ProfileStore,
};
use crate::planner::{
    estimate_required_host_ram_mib, plan_universal_placement, validate_host_ram_admission,
    MemoryRegime, MtpPlacement, PlacementMode, PlacementPlan, UniversalPlanRequest,
    MID_VRAM_REGIME_THRESHOLD_MIB,
};
use crate::telemetry::{detect_cpu_features, read_ram_metrics, GpuTelemetry, HostTelemetry};
use crate::vram_planner::VramBudgetPlan;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub protocol_version: u32,
    pub binary_path: String,
    pub libargus: bool,
    pub supports_lora_adapters: bool,
    pub supports_dynamic_k: bool,
    pub supports_native_voc: bool,
    pub supports_profile_reset: bool,
    pub vision: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_kind: Option<String>,
    #[serde(default)]
    pub supports_adaptive_mtp: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchPlan {
    pub binary: String,
    pub argv: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub load_mode: Option<String>,
    pub summary: String,
    pub has_ref_extensions: bool,
    pub budget_plan: Option<VramBudgetPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<PlacementPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<ModelCapabilities>,
    #[serde(default)]
    pub calibrated: bool,
    pub planned_loras: Vec<(String, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_memory_config: Option<EffectiveMemoryConfig>,
}

pub fn default_cpu_threads() -> (usize, usize) {
    let topo = discover_cpu_topology();
    (
        topo.recommended_decode_threads.max(1),
        topo.recommended_batch_threads.max(1),
    )
}

// Reject only an impossible resident-weight budget for an unverified upstream fallback.
// An allowed budget is not a prediction of success: unknown backends own their KV/compute fit.
fn preflight_upstream_weight_budget(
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
             Check that all GGUF shards are present.".into(),
        ));
    }
    // On UMA the GPU uses system RAM, so adding its reported free memory double-counts it.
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

/// Produce the full architecture- and backend-aware launch plan (argv + env + PlacementPlan).
pub fn plan_llama_server_launch(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    repo_root: Option<&Path>,
) -> Result<LaunchPlan> {
    cfg.validate()?;
    let model_path = cfg.llama_server_model.as_deref().ok_or_else(|| {
        ZwaanError::InvalidConfig("llama_server_model must be configured before launch".into())
    })?;
    let model_p = Path::new(model_path);
    let layout = model_p
        .is_file()
        .then(|| inspect_gguf_layout(model_p, false).ok())
        .flatten();
    if !cfg.uses_auto_memory_config() {
        return plan_launch_once(
            cfg,
            gpu,
            free_ram_mib,
            repo_root,
            model_path,
            layout.as_ref(),
        );
    }
    let layout = layout.as_ref().ok_or_else(|| ZwaanError::InvalidConfig(
        "Auto Memory Config could not read the selected GGUF layout; no backend was started. Check the file and its shards.".into(),
    ))?;
    let (mut effective, candidates) =
        memory_config::resolve_inputs(cfg, &layout.capabilities, free_ram_mib)?;
    let auto_context = cfg.num_ctx == AUTO_NUM_CTX;
    let auto_kv = cfg.kv_cache_type == "auto";
    // Preserve the earlier preflight for unknown upstream fallback paths.
    effective.memory_fit_preflight = true;
    let (mut launch, attempted_contexts) = memory_config::try_contexts(
        auto_context,
        candidates,
        |ctx| {
            effective.num_ctx = ctx;
            let plan = plan_launch_once(
                &effective,
                gpu,
                free_ram_mib,
                repo_root,
                model_path,
                Some(layout),
            )?;
            if plan.placement.as_ref().is_none_or(|p| p.use_upstream_fit) {
                return Err(ZwaanError::InvalidConfig(
                    "Auto Memory Config could not establish a validated placement. Choose explicit context and KV settings.".into()
                ));
            }
            // Non-P3 heterogeneous MoE models (e.g. Qwen4 QSA) suffer severe CPU prefill collapse
            // under `-nkvo` at long prompts (`5.8 tok/s` measured). When `--num-ctx auto` is active
            // and `--kv-offload` was not explicitly forced off, halve context first to keep GPU KV.
            if auto_context
                && cfg.kv_offload.resolve_explicit().is_none()
                && ctx > 4096
                && plan.placement.as_ref().is_some_and(|p| {
                    p.mode == PlacementMode::HeteroMoe && !p.p3_enabled && !p.kv_offload
                })
            {
                return Err(ZwaanError::MemoryBudget(format!(
                    "Non-P3 MoE spilled KV to host (-nkvo) at ctx={ctx}; reducing context to preserve GPU KV prefill speed."
                )));
            }
            Ok(plan)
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
    launch
        .summary
        .push_str(&format!(" [Auto Memory Config: {reason}]"));
    launch.effective_memory_config = Some(EffectiveMemoryConfig {
        auto_context,
        auto_kv,
        num_ctx: effective.num_ctx,
        kv_cache_type: effective.kv_cache_type,
        attempted_contexts,
        reason,
    });
    Ok(launch)
}

fn plan_launch_once(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    repo_root: Option<&Path>,
    model_path: &str,
    layout: Option<&GgufLayout>,
) -> Result<LaunchPlan> {
    let model_p = Path::new(model_path);
    // Resolve target backend from explicit `device_mode` (`cuda|rocm|vulkan|cpu`) or live telemetry.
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
    let (effective_free_vram_mib, effective_uma) = if active_backend == GpuBackendKind::CpuOnly {
        (0.0, false)
    } else if let Some(dev) = selected_gpu {
        (dev.free_mib, dev.is_unified_memory)
    } else if explicit_backend.is_some() {
        // Explicit backend (e.g. `--device cuda`) had no active matching GPU. Never fall through
        // to an unrelated iGPU/UMA device's VRAM budget (e.g. Intel Iris Xe 8 GiB for a 4 GiB dGPU).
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
    let effective_gpu_usable =
        active_backend != GpuBackendKind::CpuOnly && effective_free_vram_mib > 0.0;

    let argus_default_bin = default_ref_llama_server_for_backend(Some(active_backend), repo_root);
    let binary = resolve_llama_server_binary_for_backend(
        cfg.llama_server_bin.as_deref(),
        Some(active_backend),
        repo_root,
    );
    let bin_p = Path::new(&binary);
    let bin_info = inspect_binary_backends(bin_p, argus_default_bin.as_deref());
    let has_ref_extensions = bin_info.has_ref_extensions;
    let is_local_argus_bin = bin_info.is_local_ref_build;

    if cfg.memory_fit_preflight && layout.is_none() {
        return Err(ZwaanError::InvalidConfig(
            "Memory Fit preflight: GGUF layout could not be read; backend was not started. \
             Check the selected GGUF and its shards."
                .into(),
        ));
    }
    let is_looped_conservative = layout
        .map(|l| l.capabilities.requires_conservative_ubatch())
        .unwrap_or(false);

    let cpu_topo = discover_cpu_topology();
    let threads = cfg
        .threads
        .unwrap_or(cpu_topo.recommended_decode_threads.max(1));
    let threads_batch = cfg
        .threads_batch
        .unwrap_or(cpu_topo.recommended_batch_threads.max(1));
    let cpu_mask = cfg
        .cpu_affinity
        .as_deref()
        .or(cpu_topo.p_core_cpu_mask.as_deref());
    let numa = cfg
        .numa_policy
        .as_deref()
        .or_else(|| (cpu_topo.numa_nodes > 1).then_some("distribute"));

    let mmproj_eff = if cfg.vision_enabled {
        cfg.mmproj.as_deref().filter(|s| !s.trim().is_empty())
    } else {
        None
    };
    let mmproj_size_mib = mmproj_eff
        .and_then(|mm| fs::metadata(mm).ok())
        .map(|m| m.len() as f64 / 1_048_576.0)
        .unwrap_or(0.0);

    let (auto_ubatch_size, no_op_offload, kq_b_vram_mib) = if is_looped_conservative {
        let ub = if cfg.num_ctx <= 32_768 && mmproj_eff.is_none() {
            128
        } else if cfg.num_ctx <= 65_536 {
            64
        } else {
            32
        };
        let kqb = (2.0 * 24.0 * f64::from(cfg.num_ctx) * f64::from(ub) * 4.0) / 1_048_576.0 + 350.0;
        (Some(ub), true, kqb)
    } else {
        (None, false, 0.0)
    };
    let ubatch_size = cfg.ubatch_size.or(auto_ubatch_size);

    let extra_lora_dirs: Vec<PathBuf> = cfg
        .lora_dirs
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(PathBuf::from)
        .collect();
    let is_embedding_model = layout
        .map(|l| l.capabilities.embedding.is_embedding_only)
        .unwrap_or(false);
    let planned_loras = if model_p.is_file()
        && !is_embedding_model
        && (cfg.lora_scales.is_some() || cfg.lora_paths.is_some() || cfg.lora_auto_discover)
    {
        plan_multi_lora_scales(
            model_p,
            &MultiLoraPlanRequest {
                free_vram_mib: effective_gpu_usable.then_some(effective_free_vram_mib),
                num_ctx: cfg.num_ctx,
                kv_cache_type: &cfg.kv_cache_type,
                configured_lora_scales: cfg.lora_scales.as_deref(),
                configured_lora_paths: cfg.lora_paths.as_deref(),
                extra_dirs: &extra_lora_dirs,
                repo_root,
                max_adapters: cfg.lora_max_adapters,
                vram_reserve_mib: cfg.vram_reserve_mib.unwrap_or(512.0),
            },
        )
    } else {
        Vec::new()
    };
    let lora_paths_only: Vec<String> = planned_loras.iter().map(|(p, _)| p.clone()).collect();
    let lora_vram_mib = estimate_lora_vram_mib(&lora_paths_only);

    let explicit_p3_bufs = cfg.p3_buffers.explicit();
    let explicit_kv_offload = cfg.kv_offload.resolve_explicit();
    let explicit_no_mmproj = cfg.no_mmproj_offload.resolve_explicit();
    let raw_load_mode = cfg.load_mode.as_deref();

    let cal_entry = layout.and_then(|lay| {
        lookup_calibration_for_config(
            cfg,
            model_p,
            lay,
            bin_p,
            cfg.vision_enabled && mmproj_eff.is_some(),
            lora_vram_mib,
        )
    });
    let used_calibration = cal_entry.is_some();

    let eff_ngl_override = cfg
        .n_gpu_layers
        .or_else(|| cal_entry.as_ref().and_then(|e| e.n_gpu_layers));
    let eff_kv_override =
        explicit_kv_offload.or_else(|| cal_entry.as_ref().and_then(|e| e.kv_offload));
    let eff_no_mmproj_override =
        explicit_no_mmproj.or_else(|| cal_entry.as_ref().and_then(|e| e.no_mmproj_offload));
    let eff_p3_buf_override =
        explicit_p3_bufs.or_else(|| cal_entry.as_ref().and_then(|e| e.p3_buffers));
    let cal_load_mode = cal_entry.as_ref().and_then(|e| e.load_mode.as_deref());
    let eff_load_mode_req = match raw_load_mode {
        Some(m) if m != "auto" => Some(m),
        _ => cal_load_mode.or(raw_load_mode),
    };
    let eff_no_host_req = cfg
        .no_host
        .or_else(|| cal_entry.as_ref().and_then(|e| e.no_host));

    // Auto-wire `--spec-type draft-mtp` (and matching sibling `mtp-*.gguf` sidecar on R2/R3 GPUs)
    // ONLY when the user explicitly opts into `adaptive_mtp` or supplies `draft_model`.
    // Physical A100/L4 Qwen4-35B-A3B measurement: `mtp-Qwen4-35B-A3B-Q4_0.gguf` (1003.0 MiB weights)
    // adds +1054..1058 MiB VRAM (~total_weight_mib + 64 MiB runtime/KV).
    let model_has_mtp = layout.is_some_and(|l| l.has_mtp);
    let effective_draft_model: Option<String> = match cfg.draft_model.as_deref() {
        Some(s) if !s.trim().is_empty() => Some(s.to_string()),
        _ if cfg.adaptive_mtp
            && !model_has_mtp
            && model_p.is_file()
            && effective_free_vram_mib >= MID_VRAM_REGIME_THRESHOLD_MIB =>
        {
            match_mtp_for_model(model_p)
        }
        _ => None,
    };
    let sidecar_mtp_vram_mib: f64 = effective_draft_model
        .as_deref()
        .map(Path::new)
        .filter(|p| p.is_file())
        .map(|p| {
            let weight_mib = inspect_gguf_layout(p, false)
                .ok()
                .map(|l| l.capabilities.total_weight_mib)
                .filter(|&m| m > 0.0)
                .unwrap_or_else(|| {
                    fs::metadata(p)
                        .map(|m| m.len() as f64 / 1_048_576.0)
                        .unwrap_or(0.0)
                });
            weight_mib + 64.0
        })
        .unwrap_or(0.0);
    let effective_spec_type: Option<String> = match cfg.spec_type.as_deref() {
        Some(s) if !s.trim().is_empty() => Some(s.to_string()),
        _ if cfg.adaptive_mtp && (model_has_mtp || effective_draft_model.is_some()) => {
            Some("draft-mtp".into())
        }
        _ => None,
    };
    let mtp_requested = effective_spec_type
        .as_deref()
        .is_some_and(|s| s.contains("draft-mtp"));

    let live_ram = free_ram_mib.is_none().then(read_ram_metrics).flatten();
    let effective_free_ram_mib =
        free_ram_mib.or_else(|| live_ram.as_ref().map(|r| r.effective_available_mib()));
    let mut placement = plan_universal_placement(
        layout,
        &UniversalPlanRequest {
            free_vram_mib: effective_free_vram_mib,
            gpu_usable: effective_gpu_usable,
            device_mode: &cfg.device_mode,
            backend_kind: active_backend,
            is_unified_memory: effective_uma,
            pcie_max_bw_gbs: selected_gpu
                .map(|g| g.pcie_max_bw_gbs)
                .filter(|&bw| bw > 0.0),
            explicit_n_gpu_layers: eff_ngl_override,
            free_ram_mib: effective_free_ram_mib,
            num_ctx: cfg.num_ctx,
            n_seq_max: 1,
            kv_cache_type: &cfg.kv_cache_type,
            profile: &cfg.vram_profile,
            vram_reserve_mib: cfg.vram_reserve_mib,
            kv_offload: eff_kv_override,
            has_ref_extensions,
            prefer_p3_prefill: has_ref_extensions && !is_looped_conservative,
            mmproj_size_mib,
            vision_enabled: cfg.vision_enabled && mmproj_eff.is_some(),
            explicit_no_mmproj_offload: eff_no_mmproj_override,
            extra_vram_mib: kq_b_vram_mib + lora_vram_mib + sidecar_mtp_vram_mib,
            explicit_p3_buffers: eff_p3_buf_override,
            explicit_load_mode: if is_local_argus_bin {
                eff_load_mode_req
            } else {
                None
            },
            explicit_lazy_mode: cfg.lazy_mode.as_deref(),
            explicit_no_host: eff_no_host_req,
            mtp_requested,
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
            effective_free_vram_mib,
            placement.vram_reserve_mib,
            effective_uma,
        )?;
    }
    if mtp_requested
        && effective_draft_model.is_some()
        && placement.mtp_placement == MtpPlacement::Disabled
        && placement.mode != PlacementMode::CpuOnly
    {
        placement.mtp_placement = MtpPlacement::FullGpu;
    }

    let threads = cfg
        .threads
        .or_else(|| cal_entry.as_ref().and_then(|e| e.threads))
        .unwrap_or(threads);
    let threads_batch = cfg
        .threads_batch
        .or_else(|| cal_entry.as_ref().and_then(|e| e.threads_batch))
        .unwrap_or(threads_batch);
    let cpu_mask = cfg
        .cpu_affinity
        .as_deref()
        .or_else(|| cal_entry.as_ref().and_then(|e| e.cpu_mask.as_deref()))
        .or(cpu_mask);
    let batch_size = cfg
        .batch_size
        .or_else(|| cal_entry.as_ref().and_then(|e| e.batch_size));
    let ubatch_size = cfg
        .ubatch_size
        .or_else(|| cal_entry.as_ref().and_then(|e| e.ubatch_size))
        .or(ubatch_size);

    let mut n_cpu_moe = cfg
        .n_cpu_moe
        .or_else(|| cal_entry.as_ref().and_then(|e| e.n_cpu_moe));
    let mut tensor_overrides = cfg.tensor_overrides.clone().unwrap_or_default();
    if n_cpu_moe.is_none() && tensor_overrides.is_empty() {
        n_cpu_moe = placement.n_cpu_moe;
        tensor_overrides = placement.tensor_overrides.clone();
    } else if let (Some(explicit_ncmoe), Some(lay), Some(avail_ram)) =
        (cfg.n_cpu_moe, layout, free_ram_mib)
    {
        // Enforce Host RAM hard admission guard on explicit `-ncmoe` overrides too (prevents T4 OOMs).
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

    // Reject CPU-ISA-incompatible prebuilt binary (e.g., AVX-512 binary copied onto an AVX2 T4 host).
    if let Some(bfp) = read_binary_build_fingerprint(bin_p) {
        if let Err(msg) = binary_build_fingerprint_matches_host(&bfp, &cpu_topo.isa) {
            return Err(ZwaanError::InvalidConfig(msg));
        }
    }

    let kv_offload = if let Some(ex) = eff_kv_override {
        ex
    } else if has_ref_extensions || placement.mode == PlacementMode::CpuOnly {
        placement.kv_offload
    } else {
        true
    };

    let load_mode = match eff_load_mode_req {
        None | Some("auto") => {
            if is_local_argus_bin {
                placement.load_mode.clone()
            } else {
                None
            }
        }
        Some(other) => Some(other.to_string()),
    };
    let lazy_mode = if bin_info.supports_lazy_mode {
        placement.lazy_mode.clone()
    } else {
        None
    };
    let effective_no_host = eff_no_host_req.unwrap_or(placement.no_host);
    let effective_p3_bufs = if placement.p3_enabled {
        eff_p3_buf_override.or((placement.p3_buffers > 0).then_some(placement.p3_buffers))
    } else {
        None
    };

    let effective_cache_ram = cfg.cache_ram.or_else(|| is_local_argus_bin.then_some(1536));
    let slot_dir = runtime_dir().join("slots");
    let slot_save_path =
        if cfg.slot_cache_enabled && is_local_argus_bin && !placement.embeddings_only {
            Some(
                cfg.slot_save_path
                    .clone()
                    .unwrap_or_else(|| slot_dir.to_string_lossy().into_owned()),
            )
        } else {
            None
        };
    let fallback_lora_paths = if planned_loras.is_empty() {
        cfg.lora_paths.clone().unwrap_or_default()
    } else {
        Vec::new()
    };

    let has_voc = cfg
        .voc_dir
        .as_deref()
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
        || std::env::var("ARGUS_VOC_DIR")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
    let enable_embeddings = placement.embeddings_only || cfg.embeddings || has_voc;
    let effective_pooling = if placement.embeddings_only {
        placement.default_pooling.as_deref().or(Some("mean"))
    } else if enable_embeddings {
        Some(if cfg.pooling.trim().is_empty() {
            "last"
        } else {
            cfg.pooling.as_str()
        })
    } else {
        None
    };

    let argv = build_llama_server_command(&ServerCommandParams {
        model_path,
        port: cfg.llama_server_port,
        num_ctx: cfg.num_ctx,
        kv_cache_type: &cfg.kv_cache_type,
        binary: &binary,
        host: "127.0.0.1",
        device: cfg.gpu_device.as_deref(),
        n_gpu_layers: placement.n_gpu_layers,
        use_upstream_fit: placement.use_upstream_fit,
        fit_target_mib: placement.fit_target_mib,
        emit_cpu_moe: placement.emit_cpu_moe_flag,
        spec_type: effective_spec_type.as_deref(),
        spec_draft_n_max: cfg.spec_draft_n_max,
        draft_model: effective_draft_model.as_deref(),
        flash_attn: &cfg.flash_attn,
        load_mode: load_mode.as_deref(),
        lazy_mode: lazy_mode.as_deref(),
        spec_draft_p_min: cfg.spec_draft_p_min,
        n_cpu_moe,
        threads: Some(threads),
        threads_batch: Some(threads_batch),
        cpu_mask,
        numa,
        webui: cfg.webui && is_local_argus_bin,
        cache_ram: effective_cache_ram,
        mmproj: mmproj_eff,
        no_mmproj_offload: placement.no_mmproj_offload,
        lora_paths: &fallback_lora_paths,
        lora_scales: &planned_loras,
        lora_init_without_apply: cfg.lora_init_without_apply,
        embeddings: enable_embeddings,
        pooling: effective_pooling,
        no_warmup: cfg.no_warmup && is_local_argus_bin,
        batch_size,
        tensor_overrides: &tensor_overrides,
        ubatch_size,
        no_op_offload,
        no_host: effective_no_host,
        kv_offload,
        slot_save_path: slot_save_path.as_deref(),
        sleep_idle_seconds: (is_local_argus_bin && cfg.sleep_idle_seconds > 0)
            .then_some(cfg.sleep_idle_seconds),
        metrics: cfg.metrics && is_local_argus_bin,
    })?;

    let mut env = BTreeMap::new();
    let mut p3_calibrated = false;
    if is_local_argus_bin {
        if let Some(ld_path) = build_runtime_ld_library_path(bin_p) {
            #[cfg(windows)]
            env.insert("PATH".into(), ld_path);
            #[cfg(target_os = "macos")]
            env.insert("DYLD_LIBRARY_PATH".into(), ld_path);
            #[cfg(not(any(windows, target_os = "macos")))]
            env.insert("LD_LIBRARY_PATH".into(), ld_path);
        }
    }
    if has_ref_extensions {
        if let Some(dev) = selected_gpu {
            if !dev.bus_id.is_empty() && dev.bus_id != "0000:00:00.0" && dev.bus_id != "unknown" {
                env.insert("ARGUS_DEVICE_PCI_BUS_ID".into(), dev.bus_id.clone());
            }
            if let Some(ref uuid) = dev.uuid {
                if !uuid.trim().is_empty() {
                    env.insert("ARGUS_DEVICE_UUID".into(), uuid.trim().to_string());
                }
            }
        }
        if placement.use_libauto_policy {
            env.insert("ARGUS_AUTO".into(), "1".into());
            if let Some(explicit_reserve_mib) = cfg.vram_reserve_mib {
                let bytes = (explicit_reserve_mib.max(32.0) * 1_048_576.0).round() as u64;
                env.insert("ARGUS_KV_VRAM_MARGIN".into(), bytes.to_string());
            }
        } else {
            env.insert("ARGUS_AUTO".into(), "0".into());
        }
        if let Some(rs_opt) = cal_entry
            .as_ref()
            .and_then(|e| e.rs_gpu_opt)
            .or(placement.rs_gpu_opt)
        {
            env.insert(
                "ARGUS_RS_GPU_OPT".into(),
                if rs_opt { "1" } else { "0" }.into(),
            );
        }
        if placement.p3_enabled {
            env.insert("ARGUS_P3_LOG".into(), "1".into());
            if let Some(coalesce) = cfg
                .p3_coalesce
                .or_else(|| cal_entry.as_ref().and_then(|e| e.p3_coalesce))
            {
                env.insert(
                    "ARGUS_P3_COALESCE".into(),
                    if coalesce { "1" } else { "0" }.into(),
                );
            }
            if let Some(b) = effective_p3_bufs.filter(|&v| v == 1 || v == 2) {
                env.insert("ARGUS_P3_BUFFERS".into(), b.to_string());
            }
            if let Some(chunk_mib) = cfg.p3_chunk_mib.or(placement.p3_chunk_mib) {
                env.insert("ARGUS_P3_CHUNK_MIB".into(), chunk_mib.to_string());
            }
            let explicit_min_str = cfg.p3_min_tokens.as_ref().and_then(|v| v.as_env_string());
            let is_auto_min = explicit_min_str
                .as_deref()
                .map(|s| s.eq_ignore_ascii_case("auto"))
                .unwrap_or(true);
            if let Some(min_t) = explicit_min_str {
                env.insert("ARGUS_P3_MIN_TOKENS".into(), min_t);
            }
            if is_auto_min {
                if let Some(curve_env) = cal_entry
                    .as_ref()
                    .filter(|e| !e.min_tokens_by_k.is_empty())
                    .and_then(|e| format_min_tokens_by_k_env(&e.min_tokens_by_k))
                {
                    env.insert("ARGUS_P3_MIN_TOKENS_BY_K".into(), curve_env);
                    p3_calibrated = true;
                } else if let (Some(l), Ok(meta)) = (layout, fs::metadata(model_p)) {
                    let host = HostTelemetry {
                        gpu: gpu.clone(),
                        ram: read_ram_metrics(),
                        cpu: detect_cpu_features(),
                    };
                    let fp = build_p3_fingerprint(
                        l,
                        meta.len(),
                        &host,
                        load_mode.as_deref(),
                        effective_no_host,
                    );
                    let prof_path = cfg
                        .p3_profiles_path
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from)
                        .unwrap_or_else(default_p3_profiles_path);
                    let store = P3ProfileStore::load_optional(&prof_path);
                    if let Some(matched) = store.lookup(&fp) {
                        if let Some(curve_env) =
                            format_min_tokens_by_k_env(&matched.min_tokens_by_k)
                        {
                            env.insert("ARGUS_P3_MIN_TOKENS_BY_K".into(), curve_env);
                            p3_calibrated = true;
                        }
                    }
                }
            }
            if let Some(ut) = cfg.p3_unrepack_threads {
                env.insert("ARGUS_P3_UNREPACK_THREADS".into(), ut.to_string());
            }
        }
        if placement.host_weights_mib > 0.0 {
            env.insert(
                "ARGUS_MMAP_POLICY".into(),
                cfg.mmap_policy
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("normal")
                    .to_string(),
            );
            env.insert("ARGUS_DYNAMIC_RAM".into(), "1".into());
            if let Some(ram_res) = cfg.ram_reserve {
                env.insert("ARGUS_RAM_RESERVE_MIB".into(), ram_res.to_string());
            }
        }
        if let Some(ref vd) = cfg.voc_dir {
            if !vd.trim().is_empty() {
                env.insert("ARGUS_VOC_DIR".into(), vd.trim().to_string());
            }
        }
        if cfg.cuda_graph_ext {
            env.insert("ARGUS_CUDA_GRAPH_EXT".into(), "1".into());
        }
        if cfg.adaptive_mtp {
            env.insert("ARGUS_ADAPTIVE_MTP".into(), "1".into());
        }
        if cfg.decode_profile > 0 {
            env.insert(
                "ARGUS_DECODE_PROFILE".into(),
                cfg.decode_profile.to_string(),
            );
        }
        if cfg.ubatch_size.is_some() {
            env.insert("ARGUS_FORCE_UBATCH".into(), "1".into());
        }
    }
    if cal_entry
        .as_ref()
        .and_then(|e| e.cuda_graph_disable)
        .unwrap_or(false)
    {
        env.insert("GGML_CUDA_DISABLE_GRAPHS".into(), "1".into());
    }

    let placement_desc = match placement.mode {
        PlacementMode::FullGpu => format!("Full-GPU (ngl={})", placement.n_gpu_layers),
        PlacementMode::PartialGpu => format!(
            "Partial-GPU (ngl={}/{})",
            placement.n_gpu_layers, placement.total_layers
        ),
        PlacementMode::CpuOnly => "CPU-only (ngl=0)".into(),
        PlacementMode::UnknownUpstreamFit => "Upstream --fit".into(),
        PlacementMode::HeteroMoe => {
            if !tensor_overrides.is_empty() && n_cpu_moe == Some(0) {
                "Hetero-MoE (loop-core-gpu)".into()
            } else if let Some(n) = n_cpu_moe {
                format!("Hetero-MoE (ncmoe={n})")
            } else {
                "Hetero-MoE".into()
            }
        }
    };
    let lm_desc = load_mode
        .as_deref()
        .map(|lm| {
            format!(
                ", load={lm}{}",
                if effective_no_host { "+repack" } else { "" }
            )
        })
        .unwrap_or_default();
    let lazy_desc = lazy_mode
        .as_deref()
        .map(|lz| format!(", lazy={lz}"))
        .unwrap_or_default();
    let p3_desc = if has_ref_extensions && placement.p3_enabled {
        let mut s = effective_p3_bufs
            .map(|b| format!(", p3buf={b}"))
            .unwrap_or_default();
        if p3_calibrated {
            s.push_str(", p3=cal");
        }
        s
    } else {
        String::new()
    };
    let kv_tier_desc = if !kv_offload && placement.n_gpu_layers != 0 {
        " [tiered/-nkvo]"
    } else {
        ""
    };
    let label_backend = if placement.mode == PlacementMode::CpuOnly {
        GpuBackendKind::CpuOnly
    } else if bin_info.primary_backend != GpuBackendKind::CpuOnly {
        bin_info.primary_backend
    } else {
        active_backend
    };
    let engine_label = if has_ref_extensions {
        format!("Zwaan {}+libargus", label_backend.display_label())
    } else if is_local_argus_bin {
        format!("Zwaan {}", label_backend.display_label())
    } else if label_backend != GpuBackendKind::CpuOnly {
        format!("stock ({})", label_backend.display_label())
    } else {
        "stock".into()
    };
    let summary = format!(
        "{engine_label} [{}|{}], {placement_desc}, ctx {}, KV {}{kv_tier_desc}, t={threads}/{threads_batch}{lm_desc}{lazy_desc}{p3_desc}",
        placement.architecture_class,
        placement.memory_regime.as_str(),
        cfg.num_ctx,
        cfg.kv_cache_type
    );

    let budget_plan = Some(VramBudgetPlan::from(&placement));
    let capabilities = layout.map(|l| l.capabilities.clone());

    Ok(LaunchPlan {
        binary,
        argv,
        env,
        load_mode,
        summary,
        has_ref_extensions,
        budget_plan,
        placement: Some(placement),
        capabilities,
        calibrated: used_calibration || p3_calibrated,
        planned_loras,
        effective_memory_config: None,
    })
}
