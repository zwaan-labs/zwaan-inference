//! Universal architecture-aware memory & placement planner (UMM Regimes R0..R4)
//! for Dense, MoE, Hybrid-Recurrent, Pure-SSM, Multimodal, Embedding, Qwen4 PLE/QSA/MTP,
//! and Unknown upstream models across CUDA, ROCm, Vulkan, and CPU-only backends.

pub mod adaptive;
mod adaptive_cost;
pub mod candidates;
pub mod dense;
pub mod memory_config;
pub mod moe;
pub mod native_contract;
pub mod native_plan;
mod ple_cost;

pub use candidates::{PlanExplainability, RejectedCandidateSummary};
pub use memory_config::EffectiveMemoryConfig;
pub use native_contract::{
    reconcile_native_placement_after_init, validate_native_runtime_support, NativeRuntimeCaps,
    VramHeadroomReconciliation, VramMeasurementPhase,
};
pub use native_plan::{
    default_cpu_threads, plan_native_placement, plan_native_placement_with_caps,
    NativeExecutionPlan,
};

/// Backward-compatible re-export shim for callers importing `crate::planner::policies::*`.
pub mod policies {
    pub use super::dense::{
        plan_cpu_only, plan_dense_or_hybrid, plan_embedding, plan_unknown_upstream,
    };
    pub use super::moe::{plan_hetero_moe, LLM_FFN_EXPS_REGEX};
}

use serde::{Deserialize, Serialize};

use crate::capabilities::{DetectionConfidence, ModelCapabilities, ModelKind};
use crate::config::VRAM_PROFILES;
use crate::error::{Result, ZwaanError};
use crate::gguf::GgufLayout;
use crate::hw_discovery::{detect_cpu_isa, GpuBackendKind};
use crate::telemetry::read_available_ram_mib;

pub const DEFAULT_VRAM_RESERVE_MIB: f64 = 512.0;
pub const COEXIST_VRAM_RESERVE_MIB: f64 = 1024.0;
pub const CPU_REPACK_MIN_FREE_RAM_MIB: f64 = 6144.0;
pub const GPU_MOE_COMPUTE_OVERHEAD_MIB: f64 = 240.0;
pub const MMPROJ_RUNTIME_OVERHEAD_MIB: f64 = 96.0;
/// Discrete VRAM threshold separating R1 constrained GPUs (4-8 GB) from R2 mid/high partial GPUs (10+ GB).
pub const MID_VRAM_REGIME_THRESHOLD_MIB: f64 = 10_240.0;
/// Empirical non-weight runtime RSS ceiling (CUDA/ROCm context + GGML scratch + tokenizer + mmap overhead).
/// Calibrated to physical T4 (1,467-1,549 MiB) and L4 (1,210-1,605 MiB) measurements.
pub const RUNTIME_RAM_OVERHEAD_MAX_MIB: f64 = 1536.0;
/// OS safety headroom for large host-resident weight allocations (protects Swap=0 hosts such as T4 12 GiB).
pub const HOST_RAM_ADMISSION_MARGIN_MIB: f64 = 1024.0;
/// Conservative static mmap residency fraction matching `zwaan_admission.h::kDefaultFileResidencyFrac` (Z10B-05).
pub const DEFAULT_FILE_RESIDENCY_FRAC: f64 = 0.85;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MemoryRegime {
    #[default]
    R0CpuOnly,
    R1ConstrainedDiscrete,
    R2MidHighPartial,
    R3HighFullFit,
    R4UnifiedUma,
}

impl MemoryRegime {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryRegime::R0CpuOnly => "R0_cpu_only",
            MemoryRegime::R1ConstrainedDiscrete => "R1_constrained_discrete",
            MemoryRegime::R2MidHighPartial => "R2_mid_high_partial",
            MemoryRegime::R3HighFullFit => "R3_high_full_fit",
            MemoryRegime::R4UnifiedUma => "R4_unified_uma",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MtpPlacement {
    #[default]
    Disabled,
    FullGpu,
    SplitExpertsCpu,
    CpuOnly,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendExecutionCaps {
    pub backend: GpuBackendKind,
    pub is_unified_memory: bool,
    /// True when S1 tiered host-mirror KV (`ARGUS_AUTO=1` + `-nkvo`) is supported & beneficial.
    pub supports_s1_kv_tier: bool,
    /// True when async H2D double-buffered P3 MoE prefill (`ggml_cuda_external.cu`) is supported.
    pub supports_p3_async_dma: bool,
}

impl BackendExecutionCaps {
    pub fn resolve(
        backend: GpuBackendKind,
        has_ref_extensions: bool,
        is_unified_memory: bool,
    ) -> Self {
        let discrete_gpu = !is_unified_memory && backend != GpuBackendKind::CpuOnly;
        Self {
            backend,
            is_unified_memory,
            supports_s1_kv_tier: has_ref_extensions && discrete_gpu,
            supports_p3_async_dma: has_ref_extensions
                && discrete_gpu
                && matches!(backend, GpuBackendKind::Cuda | GpuBackendKind::Rocm),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlacementMode {
    FullGpu,
    PartialGpu,
    CpuOnly,
    HeteroMoe,
    UnknownUpstreamFit,
}

impl PlacementMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            PlacementMode::FullGpu => "full_gpu",
            PlacementMode::PartialGpu => "partial_gpu",
            PlacementMode::CpuOnly => "cpu_only",
            PlacementMode::HeteroMoe => "hetero_moe",
            PlacementMode::UnknownUpstreamFit => "upstream_fit",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum KvPlacement {
    Gpu,
    TieredHostMirror,
    Cpu,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecurrentStatePlacement {
    Gpu,
    Cpu,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MmprojPlacement {
    Disabled,
    Gpu,
    CpuFallback,
}

/// Explicit 11-bucket authoritative resource budget (G2.3), separating discrete GPU vs Unified UMA
/// memory and distinguishing anonymous resident weights from demand-paged file-backed mmap tensors.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResourceBudgetBreakdown {
    pub is_unified_memory: bool,
    pub resident_model_weights_bytes: u64,
    pub file_backed_tensor_bytes: u64,
    pub gpu_weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub recurrent_state_bytes: u64,
    pub compute_workspace_bytes: u64,
    pub transient_p3_arena_bytes: u64,
    pub dma_staging_bytes: u64,
    pub pinned_host_bytes: u64,
    pub allocation_overhead_bytes: u64,
    pub os_user_reserve_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlacementPlan {
    pub mode: PlacementMode,
    #[serde(default)]
    pub memory_regime: MemoryRegime,
    pub architecture_class: String,
    pub profile: String,
    pub n_gpu_layers: i32,
    pub total_layers: usize,
    pub use_upstream_fit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_target_mib: Option<u32>,
    pub n_cpu_moe: Option<usize>,
    pub emit_cpu_moe_flag: bool,
    pub gpu_moe_layers: usize,
    pub total_moe_layers: usize,
    pub tensor_overrides: Vec<String>,
    pub kv_placement: KvPlacement,
    pub kv_offload: bool,
    pub recurrent_state_placement: RecurrentStatePlacement,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rs_gpu_opt: Option<bool>,
    pub mmproj_placement: MmprojPlacement,
    pub no_mmproj_offload: bool,
    #[serde(default)]
    pub mtp_placement: MtpPlacement,
    pub p3_enabled: bool,
    pub p3_buffers: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p3_chunk_mib: Option<u32>,
    pub use_libauto_policy: bool,
    pub embeddings_only: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_pooling: Option<String>,
    pub load_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lazy_mode: Option<String>,
    pub no_host: bool,
    pub vram_reserve_mib: f64,
    pub kv_cache_mib: f64,
    pub recurrent_state_mib: f64,
    pub base_vram_mib: f64,
    #[serde(default)]
    pub persistent_vram_mib: f64,
    #[serde(default)]
    pub transient_p3_vram_mib: f64,
    pub estimated_idle_vram_mib: f64,
    pub estimated_peak_prefill_vram_mib: f64,
    pub remaining_idle_vram_mib: f64,
    pub remaining_prefill_vram_mib: f64,
    pub host_weights_mib: f64,
    #[serde(default)]
    pub resource_budget: ResourceBudgetBreakdown,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct UniversalPlanRequest<'a> {
    pub free_vram_mib: f64,
    pub gpu_usable: bool,
    /// `"auto"`, `"gpu"`, `"cpu"`, `"cuda"`, `"rocm"`, or `"vulkan"`.
    pub device_mode: &'a str,
    pub backend_kind: GpuBackendKind,
    pub is_unified_memory: bool,
    pub pcie_max_bw_gbs: Option<f64>,
    pub explicit_n_gpu_layers: Option<i32>,
    pub free_ram_mib: Option<f64>,
    pub num_ctx: u32,
    pub n_seq_max: u32,
    pub kv_cache_type: &'a str,
    pub profile: &'a str,
    pub vram_reserve_mib: Option<f64>,
    pub explicit_ram_reserve_mib: Option<f64>,
    pub kv_offload: Option<bool>,
    pub has_ref_extensions: bool,
    pub prefer_p3_prefill: bool,
    pub mmproj_size_mib: f64,
    pub vision_enabled: bool,
    pub explicit_no_mmproj_offload: Option<bool>,
    pub extra_vram_mib: f64,
    pub explicit_p3_buffers: Option<u8>,
    pub explicit_load_mode: Option<&'a str>,
    pub explicit_lazy_mode: Option<&'a str>,
    pub explicit_no_host: Option<bool>,
    pub mtp_requested: bool,
    pub cpu_supports_repack: Option<bool>,
    pub is_neon_only: Option<bool>,
    /// Measurement-gated flag: Dense `CPU_REPACK` stays OFF in Safe mode until A/B/A GO.
    pub allow_dense_repack_in_safe: bool,
    /// Optional total host/cgroup RAM (MiB) for proportional OS reserve calculation.
    pub total_ram_mib: Option<f64>,
    /// Optional live Linux memory PSI stall percentages (`some avg10`, `full avg10`).
    pub ram_psi_some_avg10: Option<f64>,
    pub ram_psi_full_avg10: Option<f64>,
}

impl<'a> Default for UniversalPlanRequest<'a> {
    fn default() -> Self {
        Self {
            free_vram_mib: 0.0,
            gpu_usable: false,
            device_mode: "auto",
            backend_kind: GpuBackendKind::Cuda,
            is_unified_memory: false,
            pcie_max_bw_gbs: None,
            explicit_n_gpu_layers: None,
            free_ram_mib: None,
            num_ctx: 32_768,
            n_seq_max: 1,
            kv_cache_type: "f16",
            profile: "balanced",
            vram_reserve_mib: None,
            explicit_ram_reserve_mib: None,
            kv_offload: None,
            has_ref_extensions: false,
            prefer_p3_prefill: true,
            mmproj_size_mib: 0.0,
            vision_enabled: true,
            explicit_no_mmproj_offload: None,
            extra_vram_mib: 0.0,
            explicit_p3_buffers: None,
            explicit_load_mode: None,
            explicit_lazy_mode: None,
            explicit_no_host: None,
            mtp_requested: false,
            cpu_supports_repack: None,
            is_neon_only: None,
            allow_dense_repack_in_safe: false,
            total_ram_mib: None,
            ram_psi_some_avg10: None,
            ram_psi_full_avg10: None,
        }
    }
}

pub fn kv_bytes_per_elem(kv_cache_type: &str) -> f64 {
    match kv_cache_type {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "q8_0" => 1.0625,
        "q5_0" => 0.6875,
        "q5_1" => 0.75,
        "q4_0" | "iq4_nl" => 0.5625,
        "q4_1" => 0.625,
        _ => 1.0625,
    }
}

pub(crate) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub(crate) fn cuda_runtime_and_compute_mib(num_ctx: u32, is_moe: bool, is_looped: bool) -> f64 {
    let base = if is_moe { 250.0 } else { 200.0 };
    let compute = if is_moe {
        275.0 + (num_ctx.saturating_sub(32_768) as f64) * (40.0 / 32_768.0)
    } else {
        160.0 + (num_ctx.saturating_sub(8_192) as f64) * (24.0 / 32_768.0)
    };
    let loop_extra = if is_looped { 350.0 } else { 0.0 };
    base + compute + loop_extra
}

pub(crate) fn resolve_reserve_mib(req: &UniversalPlanRequest<'_>) -> f64 {
    req.vram_reserve_mib.unwrap_or(if req.profile == "coexist" {
        COEXIST_VRAM_RESERVE_MIB
    } else {
        DEFAULT_VRAM_RESERVE_MIB
    })
}

pub(crate) fn resolve_simd(req: &UniversalPlanRequest<'_>) -> (bool, bool) {
    match (req.cpu_supports_repack, req.is_neon_only) {
        (Some(s), Some(n)) => (s, n),
        (s_opt, n_opt) => {
            let isa = detect_cpu_isa();
            (
                s_opt.unwrap_or_else(|| isa.supports_cpu_repack()),
                n_opt.unwrap_or_else(|| isa.is_neon_only()),
            )
        }
    }
}

pub(crate) fn resolve_avail_ram(req: &UniversalPlanRequest<'_>) -> Option<f64> {
    req.free_ram_mib.or_else(read_available_ram_mib)
}

/// Decide `--lazy-mode` (`on|auto|off`) for models carrying large PLE/N-gram tables (e.g. Qwen4).
pub(crate) fn resolve_lazy_mode(
    layout: Option<&GgufLayout>,
    avail_ram_mib: Option<f64>,
    host_weights_mib: f64,
    explicit: Option<&str>,
) -> Option<String> {
    if let Some(ex) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(ex.to_ascii_lowercase());
    }
    let ple_mib = layout.map(|l| l.ple_mib).unwrap_or(0.0);
    if ple_mib <= 0.0 {
        return None;
    }
    // If PLE is huge (>2 GiB, e.g. Qwen4 14-21 GiB N-gram table) and RAM cannot hold both
    // resident host weights and full PLE plus 6 GiB OS headroom, force `--lazy-mode on`.
    let needs_lazy_on = ple_mib >= 2048.0
        && avail_ram_mib
            .map(|ram| ram < host_weights_mib + ple_mib + CPU_REPACK_MIN_FREE_RAM_MIB)
            .unwrap_or(true);
    Some(if needs_lazy_on { "on" } else { "auto" }.into())
}

/// Scale P3 streaming H2D chunk size (MiB) conservatively with PCIe link ceiling.
pub(crate) fn resolve_p3_chunk_mib(pcie_max_bw_gbs: Option<f64>) -> Option<u32> {
    let bw = pcie_max_bw_gbs?;
    if bw <= 0.0 {
        return None;
    }
    if bw >= 25.0 {
        Some(16)
    } else if bw >= 6.0 {
        Some(8)
    } else {
        Some(4)
    }
}

/// Dynamic OS safety reserve scaling proportionally with host/cgroup RAM (6% clamped [256, 2048] MiB),
/// matching native `ZwaanHostMemorySnapshot::dynamic_os_reserve_bytes()` identically.
pub fn dynamic_os_ram_reserve_mib(total_ram_mib: Option<f64>, resident_mib: f64) -> f64 {
    if let Some(total) = total_ram_mib.filter(|&t| t > 0.0) {
        return (total * 0.06).clamp(256.0, 2048.0);
    }
    if resident_mib >= 2048.0 {
        HOST_RAM_ADMISSION_MARGIN_MIB
    } else {
        256.0
    }
}

/// Populate the authoritative 11-bucket `ResourceBudgetBreakdown` for a computed `PlacementPlan`.
pub fn build_resource_budget(
    plan: &PlacementPlan,
    layout: Option<&GgufLayout>,
    req: &UniversalPlanRequest<'_>,
) -> ResourceBudgetBreakdown {
    let mib_to_bytes = |mib: f64| -> u64 { (mib.max(0.0) * 1_048_576.0).round() as u64 };
    let is_uma = plan.memory_regime == MemoryRegime::R4UnifiedUma || req.is_unified_memory;
    let is_file_mapped = plan.load_mode.as_deref() == Some("mmap") && !is_uma;
    let ple_mib = layout.map(|l| l.ple_mib).unwrap_or(0.0);

    let (resident_host_mib, file_backed_mib) = if is_file_mapped {
        (0.0, plan.host_weights_mib + ple_mib)
    } else {
        (plan.host_weights_mib, ple_mib)
    };
    let kv_bytes = mib_to_bytes(plan.kv_cache_mib);
    let rec_bytes = mib_to_bytes(plan.recurrent_state_mib);
    let transient_p3_bytes = mib_to_bytes(plan.transient_p3_vram_mib);
    let gpu_weights_mib = (plan.persistent_vram_mib - plan.kv_cache_mib - plan.recurrent_state_mib)
        .max(plan.base_vram_mib)
        .max(0.0);
    let compute_mib = if plan.mode == PlacementMode::CpuOnly {
        128.0
    } else {
        cuda_runtime_and_compute_mib(
            req.num_ctx,
            plan.total_moe_layers > 0,
            layout.is_some_and(|l| l.loop_count > 1),
        )
    };
    let dma_staging_mib = if plan.p3_enabled && !is_file_mapped {
        16.0
    } else {
        0.0
    };
    let pinned_host_mib = if is_uma {
        0.0
    } else if plan.p3_enabled && plan.p3_buffers >= 2 {
        32.0
    } else {
        0.0
    };
    let alloc_overhead_mib = (plan.estimated_idle_vram_mib
        - gpu_weights_mib
        - plan.kv_cache_mib
        - plan.recurrent_state_mib)
        .max(if plan.mode == PlacementMode::CpuOnly {
            64.0
        } else {
            128.0
        });
    let os_reserve_mib = if is_uma {
        dynamic_os_ram_reserve_mib(req.total_ram_mib, resident_host_mib + gpu_weights_mib)
    } else {
        plan.vram_reserve_mib
            + dynamic_os_ram_reserve_mib(req.total_ram_mib, resident_host_mib + file_backed_mib)
    };

    ResourceBudgetBreakdown {
        is_unified_memory: is_uma,
        resident_model_weights_bytes: mib_to_bytes(resident_host_mib),
        file_backed_tensor_bytes: mib_to_bytes(file_backed_mib),
        gpu_weights_bytes: mib_to_bytes(gpu_weights_mib),
        kv_cache_bytes: kv_bytes,
        recurrent_state_bytes: rec_bytes,
        compute_workspace_bytes: mib_to_bytes(compute_mib),
        transient_p3_arena_bytes: transient_p3_bytes,
        dma_staging_bytes: mib_to_bytes(dma_staging_mib),
        pinned_host_bytes: mib_to_bytes(pinned_host_mib),
        allocation_overhead_bytes: mib_to_bytes(alloc_overhead_mib),
        os_user_reserve_bytes: mib_to_bytes(os_reserve_mib),
    }
}

/// Estimate minimum host RAM required for `host_weights_mib` + host-resident KV + runtime overhead + OS margin.
pub fn estimate_required_host_ram_mib(
    host_weights_mib: f64,
    host_kv_mib: f64,
    uma_vram_mib: f64,
) -> f64 {
    estimate_required_host_ram_mib_with_total(host_weights_mib, host_kv_mib, uma_vram_mib, None)
}

pub fn estimate_required_host_ram_mib_with_total(
    host_weights_mib: f64,
    host_kv_mib: f64,
    uma_vram_mib: f64,
    total_ram_mib: Option<f64>,
) -> f64 {
    let resident_mib = host_weights_mib.max(0.0) + host_kv_mib.max(0.0) + uma_vram_mib.max(0.0);
    let runtime_overhead = (256.0 + 0.15 * resident_mib).min(RUNTIME_RAM_OVERHEAD_MAX_MIB);
    let margin = dynamic_os_ram_reserve_mib(total_ram_mib, resident_mib);
    round1(resident_mib + runtime_overhead + margin)
}

/// Hard Host RAM admission check calibrated to T4 12 GiB / Swap=0 physical OOM boundaries.
pub fn validate_host_ram_admission(
    avail_ram_mib: f64,
    host_weights_mib: f64,
    host_kv_mib: f64,
    uma_vram_mib: f64,
) -> Result<()> {
    validate_host_ram_admission_with_total(
        avail_ram_mib,
        host_weights_mib,
        host_kv_mib,
        uma_vram_mib,
        None,
    )
}

pub fn validate_host_ram_admission_with_total(
    avail_ram_mib: f64,
    host_weights_mib: f64,
    host_kv_mib: f64,
    uma_vram_mib: f64,
    total_ram_mib: Option<f64>,
) -> Result<()> {
    if avail_ram_mib <= 0.0 || (host_weights_mib <= 0.0 && uma_vram_mib <= 0.0) {
        return Ok(());
    }
    let required = estimate_required_host_ram_mib_with_total(
        host_weights_mib,
        host_kv_mib,
        uma_vram_mib,
        total_ram_mib,
    );
    if required > avail_ram_mib {
        return Err(ZwaanError::MemoryBudget(format!(
            "Memory admission rejected (Host RAM OOM guard): need ~{required:.1} MiB host RAM \
             (weights={host_weights_mib:.1} MiB, host_kv={host_kv_mib:.1} MiB, uma_gpu={uma_vram_mib:.1} MiB + runtime/OS margin), \
             but only {avail_ram_mib:.1} MiB available. Reduce --n-cpu-moe / context length, enable --lazy-mode on, or use a smaller quant."
        )));
    }
    Ok(())
}

fn host_ram_components_for_plan(plan: &PlacementPlan) -> (f64, f64, f64) {
    let host_kv_mib = if !plan.kv_offload || plan.mode == PlacementMode::CpuOnly {
        plan.kv_cache_mib
    } else {
        0.0
    };
    let uma_vram_mib = if plan.memory_regime == MemoryRegime::R4UnifiedUma {
        plan.estimated_peak_prefill_vram_mib
    } else {
        0.0
    };
    let is_file_backed_mmap = plan.load_mode.as_deref() == Some("mmap")
        && plan.memory_regime != MemoryRegime::R4UnifiedUma
        && plan.host_weights_mib > 0.0;
    let effective_weights_mib = if is_file_backed_mmap {
        plan.host_weights_mib * DEFAULT_FILE_RESIDENCY_FRAC
    } else {
        plan.host_weights_mib
    };
    let p3_pinned_mib = if plan.p3_enabled && plan.p3_buffers >= 2 {
        32.0
    } else {
        0.0
    };
    (
        effective_weights_mib,
        host_kv_mib + p3_pinned_mib,
        uma_vram_mib,
    )
}

/// Compute effective required host RAM (MiB) for a `PlacementPlan`, matching
/// `validate_memory_admission` identically.
pub(crate) fn required_host_ram_for_plan_mib(
    plan: &PlacementPlan,
    total_ram_mib: Option<f64>,
) -> f64 {
    let (eff_weights, non_reclaimable, uma_vram) = host_ram_components_for_plan(plan);
    if eff_weights <= 0.0 && uma_vram <= 0.0 {
        return 0.0;
    }
    estimate_required_host_ram_mib_with_total(eff_weights, non_reclaimable, uma_vram, total_ram_mib)
}

pub(crate) fn validate_explicit_ram_reserve(
    avail_ram_mib: Option<f64>,
    total_ram_mib: Option<f64>,
    resident_mib: f64,
    explicit_ram_reserve_mib: Option<f64>,
) -> Result<()> {
    let Some(res_mib) = explicit_ram_reserve_mib else {
        return Ok(());
    };
    if !res_mib.is_finite() || res_mib < 0.0 {
        return Err(ZwaanError::MemoryBudget(format!(
            "Memory admission rejected (Host RAM reserve guard): explicit ram_reserve ({res_mib}) must be a non-negative finite number."
        )));
    }
    if res_mib == 0.0 {
        return Ok(());
    }
    let Some(avail_ram) = avail_ram_mib.filter(|v| v.is_finite() && *v > 0.0) else {
        return Err(ZwaanError::MemoryBudget(format!(
            "Memory admission rejected (Host RAM reserve guard): explicit ram_reserve ({res_mib:.1} MiB) cannot be verified without available host RAM telemetry."
        )));
    };
    let res_clean = resident_mib.max(0.0);
    let overhead = if res_clean > 0.0 {
        (256.0 + 0.15 * res_clean).min(RUNTIME_RAM_OVERHEAD_MAX_MIB)
    } else {
        0.0
    };
    let margin = dynamic_os_ram_reserve_mib(total_ram_mib, res_clean).max(res_mib);
    let required = round1(res_clean + overhead + margin);
    if required > avail_ram {
        return Err(ZwaanError::MemoryBudget(format!(
            "Memory admission rejected (Host RAM reserve guard): need ~{required:.1} MiB host RAM (resident={res_clean:.1} MiB, overhead={overhead:.1} MiB, reserve={margin:.1} MiB), but only {avail_ram:.1} MiB available. Reduce ram_reserve, context length, or model size."
        )));
    }
    Ok(())
}

/// Joint Host RAM + VRAM hard admission guard executed on every placement plan.
pub fn validate_memory_admission(
    plan: &PlacementPlan,
    req: &UniversalPlanRequest<'_>,
) -> Result<()> {
    let (eff_weights, non_reclaimable, uma_vram) = host_ram_components_for_plan(plan);
    let resident_mib = eff_weights.max(0.0) + non_reclaimable.max(0.0) + uma_vram.max(0.0);
    validate_explicit_ram_reserve(
        req.free_ram_mib,
        req.total_ram_mib,
        resident_mib,
        req.explicit_ram_reserve_mib,
    )?;
    let explicit_gpu = matches!(
        req.device_mode.to_ascii_lowercase().as_str(),
        "gpu" | "cuda" | "rocm" | "vulkan" | "metal"
    );
    if plan.use_upstream_fit {
        if explicit_gpu
            && req.gpu_usable
            && req.explicit_n_gpu_layers != Some(0)
            && req
                .vram_reserve_mib
                .is_some_and(|r| r.is_finite() && r > 0.0 && r >= req.free_vram_mib)
        {
            return Err(ZwaanError::MemoryBudget(format!(
                "Memory admission rejected (VRAM reserve conflict): explicit device_mode={} cannot satisfy vram_reserve_mib={:.1} MiB on {:.1} MiB free VRAM.",
                req.device_mode,
                req.vram_reserve_mib.unwrap_or(0.0),
                req.free_vram_mib
            )));
        }
        return Ok(());
    }
    if explicit_gpu
        && req.gpu_usable
        && req.explicit_n_gpu_layers != Some(0)
        && plan.mode == PlacementMode::CpuOnly
        && req
            .vram_reserve_mib
            .is_some_and(|r| r.is_finite() && r > 0.0)
    {
        return Err(ZwaanError::MemoryBudget(format!(
            "Memory admission rejected (VRAM reserve conflict): explicit device_mode={} cannot satisfy vram_reserve_mib={:.1} MiB on {:.1} MiB free VRAM without falling back to CPU-only. Lower --vram-reserve-mib or use --device auto.",
            req.device_mode,
            req.vram_reserve_mib.unwrap_or(0.0),
            req.free_vram_mib
        )));
    }
    if req.gpu_usable
        && plan.mode != PlacementMode::CpuOnly
        && req.free_vram_mib > 0.0
        && plan.estimated_peak_prefill_vram_mib > req.free_vram_mib
    {
        return Err(ZwaanError::MemoryBudget(format!(
            "Memory admission rejected (VRAM OOM guard): estimated peak {:.1} MiB exceeds free VRAM {:.1} MiB \
             (mode={}, regime={}). Lower --num-ctx, use --kv-cache-type q4_0, disable --adaptive-mtp, or switch to --device cpu.",
            plan.estimated_peak_prefill_vram_mib,
            req.free_vram_mib,
            plan.mode.as_str(),
            plan.memory_regime.as_str()
        )));
    }
    // Enforce host RAM admission whenever available RAM is explicitly supplied (or on large host weight plans).
    if let Some(avail_ram) = req.free_ram_mib {
        validate_host_ram_admission_with_total(
            avail_ram,
            eff_weights,
            non_reclaimable,
            uma_vram,
            req.total_ram_mib,
        )?;
    }
    Ok(())
}

/// Top-level architecture-aware placement entrypoint.
pub fn plan_universal_placement(
    layout: Option<&GgufLayout>,
    req: &UniversalPlanRequest<'_>,
) -> Result<PlacementPlan> {
    if !VRAM_PROFILES.contains(&req.profile) {
        return Err(ZwaanError::InvalidConfig(format!(
            "vram_profile must be one of {}; got {:?}",
            VRAM_PROFILES.join(", "),
            req.profile
        )));
    }
    if let Some(b) = req.explicit_p3_buffers {
        if b != 1 && b != 2 {
            return Err(ZwaanError::InvalidConfig(format!(
                "explicit_p3_buffers must be 1 or 2; got {b}"
            )));
        }
    }

    let force_cpu = req.device_mode.eq_ignore_ascii_case("cpu")
        || !req.gpu_usable
        || req.free_vram_mib <= 0.0
        || req.explicit_n_gpu_layers == Some(0)
        || req.backend_kind == GpuBackendKind::CpuOnly;

    let mut plan = match layout {
        None => {
            if force_cpu {
                dense::plan_cpu_only(None, req)
            } else {
                dense::plan_unknown_upstream(None, req)
            }
        }
        Some(lay) => {
            let caps: &ModelCapabilities = &lay.capabilities;
            if caps.model_kind == ModelKind::Embedding {
                dense::plan_embedding(lay, req, force_cpu)
            } else if caps.detection_confidence == DetectionConfidence::UnknownUpstream
                || caps.model_kind == ModelKind::Unknown
            {
                if force_cpu {
                    dense::plan_cpu_only(Some(lay), req)
                } else {
                    dense::plan_unknown_upstream(Some(lay), req)
                }
            } else if force_cpu {
                dense::plan_cpu_only(Some(lay), req)
            } else if caps.has_routed_moe() || !lay.moe_layers_mib.is_empty() {
                moe::plan_hetero_moe(lay, req)
            } else {
                dense::plan_dense_or_hybrid(lay, req)
            }
        }
    };

    plan.resource_budget = build_resource_budget(&plan, layout, req);
    validate_memory_admission(&plan, req)?;
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_budget_separates_discrete_and_uma_and_scales_os_reserve() {
        assert!((dynamic_os_ram_reserve_mib(Some(32_768.0), 16_000.0) - 1966.08).abs() < 0.1);
        assert!((dynamic_os_ram_reserve_mib(Some(4_096.0), 2_000.0) - 256.0).abs() < 0.01);
        assert!((dynamic_os_ram_reserve_mib(Some(131_072.0), 64_000.0) - 2048.0).abs() < 0.01);

        let req_disc = UniversalPlanRequest {
            free_vram_mib: 3_600.0,
            gpu_usable: true,
            device_mode: "auto",
            backend_kind: GpuBackendKind::Cuda,
            is_unified_memory: false,
            free_ram_mib: Some(24_000.0),
            total_ram_mib: Some(32_768.0),
            num_ctx: 16_384,
            ..Default::default()
        };
        let mut plan = dense::plan_cpu_only(None, &req_disc);
        plan.mode = PlacementMode::HeteroMoe;
        plan.memory_regime = MemoryRegime::R1ConstrainedDiscrete;
        plan.load_mode = Some("mmap".into());
        plan.host_weights_mib = 12_000.0;
        plan.persistent_vram_mib = 2_400.0;
        plan.kv_cache_mib = 400.0;
        plan.transient_p3_vram_mib = 450.0;
        plan.p3_enabled = true;
        plan.p3_buffers = 2;
        plan.vram_reserve_mib = 512.0;

        let b_disc = build_resource_budget(&plan, None, &req_disc);
        assert!(!b_disc.is_unified_memory);
        assert_eq!(b_disc.resident_model_weights_bytes, 0);
        assert!(b_disc.file_backed_tensor_bytes >= (11_999u64 << 20));
        assert_eq!(b_disc.pinned_host_bytes, 32u64 << 20);
        assert!(b_disc.transient_p3_arena_bytes >= (449u64 << 20));

        let req_uma = UniversalPlanRequest {
            is_unified_memory: true,
            ..req_disc
        };
        plan.memory_regime = MemoryRegime::R4UnifiedUma;
        let b_uma = build_resource_budget(&plan, None, &req_uma);
        assert!(b_uma.is_unified_memory);
        assert_eq!(b_uma.pinned_host_bytes, 0);
    }

    #[test]
    fn impossible_ram_reserve_fails_closed_even_on_cpu_and_upstream_fit() {
        let req_cpu = UniversalPlanRequest {
            device_mode: "cpu",
            gpu_usable: false,
            free_ram_mib: Some(24_000.0),
            total_ram_mib: Some(32_768.0),
            explicit_ram_reserve_mib: Some(99_999.0 * 1024.0),
            ..Default::default()
        };
        let err = plan_universal_placement(None, &req_cpu).unwrap_err();
        assert!(
            matches!(err, ZwaanError::MemoryBudget(_)),
            "impossible ram_reserve on CPU-only must fail closed, got {err:?}"
        );

        let req_upstream = UniversalPlanRequest {
            device_mode: "cuda",
            backend_kind: GpuBackendKind::Cuda,
            gpu_usable: true,
            free_vram_mib: 8_192.0,
            free_ram_mib: Some(24_000.0),
            total_ram_mib: Some(32_768.0),
            explicit_ram_reserve_mib: Some(99_999.0 * 1024.0),
            ..Default::default()
        };
        let err_up = plan_universal_placement(None, &req_upstream).unwrap_err();
        assert!(
            matches!(err_up, ZwaanError::MemoryBudget(_)),
            "impossible ram_reserve must fail closed even on upstream fit, got {err_up:?}"
        );

        let req_no_ram_tel = UniversalPlanRequest {
            device_mode: "cpu",
            free_ram_mib: None,
            explicit_ram_reserve_mib: Some(1024.0),
            ..Default::default()
        };
        assert!(matches!(
            plan_universal_placement(None, &req_no_ram_tel),
            Err(ZwaanError::MemoryBudget(_))
        ));

        let req_valid = UniversalPlanRequest {
            device_mode: "cpu",
            free_ram_mib: Some(24_000.0),
            total_ram_mib: Some(32_768.0),
            explicit_ram_reserve_mib: Some(4_096.0),
            ..Default::default()
        };
        assert!(plan_universal_placement(None, &req_valid).is_ok());
    }

    #[test]
    fn explicit_gpu_vram_reserve_conflict_fails_closed_while_auto_falls_back_to_cpu() {
        let mut plan = dense::plan_cpu_only(None, &UniversalPlanRequest::default());
        plan.host_weights_mib = 512.0;

        let req_cuda = UniversalPlanRequest {
            device_mode: "cuda",
            backend_kind: GpuBackendKind::Cuda,
            gpu_usable: true,
            free_vram_mib: 3_754.0,
            free_ram_mib: Some(24_000.0),
            vram_reserve_mib: Some(999_999.0),
            ..Default::default()
        };
        let err = validate_memory_admission(&plan, &req_cuda).unwrap_err();
        assert!(
            matches!(err, ZwaanError::MemoryBudget(_))
                && err.to_string().contains("VRAM reserve conflict"),
            "explicit device_mode=cuda forced to CPU by vram_reserve_mib must fail closed, got {err:?}"
        );

        let req_auto = UniversalPlanRequest {
            device_mode: "auto",
            ..req_cuda
        };
        assert!(
            validate_memory_admission(&plan, &req_auto).is_ok(),
            "device_mode=auto may validly fall back to CPU when host RAM fits"
        );

        let req_auto_bad_ram = UniversalPlanRequest {
            explicit_ram_reserve_mib: Some(99_999.0 * 1024.0),
            ..req_auto
        };
        assert!(matches!(
            validate_memory_admission(&plan, &req_auto_bad_ram),
            Err(ZwaanError::MemoryBudget(_))
        ));
    }

    #[test]
    fn non_finite_or_negative_ram_reserve_and_upstream_vram_conflict_fail_closed() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let err = validate_explicit_ram_reserve(Some(16_384.0), Some(32_768.0), 0.0, Some(bad))
                .expect_err("invalid explicit_ram_reserve_mib must fail closed");
            assert!(
                matches!(err, ZwaanError::MemoryBudget(_)),
                "bad={bad} err={err:?}"
            );
        }
        assert!(
            validate_explicit_ram_reserve(Some(16_384.0), Some(32_768.0), 0.0, Some(0.0)).is_ok()
        );

        let req_up_vram = UniversalPlanRequest {
            device_mode: "cuda",
            backend_kind: GpuBackendKind::Cuda,
            gpu_usable: true,
            free_vram_mib: 4_096.0,
            free_ram_mib: Some(24_000.0),
            vram_reserve_mib: Some(4_096.0),
            ..Default::default()
        };
        let err = plan_universal_placement(None, &req_up_vram)
            .expect_err("explicit cuda + reserve >= free VRAM on upstream fit must fail closed");
        assert!(
            matches!(err, ZwaanError::MemoryBudget(_))
                && err.to_string().contains("VRAM reserve conflict"),
            "err={err:?}"
        );
    }
}
