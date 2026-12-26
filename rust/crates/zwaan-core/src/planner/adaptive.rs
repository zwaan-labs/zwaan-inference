//! Z5 Hardware-Adaptive Execution Planner (D1-D5 / #29).
//!
//! Derives conservative resource models using checked arithmetic strictly from GGUF metadata
//! and discovered hardware capabilities (zero hardcoded device indices or model names).
//! Evaluates supported execution candidates with a transparent analytical cost model calibrated
//! against measured DDR/PCIe bandwidth, rejects unsafe or unsupported options explicitly,
//! and never silently truncates context, lowers quantization, or switches backends.

use serde::{Deserialize, Serialize};

use crate::error::{Result, ZwaanError};
use crate::gguf::GgufLayout;
use crate::hw_discovery::{DdrBandwidthCurve, GpuBackendKind, GpuProfile, HardwareProfile};

use super::adaptive_cost::{evaluate_adaptive_grid, validate_request_kv};
use super::candidates::{
    resolve_candidate_grid, CandidatePolicyInput, DenseMemoryGeometry, PlanExplainability,
};
use super::{kv_bytes_per_elem, DEFAULT_VRAM_RESERVE_MIB};
use crate::config::AUTO_NUM_CTX;

pub(super) const BYTES_PER_MIB: f64 = 1_048_576.0;
pub(super) const FALLBACK_DDR_GBS: f64 = 24.0;
pub(super) const FALLBACK_PCIE_PINNED_GBS: f64 = 3.0;
pub(super) const FALLBACK_PCIE_PAGEABLE_FACTOR: f64 = 0.55;
pub(super) const FALLBACK_VRAM_BW_DISCRETE_GBS: f64 = 192.0;
pub(super) const FALLBACK_VRAM_BW_UMA_GBS: f64 = 100.0;
pub(super) const FALLBACK_SSD_SEQ_GBS: f64 = 0.50;
const FALLBACK_ROTATIONAL_SEQ_GBS: f64 = 0.14;
pub(super) const DEFAULT_LAYER_SYNC_US: f64 = 120.0;
pub(super) const DEFAULT_GPU_DECODE_LAUNCH_US: f64 = 45.0;
pub(super) const DEFAULT_CPU_DISPATCH_US: f64 = 80.0;
const DEFAULT_PREFILL_CHUNK_TOKENS: u32 = 256;
pub(super) const DEFAULT_RING_SLOTS: u8 = 2;
pub(super) const DEFAULT_GPU_RUNTIME_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;
pub(super) const DEFAULT_CPU_RUNTIME_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;
// Measured Z5/Z5.2 effective ggml_mul_mat_id DDR utilization (~18.2 GB/s vs 36.7 GB/s peak on Gemma-4-26B).
pub(super) const DEFAULT_MOE_DDR_EFFICIENCY: f64 = 0.50;
// Measured Z6.5 PLE storage/cache constants (scratch/z6-profiles/profile_report.md Sections 4-5).
pub(super) const DEFAULT_PLE_ROW_CACHE_MIN_BYTES: u64 = 64 * 1024 * 1024;
pub(super) const DEFAULT_PLE_ROW_CACHE_MAX_BYTES: u64 = 512 * 1024 * 1024;
pub(super) const DEFAULT_PLE_COLD_BATCH_16_MS: f64 = 1.50;
pub(super) const EXPERIMENTAL_KV_TYPES: &[&str] = &["q4_0", "iq4_nl"];
pub(super) const SUPPORTED_NATIVE_KV_TYPES: &[&str] = &["f16", "q8_0", "f32", "q4_0"];

pub(super) fn mib_to_bytes_checked(mib: f64) -> Result<u64> {
    if !mib.is_finite() || mib < 0.0 {
        return Err(ZwaanError::MemoryBudget(format!(
            "invalid negative or non-finite MiB estimate: {mib}"
        )));
    }
    let bytes = (mib * BYTES_PER_MIB).ceil();
    if bytes > (u64::MAX as f64) {
        return Err(ZwaanError::MemoryBudget(format!(
            "byte estimate overflows u64: {mib} MiB"
        )));
    }
    Ok(bytes as u64)
}

pub(super) fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub(super) fn add_checked(a: u64, b: u64, label: &str) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| ZwaanError::MemoryBudget(format!("checked_add overflow in {label}")))
}

pub(super) fn mul_checked(a: u64, b: u64, label: &str) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| ZwaanError::MemoryBudget(format!("checked_mul overflow in {label}")))
}

/// Measured or estimated interconnect bandwidths feeding the analytical cost model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PcieBandwidthSample {
    pub h2d_pinned_gbs: f64,
    pub d2h_pinned_gbs: f64,
    pub h2d_pageable_gbs: f64,
    pub d2h_pageable_gbs: f64,
    pub measured: bool,
}

/// Selected GPU capability snapshot without hardcoded device indices.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdaptiveGpuCapability {
    pub index: usize,
    pub name: String,
    pub bus_id: String,
    pub backend: GpuBackendKind,
    pub is_unified_memory: bool,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub est_vram_bw_gbs: f64,
    pub pcie_h2d_pinned_gbs: f64,
    pub pcie_h2d_pageable_gbs: f64,
    pub pcie_bw_measured: bool,
}

/// D1: Hardware capability model consumed by the adaptive planner.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdaptiveHwSnapshot {
    pub os: String,
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub l3_kib: u64,
    pub isa_summary: String,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub swap_used_bytes: u64,
    pub psi_some_avg10: Option<f64>,
    pub psi_full_avg10: Option<f64>,
    pub ddr_peak_gbs: f64,
    pub ddr_optimal_threads: usize,
    pub ddr_bw_measured: bool,
    /// Optional empirical MoE DDR utilization override in `(0.05..=1.0]`.
    /// When `None`, `DEFAULT_MOE_DDR_EFFICIENCY` (0.50) is used as an empirical starting default.
    #[serde(default)]
    pub moe_ddr_efficiency: Option<f64>,
    pub storage_seq_read_gbs: f64,
    pub storage_is_rotational: Option<bool>,
    pub storage_bw_measured: bool,
    pub gpu: Option<AdaptiveGpuCapability>,
}

impl AdaptiveHwSnapshot {
    pub fn from_profile(
        hw: &HardwareProfile,
        ddr_curve: Option<&DdrBandwidthCurve>,
        pcie_sample: Option<&PcieBandwidthSample>,
        storage_seq_read_gbs: Option<f64>,
        storage_is_rotational: Option<bool>,
    ) -> Result<Self> {
        let gpu = hw
            .primary_gpu()
            .filter(|g| g.usable)
            .map(|g| build_gpu_cap(g, pcie_sample))
            .transpose()?;

        let (ddr_peak_gbs, ddr_optimal_threads, ddr_bw_measured) = match ddr_curve {
            Some(c) if c.peak_gbs > 0.0 => (c.peak_gbs, c.optimal_threads.max(1), true),
            _ => (
                FALLBACK_DDR_GBS,
                hw.cpu.recommended_decode_threads.max(1),
                false,
            ),
        };
        let (storage_gbs, storage_measured) = match storage_seq_read_gbs {
            Some(b) if b > 0.0 => (b, true),
            _ => (
                if storage_is_rotational == Some(true) {
                    FALLBACK_ROTATIONAL_SEQ_GBS
                } else {
                    FALLBACK_SSD_SEQ_GBS
                },
                false,
            ),
        };
        Ok(Self {
            os: hw.os.clone(),
            logical_cores: hw.cpu.logical_cores.max(1),
            physical_cores: hw.cpu.physical_cores.max(1),
            l3_kib: hw.cpu.caches.l3_kib,
            isa_summary: hw.cpu.isa.summary_tag(),
            ram_total_bytes: mib_to_bytes_checked(hw.system.ram_total_mib.max(0.0))?,
            ram_available_bytes: mib_to_bytes_checked(hw.system.ram_available_mib.max(0.0))?,
            swap_used_bytes: mib_to_bytes_checked(hw.system.swap_used_mib.max(0.0))?,
            psi_some_avg10: hw.system.psi_some_avg10,
            psi_full_avg10: hw.system.psi_full_avg10,
            ddr_peak_gbs: round2(ddr_peak_gbs),
            ddr_optimal_threads,
            ddr_bw_measured,
            moe_ddr_efficiency: None,
            storage_seq_read_gbs: round2(storage_gbs),
            storage_is_rotational,
            storage_bw_measured: storage_measured,
            gpu,
        })
    }

    pub fn memory_pressure_elevated(&self) -> bool {
        self.psi_some_avg10.is_some_and(|v| v >= 5.0)
            || self.psi_full_avg10.is_some_and(|v| v >= 1.0)
    }
}

fn build_gpu_cap(
    g: &GpuProfile,
    pcie_sample: Option<&PcieBandwidthSample>,
) -> Result<AdaptiveGpuCapability> {
    let (h2d_pin, h2d_page, measured) = match pcie_sample {
        Some(s) if s.h2d_pinned_gbs > 0.0 => {
            let page = if s.h2d_pageable_gbs > 0.0 {
                s.h2d_pageable_gbs
            } else {
                s.h2d_pinned_gbs * FALLBACK_PCIE_PAGEABLE_FACTOR
            };
            (s.h2d_pinned_gbs, page, s.measured)
        }
        _ => {
            let link_est = if g.pcie_current_speed_gts > 0.0 && g.pcie_current_width > 0 {
                // PCIe Gen3 uses 128b/130b; Gen1/2 uses 8b/10b; apply conservative 0.78 payload efficiency.
                let line_eff = if g.pcie_current_speed_gts >= 8.0 {
                    128.0 / 130.0
                } else {
                    0.80
                };
                ((g.pcie_current_speed_gts * f64::from(g.pcie_current_width)) / 8.0)
                    * line_eff
                    * 0.78
            } else if g.pcie_max_bw_gbs > 0.0 {
                g.pcie_max_bw_gbs
            } else {
                FALLBACK_PCIE_PINNED_GBS
            };
            (
                link_est.max(0.5),
                (link_est * FALLBACK_PCIE_PAGEABLE_FACTOR).max(0.3),
                false,
            )
        }
    };
    let est_vram_bw_gbs = if g.is_unified_memory {
        FALLBACK_VRAM_BW_UMA_GBS
    } else {
        FALLBACK_VRAM_BW_DISCRETE_GBS
    };
    Ok(AdaptiveGpuCapability {
        index: g.index,
        name: g.name.clone(),
        bus_id: g.bus_id.clone(),
        backend: g.backend,
        is_unified_memory: g.is_unified_memory,
        total_vram_bytes: mib_to_bytes_checked(g.total_vram_mib.max(0.0))?,
        free_vram_bytes: mib_to_bytes_checked(g.free_vram_mib.max(0.0))?,
        est_vram_bw_gbs,
        pcie_h2d_pinned_gbs: round2(h2d_pin),
        pcie_h2d_pageable_gbs: round2(h2d_page),
        pcie_bw_measured: measured,
    })
}

/// D2: Checked-arithmetic model resource profile derived purely from GGUF metadata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelResourceProfile {
    pub architecture: String,
    pub n_layers: usize,
    pub moe_layers: usize,
    pub n_experts: u64,
    pub n_experts_used: u64,
    pub is_moe: bool,
    pub is_hybrid_recurrent: bool,
    pub has_sparse_indexer: bool,
    pub non_moe_bytes: u64,
    pub gpu_non_moe_bytes: u64,
    pub moe_total_bytes: u64,
    pub max_moe_layer_bytes: u64,
    pub avg_single_expert_bytes: u64,
    pub active_moe_bytes_per_token: u64,
    pub ple_bytes: u64,
    pub kv_cache_bytes: u64,
    pub qsa_kpool_bytes: u64,
    pub recurrent_state_bytes: u64,
    /// GPU D2D transactional shadow backup bytes (E1 default ON doubles GPU recurrent state).
    pub recurrent_shadow_bytes: u64,
    /// Temporary extra host RAM peak when opt-in `ZWAAN_CPU_REPACK=1` materializes Q4_0/Q4_K experts.
    pub cpu_repack_temp_bytes: u64,
    pub gpu_scratch_bytes: u64,
    pub cpu_scratch_bytes: u64,
    pub total_model_bytes: u64,
    pub kv_type: String,
    pub n_ctx: u32,
    pub n_seq_max: u32,
    #[serde(default)]
    pub fixed_lm_head_bytes: u64,
    #[serde(default)]
    pub embd_host_bytes: u64,
    #[serde(default)]
    pub layer_bytes: Vec<u64>,
    #[serde(default)]
    pub embd_dim: u64,
}

pub fn build_model_resource_profile(
    layout: &GgufLayout,
    n_ctx: u32,
    n_seq_max: u32,
    kv_type: &str,
) -> Result<ModelResourceProfile> {
    let caps = &layout.capabilities;
    let seqs = n_seq_max.max(1);
    let bpe = kv_bytes_per_elem(kv_type);
    if bpe <= 0.0 {
        return Err(ZwaanError::InvalidConfig(format!(
            "unsupported kv_type {kv_type:?}"
        )));
    }
    let non_moe_bytes = mib_to_bytes_checked(layout.non_moe_mib.max(0.0))?;
    let gpu_non_moe_bytes = mib_to_bytes_checked(layout.gpu_non_moe_mib.max(0.0))?;
    let moe_total_bytes = mib_to_bytes_checked(layout.moe_total_mib.max(0.0))?;
    let ple_bytes = mib_to_bytes_checked(layout.ple_mib.max(0.0))?;

    let moe_layers = layout.moe_layers_mib.iter().filter(|&&m| m > 0.0).count();
    let is_moe = moe_layers > 0 && layout.expert_count > 0;
    let max_moe_layer_mib = layout.moe_layers_mib.iter().copied().fold(0.0f64, f64::max);
    let max_moe_layer_bytes = mib_to_bytes_checked(max_moe_layer_mib)?;
    let avg_single_expert_bytes = if is_moe {
        let denom = mul_checked(moe_layers as u64, layout.expert_count, "moe_layers*experts")?;
        moe_total_bytes.checked_div(denom).unwrap_or(0)
    } else {
        0
    };
    let active_moe_bytes_per_token = if is_moe {
        let per_layer = mul_checked(
            avg_single_expert_bytes,
            layout.expert_used_count.max(1),
            "active_expert_bytes_per_layer",
        )?;
        mul_checked(per_layer, moe_layers as u64, "active_moe_bytes_total")?
    } else {
        0
    };

    // Checked KV bytes: (n_ctx * kv_elems_per_token + swa_kv_elems_fixed) * n_seq_max * bpe
    let ctx_kv_elems = mul_checked(
        u64::from(n_ctx),
        layout.kv_elems_per_token,
        "n_ctx*kv_elems_per_token",
    )?;
    let total_kv_elems_seq = add_checked(
        ctx_kv_elems,
        layout.swa_kv_elems_fixed,
        "ctx_kv_elems+swa_kv_fixed",
    )?;
    let total_kv_elems = mul_checked(total_kv_elems_seq, u64::from(seqs), "kv_elems*n_seq_max")?;
    let kv_bytes_f64 = (total_kv_elems as f64) * bpe;
    if !kv_bytes_f64.is_finite() || kv_bytes_f64 > (u64::MAX as f64) {
        return Err(ZwaanError::MemoryBudget(
            "KV cache byte calculation overflows u64".into(),
        ));
    }
    let kv_cache_bytes = kv_bytes_f64.ceil() as u64;

    // Checked QSA sparse indexer kpool estimate (F16 rows for pooled KV entries).
    let qsa_kpool_bytes = if caps.attention.has_sparse_indexer {
        let idx_elems = mul_checked(
            u64::from(n_ctx),
            caps.attention.indexer_kv_elems_per_token,
            "n_ctx*indexer_kv_elems",
        )?;
        let idx_seq = mul_checked(idx_elems, u64::from(seqs), "indexer_kv*n_seq_max")?;
        mul_checked(idx_seq, 2, "indexer_kv_f16_bytes")?
    } else {
        0
    };

    let recurrent_state_bytes = mul_checked(
        caps.recurrent.state_bytes_per_seq,
        u64::from(seqs),
        "recurrent_state*n_seq_max",
    )?;
    let recurrent_shadow_bytes = recurrent_state_bytes;
    let cpu_repack_temp_bytes = if is_moe && (layout.moe_repack_bytes_ratio > 0.0) {
        ((moe_total_bytes as f64) * layout.moe_repack_bytes_ratio.clamp(0.0, 1.0)).ceil() as u64
    } else {
        0
    };
    let gpu_scratch_mib = if is_moe { 240.0 } else { 160.0 }
        + (n_ctx.saturating_sub(8_192) as f64) * (32.0 / 32_768.0);
    let gpu_scratch_bytes = mib_to_bytes_checked(gpu_scratch_mib)?;
    let cpu_scratch_bytes = mib_to_bytes_checked(if is_moe { 192.0 } else { 128.0 })?;

    let w_sum = add_checked(non_moe_bytes, moe_total_bytes, "non_moe+moe")?;
    let total_model_bytes = add_checked(w_sum, ple_bytes, "weights+ple")?;
    let geom = DenseMemoryGeometry::from_layout(layout);
    let fixed_lm_head_bytes = mib_to_bytes_checked(geom.lm_head_gpu_mib)?;
    let embd_host_bytes = mib_to_bytes_checked(geom.embd_host_mib)?;
    let layer_bytes = geom
        .layer_sizes_mib
        .iter()
        .map(|&m| mib_to_bytes_checked(m))
        .collect::<Result<Vec<_>>>()?;

    Ok(ModelResourceProfile {
        architecture: layout.architecture.clone(),
        n_layers: layout.block_count,
        moe_layers,
        n_experts: layout.expert_count,
        n_experts_used: layout.expert_used_count,
        is_moe,
        is_hybrid_recurrent: caps.has_recurrent(),
        has_sparse_indexer: caps.attention.has_sparse_indexer,
        non_moe_bytes,
        gpu_non_moe_bytes,
        moe_total_bytes,
        max_moe_layer_bytes,
        avg_single_expert_bytes,
        active_moe_bytes_per_token,
        ple_bytes,
        kv_cache_bytes,
        qsa_kpool_bytes,
        recurrent_state_bytes,
        recurrent_shadow_bytes,
        cpu_repack_temp_bytes,
        gpu_scratch_bytes,
        cpu_scratch_bytes,
        total_model_bytes,
        kv_type: kv_type.to_ascii_lowercase(),
        n_ctx,
        n_seq_max: seqs,
        fixed_lm_head_bytes,
        embd_host_bytes,
        layer_bytes,
        embd_dim: caps.structure.embd_dim,
    })
}

fn default_quality_mode() -> String {
    "exact".into()
}

fn default_flash_attn() -> String {
    "on".into()
}

/// Request inputs for the Z5 adaptive planner.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdaptivePlanRequest {
    pub n_ctx: u32,
    pub n_seq_max: u32,
    pub kv_type: String,
    pub kv_type_explicit: bool,
    pub prefill_chunk_tokens: u32,
    pub expected_expert_hit_rate: Option<f64>,
    pub vram_reserve_bytes: Option<u64>,
    pub target_decode_tok_s: Option<f64>,
    pub allow_experimental_kv: bool,
    pub cpu_only_requested: bool,
    pub native_engine: bool,
    #[serde(default)]
    pub auto_context: bool,
    #[serde(default)]
    pub auto_kv: bool,
    #[serde(default = "default_quality_mode")]
    pub quality_mode: String,
    #[serde(default = "default_flash_attn")]
    pub flash_attn: String,
    #[serde(default)]
    pub explicit_n_gpu_layers: Option<i32>,
    #[serde(default)]
    pub kv_offload: Option<bool>,
}

impl Default for AdaptivePlanRequest {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            n_seq_max: 1,
            kv_type: "f16".into(),
            kv_type_explicit: false,
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
            expected_expert_hit_rate: None,
            vram_reserve_bytes: None,
            target_decode_tok_s: Some(40.0),
            allow_experimental_kv: false,
            cpu_only_requested: false,
            native_engine: true,
            auto_context: false,
            auto_kv: false,
            quality_mode: default_quality_mode(),
            flash_attn: default_flash_attn(),
            explicit_n_gpu_layers: None,
            kv_offload: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImplementationStatus {
    ImplementedExecutable,
    ImplementedUnverified,
    EstimatedUnimplemented,
    Unsupported,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStrategy {
    CpuOnly,
    FullGpuResident,
    PartialGpuOffload,
    NativeMoeCpuExperts,
    NativeMoeStreamLayerMajor,
    NativeMoeHybridHotCache,
}

impl ExecutionStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExecutionStrategy::CpuOnly => "cpu_only",
            ExecutionStrategy::FullGpuResident => "full_gpu_resident",
            ExecutionStrategy::PartialGpuOffload => "partial_gpu_offload",
            ExecutionStrategy::NativeMoeCpuExperts => "native_moe_cpu_experts",
            ExecutionStrategy::NativeMoeStreamLayerMajor => "native_moe_stream_layer_major",
            ExecutionStrategy::NativeMoeHybridHotCache => "native_moe_hybrid_hot_cache",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BottleneckKind {
    VramBandwidthBound,
    DdrBandwidthBound,
    PcieTransferBound,
    StorageIoBound,
    SyncOverheadBound,
    ComputeBound,
    MemoryInfeasible,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CostEstimate {
    pub prefill_ms_per_tok: f64,
    pub prefill_tok_s: f64,
    pub decode_ms_per_tok: f64,
    pub decode_tok_s: f64,
    pub decode_non_expert_ms: f64,
    pub decode_expert_ms: f64,
    pub decode_transfer_ms: f64,
    pub decode_sync_ms: f64,
    pub decode_storage_ms: f64,
    pub dma_overlap_credit_ms: f64,
    pub est_expert_cache_hit_rate: f64,
    pub meets_target_decode_tok_s: Option<bool>,
    pub target_budget_ms_per_tok: Option<f64>,
    pub bottleneck: BottleneckKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidatePlanEvaluation {
    pub strategy: ExecutionStrategy,
    pub implementation_status: ImplementationStatus,
    pub feasible: bool,
    pub rejection_reasons: Vec<String>,
    pub n_gpu_layers: usize,
    pub kv_placement: String,
    pub kv_type: String,
    pub ring_slots: u8,
    pub pinned_host_bytes: u64,
    pub prefill_chunk_tokens: u32,
    pub max_concurrency: u32,
    pub est_vram_required_bytes: u64,
    pub est_ram_required_bytes: u64,
    pub hot_expert_cache_bytes: u64,
    #[serde(default)]
    pub ple_storage_backed: bool,
    #[serde(default)]
    pub ple_row_cache_bytes: u64,
    pub cost: CostEstimate,
    pub rationale: String,
}

/// D5: Explainable adaptive plan decision output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdaptivePlanReport {
    pub model: ModelResourceProfile,
    pub hardware: AdaptiveHwSnapshot,
    pub selected: Option<CandidatePlanEvaluation>,
    pub rejected: Vec<CandidatePlanEvaluation>,
    pub explain_summary: String,
    pub confidence: String,
    pub limitations: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explainability: Option<PlanExplainability>,
}

impl AdaptiveHwSnapshot {
    /// Apply validated measurements from a `zwaan.hw_probe.v1` report (`Z10B-03`), preserving
    /// analytical fallbacks whenever PCIe/DDR probing was skipped (UMA/D3cold) or exceeded IQR bounds.
    pub fn apply_live_probe(
        &mut self,
        probe: &crate::hw_discovery::probe_bridge::AdaptiveProbeReport,
        runtime_status: &str,
    ) {
        if let Some((ddr_gbs, threads)) = probe.reliable_ddr_peak_gbs() {
            self.ddr_peak_gbs = ddr_gbs;
            self.ddr_optimal_threads = threads;
            self.ddr_bw_measured = true;
        }
        if let Some(ref mut gpu) = self.gpu {
            if let Some((h2d_pin, _d2h_pin, h2d_pageable)) =
                probe.reliable_pcie_gbs(gpu.is_unified_memory, runtime_status)
            {
                gpu.pcie_h2d_pinned_gbs = h2d_pin;
                gpu.pcie_h2d_pageable_gbs = h2d_pageable;
                gpu.pcie_bw_measured = true;
            }
        }
    }
}

/// D1-D5 entrypoint: enumerate candidates, score analytically, explain rejections, and refuse unsafe fits.
pub fn plan_adaptive_execution(
    layout: &GgufLayout,
    hw: &AdaptiveHwSnapshot,
    req: &AdaptivePlanRequest,
) -> Result<AdaptivePlanReport> {
    validate_request_kv(req)?;
    let has_active_gpu = !req.cpu_only_requested && hw.gpu.is_some();
    let auto_kv = req.auto_kv || req.kv_type.trim().eq_ignore_ascii_case("auto");
    let auto_ctx = req.auto_context || req.n_ctx == AUTO_NUM_CTX;
    let grid = resolve_candidate_grid(
        layout,
        &CandidatePolicyInput {
            requested_ctx: req.n_ctx,
            auto_context: auto_ctx,
            requested_kv_policy: if auto_kv { "auto" } else { &req.kv_type },
            kv_explicit: req.kv_type_explicit,
            quality_mode: &req.quality_mode,
            flash_attn: &req.flash_attn,
            has_active_gpu,
            allow_experimental_kv: req.allow_experimental_kv,
            native_engine: req.native_engine,
            require_full_metadata_for_auto: auto_ctx || auto_kv,
        },
    )?;
    let vram_reserve = match req.vram_reserve_bytes {
        Some(v) => v,
        None => mib_to_bytes_checked(DEFAULT_VRAM_RESERVE_MIB)?,
    };
    let outcome = evaluate_adaptive_grid(layout, hw, req, &grid, vram_reserve)?;
    let (model, selected, rejected, explainability) = (
        outcome.model,
        outcome.selected,
        outcome.rejected,
        outcome.explainability,
    );

    let mut limitations = Vec::new();
    if !hw.ddr_bw_measured {
        limitations.push("DDR bandwidth uses fallback constant; run multi-threaded L3-exceeding DDR probe for calibration.".into());
    }
    if model.is_moe && hw.moe_ddr_efficiency.is_none() {
        limitations.push(format!(
            "MoE DDR utilization uses empirical default {:.2} (not a universal hardware constant; pass moe_ddr_efficiency to calibrate for this CPU/quant).",
            DEFAULT_MOE_DDR_EFFICIENCY
        ));
    }
    if hw.gpu.as_ref().is_some_and(|g| !g.pcie_bw_measured) {
        limitations.push("PCIe H2D bandwidth estimated from sysfs link capability; run pinned DMA probe for calibration.".into());
    }
    if !hw.storage_bw_measured {
        limitations
            .push("Storage sequential read bandwidth uses conservative class default.".into());
    }
    if model.is_moe && req.expected_expert_hit_rate.is_none() {
        limitations.push("Expert cache hit rate uses concave fraction heuristic until workload routing telemetry is provided.".into());
    }
    if model.ple_bytes > 0 {
        limitations.push("Storage-backed PLE latency uses Z6.5 SATA pread_mt8_sorted_dontneed baseline (1.50 ms / 16 cold rows, 69% LRU hit rate >= 32 MiB) scaled by storage bandwidth.".into());
    }

    let all_measured = hw.ddr_bw_measured
        && hw.storage_bw_measured
        && hw.gpu.as_ref().is_none_or(|g| g.pcie_bw_measured);
    if hw.gpu.is_some() {
        limitations.push(
            "GPU VRAM bandwidth uses class fallback constant rather than a live device memory probe."
                .into(),
        );
    }
    if model.is_moe && model.cpu_repack_temp_bytes > 0 {
        let peak_bytes = model
            .cpu_repack_temp_bytes
            .saturating_add(model.max_moe_layer_bytes);
        limitations.push(format!(
            "Opt-in ZWAAN_CPU_REPACK=1 allocates ~{:.1} MiB anon host RAM (~{:.1} MiB peak during load with per-tensor source mmap reclamation; not enabled by default).",
            model.cpu_repack_temp_bytes as f64 / BYTES_PER_MIB,
            peak_bytes as f64 / BYTES_PER_MIB
        ));
    }
    let confidence = if all_measured && hw.gpu.is_none() {
        "calibrated_analytical"
    } else if hw.ddr_bw_measured || hw.gpu.as_ref().is_some_and(|g| g.pcie_bw_measured) {
        "partially_calibrated_analytical"
    } else {
        "uncalibrated_analytical"
    }
    .to_string();

    let explain_summary = match &selected {
        Some(sel) => {
            let tgt_note = match (sel.cost.meets_target_decode_tok_s, sel.cost.target_budget_ms_per_tok) {
                (Some(true), Some(b)) => format!("; MEETS target budget <= {b:.2} ms/tok"),
                (Some(false), Some(b)) => format!("; EXCEEDS target budget {b:.2} ms/tok"),
                _ => String::new(),
            };
            format!(
                "Selected {} (est. decode {:.2} tok/s / {:.2} ms/tok, prefill {:.1} tok/s, bottleneck={:?}{tgt_note}). Rejected {} alternatives.",
                sel.strategy.as_str(),
                sel.cost.decode_tok_s,
                sel.cost.decode_ms_per_tok,
                sel.cost.prefill_tok_s,
                sel.cost.bottleneck,
                rejected.len()
            )
        }
        None => format!(
            "No safe execution plan exists within hardware memory limits (rejected {} candidates). Context ({}) and KV quant ({}) were NOT silently lowered.",
            rejected.len(),
            if auto_ctx { "auto".into() } else { req.n_ctx.to_string() },
            if auto_kv { "auto" } else { req.kv_type.as_str() }
        ),
    };

    Ok(AdaptivePlanReport {
        model,
        hardware: hw.clone(),
        selected,
        rejected,
        explain_summary,
        confidence,
        limitations,
        explainability,
    })
}

#[cfg(test)]
#[path = "adaptive_tests.rs"]
mod tests;
