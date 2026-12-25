//! Shared bounded multi-candidate placement planner (Issue #96).
//!
//! Single source of truth for:
//! - Dense/Hybrid per-layer vs fixed `lm_head` VRAM geometry (`DenseMemoryGeometry`),
//! - Policy-gated context & KV candidate generation (`resolve_candidate_grid`, `evaluate_q8_0_auto_gate`),
//! - Analytical split/transfer/sync cost scoring for `PartialGpu` cliffs,
//! - Deterministic multi-objective candidate ranking (context preservation + tier + lossless preference + speed + headroom),
//! - Backward-compatible `PlanExplainability` and `RejectedCandidateSummary` payloads.
//!
//! Zero hardcoded GPU/VRAM constants; zero decode hot-path overhead; strictly bounded (`<= 7` contexts x `<= 2` KV codecs).

use std::cmp::Reverse;

use serde::{Deserialize, Serialize};

use crate::capabilities::{ModelCapabilities, ModelKind};
use crate::config::{AUTO_NUM_CTX, LLAMA_KV_CACHE_TYPES, QUALITY_MODES};
use crate::error::{Result, ZwaanError};
use crate::gguf::GgufLayout;

use super::adaptive::{
    AdaptiveGpuCapability, AdaptiveHwSnapshot, ExecutionStrategy, EXPERIMENTAL_KV_TYPES,
    SUPPORTED_NATIVE_KV_TYPES,
};
use super::memory_config;

/// Maximum attention head dimension (K or V, full or SWA) allowed for automatic `q8_0` KV selection.
/// Wide head-dim models (e.g. `hd=512`) suffer dequantization/Flash-Attention fallback penalties under uniform `q8_0`.
pub const MAX_HEAD_DIM_FOR_AUTO_Q8_0: u64 = 256;
pub const PREFERRED_AUTO_CTX_FLOOR: u32 = 4096;
pub const SECONDARY_AUTO_CTX_FLOOR: u32 = 2048;
pub const PERFORMANCE_BASIS_ANALYTICAL: &str = "analytical_estimate_not_measured";
/// PCIe per-transfer H2D DMA launch/sync floor for small activation copies (ms).
pub(super) const PCIE_SMALL_XFER_LATENCY_MS: f64 = 0.035;

/// Shared dense/hybrid weight breakdown separating fixed `lm_head` from packable transformer layers.
#[derive(Debug, Clone)]
pub struct DenseMemoryGeometry {
    pub total_layers: usize,
    pub lm_head_gpu_mib: f64,
    pub all_layers_mib: f64,
    pub embd_host_mib: f64,
    pub layer_sizes_mib: Vec<f64>,
}

impl DenseMemoryGeometry {
    pub fn from_layout(layout: &GgufLayout) -> Self {
        let caps = &layout.capabilities;
        let total_layers = layout.block_count;
        let lm_head_gpu_mib = if caps.structure.has_output_weight {
            caps.lm_head_mib
        } else {
            caps.embd_mib
        }
        .max(0.0);
        let embd_host_mib = if caps.structure.has_output_weight {
            caps.embd_mib.max(0.0)
        } else {
            0.0
        };
        let all_layers_mib = if !caps.layers.is_empty() {
            caps.layers
                .iter()
                .map(|l| l.total_mib())
                .sum::<f64>()
                .max(0.0)
        } else {
            (layout.gpu_non_moe_mib - lm_head_gpu_mib).max(0.0)
        };
        let uniform = if total_layers > 0 {
            all_layers_mib / (total_layers as f64)
        } else {
            0.0
        };
        let layer_sizes_mib = (0..total_layers)
            .map(|il| {
                caps.layers
                    .get(il)
                    .map(|l| l.total_mib().max(0.0))
                    .unwrap_or(uniform)
            })
            .collect();
        Self {
            total_layers,
            lm_head_gpu_mib,
            all_layers_mib,
            embd_host_mib,
            layer_sizes_mib,
        }
    }

    pub fn from_totals(
        total_layers: usize,
        gpu_non_moe_mib: f64,
        lm_head_gpu_mib: f64,
        embd_host_mib: f64,
        layer_sizes_mib: &[f64],
    ) -> Self {
        let fixed_lm = lm_head_gpu_mib.max(0.0).min(gpu_non_moe_mib.max(0.0));
        let all_layers_mib = if !layer_sizes_mib.is_empty() {
            layer_sizes_mib.iter().copied().sum::<f64>().max(0.0)
        } else {
            (gpu_non_moe_mib - fixed_lm).max(0.0)
        };
        let uniform = if total_layers > 0 {
            all_layers_mib / (total_layers as f64)
        } else {
            0.0
        };
        let sizes = if layer_sizes_mib.len() == total_layers && total_layers > 0 {
            layer_sizes_mib.to_vec()
        } else {
            vec![uniform; total_layers]
        };
        Self {
            total_layers,
            lm_head_gpu_mib: fixed_lm,
            all_layers_mib,
            embd_host_mib: embd_host_mib.max(0.0),
            layer_sizes_mib: sizes,
        }
    }

    pub fn avg_layer_mib(&self) -> f64 {
        if self.total_layers > 0 {
            self.all_layers_mib / (self.total_layers as f64)
        } else {
            0.0
        }
    }

    /// Pack as many tail layers (`n_layers-1` down to `0`) as fit inside `avail_mib`.
    /// Returns `(n_gpu_layers, gpu_layers_mib, cpu_layers_mib)`.
    pub fn pack_tail_layers(&self, avail_mib: f64) -> (usize, f64, f64) {
        if self.total_layers == 0 || avail_mib <= 0.0 {
            return (0, 0.0, self.all_layers_mib);
        }
        let mut cnt = 0usize;
        let mut used = 0.0;
        for &l_mib in self.layer_sizes_mib.iter().rev() {
            if used + l_mib <= avail_mib {
                used += l_mib;
                cnt += 1;
            } else {
                break;
            }
        }
        (cnt, used, (self.all_layers_mib - used).max(0.0))
    }

    /// Exact weight split for an explicit tail layer count `n_gpu_layers`.
    /// Returns `(clamped_layers, gpu_layers_mib, cpu_layers_mib)`.
    pub fn split_tail_layers(&self, n_gpu_layers: usize) -> (usize, f64, f64) {
        let clamped = n_gpu_layers.min(self.total_layers);
        let gpu_mib: f64 = self.layer_sizes_mib[(self.total_layers - clamped)..]
            .iter()
            .copied()
            .sum();
        (clamped, gpu_mib, (self.all_layers_mib - gpu_mib).max(0.0))
    }
}

/// Summary of a rejected or explain-only alternative candidate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RejectedCandidateSummary {
    pub ctx: u32,
    pub kv_type: String,
    pub placement: String,
    pub n_gpu_layers: usize,
    pub total_layers: usize,
    pub policy_eligible: bool,
    pub estimated_vram_required_bytes: u64,
    pub estimated_ram_required_bytes: u64,
    pub estimated_decode_tok_s: f64,
    pub estimated_prefill_tok_s: f64,
    pub reasons: Vec<String>,
}

/// Backward-compatible explainability payload attached to `NativeExecutionPlan` and `AdaptivePlanReport`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlanExplainability {
    pub requested_ctx: String,
    pub selected_ctx: u32,
    pub requested_kv_policy: String,
    pub selected_kv_type: String,
    pub quality_mode: String,
    pub quality_policy_constraints: Vec<String>,
    /// Total `(ctx, kv)` pairs evaluated, including explain-only alternatives when `FullGpu` was not selected.
    pub evaluated_candidate_count: usize,
    pub selected_placement: String,
    pub full_gpu_feasible: bool,
    pub full_gpu_feasible_under_policy: bool,
    pub estimated_vram_required_bytes: u64,
    pub estimated_ram_required_bytes: u64,
    pub expected_vram_headroom_bytes: i64,
    pub expected_ram_headroom_bytes: i64,
    pub estimated_transfer_ms_per_tok: f64,
    pub estimated_decode_tok_s: f64,
    pub estimated_prefill_tok_s: f64,
    pub performance_basis: String,
    pub rejected_candidates: Vec<RejectedCandidateSummary>,
}

/// Policy inputs controlling bounded context/KV candidate generation.
#[derive(Debug, Clone)]
pub struct CandidatePolicyInput<'a> {
    pub requested_ctx: u32,
    pub auto_context: bool,
    pub requested_kv_policy: &'a str,
    pub kv_explicit: bool,
    pub quality_mode: &'a str,
    pub flash_attn: &'a str,
    pub has_active_gpu: bool,
    pub allow_experimental_kv: bool,
    pub native_engine: bool,
    pub require_full_metadata_for_auto: bool,
}

#[derive(Debug, Clone)]
pub struct CandidateGrid {
    pub auto_context: bool,
    pub auto_kv: bool,
    pub quality_mode: String,
    pub selectable_contexts: Vec<u32>,
    pub selectable_kvs: Vec<String>,
    pub explain_only_contexts: Vec<u32>,
    pub explain_only_kvs: Vec<String>,
    pub quality_policy_constraints: Vec<String>,
    pub policy_skipped_candidates: Vec<RejectedCandidateSummary>,
}

/// Strict gate for automatic `q8_0` KV selection (never permits `q4_0`).
pub fn evaluate_q8_0_auto_gate(
    caps: &ModelCapabilities,
    flash_attn: &str,
    has_active_gpu: bool,
) -> std::result::Result<(), String> {
    if !has_active_gpu {
        return Err("auto q8_0 KV excluded: no active GPU backend (CPU-only)".into());
    }
    if !caps.has_attention() {
        return Err("auto q8_0 KV excluded: model has no attention KV cache".into());
    }
    if flash_attn.eq_ignore_ascii_case("off") {
        return Err("auto q8_0 KV excluded: flash_attn is disabled".into());
    }
    let attn = &caps.attention;
    if attn.head_count_kv == 0 {
        return Err("auto q8_0 KV excluded: head_count_kv is unknown (0)".into());
    }
    let dims = [
        (attn.full_attn_layers > 0).then_some(("full", attn.head_dim_k, attn.head_dim_v)),
        (attn.swa_layers > 0).then_some(("swa", attn.head_dim_k_swa, attn.head_dim_v_swa)),
    ];
    let mut active_count = 0usize;
    let mut max_head_dim = 0u64;
    for (kind, k, v) in dims.into_iter().flatten() {
        active_count += 1;
        if k == 0 || v == 0 {
            return Err(format!(
                "auto q8_0 KV excluded: {kind} attention K/V head_dim unknown ({k}/{v})"
            ));
        }
        if k % 32 != 0 || v % 32 != 0 {
            return Err(format!(
                "auto q8_0 KV excluded: {kind} attention head_dim {k}/{v} is not a multiple of 32"
            ));
        }
        max_head_dim = max_head_dim.max(k).max(v);
    }
    if active_count == 0 {
        return Err("auto q8_0 KV excluded: no active attention head dimensions validated".into());
    }
    if max_head_dim > MAX_HEAD_DIM_FOR_AUTO_Q8_0 {
        return Err(format!(
            "auto q8_0 KV excluded: max head_dim={max_head_dim} exceeds {MAX_HEAD_DIM_FOR_AUTO_Q8_0} (wide head-dim dequant/FA guard)"
        ));
    }
    Ok(())
}

/// Validate an explicit KV codec strictly without silently replacing it.
pub fn validate_explicit_kv_codec(
    kv_raw: &str,
    native_engine: bool,
    kv_explicit: bool,
    allow_experimental_kv: bool,
) -> Result<String> {
    let kv = kv_raw.trim().to_ascii_lowercase();
    if !LLAMA_KV_CACHE_TYPES.contains(&kv.as_str()) {
        return Err(ZwaanError::InvalidConfig(format!(
            "unsupported KV cache type {kv:?}; allowed: {}",
            LLAMA_KV_CACHE_TYPES.join(", ")
        )));
    }
    if native_engine && !SUPPORTED_NATIVE_KV_TYPES.contains(&kv.as_str()) {
        return Err(ZwaanError::InvalidConfig(format!(
            "unsupported native KV cache type {kv:?}; supported: F16 (default), Q8_0, F32; experimental opt-in: Q4_0"
        )));
    }
    if EXPERIMENTAL_KV_TYPES.contains(&kv.as_str()) && (!kv_explicit || !allow_experimental_kv) {
        return Err(ZwaanError::InvalidConfig(format!(
            "experimental KV cache type {kv:?} requires explicit user opt-in (never implicit default)"
        )));
    }
    Ok(kv)
}

/// Build the bounded, policy-compliant `(ctx, kv)` candidate grid shared by native and adaptive planners.
pub fn resolve_candidate_grid(
    layout: &GgufLayout,
    policy: &CandidatePolicyInput<'_>,
) -> Result<CandidateGrid> {
    let qm = policy.quality_mode.trim().to_ascii_lowercase();
    if !QUALITY_MODES.contains(&qm.as_str()) {
        return Err(ZwaanError::InvalidConfig(format!(
            "quality_mode must be one of {}; got {:?}",
            QUALITY_MODES.join(", "),
            policy.quality_mode
        )));
    }
    let kv_policy = policy.requested_kv_policy.trim().to_ascii_lowercase();
    let auto_kv = kv_policy == "auto";
    let auto_ctx = policy.auto_context || policy.requested_ctx == AUTO_NUM_CTX;
    let caps = &layout.capabilities;

    let mut constraints = Vec::new();
    let mut skipped = Vec::new();

    if (auto_ctx || auto_kv) && policy.require_full_metadata_for_auto {
        let attn = &caps.attention;
        let dims = [
            (attn.full_attn_layers > 0).then_some((attn.head_dim_k, attn.head_dim_v)),
            (attn.swa_layers > 0).then_some((attn.head_dim_k_swa, attn.head_dim_v_swa)),
        ];
        if caps.model_kind != ModelKind::CausalLm
            || !caps.has_attention()
            || !caps.total_weight_mib.is_finite()
            || caps.total_weight_mib <= 0.0
            || attn.head_count_kv == 0
            || dims.iter().flatten().any(|&(k, v)| k == 0 || v == 0)
        {
            return Err(ZwaanError::InvalidConfig(
                "Auto Memory Config requires a supported GGUF causal model with validated attention and resident-weight metadata. Choose explicit context and KV settings for this model.".into(),
            ));
        }
    }

    let selectable_contexts = if auto_ctx {
        let trained = caps.structure.context_length_train;
        if trained == 0 {
            return Err(ZwaanError::InvalidConfig(
                "Auto Memory Config requires a known GGUF training context. Choose explicit context and KV settings for this model.".into(),
            ));
        }
        memory_config::context_candidates(trained)
    } else if policy.requested_ctx == 0 {
        return Err(ZwaanError::InvalidConfig(
            "Context length 0 is invalid for placement planning; use a positive context or 'auto'."
                .into(),
        ));
    } else {
        constraints.push(format!(
            "explicit num_ctx={} preserved (never silently lowered)",
            policy.requested_ctx
        ));
        vec![policy.requested_ctx]
    };

    let explain_only_contexts = if auto_ctx {
        Vec::new()
    } else {
        memory_config::context_candidates(u64::from(policy.requested_ctx))
            .into_iter()
            .filter(|&c| c < policy.requested_ctx)
            .collect()
    };

    let mut selectable_kvs = Vec::new();
    let mut explain_only_kvs = Vec::new();
    let q8_gate = evaluate_q8_0_auto_gate(caps, policy.flash_attn, policy.has_active_gpu);

    if auto_kv {
        selectable_kvs.push("f16".to_string());
        constraints.push("auto KV never selects experimental q4_0 (explicit opt-in only)".into());
        if qm == "exact" {
            constraints.push(
                "quality_mode=exact: auto KV restricted to lossless f16 (no silent lossy downgrade)"
                    .into(),
            );
            match q8_gate {
                Ok(()) => explain_only_kvs.push("q8_0".to_string()),
                Err(reason) => {
                    constraints.push(reason.clone());
                    skipped.push(RejectedCandidateSummary {
                        ctx: selectable_contexts[0],
                        kv_type: "q8_0".into(),
                        placement: "ineligible".into(),
                        n_gpu_layers: 0,
                        total_layers: layout.block_count,
                        policy_eligible: false,
                        estimated_vram_required_bytes: 0,
                        estimated_ram_required_bytes: 0,
                        estimated_decode_tok_s: 0.0,
                        estimated_prefill_tok_s: 0.0,
                        reasons: vec!["quality_mode=exact forbids automatic q8_0".into(), reason],
                    });
                }
            }
        } else {
            // balanced_kv | fast_k
            match q8_gate {
                Ok(()) => {
                    selectable_kvs.push("q8_0".to_string());
                    constraints.push(format!(
                        "quality_mode={qm}: evaluating lossless f16 and policy-gated q8_0 (never q4_0)"
                    ));
                }
                Err(reason) => {
                    constraints.push(reason.clone());
                    skipped.push(RejectedCandidateSummary {
                        ctx: selectable_contexts[0],
                        kv_type: "q8_0".into(),
                        placement: "ineligible".into(),
                        n_gpu_layers: 0,
                        total_layers: layout.block_count,
                        policy_eligible: false,
                        estimated_vram_required_bytes: 0,
                        estimated_ram_required_bytes: 0,
                        estimated_decode_tok_s: 0.0,
                        estimated_prefill_tok_s: 0.0,
                        reasons: vec![reason],
                    });
                }
            }
        }
    } else {
        let valid_kv = validate_explicit_kv_codec(
            &kv_policy,
            policy.native_engine,
            policy.kv_explicit,
            policy.allow_experimental_kv,
        )?;
        if !matches!(valid_kv.as_str(), "f32" | "f16" | "bf16") {
            let attn = &caps.attention;
            let dims = [
                (attn.full_attn_layers > 0).then_some((attn.head_dim_k, attn.head_dim_v)),
                (attn.swa_layers > 0).then_some((attn.head_dim_k_swa, attn.head_dim_v_swa)),
            ];
            let has_bad_dim = dims
                .iter()
                .flatten()
                .any(|&(k, v)| (k > 0 && k % 32 != 0) || (v > 0 && v % 32 != 0));
            if has_bad_dim || policy.flash_attn.eq_ignore_ascii_case("off") {
                return Err(ZwaanError::InvalidConfig(format!(
                    "Cannot use explicit KV codec {valid_kv} with this model's head dimensions or Flash Attention disabled. The requested codec was not changed."
                )));
            }
        }
        constraints.push(format!(
            "explicit kv_cache_type={valid_kv} preserved (never silently changed)"
        ));
        if valid_kv == "f16" && q8_gate.is_ok() {
            explain_only_kvs.push("q8_0".to_string());
        }
        selectable_kvs.push(valid_kv);
    }

    Ok(CandidateGrid {
        auto_context: auto_ctx,
        auto_kv,
        quality_mode: qm,
        selectable_contexts,
        selectable_kvs,
        explain_only_contexts,
        explain_only_kvs,
        quality_policy_constraints: constraints,
        policy_skipped_candidates: skipped,
    })
}

/// Quality rank for equal-context KV tie-breaking (lower is higher fidelity).
pub fn kv_quality_rank(kv_type: &str) -> u8 {
    match kv_type.trim().to_ascii_lowercase().as_str() {
        "f32" => 0,
        "f16" | "bf16" => 1,
        "q8_0" => 2,
        "q5_0" | "q5_1" => 3,
        "q4_0" | "q4_1" | "iq4_nl" => 4,
        _ => 5,
    }
}

/// Execution tier rank for multi-objective selection (lower is better).
pub fn execution_tier_rank(strategy: ExecutionStrategy, kv_offload: bool, p3_enabled: bool) -> u8 {
    match strategy {
        ExecutionStrategy::FullGpuResident => 0,
        ExecutionStrategy::NativeMoeCpuExperts
        | ExecutionStrategy::NativeMoeStreamLayerMajor
        | ExecutionStrategy::NativeMoeHybridHotCache
            if kv_offload || p3_enabled =>
        {
            1
        }
        ExecutionStrategy::PartialGpuOffload => 2,
        ExecutionStrategy::NativeMoeCpuExperts
        | ExecutionStrategy::NativeMoeStreamLayerMajor
        | ExecutionStrategy::NativeMoeHybridHotCache => 3,
        ExecutionStrategy::CpuOnly => 4,
    }
}

/// Compute context utility band ensuring `auto_context` never drops below 2K just for speed
/// when `PartialGpu` (or spilled MoE) is available at `>= 2K`.
pub fn context_utility_band(ctx: u32, ctx_train: u64, tier_rank: u8) -> u8 {
    let pref = if ctx_train > 0 {
        ctx_train.min(u64::from(PREFERRED_AUTO_CTX_FLOOR)) as u32
    } else {
        PREFERRED_AUTO_CTX_FLOOR
    };
    let sec = if ctx_train > 0 {
        ctx_train.min(u64::from(SECONDARY_AUTO_CTX_FLOOR)) as u32
    } else {
        SECONDARY_AUTO_CTX_FLOOR
    };
    if tier_rank <= 1 {
        if ctx >= pref {
            0
        } else if ctx >= sec {
            1
        } else {
            3
        }
    } else if tier_rank <= 3 {
        if ctx >= sec {
            2
        } else {
            4
        }
    } else {
        5
    }
}

#[derive(Debug, Clone)]
pub struct CandidateRankMeta {
    pub ctx: u32,
    pub kv_type: String,
    pub strategy: ExecutionStrategy,
    pub kv_offload: bool,
    pub p3_enabled: bool,
    pub decode_ms_per_tok: f64,
    pub prefill_ms_per_tok: f64,
    pub headroom_bytes: i64,
}

fn f64_ord_key(v: f64) -> u64 {
    if !v.is_finite() {
        return u64::MAX;
    }
    (v.max(0.0) * 1000.0).round() as u64
}

/// Compare two feasible candidates (returns `Ordering::Less` if `a` should be preferred over `b`).
pub fn cmp_candidates_multi_objective(
    a: &CandidateRankMeta,
    b: &CandidateRankMeta,
    ctx_train: u64,
) -> std::cmp::Ordering {
    let tier_a = execution_tier_rank(a.strategy, a.kv_offload, a.p3_enabled);
    let tier_b = execution_tier_rank(b.strategy, b.kv_offload, b.p3_enabled);
    let band_a = context_utility_band(a.ctx, ctx_train, tier_a);
    let band_b = context_utility_band(b.ctx, ctx_train, tier_b);
    let key_a = (
        band_a,
        tier_a,
        Reverse(a.ctx),
        kv_quality_rank(&a.kv_type),
        f64_ord_key(a.decode_ms_per_tok),
        f64_ord_key(a.prefill_ms_per_tok),
        Reverse(a.headroom_bytes),
        a.strategy.as_str(),
        a.kv_type.as_str(),
    );
    let key_b = (
        band_b,
        tier_b,
        Reverse(b.ctx),
        kv_quality_rank(&b.kv_type),
        f64_ord_key(b.decode_ms_per_tok),
        f64_ord_key(b.prefill_ms_per_tok),
        Reverse(b.headroom_bytes),
        b.strategy.as_str(),
        b.kv_type.as_str(),
    );
    key_a.cmp(&key_b)
}

/// Inputs for analytical split CPU/GPU transfer and sync overhead estimation.
#[derive(Debug, Clone, Copy)]
pub struct PartialSplitInputs<'a> {
    pub embd_dim: u64,
    pub n_cpu_layers: usize,
    pub kv_on_gpu: bool,
    pub cpu_kv_write_bytes_per_tok: u64,
    pub gpu: &'a AdaptiveGpuCapability,
    pub prefill_chunk_tokens: u32,
    pub default_gpu_launch_us: f64,
    pub default_cpu_dispatch_us: f64,
    pub default_layer_sync_us: f64,
}

/// Analytical transfer + sync overhead for a split CPU/GPU dense or hybrid-recurrent model.
/// Derived strictly from model geometry and interconnect bandwidth (no machine-specific constants).
pub fn estimate_partial_split_overhead_ms(inp: &PartialSplitInputs<'_>) -> (f64, f64, f64) {
    if inp.n_cpu_layers == 0 {
        return (0.0, inp.default_gpu_launch_us / 1000.0, 0.0);
    }
    let hidden_bytes = inp.embd_dim.max(256).saturating_mul(4);
    let pcie_bw = inp.gpu.pcie_h2d_pageable_gbs.max(0.3);
    let dec_xfer_bytes = hidden_bytes.saturating_add(if inp.kv_on_gpu {
        inp.cpu_kv_write_bytes_per_tok
    } else {
        0
    });
    let xfer_ms = PCIE_SMALL_XFER_LATENCY_MS + ((dec_xfer_bytes as f64) / (pcie_bw * 1e9)) * 1000.0;
    // Split boundary sync + GPU launch + per-host-layer CPU threadpool dispatch barrier.
    let sync_ms = (inp.default_gpu_launch_us + inp.default_layer_sync_us) / 1000.0
        + (inp.n_cpu_layers as f64) * (inp.default_cpu_dispatch_us / 1000.0) * 0.50;
    let pp_chunk = inp.prefill_chunk_tokens.max(1) as f64;
    let pp_xfer_bytes = dec_xfer_bytes.saturating_mul(inp.prefill_chunk_tokens.max(1) as u64);
    let pp_xfer_ms_tok = (PCIE_SMALL_XFER_LATENCY_MS
        + ((pp_xfer_bytes as f64) / (pcie_bw * 1e9)) * 1000.0)
        / pp_chunk;
    (xfer_ms, sync_ms, pp_xfer_ms_tok)
}

/// Build an explainability record from selected and rejected candidate summaries.
#[allow(clippy::too_many_arguments)]
pub fn build_plan_explainability(
    requested_ctx: u32,
    auto_context: bool,
    requested_kv_policy: &str,
    quality_mode: &str,
    quality_policy_constraints: Vec<String>,
    evaluated_candidate_count: usize,
    selected_ctx: u32,
    selected_kv_type: &str,
    selected_placement: &str,
    selected_vram_req: u64,
    selected_ram_req: u64,
    selected_transfer_ms: f64,
    selected_decode_tok_s: f64,
    selected_prefill_tok_s: f64,
    hw: &AdaptiveHwSnapshot,
    full_gpu_feasible: bool,
    full_gpu_feasible_under_policy: bool,
    rejected_candidates: Vec<RejectedCandidateSummary>,
) -> PlanExplainability {
    let avail_vram = hw.gpu.as_ref().map(|g| g.free_vram_bytes).unwrap_or(0);
    let expected_vram_headroom_bytes = (avail_vram as i128 - selected_vram_req as i128)
        .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let expected_ram_headroom_bytes = (hw.ram_available_bytes as i128 - selected_ram_req as i128)
        .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    PlanExplainability {
        requested_ctx: if auto_context || requested_ctx == AUTO_NUM_CTX {
            "auto".into()
        } else {
            requested_ctx.to_string()
        },
        selected_ctx,
        requested_kv_policy: requested_kv_policy.to_ascii_lowercase(),
        selected_kv_type: selected_kv_type.to_ascii_lowercase(),
        quality_mode: quality_mode.to_ascii_lowercase(),
        quality_policy_constraints,
        evaluated_candidate_count,
        selected_placement: selected_placement.to_string(),
        full_gpu_feasible,
        full_gpu_feasible_under_policy,
        estimated_vram_required_bytes: selected_vram_req,
        estimated_ram_required_bytes: selected_ram_req,
        expected_vram_headroom_bytes,
        expected_ram_headroom_bytes,
        estimated_transfer_ms_per_tok: selected_transfer_ms,
        estimated_decode_tok_s: selected_decode_tok_s,
        estimated_prefill_tok_s: selected_prefill_tok_s,
        performance_basis: PERFORMANCE_BASIS_ANALYTICAL.into(),
        rejected_candidates,
    }
}

/// Signed headroom helper (`available - required`) clamped to `i64`.
pub fn signed_headroom(available: u64, required: u64) -> i64 {
    (available as i128 - required as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// Format a concise single-line summary of `PlanExplainability` for CLI text output.
pub fn format_explainability_line(exp: &PlanExplainability) -> String {
    format!(
        "Explainability [{}]: req_ctx={}->{} | req_kv={}->{} | quality={} | eval={} | full_gpu_feasible={} (policy={}) | xfer={:.2} ms/tok | est_dec={:.2} t/s | est_pp={:.1} t/s | vram_headroom={:.1} MiB | ram_headroom={:.1} MiB | alternatives={}",
        exp.performance_basis,
        exp.requested_ctx,
        exp.selected_ctx,
        exp.requested_kv_policy,
        exp.selected_kv_type,
        exp.quality_mode,
        exp.evaluated_candidate_count,
        exp.full_gpu_feasible,
        exp.full_gpu_feasible_under_policy,
        exp.estimated_transfer_ms_per_tok,
        exp.estimated_decode_tok_s,
        exp.estimated_prefill_tok_s,
        exp.expected_vram_headroom_bytes as f64 / 1_048_576.0,
        exp.expected_ram_headroom_bytes as f64 / 1_048_576.0,
        exp.rejected_candidates.len(),
    )
}

#[cfg(test)]
#[path = "candidates_tests.rs"]
mod tests;
