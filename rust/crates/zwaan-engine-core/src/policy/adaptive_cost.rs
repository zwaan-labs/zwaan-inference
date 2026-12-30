//! Canonical adaptive execution cost model & robust probe statistics
//! (single owner across Rust and C++ engine).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RobustProbeStats {
    pub p25: f64,
    pub median: f64,
    pub p75: f64,
    pub rel_iqr: f64,
    pub n_samples: u32,
}

pub fn compute_robust_stats(samples: &[f64]) -> RobustProbeStats {
    let mut clean: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if clean.is_empty() {
        return RobustProbeStats::default();
    }
    clean.sort_by(|a, b| a.total_cmp(b));
    let pct = |q: f64| -> f64 {
        if clean.len() == 1 {
            return clean[0];
        }
        let idx = q * (clean.len() - 1) as f64;
        let lo = idx.floor() as usize;
        let hi = (lo + 1).min(clean.len() - 1);
        let f = idx - lo as f64;
        clean[lo] * (1.0 - f) + clean[hi] * f
    };
    let median = pct(0.50);
    let p25 = pct(0.25);
    let p75 = pct(0.75);
    let rel_iqr = if median > 0.0 {
        ((p75 - p25) / median).max(0.0)
    } else {
        0.0
    };
    RobustProbeStats {
        p25,
        median,
        p75,
        rel_iqr,
        n_samples: clean.len() as u32,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpOffloadModelInput {
    pub n_tokens: i32,
    pub n_moe_layers: i32,
    pub n_experts: i32,
    pub n_experts_used: i32,
    pub cpu_exp_bytes: u64,
    pub max_single_exp_tensor_bytes: u64,
    pub measured_ws_delta_bytes: u64,
    pub exp_bytes_per_param: f64,
    pub free_vram_bytes: u64,
    pub vram_reserve_bytes: u64,
    pub pcie_h2d_bps: f64,
    pub ddr_bw_bps: f64,
    pub cpu_moe_gflops: f64,
    pub gpu_moe_gflops: f64,
    pub pcie_h2d_rel_iqr: f64,
    pub cpu_moe_gflops_rel_iqr: f64,
    pub gpu_moe_gflops_rel_iqr: f64,
    pub repack_active: bool,
    pub currently_enabled: bool,
    pub observed_cpu_ms_per_tok: f64,
    pub observed_gpu_ms_per_tok: f64,
}

impl Default for OpOffloadModelInput {
    fn default() -> Self {
        Self {
            n_tokens: 1,
            n_moe_layers: 0,
            n_experts: 0,
            n_experts_used: 0,
            cpu_exp_bytes: 0,
            max_single_exp_tensor_bytes: 0,
            measured_ws_delta_bytes: 0,
            exp_bytes_per_param: 0.5625,
            free_vram_bytes: 0,
            vram_reserve_bytes: 256u64 << 20,
            pcie_h2d_bps: 0.0,
            ddr_bw_bps: 0.0,
            cpu_moe_gflops: 0.0,
            gpu_moe_gflops: 0.0,
            pcie_h2d_rel_iqr: 0.0,
            cpu_moe_gflops_rel_iqr: 0.0,
            gpu_moe_gflops_rel_iqr: 0.0,
            repack_active: false,
            currently_enabled: false,
            observed_cpu_ms_per_tok: 0.0,
            observed_gpu_ms_per_tok: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpOffloadDecision {
    pub enable_offload: bool,
    pub reason: &'static str,
    pub active_expert_frac: f64,
    pub est_cpu_ms: f64,
    pub est_gpu_offload_ms: f64,
    pub uncertainty_margin: f64,
}

pub fn estimate_op_offload(input: &OpOffloadModelInput) -> OpOffloadDecision {
    let mut out = OpOffloadDecision {
        enable_offload: false,
        reason: "unset",
        active_expert_frac: 0.0,
        est_cpu_ms: 0.0,
        est_gpu_offload_ms: 0.0,
        uncertainty_margin: 0.05,
    };
    if input.cpu_exp_bytes == 0
        || input.n_moe_layers <= 0
        || input.n_experts <= 0
        || input.n_experts_used <= 0
    {
        out.enable_offload = true;
        out.reason = "no_cpu_moe_experts";
        return out;
    }
    if input.n_tokens <= 1 {
        out.active_expert_frac = (input.n_experts_used as f64 / input.n_experts as f64).min(1.0);
        out.reason = "decode_sparse_routing";
        return out;
    }
    let ws_gate = if input.measured_ws_delta_bytes > 0 {
        input.measured_ws_delta_bytes
    } else {
        input.max_single_exp_tensor_bytes
    };
    let vram_need = input.vram_reserve_bytes.saturating_add(ws_gate);
    if input.free_vram_bytes > 0 && input.free_vram_bytes < vram_need {
        out.reason = "vram_insufficient_for_offload";
        return out;
    }
    if input.pcie_h2d_bps <= 0.0
        || input.ddr_bw_bps <= 0.0
        || input.cpu_moe_gflops <= 0.0
        || input.gpu_moe_gflops <= 0.0
    {
        out.reason = "probe_unavailable_fail_safe";
        return out;
    }

    let k_over_e = (input.n_experts_used as f64 / input.n_experts as f64).clamp(0.0, 1.0);
    let f_uniq = if k_over_e >= 1.0 {
        1.0
    } else {
        (1.0 - (1.0 - k_over_e).powf(input.n_tokens as f64)).clamp(k_over_e, 1.0)
    };
    out.active_expert_frac = f_uniq;

    let bpp = input.exp_bytes_per_param.max(0.125);
    let total_exp_params = input.cpu_exp_bytes as f64 / bpp;
    let active_params_per_tok = total_exp_params * k_over_e;
    let total_flops = 2.0 * active_params_per_tok * input.n_tokens as f64;
    let active_bytes = input.cpu_exp_bytes as f64 * f_uniq;

    let mut est_cpu_s =
        active_bytes / input.ddr_bw_bps + total_flops / (input.cpu_moe_gflops * 1e9);
    let mut est_gpu_s = input.cpu_exp_bytes as f64 / input.pcie_h2d_bps
        + total_flops / (input.gpu_moe_gflops * 1e9);
    if input.observed_cpu_ms_per_tok > 0.0 {
        est_cpu_s = (input.observed_cpu_ms_per_tok * input.n_tokens as f64) / 1000.0;
    }
    if input.observed_gpu_ms_per_tok > 0.0 {
        est_gpu_s = (input.observed_gpu_ms_per_tok * input.n_tokens as f64) / 1000.0;
    }
    out.est_cpu_ms = est_cpu_s * 1000.0;
    out.est_gpu_offload_ms = est_gpu_s * 1000.0;

    let max_rel = input
        .cpu_moe_gflops_rel_iqr
        .clamp(0.0, 1.0)
        .max(input.gpu_moe_gflops_rel_iqr.clamp(0.0, 1.0))
        .max(input.pcie_h2d_rel_iqr.clamp(0.0, 1.0));
    let margin = (0.05 + 0.5 * max_rel).clamp(0.05, 0.25);
    let hyst = 1.0 - margin;
    out.uncertainty_margin = margin;
    if input.currently_enabled {
        out.enable_offload = est_cpu_s >= est_gpu_s * hyst;
        out.reason = if out.enable_offload {
            "cost_model_keep_gpu_offload"
        } else {
            "cost_model_cpu_faster"
        };
    } else {
        out.enable_offload = est_gpu_s < est_cpu_s * hyst;
        out.reason = if out.enable_offload {
            "cost_model_gpu_offload_faster"
        } else {
            "cost_model_keep_cpu"
        };
    }
    out
}

pub fn compute_ddr_working_set_bytes(l3_bytes: u64, avail_ram_bytes: u64) -> u64 {
    const MIN_BYTES: u64 = 64u64 << 20;
    const MAX_BYTES: u64 = 256u64 << 20;
    let mut desired = if l3_bytes > 0 {
        l3_bytes.saturating_mul(16).clamp(MIN_BYTES, MAX_BYTES)
    } else {
        128u64 << 20
    };
    if avail_ram_bytes > 0 {
        let cap = (16u64 << 20).max(avail_ram_bytes / 8);
        desired = desired.min(cap);
    }
    (desired / 4096) * 4096
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpOffloadH2dResolution {
    pub effective_bps: f64,
    pub effective_rel_iqr: f64,
    pub source_kind: &'static str,
}

/// Select H2D bandwidth for `op_offload` from actual routed-expert host buffer placement.
///
/// Never forces pageable bandwidth unconditionally and never optimistically assumes pinned
/// DMA speed for unmeasured pageable transfers: uses pinned bandwidth for pinned buffers,
/// pageable bandwidth for pageable mmap/anon buffers, exact harmonic combined bandwidth for
/// mixed placement when both probes succeeded, and fails closed (`"pageable_unavailable"`,
/// `0.0`) whenever pageable bytes exist without a valid pageable probe.
pub fn resolve_op_offload_h2d_bandwidth(
    pinned_bytes: u64,
    pageable_bytes: u64,
    pinned_bps: f64,
    pageable_bps: f64,
    pinned_rel_iqr: f64,
    pageable_rel_iqr: f64,
) -> OpOffloadH2dResolution {
    let pin_ok = pinned_bps.is_finite() && pinned_bps > 0.0;
    let pg_ok = pageable_bps.is_finite() && pageable_bps > 0.0;
    if pinned_bytes == 0 && pageable_bytes == 0 {
        return if pin_ok {
            OpOffloadH2dResolution {
                effective_bps: pinned_bps,
                effective_rel_iqr: pinned_rel_iqr,
                source_kind: "pinned",
            }
        } else {
            OpOffloadH2dResolution {
                effective_bps: 0.0,
                effective_rel_iqr: 0.0,
                source_kind: "unavailable",
            }
        };
    }
    if pageable_bytes == 0 {
        return if pin_ok {
            OpOffloadH2dResolution {
                effective_bps: pinned_bps,
                effective_rel_iqr: pinned_rel_iqr,
                source_kind: "pinned",
            }
        } else {
            OpOffloadH2dResolution {
                effective_bps: 0.0,
                effective_rel_iqr: 0.0,
                source_kind: "unavailable",
            }
        };
    }
    if !pg_ok {
        return OpOffloadH2dResolution {
            effective_bps: 0.0,
            effective_rel_iqr: 0.0,
            source_kind: "pageable_unavailable",
        };
    }
    if pinned_bytes == 0 {
        return OpOffloadH2dResolution {
            effective_bps: pageable_bps,
            effective_rel_iqr: pageable_rel_iqr,
            source_kind: "pageable",
        };
    }
    if !pin_ok {
        return OpOffloadH2dResolution {
            effective_bps: 0.0,
            effective_rel_iqr: 0.0,
            source_kind: "unavailable",
        };
    }
    let t_s = (pinned_bytes as f64) / pinned_bps + (pageable_bytes as f64) / pageable_bps;
    let total = pinned_bytes.saturating_add(pageable_bytes) as f64;
    OpOffloadH2dResolution {
        effective_bps: total / t_s,
        effective_rel_iqr: pinned_rel_iqr.max(pageable_rel_iqr),
        source_kind: "mixed",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h2d_source_selection_respects_actual_buffer_placement() {
        let pin = resolve_op_offload_h2d_bandwidth(1024, 0, 11.9e9, 5.5e9, 0.02, 0.04);
        assert_eq!(pin.source_kind, "pinned");
        assert!((pin.effective_bps - 11.9e9).abs() < 1.0);
        assert!((pin.effective_rel_iqr - 0.02).abs() < 1e-9);

        let pg = resolve_op_offload_h2d_bandwidth(0, 24_771_559_424, 11.9e9, 5.5e9, 0.02, 0.04);
        assert_eq!(pg.source_kind, "pageable");
        assert!((pg.effective_bps - 5.5e9).abs() < 1.0);
        assert!((pg.effective_rel_iqr - 0.04).abs() < 1e-9);

        let mix = resolve_op_offload_h2d_bandwidth(500, 500, 10.0e9, 5.0e9, 0.02, 0.05);
        assert_eq!(mix.source_kind, "mixed");
        let expected = 1000.0 / (500.0 / 10.0e9 + 500.0 / 5.0e9);
        assert!((mix.effective_bps - expected).abs() < 1.0);
        assert!((mix.effective_rel_iqr - 0.05).abs() < 1e-9);

        let fb = resolve_op_offload_h2d_bandwidth(0, 4096, 11.9e9, 0.0, 0.03, 0.0);
        assert_eq!(fb.source_kind, "pageable_unavailable");
        assert_eq!(fb.effective_bps, 0.0);
        assert_eq!(fb.effective_rel_iqr, 0.0);

        let mix_fb = resolve_op_offload_h2d_bandwidth(4096, 4096, 11.9e9, 0.0, 0.03, 0.0);
        assert_eq!(mix_fb.source_kind, "pageable_unavailable");
        assert_eq!(mix_fb.effective_bps, 0.0);
        assert_eq!(mix_fb.effective_rel_iqr, 0.0);

        let fail_dec = estimate_op_offload(&OpOffloadModelInput {
            n_tokens: 64,
            n_moe_layers: 40,
            n_experts: 256,
            n_experts_used: 8,
            cpu_exp_bytes: 24_771_559_424,
            max_single_exp_tensor_bytes: 250_000_000,
            free_vram_bytes: 8u64 << 30,
            pcie_h2d_bps: fb.effective_bps,
            ddr_bw_bps: 37.5e9,
            cpu_moe_gflops: 100.0,
            gpu_moe_gflops: 5286.0,
            ..Default::default()
        });
        assert!(!fail_dec.enable_offload);
        assert_eq!(fail_dec.reason, "probe_unavailable_fail_safe");

        let unavail = resolve_op_offload_h2d_bandwidth(0, 4096, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(unavail.source_kind, "pageable_unavailable");
        assert_eq!(unavail.effective_bps, 0.0);

        let pin_unavail = resolve_op_offload_h2d_bandwidth(4096, 0, 0.0, 5.5e9, 0.0, 0.0);
        assert_eq!(pin_unavail.source_kind, "unavailable");
        assert_eq!(pin_unavail.effective_bps, 0.0);
    }

    #[test]
    fn qwen4_pageable_h2d_prevents_knife_edge_flip_at_4_threads() {
        let h2d_pg = resolve_op_offload_h2d_bandwidth(0, 24_771_559_424, 11.9e9, 5.5e9, 0.03, 0.03);
        let h2d_pin =
            resolve_op_offload_h2d_bandwidth(24_771_559_424, 0, 11.9e9, 5.5e9, 0.03, 0.03);
        let base = OpOffloadModelInput {
            n_tokens: 64,
            n_moe_layers: 40,
            n_experts: 256,
            n_experts_used: 8,
            cpu_exp_bytes: 24_771_559_424,
            max_single_exp_tensor_bytes: 250_000_000,
            exp_bytes_per_param: 0.5625,
            free_vram_bytes: 8u64 << 30,
            vram_reserve_bytes: 256u64 << 20,
            ddr_bw_bps: 37.5e9,
            cpu_moe_gflops: 100.0,
            gpu_moe_gflops: 5286.0,
            pcie_h2d_rel_iqr: h2d_pg.effective_rel_iqr,
            cpu_moe_gflops_rel_iqr: 0.03,
            gpu_moe_gflops_rel_iqr: 0.03,
            ..Default::default()
        };
        let dec_pg = estimate_op_offload(&OpOffloadModelInput {
            pcie_h2d_bps: h2d_pg.effective_bps,
            ..base
        });
        let dec_pin = estimate_op_offload(&OpOffloadModelInput {
            pcie_h2d_bps: h2d_pin.effective_bps,
            ..base
        });
        assert!(!dec_pg.enable_offload);
        assert!(dec_pin.enable_offload);
    }
}
