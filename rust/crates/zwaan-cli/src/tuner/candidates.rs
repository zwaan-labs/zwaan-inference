//! Pure candidate generation, DDR bandwidth micro-probe, swap telemetry, and statistical safety gates.

use std::fs;

use serde::{Deserialize, Serialize};
use zwaan_core::command::LaunchPlan;
use zwaan_core::gguf::GgufLayout;
use zwaan_core::hw_discovery::HardwareProfile;
use zwaan_core::planner::PlacementMode;

use crate::bench::StatsSummary;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneCandidate {
    pub id: String,
    pub label: String,
    pub n_gpu_layers: Option<i32>,
    pub load_mode: Option<String>,
    pub no_host: Option<bool>,
    pub threads: Option<usize>,
    pub threads_batch: Option<usize>,
    pub ubatch_size: Option<u32>,
    pub p3_buffers: Option<u8>,
    pub rs_gpu_opt: Option<bool>,
    pub cuda_graph_disable: Option<bool>,
    pub no_mmproj_offload: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateEval {
    pub candidate: TuneCandidate,
    pub accepted: bool,
    pub rejected_reason: Option<String>,
    pub score_primary: f64,
    pub score_unit: String,
    pub decode_tok_s: Option<StatsSummary>,
    pub prompt_tok_s: Option<StatsSummary>,
    pub embed_req_s: Option<StatsSummary>,
    pub swap_delta_mib: f64,
    pub temp_start_c: Option<u32>,
    pub temp_peak_c: Option<u32>,
    pub thermal_drift: bool,
    pub launch_ms: u64,
}

/// Read current Linux swap usage in MiB from `/proc/meminfo` (`SwapTotal - SwapFree`).
pub fn read_swap_used_mib() -> f64 {
    let Ok(raw) = fs::read_to_string("/proc/meminfo") else {
        return 0.0;
    };
    let mut total_kib = 0.0f64;
    let mut free_kib = 0.0f64;
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        let Some(k) = parts.next() else { continue };
        let Some(v) = parts.next().and_then(|n| n.parse::<f64>().ok()) else {
            continue;
        };
        match k {
            "SwapTotal:" => total_kib = v,
            "SwapFree:" => free_kib = v,
            _ => {}
        }
    }
    ((total_kib - free_kib).max(0.0)) / 1024.0
}

/// Measure effective sustained multi-threaded host DDR read bandwidth via the L3-exceeding
/// sweep in `zwaan_core::hw_discovery::bandwidth` (never wakes inactive GPUs).
pub fn measure_ddr_bandwidth_gbs() -> f64 {
    let hw = zwaan_core::hw_discovery::discover_hardware_profile(false);
    let curve = zwaan_core::hw_discovery::probe_ddr_bandwidth(
        &hw.cpu,
        (hw.system.ram_available_mib > 0.0).then_some(hw.system.ram_available_mib),
    );
    (curve.peak_gbs * 10.0).round() / 10.0
}

/// Generate architecture-specific, quality-preserving candidate configurations to benchmark.
pub fn generate_candidates(
    layout: &GgufLayout,
    hw: &HardwareProfile,
    base_plan: &LaunchPlan,
    mode: &str,
    _quality_mode: &str,
) -> Vec<TuneCandidate> {
    let caps = &layout.capabilities;
    let comprehensive = mode == "comprehensive";
    let Some(ref pl) = base_plan.placement else {
        return Vec::new();
    };
    let phys = hw.cpu.recommended_decode_threads.max(1);
    let logical = hw.cpu.logical_cores.max(phys);
    let mut out = vec![TuneCandidate {
        id: "safe_baseline".into(),
        label: format!("Safe ({:?}, load={:?})", pl.mode, pl.load_mode),
        n_gpu_layers: Some(pl.n_gpu_layers),
        load_mode: pl.load_mode.clone(),
        no_host: Some(pl.no_host),
        threads: Some(phys),
        threads_batch: Some(hw.cpu.recommended_batch_threads.max(1)),
        ubatch_size: None,
        p3_buffers: (pl.p3_buffers > 0).then_some(pl.p3_buffers),
        rs_gpu_opt: pl.rs_gpu_opt,
        cuda_graph_disable: Some(false),
        no_mmproj_offload: Some(pl.no_mmproj_offload),
    }];

    // Embedding models: compare GPU vs CPU placement
    if caps.embedding.is_embedding_only {
        if pl.n_gpu_layers != 0 {
            out.push(TuneCandidate {
                id: "embed_cpu".into(),
                label: "CPU-only (ngl=0)".into(),
                n_gpu_layers: Some(0),
                load_mode: Some("mmap".into()),
                no_host: Some(false),
                threads: Some(phys),
                threads_batch: Some(logical),
                ubatch_size: None,
                p3_buffers: None,
                rs_gpu_opt: None,
                cuda_graph_disable: None,
                no_mmproj_offload: Some(false),
            });
        }
        return out;
    }

    // Sparse MoE models: test load mode (repack vs mmap), threads, and comprehensive graph/p3buf
    if caps.has_routed_moe() {
        let base_repack = pl.no_host;
        let free_ram = hw.system.ram_available_mib;
        if base_repack {
            out.push(TuneCandidate {
                id: "moe_mmap".into(),
                label: "MoE mmap (no repack)".into(),
                load_mode: Some("mmap".into()),
                no_host: Some(false),
                ..out[0].clone()
            });
        } else if caps
            .quants
            .moe_exps
            .repackable_ratio(hw.cpu.isa.is_neon_only())
            >= 0.5
            && hw.cpu.isa.supports_cpu_repack()
            && free_ram > pl.host_weights_mib * 1.15 + 1024.0
        {
            out.push(TuneCandidate {
                id: "moe_repack".into(),
                label: "MoE CPU_REPACK".into(),
                load_mode: Some("none".into()),
                no_host: Some(true),
                ..out[0].clone()
            });
        }
        if logical > phys {
            out.push(TuneCandidate {
                id: "moe_smt_threads".into(),
                label: format!("MoE SMT threads ({logical})"),
                threads: Some(logical),
                ..out[0].clone()
            });
        }
        if comprehensive {
            out.push(TuneCandidate {
                id: "moe_nograph".into(),
                label: "MoE CUDA graphs OFF".into(),
                cuda_graph_disable: Some(true),
                ..out[0].clone()
            });
            if pl.p3_buffers == 2 {
                out.push(TuneCandidate {
                    id: "moe_p3buf1".into(),
                    label: "MoE P3 single buffer".into(),
                    p3_buffers: Some(1),
                    ..out[0].clone()
                });
            }
        }
        return out;
    }

    // Full-GPU Dense / Pure-SSM models: ubatch + CUDA graph check
    if pl.mode == PlacementMode::FullGpu {
        out.push(TuneCandidate {
            id: "fullgpu_ub512".into(),
            label: "Full-GPU ubatch=512".into(),
            ubatch_size: Some(512),
            ..out[0].clone()
        });
        if comprehensive {
            out.push(TuneCandidate {
                id: "fullgpu_nograph".into(),
                label: "Full-GPU CUDA graphs OFF".into(),
                cuda_graph_disable: Some(true),
                ..out[0].clone()
            });
        }
        return out;
    }

    // Partial-GPU or CPU-only Dense / Hybrid-Recurrent-Dense / Pure-SSM:
    // Directly test CPU_REPACK vs mmap GO/NO-GO when quant+ISA+RAM allow.
    let free_ram = hw.system.ram_available_mib;
    let can_repack = caps
        .quants
        .dense_repackable_ratio(hw.cpu.isa.is_neon_only())
        >= 0.5
        && hw.cpu.isa.supports_cpu_repack()
        && free_ram > pl.host_weights_mib * 1.15 + 1024.0;
    if can_repack && !pl.no_host {
        out.push(TuneCandidate {
            id: "dense_repack".into(),
            label: "Host CPU_REPACK (load=none, --no-host)".into(),
            load_mode: Some("none".into()),
            no_host: Some(true),
            ..out[0].clone()
        });
    }
    if pl.mode == PlacementMode::PartialGpu && pl.n_gpu_layers > 0 {
        let total = pl.total_layers as i32;
        if pl.n_gpu_layers + 2 <= total {
            out.push(TuneCandidate {
                id: "ngl_plus2".into(),
                label: format!("Partial-GPU ngl={}/{}", pl.n_gpu_layers + 2, total),
                n_gpu_layers: Some(pl.n_gpu_layers + 2),
                ..out[0].clone()
            });
        }
        if pl.n_gpu_layers >= 4 {
            out.push(TuneCandidate {
                id: "ngl_minus2".into(),
                label: format!("Partial-GPU ngl={}/{}", pl.n_gpu_layers - 2, total),
                n_gpu_layers: Some(pl.n_gpu_layers - 2),
                ..out[0].clone()
            });
        }
    }
    if logical > phys {
        out.push(TuneCandidate {
            id: "smt_threads".into(),
            label: format!("SMT threads ({logical})"),
            threads: Some(logical),
            ..out[0].clone()
        });
    }
    if comprehensive {
        if pl.mode == PlacementMode::PartialGpu {
            out.push(TuneCandidate {
                id: "partial_nograph".into(),
                label: "Partial-GPU CUDA graphs OFF".into(),
                cuda_graph_disable: Some(true),
                ..out[0].clone()
            });
        }
        if caps.has_recurrent() {
            let flipped = !pl.rs_gpu_opt.unwrap_or(false);
            out.push(TuneCandidate {
                id: "rs_gpu_flip".into(),
                label: format!("ARGUS_RS_GPU_OPT={}", u8::from(flipped)),
                rs_gpu_opt: Some(flipped),
                ..out[0].clone()
            });
        }
        out.push(TuneCandidate {
            id: "ubatch_256".into(),
            label: "ubatch=256".into(),
            ubatch_size: Some(256),
            ..out[0].clone()
        });
    }
    out
}

/// Decide winner vs `safe_baseline` with strict noise/thermal/swap safety gates.
/// Returns `(winning_index, noise_limited, thermal_drift, notes)`.
pub fn select_winner_with_gates(evals: &[CandidateEval]) -> (usize, bool, bool, String) {
    let any_thermal = evals.iter().any(|e| e.thermal_drift);
    let baseline = match evals
        .first()
        .filter(|e| e.accepted && e.score_primary > 0.0)
    {
        Some(b) => b,
        None => {
            if let Some((idx, _)) = evals
                .iter()
                .enumerate()
                .find(|(_, e)| e.accepted && e.score_primary > 0.0)
            {
                return (
                    idx,
                    false,
                    any_thermal,
                    "baseline rejected; selected first healthy candidate".into(),
                );
            }
            return (
                0,
                true,
                any_thermal,
                "no candidate passed safety gates; retaining Safe fallback".into(),
            );
        }
    };

    let baseline_prefill = baseline
        .prompt_tok_s
        .as_ref()
        .map(|s| s.median)
        .unwrap_or(0.0);
    let mut best_idx = 0usize;
    let mut best_score = baseline.score_primary;
    for (i, ev) in evals.iter().enumerate().skip(1) {
        let prefill_ok = baseline_prefill <= 0.0
            || ev
                .prompt_tok_s
                .as_ref()
                .map(|s| s.median >= baseline_prefill * 0.85)
                .unwrap_or(true);
        if ev.accepted && prefill_ok && ev.score_primary > best_score {
            best_score = ev.score_primary;
            best_idx = i;
        }
    }

    if best_idx == 0 {
        return (
            0,
            false,
            any_thermal,
            "Safe baseline achieved best measured throughput".into(),
        );
    }

    let winner = &evals[best_idx];
    let gain_pct =
        ((winner.score_primary - baseline.score_primary) / baseline.score_primary) * 100.0;
    let iqr_pct = winner
        .decode_tok_s
        .as_ref()
        .or(winner.embed_req_s.as_ref())
        .map(|s| s.iqr_pct)
        .unwrap_or(0.0);

    // Require statistically separable gain (>2.0% and >1.5x IQR when IQR > 5%) before overriding Safe.
    if gain_pct < 2.0 || (iqr_pct > 5.0 && gain_pct < 1.5 * iqr_pct) {
        return (
            0,
            true,
            any_thermal,
            format!(
                "candidate '{}' gain (+{gain_pct:.2}%) is noise-limited (IQR={iqr_pct:.2}%); retaining Safe fallback",
                winner.candidate.id
            ),
        );
    }

    (
        best_idx,
        false,
        any_thermal,
        format!(
            "selected '{}' (+{gain_pct:.2}% over Safe baseline, IQR={iqr_pct:.2}%)",
            winner.candidate.id
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddr_micro_probe_returns_positive_bandwidth() {
        let bw = measure_ddr_bandwidth_gbs();
        assert!(bw > 0.5 && bw < 5000.0, "unexpected DDR BW: {bw}");
    }

    #[test]
    fn safety_and_noise_gates_reject_marginal_or_noisy_gains() {
        let mk = |id: &str, accepted: bool, med: f64, iqr_pct: f64, thermal: bool| CandidateEval {
            candidate: TuneCandidate {
                id: id.into(),
                label: id.into(),
                n_gpu_layers: Some(20),
                load_mode: Some("mmap".into()),
                no_host: Some(false),
                threads: Some(4),
                threads_batch: Some(8),
                ubatch_size: None,
                p3_buffers: None,
                rs_gpu_opt: None,
                cuda_graph_disable: Some(false),
                no_mmproj_offload: Some(true),
            },
            accepted,
            rejected_reason: (!accepted).then(|| "swap_thrash".into()),
            score_primary: med,
            score_unit: "tok/s".into(),
            decode_tok_s: Some(StatsSummary {
                n: 3,
                mean: med,
                median: med,
                p95: med,
                iqr: med * iqr_pct / 100.0,
                iqr_pct,
                stddev: 0.1,
                min: med,
                max: med,
                samples: vec![med, med, med],
            }),
            prompt_tok_s: None,
            embed_req_s: None,
            swap_delta_mib: 0.0,
            temp_start_c: Some(60),
            temp_peak_c: Some(if thermal { 85 } else { 65 }),
            thermal_drift: thermal,
            launch_ms: 1000,
        };

        let (idx, noisy, _, _) = select_winner_with_gates(&[
            mk("safe", true, 20.0, 1.0, false),
            mk("cand", true, 20.2, 1.0, false),
        ]);
        assert_eq!(idx, 0);
        assert!(noisy);

        let (idx2, noisy2, _, _) = select_winner_with_gates(&[
            mk("safe", true, 20.0, 1.0, false),
            mk("repack", true, 23.0, 1.5, false),
        ]);
        assert_eq!(idx2, 1);
        assert!(!noisy2);

        let (idx3, noisy3, th3, _) = select_winner_with_gates(&[
            mk("safe", true, 20.0, 1.0, false),
            mk("swap_bad", false, 99.0, 1.0, true),
        ]);
        assert_eq!(idx3, 0);
        assert!(!noisy3);
        assert!(th3);
    }
}
