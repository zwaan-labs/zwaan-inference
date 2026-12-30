//! Multi-threaded L3-exceeding host DRAM read bandwidth probe and thread-scaling curve (Z5 / #29).
//!
//! Replaces the single-threaded 64 MiB scalar estimate with a barrier-synchronized streaming
//! read sweep sized strictly above the discovered L3 cache hierarchy, capturing both peak
//! sustained bandwidth and the smallest thread count reaching >=97% of peak (avoiding SMT thrash).

use std::hint::black_box;
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::CpuTopology;

const MIN_WORKING_SET_BYTES: usize = 64 * 1024 * 1024;
const MAX_WORKING_SET_BYTES: usize = 256 * 1024 * 1024;
const L3_OVERSIZE_FACTOR: u64 = 16;
const PASSES_PER_POINT: usize = 3;
const DEFAULT_OPTIMAL_THRESHOLD_RATIO: f64 = 0.97;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DdrBandPoint {
    pub threads: usize,
    pub median_gbs: f64,
    pub min_gbs: f64,
    pub max_gbs: f64,
    pub spread_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DdrBandwidthCurve {
    pub working_set_mib: f64,
    pub l3_kib_reported: u64,
    pub passes_per_point: usize,
    pub single_thread_gbs: f64,
    pub peak_gbs: f64,
    pub optimal_threads: usize,
    pub mt_over_st_ratio: f64,
    pub confidence: String,
    pub points: Vec<DdrBandPoint>,
}

/// Choose a DRAM-resident read buffer size exceeding `l3_kib`, clamped to safe host RAM bounds.
pub fn working_set_bytes_for_l3(l3_kib: u64, avail_ram_mib: Option<f64>) -> usize {
    let l3_bytes = l3_kib.saturating_mul(1024);
    let desired = if l3_bytes > 0 {
        l3_bytes
            .saturating_mul(L3_OVERSIZE_FACTOR)
            .clamp(MIN_WORKING_SET_BYTES as u64, MAX_WORKING_SET_BYTES as u64) as usize
    } else {
        128 * 1024 * 1024
    };
    let capped = match avail_ram_mib {
        Some(avail) if avail > 0.0 => {
            // Never reserve more than 12.5% of available RAM for a read probe.
            let budget_bytes = ((avail * 1024.0 * 1024.0) * 0.125) as usize;
            desired.min(budget_bytes.max(16 * 1024 * 1024))
        }
        _ => desired,
    };
    // Align down to 4 KiB page / 32-byte unroll boundary.
    (capped / 4096).max(1) * 4096
}

/// Build an ascending, deduplicated thread sweep covering 1, physical cores, and logical cores.
pub fn build_thread_sweep(physical_cores: usize, logical_cores: usize) -> Vec<usize> {
    let logical = logical_cores.max(1);
    let physical = physical_cores.max(1).min(logical);
    let mut pts = vec![1usize, physical, logical];
    let mut t = 2usize;
    while t < logical {
        pts.push(t);
        t = t.saturating_mul(2);
    }
    pts.sort_unstable();
    pts.dedup();
    pts
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        (vals[mid - 1] + vals[mid]) * 0.5
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn stream_sum_u64(slice: &[u64]) -> u64 {
    let mut s0 = 0u64;
    let mut s1 = 0u64;
    let mut s2 = 0u64;
    let mut s3 = 0u64;
    let (chunks, rem) = slice.as_chunks::<4>();
    for c in chunks {
        s0 = s0.wrapping_add(c[0]);
        s1 = s1.wrapping_add(c[1]);
        s2 = s2.wrapping_add(c[2]);
        s3 = s3.wrapping_add(c[3]);
    }
    let mut tail = s0 ^ s1 ^ s2 ^ s3;
    for &x in rem {
        tail = tail.wrapping_add(x);
    }
    tail
}

fn measure_threads_point(buf: &[u64], threads: usize, passes: usize) -> DdrBandPoint {
    let total_bytes = std::mem::size_of_val(buf) as f64;
    let n_threads = threads.max(1);
    let chunk_len = buf.len().div_ceil(n_threads);
    let mut samples = Vec::with_capacity(passes.max(1));

    for _ in 0..passes.max(1) {
        let barrier = Barrier::new(n_threads);
        let elapsed_secs = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for tid in 0..n_threads {
                let start = tid.saturating_mul(chunk_len).min(buf.len());
                let end = start.saturating_add(chunk_len).min(buf.len());
                let slice = &buf[start..end];
                let b = &barrier;
                handles.push(s.spawn(move || {
                    b.wait();
                    let t0 = Instant::now();
                    let acc = stream_sum_u64(slice);
                    black_box(acc);
                    b.wait();
                    t0.elapsed().as_secs_f64()
                }));
            }
            let mut max_s = 0.0f64;
            for h in handles {
                if let Ok(sec) = h.join() {
                    if sec > max_s {
                        max_s = sec;
                    }
                }
            }
            max_s.max(1e-6)
        });
        samples.push(total_bytes / 1e9 / elapsed_secs);
    }

    let min_gbs = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let max_gbs = samples.iter().copied().fold(0.0f64, f64::max);
    let med = median_f64(&mut samples);
    let spread_pct = if med > 0.0 {
        ((max_gbs - min_gbs) / med) * 100.0
    } else {
        0.0
    };
    DdrBandPoint {
        threads: n_threads,
        median_gbs: round2(med),
        min_gbs: round2(if min_gbs.is_finite() { min_gbs } else { 0.0 }),
        max_gbs: round2(max_gbs),
        spread_pct: round2(spread_pct),
    }
}

/// Summarize raw thread-scaling points into peak BW, optimal thread count, and ST/MT ratio.
pub fn summarize_curve(
    working_set_bytes: usize,
    l3_kib: u64,
    passes_per_point: usize,
    points: Vec<DdrBandPoint>,
) -> DdrBandwidthCurve {
    let single_thread_gbs = points
        .iter()
        .find(|p| p.threads == 1)
        .map(|p| p.median_gbs)
        .unwrap_or(0.0);
    let peak_gbs = points.iter().map(|p| p.median_gbs).fold(0.0f64, f64::max);
    let threshold = peak_gbs * DEFAULT_OPTIMAL_THRESHOLD_RATIO;
    let optimal_threads = points
        .iter()
        .find(|p| p.median_gbs >= threshold)
        .map(|p| p.threads)
        .unwrap_or(1);
    let mt_over_st_ratio = if single_thread_gbs > 0.0 {
        round2(peak_gbs / single_thread_gbs)
    } else {
        0.0
    };
    let max_spread = points.iter().map(|p| p.spread_pct).fold(0.0f64, f64::max);
    let confidence = if max_spread <= 8.0 && working_set_bytes >= MIN_WORKING_SET_BYTES {
        "high"
    } else if max_spread <= 20.0 {
        "medium"
    } else {
        "low_noisy"
    }
    .to_string();

    DdrBandwidthCurve {
        working_set_mib: round2(working_set_bytes as f64 / 1_048_576.0),
        l3_kib_reported: l3_kib,
        passes_per_point,
        single_thread_gbs: round2(single_thread_gbs),
        peak_gbs: round2(peak_gbs),
        optimal_threads,
        mt_over_st_ratio,
        confidence,
        points,
    }
}

/// Execute the full L3-exceeding multi-threaded DRAM read bandwidth probe on the live host.
pub fn probe_ddr_bandwidth(cpu: &CpuTopology, avail_ram_mib: Option<f64>) -> DdrBandwidthCurve {
    let ws_bytes = working_set_bytes_for_l3(cpu.caches.l3_kib, avail_ram_mib);
    let len_u64 = ws_bytes / std::mem::size_of::<u64>();
    let mut buf = vec![0u64; len_u64];
    // Touch every page with non-zero data so Linux cannot serve reads from the shared zero page.
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_55aa_55aa_55aa;
    }
    let sweep = build_thread_sweep(cpu.physical_cores, cpu.logical_cores);
    // Warm up once across all sweep threads before timing.
    let _ = measure_threads_point(&buf, *sweep.last().unwrap_or(&1), 1);

    let mut points = Vec::with_capacity(sweep.len());
    for t in sweep {
        points.push(measure_threads_point(&buf, t, PASSES_PER_POINT));
    }
    let curve = summarize_curve(ws_bytes, cpu.caches.l3_kib, PASSES_PER_POINT, points);
    publish_ddr_curve_to_engine_core(cpu, ws_bytes, &curve);
    curve
}

fn publish_ddr_curve_to_engine_core(cpu: &CpuTopology, ws_bytes: usize, curve: &DdrBandwidthCurve) {
    use zwaan_engine_core::policy::ddr_curve::{
        store_ddr_curve, ZwaanPolicyDdrCurveC, ZwaanPolicyDdrPointC, ZWAAN_DDR_CURVE_MAX_POINTS,
    };
    if curve.points.is_empty() || !curve.peak_gbs.is_finite() || curve.peak_gbs <= 0.0 {
        return;
    }
    let phys = cpu.physical_cores.max(1);
    let logical = cpu.logical_cores.max(phys);
    let n = curve.points.len().min(ZWAAN_DDR_CURVE_MAX_POINTS);
    let mut c = ZwaanPolicyDdrCurveC {
        phys_cores: phys as i32,
        logical_cores: logical as i32,
        l3_bytes: curve.l3_kib_reported.saturating_mul(1024),
        working_set_bytes: ws_bytes as u64,
        peak_bw_gbs: curve.peak_gbs,
        optimal_threads: curve.optimal_threads.max(1) as i32,
        n_points: 0,
        ..Default::default()
    };
    let mut out_n = 0usize;
    for pt in curve.points.iter().take(n) {
        if pt.threads > 0 && pt.median_gbs.is_finite() && pt.median_gbs > 0.0 {
            c.points[out_n] = ZwaanPolicyDdrPointC {
                threads: pt.threads as i32,
                bw_gbs: pt.median_gbs,
            };
            out_n += 1;
        }
    }
    if out_n > 0 {
        c.n_points = out_n as u32;
        let _ = store_ddr_curve(c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_set_exceeds_l3_and_respects_ram_cap() {
        // 8 MiB L3 -> 16x = 128 MiB when RAM is plentiful.
        assert_eq!(
            working_set_bytes_for_l3(8 * 1024, Some(24_000.0)),
            128 * 1024 * 1024
        );
        // 32 MiB L3 -> clamped at 256 MiB max.
        assert_eq!(
            working_set_bytes_for_l3(32 * 1024, Some(64_000.0)),
            256 * 1024 * 1024
        );
        // Tiny RAM (512 MiB) -> capped at 12.5% = 64 MiB.
        assert_eq!(
            working_set_bytes_for_l3(32 * 1024, Some(512.0)),
            64 * 1024 * 1024
        );
        // Very tiny RAM (200 MiB) -> capped to 25 MiB (page-aligned).
        let ws = working_set_bytes_for_l3(8 * 1024, Some(200.0));
        assert!((16 * 1024 * 1024..=26 * 1024 * 1024).contains(&ws) && ws.is_multiple_of(4096));
    }

    #[test]
    fn thread_sweep_and_optimal_selection() {
        assert_eq!(build_thread_sweep(4, 8), vec![1, 2, 4, 8]);
        assert_eq!(build_thread_sweep(6, 12), vec![1, 2, 4, 6, 8, 12]);
        assert_eq!(build_thread_sweep(1, 1), vec![1]);

        let pts = vec![
            DdrBandPoint {
                threads: 1,
                median_gbs: 19.5,
                min_gbs: 19.0,
                max_gbs: 20.0,
                spread_pct: 5.1,
            },
            DdrBandPoint {
                threads: 2,
                median_gbs: 31.0,
                min_gbs: 30.2,
                max_gbs: 31.8,
                spread_pct: 5.2,
            },
            DdrBandPoint {
                threads: 4,
                median_gbs: 37.8,
                min_gbs: 37.0,
                max_gbs: 38.4,
                spread_pct: 3.7,
            },
            DdrBandPoint {
                threads: 8,
                median_gbs: 38.5,
                min_gbs: 37.5,
                max_gbs: 39.0,
                spread_pct: 3.9,
            },
        ];
        let curve = summarize_curve(128 * 1024 * 1024, 8 * 1024, 3, pts);
        assert_eq!(curve.optimal_threads, 4); // 37.8 >= 0.97 * 38.5 (37.345)
        assert_eq!(curve.peak_gbs, 38.5);
        assert!((curve.mt_over_st_ratio - 1.97).abs() < 0.02);
        assert_eq!(curve.confidence, "high");
    }

    // Zero-alloc cached curve publish test in pure Rust.
    #[test]
    fn publish_ddr_curve_roundtrips_into_engine_core() {
        use zwaan_engine_core::policy::ddr_curve::{clear_ddr_curve, load_ddr_curve};
        clear_ddr_curve();
        let cpu = CpuTopology {
            model_name: "test".to_string(),
            arch: "x86_64".to_string(),
            logical_cores: 8,
            physical_cores: 4,
            smt_enabled: true,
            is_hybrid_pe: false,
            p_core_logical_ids: vec![],
            e_core_logical_ids: vec![],
            numa_nodes: 1,
            caches: super::super::CpuCacheHierarchy {
                l1d_kib: 32,
                l1i_kib: 32,
                l2_kib: 256,
                l3_kib: 8 * 1024,
            },
            isa: super::super::CpuIsaCapabilities {
                avx2: true,
                avx512f: false,
                avx512vnni: false,
                avx512bf16: false,
                amx: false,
                neon: false,
                dotprod: false,
                i8mm: false,
                sve: false,
            },
            recommended_decode_threads: 4,
            recommended_batch_threads: 8,
            p_core_cpu_mask: None,
        };
        let pts = vec![
            DdrBandPoint {
                threads: 1,
                median_gbs: 20.0,
                min_gbs: 19.5,
                max_gbs: 20.5,
                spread_pct: 5.0,
            },
            DdrBandPoint {
                threads: 4,
                median_gbs: 38.0,
                min_gbs: 37.0,
                max_gbs: 39.0,
                spread_pct: 5.3,
            },
        ];
        let curve = summarize_curve(128 * 1024 * 1024, 8 * 1024, 3, pts);
        publish_ddr_curve_to_engine_core(&cpu, 128 * 1024 * 1024, &curve);
        let got = load_ddr_curve().expect("expected published curve");
        assert_eq!(got.phys_cores, 4);
        assert_eq!(got.logical_cores, 8);
        assert_eq!(got.n_points, 2);
        assert_eq!(got.optimal_threads, 4);
        assert_eq!(got.peak_bw_gbs, 38.0);
        clear_ddr_curve();
    }

    #[test]
    fn micro_probe_measures_positive_bandwidth_on_small_buffer() {
        let len = (2 * 1024 * 1024) / std::mem::size_of::<u64>();
        let buf: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 1)
            .collect();
        let p = measure_threads_point(&buf, 2, 2);
        assert!(p.median_gbs > 0.1, "expected positive BW, got {:?}", p);
    }
}
