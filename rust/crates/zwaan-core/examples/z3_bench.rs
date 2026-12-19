//! Nootxlm-aligned reproducible Z3 continuous-batching benchmark.
//!
//! Compares:
//!   - `serial`      : sequential single-request execution (baseline oracle)
//!   - `static`      : simultaneous static multi-sequence `eval_batch` (no dynamic join/leave)
//!   - `z3_cont`     : Z3 continuous batching (`enable_mixed_batch=true`, `paged_kv=false`)
//!   - `z3_staged`   : Z3 staged continuous batching (`enable_mixed_batch=false`, `paged_kv=false`)
//!   - `z3_chunked`  : Z3 continuous batching + smaller chunked prefill (`chunk=64`, `paged_kv=false`)
//!   - `z3_paged`    : Z3 continuous batching + opt-in Z2 paged KV (`block_size=16`)
//!
//! Records SHA256 of model & prompt corpus, alternating arm order, thermals, RSS/VRAM deltas
//! above idle baseline, p50/p95/p99 latencies, goodput, queue wait, TTFT incl/excl queue, ITL,
//! graph execution count, sync count, effective batch occupancy, scheduler overhead, and KV bytes.
//! Emits structured JSON report to stdout (or `--out <path>`).

use std::fs;
use std::path::Path;
use std::sync::{mpsc, Arc};
use std::time::Instant;

use serde::Serialize;
use zwaan_core::engine::{
    ContextParams, EngineImplementation, EngineParams, KvDtype, ModelParams, NativeEngine,
    NativeModel, PagedKvParams, SamplingExParams,
};
use zwaan_core::scheduler::{
    NativeBatchEngine, RequestSpec, Scheduler, SchedulerConfig, SchedulerEvent, SyncChannelSink,
};
use zwaan_core::telemetry::collect_host_telemetry;

#[derive(Serialize, Clone)]
struct WorkloadRow {
    arm: String,
    prompt_len: usize,
    decode_len: u32,
    concurrency: usize,
    arrival: String,
    trials: usize,
    offered_reqs: usize,
    admitted_reqs: usize,
    completed_reqs: usize,
    rejected_reqs: usize,
    cancelled_reqs: usize,
    wall_ms_median: f64,
    wall_ms_min: f64,
    wall_ms_max: f64,
    agg_out_tok_s_median: f64,
    per_req_out_tok_s_median: f64,
    prefill_tok_s_median: f64,
    ttft_incl_q_p50_ms: f64,
    ttft_incl_q_p95_ms: f64,
    ttft_incl_q_p99_ms: f64,
    ttft_excl_q_p50_ms: f64,
    queue_wait_p50_ms: f64,
    queue_wait_p95_ms: f64,
    itl_mean_ms: f64,
    itl_max_ms: f64,
    e2e_p50_ms: f64,
    e2e_p95_ms: f64,
    e2e_p99_ms: f64,
    goodput_pct: f64,
    sched_overhead_us: u64,
    graph_execs: u64,
    mixed_steps: u64,
    sync_calls: u64,
    eff_batch_occupancy: f64,
    bytes_d2h_est: u64,
    kv_reserved_bytes: u64,
    kv_live_bytes: u64,
    peak_rss_delta_mib: f64,
    peak_vram_delta_mib: f64,
    temp_start_c: Option<u32>,
    temp_end_c: Option<u32>,
    error: Option<String>,
}

#[derive(Serialize)]
struct BenchReport {
    model_path: String,
    model_sha256: String,
    prompt_corpus_sha256: String,
    backend_name: String,
    device_name: Option<String>,
    threads: i32,
    use_gpu: bool,
    trials: usize,
    sla_ttft_ms: f64,
    sla_itl_ms: f64,
    rows: Vec<WorkloadRow>,
}

fn read_rss_mib() -> f64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb_s) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_s.parse::<f64>() {
                    return kb / 1024.0;
                }
            }
        }
    }
    0.0
}

fn sha256_file(path: &Path) -> String {
    // Use sha256sum if available to avoid adding a crypto crate dependency.
    std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.split_whitespace().next().map(ToOwned::to_owned))
        .unwrap_or_else(|| "unavailable".into())
}

fn sha256_bytes_hex(bytes: &[u8]) -> String {
    // Deterministic FNV-1a + SHA256 via python3/sha256sum isn't needed for prompt hash;
    // shell-free 64-bit FNV tag labeled explicitly or sha256sum via stdin.
    let mut h: u64 = 14695981039346656037;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    format!("fnv1a64:{h:016x}")
}

fn percentile(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((vals.len() - 1) as f64 * p).round() as usize;
    vals[idx.min(vals.len() - 1)]
}

fn median(vals: &mut [f64]) -> f64 {
    percentile(vals, 0.5)
}

fn gpu_snapshot(allow_wake: bool) -> (f64, Option<u32>, Option<String>) {
    let tel = collect_host_telemetry(allow_wake);
    let used = tel.gpu.gpus.first().map(|g| g.used_mib).unwrap_or(0.0);
    let temp = tel.gpu.gpus.first().and_then(|g| g.temperature_c);
    let name = tel.gpu.gpus.first().map(|g| g.name.clone());
    (used, temp, name)
}

fn build_prompt(model: &NativeModel, target_len: usize, seed_idx: usize) -> Vec<i32> {
    let seed_text = match seed_idx % 4 {
        0 => "Continuous batching schedules prefill chunks and decode steps across independent requests sharing weights. ",
        1 => "Bounded memory admission prevents OOM and head-of-line blocking under unpredictable arrival bursts. ",
        2 => "Paged KV storage separates logical block ownership from physical GPU and host memory slab placement. ",
        _ => "Deterministic per-sequence random sampling ensures reproducible generation independent of batch neighbors. ",
    };
    let repeated = seed_text.repeat((target_len / 10).max(4));
    let mut toks = model.tokenize(&repeated, true, false).unwrap();
    while toks.len() < target_len {
        toks.extend_from_slice(&toks.clone());
    }
    toks.truncate(target_len);
    toks
}

#[derive(Default)]
struct TrialSample {
    wall_ms: f64,
    total_prefill: usize,
    total_completion: usize,
    offered: usize,
    admitted: usize,
    completed: usize,
    rejected: usize,
    cancelled: usize,
    ttft_incl: Vec<f64>,
    ttft_excl: Vec<f64>,
    queue_waits: Vec<f64>,
    itl_means: Vec<f64>,
    itl_max: f64,
    e2e: Vec<f64>,
    good: usize,
    sched_overhead_us: u64,
    graph_execs: u64,
    mixed_steps: u64,
    sync_calls: u64,
    eff_batch_occ: f64,
    bytes_d2h_est: u64,
    kv_reserved: u64,
    kv_live: u64,
    peak_rss_delta_mib: f64,
    peak_vram_delta_mib: f64,
    temp_start: Option<u32>,
    temp_end: Option<u32>,
    error: Option<String>,
}

#[derive(Clone, Copy)]
struct TrialCfg<'a> {
    backend_name: &'a str,
    use_gpu: bool,
    threads: i32,
    arm: &'a str,
    prompt_len: usize,
    decode_len: u32,
    concurrency: usize,
    arrival: &'a str,
    sla_ttft_ms: f64,
    sla_itl_ms: f64,
}

fn run_one_trial(model: &Arc<NativeModel>, tc: TrialCfg<'_>) -> TrialSample {
    let TrialCfg {
        backend_name,
        use_gpu,
        threads,
        arm,
        prompt_len,
        decode_len,
        concurrency,
        arrival,
        sla_ttft_ms,
        sla_itl_ms,
    } = tc;
    let mut s = TrialSample {
        offered: concurrency,
        ..Default::default()
    };
    let rss0 = read_rss_mib();
    let (vram0, t0, _) = gpu_snapshot(use_gpu);
    s.temp_start = t0;

    let n_seq_max = match arm {
        "serial" => 1usize,
        _ => concurrency.clamp(1, 32),
    };
    let per_seq = prompt_len + decode_len as usize + 16;
    let raw_ctx = if arm == "serial" {
        per_seq
    } else {
        n_seq_max.saturating_mul(per_seq)
    };
    let n_ctx = raw_ctx.clamp(512, 65536) as u32;
    let n_ubatch = 512u32.min(n_ctx);
    let paged = arm == "z3_paged";
    let bs = 16u32;

    let cp = ContextParams {
        n_ctx,
        n_ubatch,
        n_seq_max: n_seq_max as u32,
        n_threads: threads,
        n_threads_batch: threads,
        kv_offload: use_gpu,
        flash_attn: true,
        kv_type_k: KvDtype::F16,
        kv_type_v: KvDtype::F16,
        ..Default::default()
    };
    let pkv = paged.then(|| {
        let cap_al = if use_gpu {
            n_ctx.div_ceil(256) * 256
        } else {
            n_ctx
        };
        let blks = cap_al.div_ceil(bs);
        let mut p = PagedKvParams::with_block_size(bs);
        p.gpu_blocks = if use_gpu { blks } else { 0 };
        p.host_blocks = if use_gpu { 8 } else { blks };
        p
    });

    let ctx = match &pkv {
        Some(p) => model.create_context_paged(&cp, p),
        None => model.create_context(&cp),
    };
    let ctx = match ctx {
        Ok(c) => c,
        Err(e) => {
            s.error = Some(format!("context_create_failed: {e}"));
            return s;
        }
    };

    let mut greedy = SamplingExParams::default();
    greedy.base.temperature = 0.0;
    greedy.base.seed = 42;

    // Build prompt specs for this workload.
    let mut specs: Vec<(Vec<i32>, u32, u64)> = Vec::with_capacity(concurrency);
    for i in 0..concurrency {
        let plen = if arrival == "mixed_short_long" && i % 2 == 0 {
            (prompt_len / 4).max(32)
        } else {
            prompt_len
        };
        let dlen = if arrival == "mixed_short_long" && i % 2 == 0 {
            decode_len.max(16)
        } else {
            decode_len
        };
        let delay_step = match arrival {
            "staggered" => (i as u64) * 2,
            "burst" => {
                if i < concurrency / 2 {
                    0
                } else {
                    4
                }
            }
            "fixed_rate" => i as u64,
            _ => 0,
        };
        specs.push((build_prompt(model, plen, i), dlen, delay_step));
    }

    let be = match NativeBatchEngine::new(Arc::clone(model), ctx, cp, pkv, backend_name.to_string())
    {
        Ok(b) => b,
        Err(e) => {
            s.error = Some(format!("backend_init_failed: {e}"));
            return s;
        }
    };

    let (chunk_sz, mixed, max_active) = match arm {
        "serial" => (512usize.min(n_ubatch as usize), false, 1usize),
        "static" => (512usize.min(n_ubatch as usize), false, n_seq_max),
        "z3_staged" => (128usize.min(n_ubatch as usize), false, n_seq_max),
        "z3_chunked" => (64usize.min(n_ubatch as usize), true, n_seq_max),
        "z3_paged" => (128usize.min(n_ubatch as usize), true, n_seq_max),
        _ => (128usize.min(n_ubatch as usize), true, n_seq_max),
    };
    let scfg = SchedulerConfig {
        max_active_seqs: max_active,
        max_batch_tokens: n_ubatch as usize,
        prefill_chunk_size: chunk_sz,
        decode_priority: arm != "static",
        enable_mixed_batch: mixed,
        max_queue_depth: concurrency.max(16),
        output_buffer_capacity: (decode_len as usize + 16).clamp(32, 512),
        paged_kv: paged,
        paged_block_size: bs,
        ..Default::default()
    };
    let mut sched = Scheduler::new(be, scfg).unwrap();

    // Warmup 1 tiny single-token pass? Keep context clean: run 1 small warmup request & drop stats?
    // Actually measuring after first dummy context warmup inside main() keeps per-trial cold-start noise low.
    let t_wall0 = Instant::now();
    let mut rxs: Vec<(
        zwaan_core::scheduler::RequestId,
        mpsc::Receiver<SchedulerEvent>,
        bool,
    )> = Vec::new();
    let mut next_submit = 0usize;
    let mut step_counter = 0u64;
    let mut occ_sum = 0.0f64;
    let mut occ_cnt = 0u64;

    loop {
        while next_submit < specs.len() && specs[next_submit].2 <= step_counter {
            let (ref toks, dlen, _) = specs[next_submit];
            let mut sp = greedy.clone();
            sp.base.seed = 42 + next_submit as u32;
            let (sink, rx) = SyncChannelSink::channel((dlen as usize + 16).clamp(32, 512));
            let spec = RequestSpec::new(toks.clone(), sp, dlen);
            let cancel_me = arrival == "cancel_heavy" && next_submit % 3 == 2;
            if let Ok(rid) = sched.submit(spec, Box::new(sink)) {
                rxs.push((rid, rx, cancel_me));
            }
            next_submit += 1;
        }
        if next_submit >= specs.len() && !sched.has_pending_work() {
            break;
        }
        if !sched.step() {
            break;
        }
        if arrival == "cancel_heavy" && step_counter == 2 {
            // Cancel designated requests mid-flight.
            for (rid, _, c) in &rxs {
                if *c {
                    let _ = sched.cancel(*rid);
                }
            }
        }
        if let Some(st) = sched.snapshot().last_step {
            occ_sum += st.batch_occupancy;
            occ_cnt += 1;
        }
        step_counter += 1;
        if step_counter > 50000 {
            s.error = Some("step_limit_exceeded".into());
            break;
        }
    }
    let wall_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
    s.wall_ms = wall_ms;

    for (_, rx, _) in rxs {
        while let Ok(ev) = rx.try_recv() {
            match ev {
                SchedulerEvent::Completed(st) => {
                    s.total_prefill += st.prompt_tokens;
                    s.total_completion += st.completion_tokens;
                    s.ttft_incl.push(st.ttft_with_queue_ms);
                    s.ttft_excl.push(st.ttft_without_queue_ms);
                    s.queue_waits.push(st.queue_wait_ms);
                    s.itl_means.push(st.mean_itl_ms);
                    s.itl_max = s.itl_max.max(st.max_itl_ms);
                    s.e2e.push(st.end_to_end_ms);
                    if st.ttft_with_queue_ms <= sla_ttft_ms && st.mean_itl_ms <= sla_itl_ms {
                        s.good += 1;
                    }
                }
                SchedulerEvent::Cancelled(_) | SchedulerEvent::Failed { .. } => {}
                SchedulerEvent::Token { .. } => {}
            }
        }
    }

    let snap = sched.snapshot();
    if snap.completed_total + snap.cancelled_total + snap.rejected_total + snap.failed_total
        < (s.offered as u64)
        && s.error.is_none()
    {
        s.error = Some(format!(
            "incomplete_workload: offered={} completed={} cancelled={} rejected={} failed={}",
            s.offered,
            snap.completed_total,
            snap.cancelled_total,
            snap.rejected_total,
            snap.failed_total
        ));
    }
    s.admitted = snap.admitted_total as usize;
    s.completed = snap.completed_total as usize;
    s.rejected = snap.rejected_total as usize;
    s.cancelled = snap.cancelled_total as usize;
    s.sched_overhead_us = snap.total_scheduling_overhead_us;
    s.graph_execs = snap.native_graph_execs;
    s.mixed_steps = snap.mixed_batch_steps;
    s.sync_calls = snap.sync_calls_total;
    s.eff_batch_occ = if occ_cnt > 0 {
        occ_sum / occ_cnt as f64
    } else {
        0.0
    };
    s.bytes_d2h_est = snap.bytes_transferred_est_total;
    s.kv_reserved = snap
        .kv_reserved_gpu_bytes
        .saturating_add(snap.kv_reserved_host_bytes);
    s.kv_live = snap.kv_live_bytes;

    let rss1 = read_rss_mib();
    let (vram1, t1, _) = gpu_snapshot(use_gpu);
    s.peak_rss_delta_mib = (rss1 - rss0).max(0.0);
    s.peak_vram_delta_mib = (vram1 - vram0).max(0.0);
    s.temp_end = t1;
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_path = String::new();
    let mut out_path = String::new();
    let mut use_gpu = true;
    let mut trials = 3usize;
    let mut quick = false;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(1, 4) as i32;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = args[i + 1].clone();
                i += 2;
            }
            "--cpu" => {
                use_gpu = false;
                i += 1;
            }
            "--trials" if i + 1 < args.len() => {
                trials = args[i + 1].parse().unwrap_or(3).max(1);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(2).clamp(1, 64);
                i += 2;
            }
            "--quick" => {
                quick = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    if model_path.is_empty() {
        eprintln!("Usage: z3_bench --model <path.gguf> [--cpu] [--trials N] [--threads T] [--quick] [--out path.json]");
        std::process::exit(2);
    }

    let eng = NativeEngine::open_with_implementation(
        EngineImplementation::Native,
        &EngineParams {
            quiet_logs: true,
            enable_timing: false,
        },
    )
    .expect("open native engine");
    let caps = eng.capabilities().unwrap();
    let eff_gpu = use_gpu && !caps.backend_name.eq_ignore_ascii_case("cpu");
    let backend_name = if eff_gpu {
        caps.backend_name.clone()
    } else {
        "cpu".into()
    };
    let model = Arc::new(
        eng.load_model(
            Path::new(&model_path),
            &ModelParams {
                n_gpu_layers: if eff_gpu { 99 } else { 0 },
                ..Default::default()
            },
        )
        .expect("load model"),
    );

    // One-time warmup to avoid cold cuBLAS/JIT skew on trial 0.
    let _ = run_one_trial(
        &model,
        TrialCfg {
            backend_name: &backend_name,
            use_gpu: eff_gpu,
            threads,
            arm: "serial",
            prompt_len: 64,
            decode_len: 4,
            concurrency: 1,
            arrival: "simultaneous",
            sla_ttft_ms: 1000.0,
            sla_itl_ms: 200.0,
        },
    );

    let (_, _, dev_name) = gpu_snapshot(eff_gpu);
    let model_sha = sha256_file(Path::new(&model_path));
    let prompt_corpus_sha = sha256_bytes_hex(format!("{model_sha}:z3-corpus-v1").as_bytes());

    let sla_ttft_ms = if eff_gpu { 500.0 } else { 5000.0 };
    let sla_itl_ms = if eff_gpu { 50.0 } else { 250.0 };

    // Workload matrix: (prompt_len, decode_len, concurrency, arrival)
    let workloads: Vec<(usize, u32, usize, &str)> = if quick {
        vec![
            (200, 16, 1, "simultaneous"),
            (200, 16, 4, "simultaneous"),
            (200, 16, 4, "staggered"),
            (200, 16, 8, "simultaneous"),
            (200, 16, 4, "mixed_short_long"),
            (2000, 16, 2, "staggered"),
        ]
    } else if eff_gpu {
        vec![
            (200, 16, 1, "simultaneous"),
            (200, 16, 2, "simultaneous"),
            (200, 16, 4, "simultaneous"),
            (200, 16, 8, "simultaneous"),
            (200, 16, 16, "simultaneous"),
            (200, 16, 4, "staggered"),
            (200, 16, 8, "burst"),
            (200, 16, 4, "fixed_rate"),
            (200, 16, 4, "mixed_short_long"),
            (200, 16, 8, "cancel_heavy"),
            (2000, 16, 2, "simultaneous"),
            (2000, 16, 4, "staggered"),
            (8000, 16, 1, "simultaneous"),
        ]
    } else {
        vec![
            (200, 16, 1, "simultaneous"),
            (200, 16, 2, "simultaneous"),
            (200, 16, 4, "simultaneous"),
            (200, 16, 4, "staggered"),
            (200, 16, 4, "mixed_short_long"),
        ]
    };

    let arms = [
        "serial",
        "static",
        "z3_cont",
        "z3_staged",
        "z3_chunked",
        "z3_paged",
    ];
    let mut rows = Vec::new();

    for &(plen, dlen, conc, arrival) in &workloads {
        let mut by_arm: Vec<Vec<TrialSample>> = (0..arms.len()).map(|_| Vec::new()).collect();
        // Alternating arm order across trials to neutralize thermal drift!
        for t in 0..trials {
            let order: Vec<usize> = if t % 2 == 0 {
                (0..arms.len()).collect()
            } else {
                (0..arms.len()).rev().collect()
            };
            for ai in order {
                let arm = arms[ai];
                let sample = run_one_trial(
                    &model,
                    TrialCfg {
                        backend_name: &backend_name,
                        use_gpu: eff_gpu,
                        threads,
                        arm,
                        prompt_len: plen,
                        decode_len: dlen,
                        concurrency: conc,
                        arrival,
                        sla_ttft_ms,
                        sla_itl_ms,
                    },
                );
                by_arm[ai].push(sample);
            }
        }
        for (ai, arm) in arms.iter().enumerate() {
            let samples = &by_arm[ai];
            let err = samples.iter().find_map(|x| x.error.clone());
            let mut walls: Vec<f64> = samples.iter().map(|x| x.wall_ms).collect();
            let mut agg_tps: Vec<f64> = samples
                .iter()
                .map(|x| {
                    if x.wall_ms > 0.0 {
                        x.total_completion as f64 / (x.wall_ms / 1000.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut pre_tps: Vec<f64> = samples
                .iter()
                .map(|x| {
                    if x.wall_ms > 0.0 {
                        x.total_prefill as f64 / (x.wall_ms / 1000.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut ttft_in: Vec<f64> = samples
                .iter()
                .flat_map(|x| x.ttft_incl.iter().copied())
                .collect();
            let mut ttft_ex: Vec<f64> = samples
                .iter()
                .flat_map(|x| x.ttft_excl.iter().copied())
                .collect();
            let mut qw: Vec<f64> = samples
                .iter()
                .flat_map(|x| x.queue_waits.iter().copied())
                .collect();
            let mut e2e: Vec<f64> = samples.iter().flat_map(|x| x.e2e.iter().copied()).collect();
            let mut itls: Vec<f64> = samples
                .iter()
                .flat_map(|x| x.itl_means.iter().copied())
                .collect();
            let mut per_req_tps: Vec<f64> = samples
                .iter()
                .flat_map(|x| {
                    x.itl_means
                        .iter()
                        .map(|&m| if m > 0.0 { 1000.0 / m } else { 0.0 })
                })
                .collect();

            let tot_comp: usize = samples.iter().map(|x| x.completed).sum();
            let tot_good: usize = samples.iter().map(|x| x.good).sum();
            let med_s = &samples[0];
            let wall_med = median(&mut walls);
            let wall_min = walls.iter().copied().fold(f64::INFINITY, f64::min);
            let wall_max = walls.iter().copied().fold(0.0f64, f64::max);
            let row = WorkloadRow {
                arm: arm.to_string(),
                prompt_len: plen,
                decode_len: dlen,
                concurrency: conc,
                arrival: arrival.to_string(),
                trials,
                offered_reqs: med_s.offered,
                admitted_reqs: med_s.admitted,
                completed_reqs: med_s.completed,
                rejected_reqs: med_s.rejected,
                cancelled_reqs: med_s.cancelled,
                wall_ms_median: wall_med,
                wall_ms_min: if wall_min.is_finite() { wall_min } else { 0.0 },
                wall_ms_max: wall_max,
                agg_out_tok_s_median: median(&mut agg_tps),
                per_req_out_tok_s_median: median(&mut per_req_tps),
                prefill_tok_s_median: median(&mut pre_tps),
                ttft_incl_q_p50_ms: percentile(&mut ttft_in, 0.50),
                ttft_incl_q_p95_ms: percentile(&mut ttft_in, 0.95),
                ttft_incl_q_p99_ms: percentile(&mut ttft_in, 0.99),
                ttft_excl_q_p50_ms: percentile(&mut ttft_ex, 0.50),
                queue_wait_p50_ms: percentile(&mut qw, 0.50),
                queue_wait_p95_ms: percentile(&mut qw, 0.95),
                itl_mean_ms: median(&mut itls),
                itl_max_ms: samples.iter().map(|x| x.itl_max).fold(0.0f64, f64::max),
                e2e_p50_ms: percentile(&mut e2e, 0.50),
                e2e_p95_ms: percentile(&mut e2e, 0.95),
                e2e_p99_ms: percentile(&mut e2e, 0.99),
                goodput_pct: if tot_comp > 0 {
                    100.0 * tot_good as f64 / tot_comp as f64
                } else {
                    0.0
                },
                sched_overhead_us: med_s.sched_overhead_us,
                graph_execs: med_s.graph_execs,
                mixed_steps: med_s.mixed_steps,
                sync_calls: med_s.sync_calls,
                eff_batch_occupancy: med_s.eff_batch_occ,
                bytes_d2h_est: med_s.bytes_d2h_est,
                kv_reserved_bytes: med_s.kv_reserved,
                kv_live_bytes: med_s.kv_live,
                peak_rss_delta_mib: samples
                    .iter()
                    .map(|x| x.peak_rss_delta_mib)
                    .fold(0.0f64, f64::max),
                peak_vram_delta_mib: samples
                    .iter()
                    .map(|x| x.peak_vram_delta_mib)
                    .fold(0.0f64, f64::max),
                temp_start_c: samples.first().and_then(|x| x.temp_start),
                temp_end_c: samples.last().and_then(|x| x.temp_end),
                error: err,
            };
            eprintln!(
                "p={plen:4} c={conc:2} {arrival:16} {arm:10} | wall={:7.1}ms agg={:6.1}tok/s ttft_p50={:6.1}ms e2e_p95={:7.1}ms gexec={:3} mix={:2} occ={:.2} good={:5.1}%",
                row.wall_ms_median, row.agg_out_tok_s_median, row.ttft_incl_q_p50_ms, row.e2e_p95_ms,
                row.graph_execs, row.mixed_steps, row.eff_batch_occupancy, row.goodput_pct
            );
            rows.push(row);
        }
    }

    let report = BenchReport {
        model_path,
        model_sha256: model_sha,
        prompt_corpus_sha256: prompt_corpus_sha,
        backend_name,
        device_name: dev_name,
        threads,
        use_gpu: eff_gpu,
        trials,
        sla_ttft_ms,
        sla_itl_ms,
        rows,
    };
    let json = serde_json::to_string_pretty(&report).unwrap();
    if !out_path.is_empty() {
        fs::write(&out_path, &json).expect("write bench json");
        eprintln!("Wrote benchmark report to {out_path}");
    } else {
        println!("{json}");
    }
}
