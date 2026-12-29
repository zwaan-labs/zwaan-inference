//! Universal hardware & model auto-tuner (`argus tune`).
//!
//! Spawns isolated ephemeral `llama-server` instances with RAII cleanup (`setpgid`,
//! `PR_SET_PDEATHSIG`, `nice(5)`), evaluates quality-preserving candidates, enforces
//! swap/OOM/thermal/noise gates, and persists winning entries atomically to `calibration_store.json`.

pub mod candidates;
pub use candidates::read_swap_used_mib;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::Client;
use serde_json::{json, Value};
use zwaan_core::calibration::{
    build_calibration_key_for_config, default_calibration_store_path, CalibrationEntry,
    CalibrationStore,
};
use zwaan_core::command::{plan_llama_server_launch, resolve_llama_server_binary, LaunchPlan};
use zwaan_core::config::{AutoOrBool, P3BuffersSetting, ZwaanConfig, QUALITY_MODES, TUNING_MODES};
use zwaan_core::gguf::{inspect_gguf_layout, GgufLayout};
use zwaan_core::hw_discovery::discover_hardware_profile;
use zwaan_core::model_registry::match_mmproj_for_model;
use zwaan_core::telemetry::{collect_host_telemetry, read_ram_metrics};

use crate::bench::{run_embedding_call, run_streaming_call, summarize_stats, StreamCallParams};
use candidates::{
    generate_candidates, measure_ddr_bandwidth_gbs, select_winner_with_gates, CandidateEval,
    TuneCandidate,
};

const MAX_SWAP_DELTA_MIB: f64 = 64.0;
const THERMAL_ABS_LIMIT_C: u32 = 83;
const THERMAL_RISE_LIMIT_C: u32 = 12;

pub struct TuneOptions {
    pub cfg_path: PathBuf,
    pub repo_root: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub mode: String,
    pub quality_mode: String,
    pub num_ctx: Option<u32>,
    pub kv_cache_type: Option<String>,
    pub vram_profile: Option<String>,
    pub device: Option<String>,
    pub no_vision: bool,
    pub store_path: Option<PathBuf>,
    pub out_path: Option<PathBuf>,
    pub as_json: bool,
}

/// RAII guard for ephemeral calibration/benchmark `llama-server` processes.
pub(crate) struct TempServerGuard {
    child: Option<Child>,
    log_path: PathBuf,
}

impl TempServerGuard {
    pub(crate) fn spawn(plan: &LaunchPlan, log_path: PathBuf) -> Result<Self, String> {
        let log_f = File::create(&log_path)
            .map_err(|e| format!("failed creating tune log {}: {e}", log_path.display()))?;
        let stderr_f = log_f
            .try_clone()
            .map_err(|e| format!("failed cloning tune log fd: {e}"))?;
        let mut cmd = Command::new(&plan.binary);
        if plan.argv.len() > 1 {
            cmd.args(&plan.argv[1..]);
        }
        for (k, v) in &plan.env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(log_f))
            .stderr(Stdio::from(stderr_f));
        // SAFETY: Closure only invokes async-signal-safe OS calls (`setpgid`, `prctl`, `nice`) with no allocations, locks, or Rust unwinding.
        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                #[cfg(target_os = "linux")]
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                libc::nice(5);
                Ok(())
            });
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("failed spawning {}: {e}", plan.binary))?;
        Ok(Self {
            child: Some(child),
            log_path,
        })
    }

    pub(crate) fn try_exited(&mut self) -> Option<String> {
        if let Some(ref mut c) = self.child {
            if let Ok(Some(st)) = c.try_wait() {
                return Some(format!("exited early ({st})"));
            }
        }
        None
    }

    pub(crate) fn stop_now(&mut self) {
        if let Some(mut c) = self.child.take() {
            #[cfg(unix)]
            {
                let pid = c.id() as i32;
                if pid > 1 {
                    // SAFETY: `pid > 1` belongs to the spawned child whose process group was set via `setpgid(0, 0)`.
                    unsafe {
                        if libc::kill(-pid, libc::SIGTERM) != 0 {
                            libc::kill(pid, libc::SIGTERM);
                        }
                    }
                }
                let deadline = Instant::now() + Duration::from_secs(8);
                while Instant::now() < deadline {
                    if let Ok(Some(_)) = c.try_wait() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(80));
                }
                if c.try_wait().ok().flatten().is_none() {
                    if pid > 1 {
                        // SAFETY: `pid > 1` is still alive past the shutdown deadline; send `SIGKILL` to its process group.
                        unsafe {
                            libc::kill(-pid, libc::SIGKILL);
                        }
                    }
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
            #[cfg(not(unix))]
            {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        let _ = fs::remove_file(&self.log_path);
    }
}

impl Drop for TempServerGuard {
    fn drop(&mut self) {
        self.stop_now();
    }
}

pub(crate) fn pick_ephemeral_port() -> Result<u16, String> {
    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(|e| format!("ephemeral port bind failed: {e}"))?;
    Ok(listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?
        .port())
}

fn current_gpu_temp_c() -> Option<u32> {
    discover_hardware_profile(true)
        .primary_gpu()
        .and_then(|g| g.temperature_c)
}

async fn evaluate_candidate(
    client: &Client,
    base_cfg: &ZwaanConfig,
    cand: &TuneCandidate,
    layout: &GgufLayout,
    repo_root: Option<&Path>,
    repeats: usize,
) -> CandidateEval {
    let is_embed = layout.capabilities.embedding.is_embedding_only;
    let score_unit = if is_embed { "req/s" } else { "tok/s" }.to_string();
    let swap_start = read_swap_used_mib();
    let temp_start = current_gpu_temp_c();
    let mut temp_peak = temp_start;

    let fail_eval = |reason: String, launch_ms: u64, tp: Option<u32>| CandidateEval {
        candidate: cand.clone(),
        accepted: false,
        rejected_reason: Some(reason),
        score_primary: 0.0,
        score_unit: score_unit.clone(),
        decode_tok_s: None,
        prompt_tok_s: None,
        embed_req_s: None,
        swap_delta_mib: (read_swap_used_mib() - swap_start).max(0.0),
        temp_start_c: temp_start,
        temp_peak_c: tp,
        thermal_drift: false,
        launch_ms,
    };

    let port = match pick_ephemeral_port() {
        Ok(p) => p,
        Err(e) => return fail_eval(e, 0, temp_peak),
    };
    let mut ccfg = base_cfg.clone();
    ccfg.llama_server_port = port;
    ccfg.calibration_store_path = Some("none".into());
    ccfg.slot_cache_enabled = false;
    ccfg.n_gpu_layers = cand.n_gpu_layers;
    ccfg.load_mode = cand.load_mode.clone();
    ccfg.no_host = cand.no_host;
    ccfg.threads = cand.threads;
    ccfg.threads_batch = cand.threads_batch;
    ccfg.ubatch_size = cand.ubatch_size;
    if let Some(pb) = cand.p3_buffers {
        ccfg.p3_buffers = P3BuffersSetting::Num(pb);
    }
    if let Some(nm) = cand.no_mmproj_offload {
        ccfg.no_mmproj_offload = AutoOrBool::Bool(nm);
    }

    let tel = collect_host_telemetry(true);
    let ram_mib = read_ram_metrics().map(|r| r.available_mib);
    let mut plan = match plan_llama_server_launch(&ccfg, &tel.gpu, ram_mib, repo_root) {
        Ok(p) => p,
        Err(e) => return fail_eval(format!("plan error: {e}"), 0, temp_peak),
    };
    if let Some(rs) = cand.rs_gpu_opt {
        plan.env
            .insert("ARGUS_RS_GPU_OPT".into(), if rs { "1" } else { "0" }.into());
    }
    if cand.cuda_graph_disable == Some(true) {
        plan.env
            .insert("GGML_CUDA_DISABLE_GRAPHS".into(), "1".into());
    } else {
        plan.env.remove("GGML_CUDA_DISABLE_GRAPHS");
    }

    let log_path =
        std::env::temp_dir().join(format!("argus-tune-{}-{}.log", std::process::id(), cand.id));
    let t_spawn = Instant::now();
    let mut guard = match TempServerGuard::spawn(&plan, log_path) {
        Ok(g) => g,
        Err(e) => return fail_eval(e, 0, temp_peak),
    };

    let base_url = format!("http://127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(75);
    let mut ready = false;
    while Instant::now() < deadline {
        if let Some(reason) = guard.try_exited() {
            return fail_eval(reason, t_spawn.elapsed().as_millis() as u64, temp_peak);
        }
        if let Ok(r) = client
            .get(format!("{base_url}/health"))
            .timeout(Duration::from_millis(800))
            .send()
            .await
        {
            if r.status().is_success() {
                ready = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let launch_ms = t_spawn.elapsed().as_millis() as u64;
    if !ready {
        return fail_eval("health timeout (75s)".into(), launch_ms, temp_peak);
    }

    let mut decode_samples = Vec::with_capacity(repeats);
    let mut prompt_samples = Vec::with_capacity(repeats);
    let mut embed_samples = Vec::with_capacity(repeats);

    if is_embed {
        let _ = run_embedding_call(client, &base_url, None, "ARGUS warmup text").await;
        for r in 0..repeats {
            let txt = format!(
                "ARGUS hardware calibration embedding sample #{r}: dense, MoE, and SSM runtime."
            );
            match run_embedding_call(client, &base_url, None, &txt).await {
                Ok(m) => {
                    embed_samples.push(if m.wall_ms > 0.0 {
                        1000.0 / m.wall_ms
                    } else {
                        0.0
                    });
                }
                Err(e) => {
                    return fail_eval(format!("embedding call failed: {e}"), launch_ms, temp_peak);
                }
            }
            if let Some(t) = current_gpu_temp_c() {
                temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
            }
        }
    } else {
        let moe_k = layout
            .capabilities
            .has_routed_moe()
            .then_some(layout.capabilities.experts.expert_used_default as u32)
            .filter(|&k| k > 0);
        if let Err(e) = run_streaming_call(
            client,
            StreamCallParams {
                base_url: &base_url,
                api_token: None,
                prompt: "Explain PCIe bandwidth in one sentence.",
                moe_top_k: moe_k,
                gen_tokens: 16,
                thinking: false,
                cache_prompt: false,
            },
        )
        .await
        {
            return fail_eval(format!("warmup failed: {e}"), launch_ms, temp_peak);
        }
        for r in 0..repeats {
            let prompt = format!(
                "[tune:{r}] Modern heterogeneous inference coordinates GPU compute, PCIe DMA, and DDR4 memory bandwidth across dense, hybrid, and sparse expert layers. Summarize the key scheduling tradeoff concisely."
            );
            match run_streaming_call(
                client,
                StreamCallParams {
                    base_url: &base_url,
                    api_token: None,
                    prompt: &prompt,
                    moe_top_k: moe_k,
                    gen_tokens: 32,
                    thinking: false,
                    cache_prompt: false,
                },
            )
            .await
            {
                Ok(m) => {
                    decode_samples.push(m.decode_tok_s);
                    prompt_samples.push(m.prompt_tok_s);
                }
                Err(e) => {
                    return fail_eval(format!("decode sample failed: {e}"), launch_ms, temp_peak);
                }
            }
            if let Some(t) = current_gpu_temp_c() {
                temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
            }
        }
    }

    guard.stop_now();
    let swap_delta = (read_swap_used_mib() - swap_start).max(0.0);
    let thermal_drift = temp_peak.is_some_and(|p| {
        p >= THERMAL_ABS_LIMIT_C
            || temp_start.is_some_and(|s| p.saturating_sub(s) >= THERMAL_RISE_LIMIT_C)
    });
    if swap_delta > MAX_SWAP_DELTA_MIB {
        return CandidateEval {
            candidate: cand.clone(),
            accepted: false,
            rejected_reason: Some(format!(
                "swap_thrash (+{swap_delta:.1} MiB > {MAX_SWAP_DELTA_MIB} MiB)"
            )),
            score_primary: 0.0,
            score_unit,
            decode_tok_s: None,
            prompt_tok_s: None,
            embed_req_s: None,
            swap_delta_mib: swap_delta,
            temp_start_c: temp_start,
            temp_peak_c: temp_peak,
            thermal_drift,
            launch_ms,
        };
    }

    if is_embed {
        let es = summarize_stats(&embed_samples);
        CandidateEval {
            candidate: cand.clone(),
            accepted: true,
            rejected_reason: None,
            score_primary: es.median,
            score_unit,
            decode_tok_s: None,
            prompt_tok_s: None,
            embed_req_s: Some(es),
            swap_delta_mib: swap_delta,
            temp_start_c: temp_start,
            temp_peak_c: temp_peak,
            thermal_drift,
            launch_ms,
        }
    } else {
        let ds = summarize_stats(&decode_samples);
        let ps = summarize_stats(&prompt_samples);
        CandidateEval {
            candidate: cand.clone(),
            accepted: true,
            rejected_reason: None,
            score_primary: ds.median,
            score_unit,
            decode_tok_s: Some(ds),
            prompt_tok_s: Some(ps),
            embed_req_s: None,
            swap_delta_mib: swap_delta,
            temp_start_c: temp_start,
            temp_peak_c: temp_peak,
            thermal_drift,
            launch_ms,
        }
    }
}

pub async fn run_tune(opts: TuneOptions) -> i32 {
    if !TUNING_MODES.contains(&opts.mode.as_str()) {
        eprintln!(
            "Geçersiz --mode {:?} (izin verilen: {})",
            opts.mode,
            TUNING_MODES.join(", ")
        );
        return 2;
    }
    if !QUALITY_MODES.contains(&opts.quality_mode.as_str()) {
        eprintln!(
            "Geçersiz --quality-mode {:?} (izin verilen: {})",
            opts.quality_mode,
            QUALITY_MODES.join(", ")
        );
        return 2;
    }

    let mut cfg = match ZwaanConfig::load_or_default(&opts.cfg_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Config hatası: {e}");
            return 1;
        }
    };
    if let Some(m) = opts.model {
        cfg.mmproj = match_mmproj_for_model(&m);
        cfg.llama_server_model = Some(m.to_string_lossy().into_owned());
    }
    if let Some(c) = opts.num_ctx {
        cfg.num_ctx = c;
    }
    if let Some(kv) = opts.kv_cache_type {
        cfg.kv_cache_type = kv;
    }
    if let Some(vp) = opts.vram_profile {
        cfg.vram_profile = vp;
    }
    if let Some(dev) = opts.device {
        cfg.device_mode = dev;
    }
    if opts.no_vision {
        cfg.vision_enabled = false;
    }
    cfg.quality_mode = opts.quality_mode.clone();

    let Some(model_str) = cfg.llama_server_model.clone() else {
        eprintln!("Tune için --model veya config.json içinde llama_server_model gerekli.");
        return 1;
    };
    let model_p = PathBuf::from(&model_str);
    let layout = match inspect_gguf_layout(&model_p, false) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("GGUF inceleme hatası: {e}");
            return 1;
        }
    };

    let allow_wake = opts.mode != "safe";
    let hw = discover_hardware_profile(allow_wake);
    let ddr_bw_gbs = measure_ddr_bandwidth_gbs();
    let pcie_bw_gbs = hw.primary_gpu().map(|g| g.pcie_max_bw_gbs);

    let bin =
        resolve_llama_server_binary(cfg.llama_server_bin.as_deref(), opts.repo_root.as_deref());
    let tel = collect_host_telemetry(allow_wake);
    let ram_mib = read_ram_metrics().map(|r| r.available_mib);

    let mut safe_cfg = cfg.clone();
    safe_cfg.calibration_store_path = Some("none".into());
    let safe_plan =
        match plan_llama_server_launch(&safe_cfg, &tel.gpu, ram_mib, opts.repo_root.as_deref()) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Safe plan hatası: {e}");
                return 1;
            }
        };

    // Key any calibrations to effective values rather than the auto setting sentinels.
    if let Some(effective) = &safe_plan.effective_memory_config {
        cfg.num_ctx = effective.num_ctx;
        cfg.kv_cache_type.clone_from(&effective.kv_cache_type);
    }
    let vision_active = cfg.vision_enabled && cfg.mmproj.is_some();
    let cal_key = build_calibration_key_for_config(
        &cfg,
        &hw,
        &model_p,
        &layout,
        Path::new(&bin),
        vision_active,
        0.0,
    );

    if opts.mode == "safe" {
        let report = json!({
            "mode": "safe",
            "quality_mode": opts.quality_mode,
            "model": model_str,
            "architecture_class": layout.capabilities.architecture_class_label(),
            "calibration_key_id": cal_key.canonical_id(),
            "calibration_key": cal_key,
            "measured_ddr_bw_gbs": ddr_bw_gbs,
            "pcie_max_bw_gbs": pcie_bw_gbs,
            "safe_plan": safe_plan,
        });
        if let Some(ref out_p) = opts.out_path {
            if let Some(p) = out_p.parent() {
                let _ = fs::create_dir_all(p);
            }
            let _ = fs::write(out_p, serde_json::to_string_pretty(&report).unwrap() + "\n");
        }
        if opts.as_json {
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        } else {
            println!(
                "Zwaan Tune [safe] | {} ({}) | DDR={ddr_bw_gbs:.1} GB/s | PCIe max={:.1} GB/s",
                model_p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&model_str),
                layout.capabilities.architecture_class_label(),
                pcie_bw_gbs.unwrap_or(0.0)
            );
            println!("  Plan: {}", safe_plan.summary);
        }
        return 0;
    }

    let candidates = generate_candidates(&layout, &hw, &safe_plan, &opts.mode, &opts.quality_mode);
    let repeats = if opts.mode == "comprehensive" { 5 } else { 3 };
    let client = Client::new();
    let mut evals = Vec::with_capacity(candidates.len());

    if !opts.as_json {
        println!(
            "Zwaan Tune [{}] | {} ({}) | DDR={ddr_bw_gbs:.1} GB/s | {} aday (repeats={repeats})",
            opts.mode,
            model_p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&model_str),
            layout.capabilities.architecture_class_label(),
            candidates.len()
        );
    }

    for cand in &candidates {
        if !opts.as_json {
            eprintln!("  -> ölçülüyor: {} [{}]", cand.id, cand.label);
        }
        let ev = evaluate_candidate(
            &client,
            &cfg,
            cand,
            &layout,
            opts.repo_root.as_deref(),
            repeats,
        )
        .await;
        if !opts.as_json {
            if ev.accepted {
                eprintln!(
                    "     OK: {:.2} {} (swap +{:.1} MiB, temp={:?}C, launch={}ms)",
                    ev.score_primary,
                    ev.score_unit,
                    ev.swap_delta_mib,
                    ev.temp_peak_c,
                    ev.launch_ms
                );
            } else {
                eprintln!(
                    "     RED: {}",
                    ev.rejected_reason.as_deref().unwrap_or("unknown")
                );
            }
        }
        evals.push(ev);
    }

    let (win_idx, noise_limited, thermal_drift, notes) = select_winner_with_gates(&evals);
    let winner = &evals[win_idx];
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let entry = CalibrationEntry {
        key: cal_key.clone(),
        tuning_mode: opts.mode.clone(),
        quality_mode: opts.quality_mode.clone(),
        n_gpu_layers: winner.candidate.n_gpu_layers,
        n_cpu_moe: None,
        threads: winner.candidate.threads,
        threads_batch: winner.candidate.threads_batch,
        cpu_mask: None,
        batch_size: None,
        ubatch_size: winner.candidate.ubatch_size,
        load_mode: winner.candidate.load_mode.clone(),
        no_host: winner.candidate.no_host,
        p3_buffers: winner.candidate.p3_buffers,
        p3_coalesce: None,
        min_tokens_by_k: BTreeMap::new(),
        kv_offload: None,
        rs_gpu_opt: winner.candidate.rs_gpu_opt,
        no_mmproj_offload: winner.candidate.no_mmproj_offload,
        cuda_graph_disable: winner.candidate.cuda_graph_disable,
        measured_ddr_bw_gbs: Some(ddr_bw_gbs),
        measured_pcie_bw_gbs: pcie_bw_gbs,
        measured_decode_tok_s: winner.decode_tok_s.as_ref().map(|s| s.median),
        measured_prefill_tok_s: winner.prompt_tok_s.as_ref().map(|s| s.median),
        noise_limited,
        thermal_drift,
        updated_at_epoch_s: now_s,
        notes: notes.clone(),
    };

    let store_path = opts
        .store_path
        .unwrap_or_else(default_calibration_store_path);
    let mut store = CalibrationStore::load_with_recovery(&store_path);
    store.upsert(entry.clone());
    if let Err(e) = store.save_atomic(&store_path) {
        eprintln!(
            "CalibrationStore kaydedilemedi ({}): {e}",
            store_path.display()
        );
        return 1;
    }

    let report: Value = json!({
        "mode": opts.mode,
        "quality_mode": opts.quality_mode,
        "model": model_str,
        "architecture_class": layout.capabilities.architecture_class_label(),
        "measured_ddr_bw_gbs": ddr_bw_gbs,
        "pcie_max_bw_gbs": pcie_bw_gbs,
        "store_path": store_path.to_string_lossy(),
        "winner_id": winner.candidate.id,
        "noise_limited": noise_limited,
        "thermal_drift": thermal_drift,
        "notes": notes,
        "saved_entry": entry,
        "candidates": evals,
    });

    if let Some(ref out_p) = opts.out_path {
        if let Some(p) = out_p.parent() {
            let _ = fs::create_dir_all(p);
        }
        let _ = fs::write(out_p, serde_json::to_string_pretty(&report).unwrap() + "\n");
    }

    if opts.as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!(
            "Kazanan: {} ({:.2} {}) | noise_limited={} | thermal_drift={}",
            winner.candidate.id,
            winner.score_primary,
            winner.score_unit,
            noise_limited,
            thermal_drift
        );
        println!("  Not: {notes}");
        println!("  Kaydedildi: {}", store_path.display());
    }
    0
}
