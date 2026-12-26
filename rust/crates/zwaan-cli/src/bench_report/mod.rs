//! One-command hardware benchmark and strictly anonymized, shareable JSON/Markdown report
//! (`zwaan bench --share`) designed for zero-friction community hardware data collection
//! on GitHub Discussions (strictly local & offline: nothing is ever uploaded automatically).

mod native;
pub mod sanitize;
pub mod serving_ext;

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::Client;
use serde_json::{json, Map, Value};
use zwaan_core::command::{plan_llama_server_launch, LaunchPlan};
use zwaan_core::config::{ZwaanConfig, AUTO_NUM_CTX};
use zwaan_core::gguf::{inspect_gguf_layout, GgufLayout};
use zwaan_core::hw_discovery::discover_hardware_profile;
use zwaan_core::safety_floor::{MemorySafetyFloorConfig, SafetyFloorTracker};
use zwaan_core::telemetry::{collect_host_telemetry, read_ram_metrics};

use crate::bench::{
    build_synthetic_prompt, extract_pcie_kib_per_tok, gpu_temp_now, run_embedding_call,
    run_streaming_call, summarize_stats, StreamCallParams,
};
use crate::profile::{fetch_remote_profile, reset_remote_profile};
use crate::tuner::candidates::measure_ddr_bandwidth_gbs;
use crate::tuner::{pick_ephemeral_port, read_swap_used_mib, TempServerGuard};

use sanitize::{
    render_discussion_markdown, round1, sanitize_explainability, sanitize_hardware, sanitize_model,
    sanitize_native_plan, sanitize_plan, sanitize_zwaan_runtime, utc_date_from_unix,
    DISCUSSIONS_URL, REPORT_SCHEMA,
};

pub struct ShareBenchOptions {
    pub cfg_path: PathBuf,
    pub repo_root: Option<PathBuf>,
    pub url: String,
    pub url_explicit: bool,
    pub api_token: Option<String>,
    pub model_override: Option<PathBuf>,
    pub num_ctx: Option<u32>,
    pub kv_cache_type: Option<String>,
    pub mode: String,
    pub hardware_only: bool,
    pub ks_explicit: Option<Vec<u32>>,
    pub repeats: usize,
    pub warmups: usize,
    pub prompt_tokens: usize,
    pub gen_tokens: u32,
    pub thinking: bool,
    pub cache_prompt: bool,
    pub check_parity: bool,
    pub out_path: Option<PathBuf>,
    pub as_json: bool,
    pub as_markdown: bool,
}

async fn probe_server_health(client: &Client, base_url: &str, api_token: Option<&str>) -> bool {
    let url = format!("{}/health", base_url.trim_end_matches('/'));
    let mut req = client.get(&url).timeout(Duration::from_millis(1200));
    if let Some(tok) = api_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    matches!(req.send().await, Ok(r) if r.status().is_success())
}

async fn fetch_allocated_ctx(
    client: &Client,
    base_url: &str,
    api_token: Option<&str>,
) -> Option<u32> {
    let base = base_url.trim_end_matches('/');
    let mut req = client
        .get(format!("{base}/props"))
        .timeout(Duration::from_secs(3));
    if let Some(tok) = api_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            if let Ok(v) = resp.json::<Value>().await {
                if let Some(ctx) = v
                    .pointer("/default_generation_settings/n_ctx")
                    .and_then(Value::as_u64)
                {
                    return u32::try_from(ctx).ok();
                }
            }
        }
    }
    None
}

async fn query_live_status_model(
    client: &Client,
    base_url: &str,
    api_token: Option<&str>,
) -> (Option<PathBuf>, String, bool, bool) {
    let mut req = client
        .get(format!("{}/api/status", base_url.trim_end_matches('/')))
        .timeout(Duration::from_millis(1500));
    if let Some(tok) = api_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            if let Ok(st) = resp.json::<Value>().await {
                let mp = st
                    .get("model_path")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from);
                if let Some(mc) = st.get("model_capabilities").filter(|v| v.is_object()) {
                    let cls = mc
                        .get("architecture_class")
                        .and_then(Value::as_str)
                        .unwrap_or("Unknown")
                        .to_string();
                    let is_moe = mc
                        .get("has_routed_moe")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let is_emb = mc
                        .get("is_embedding_only")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    return (mp, cls, is_moe, is_emb);
                }
                return (mp, "Unknown".into(), false, false);
            }
        }
    }
    (None, "Unknown".into(), false, false)
}

fn should_wake_gpu_for_share_bench(
    hardware_only: bool,
    device_mode: &str,
    native_backend: Option<&str>,
    has_live_server: bool,
) -> bool {
    if hardware_only || has_live_server || device_mode.eq_ignore_ascii_case("cpu") {
        return false;
    }
    !matches!(
        native_backend
            .map(|b| b.trim().to_ascii_lowercase())
            .as_deref(),
        Some("cpu")
    )
}

pub async fn run_share_bench(opts: ShareBenchOptions) -> i32 {
    if opts.repeats == 0 {
        eprintln!("--repeats >= 1 olmalıdır.");
        return 2;
    }

    // Never wake suspended D3cold dGPUs up front (hardware-only, live-server, and CPU-only runs stay asleep).
    let mut hw = discover_hardware_profile(false);
    let ddr_bw_gbs = measure_ddr_bandwidth_gbs();
    let ts_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let date_utc = utc_date_from_unix(ts_unix);

    let client = Client::new();
    let cfg_loaded = ZwaanConfig::load_or_default(&opts.cfg_path).unwrap_or_default();

    let live_server_reachable = !opts.hardware_only
        && (opts.url_explicit || opts.model_override.is_none())
        && probe_server_health(&client, &opts.url, opts.api_token.as_deref()).await;

    let mut ephemeral_guard: Option<TempServerGuard> = None;
    let mut launch_plan: Option<LaunchPlan> = None;
    let mut native_plan: Option<zwaan_core::planner::NativeExecutionPlan> = None;
    let mut model_path: Option<PathBuf> = opts.model_override.clone();
    let mut layout: Option<GgufLayout> = None;
    let mut arch_class = "Unknown".to_string();
    let mut has_routed_moe = false;
    let mut is_embedding_only = false;
    let mut active_url = opts.url.clone();
    let mut active_token = opts.api_token.clone();
    let mut native_meta = Value::Null;
    let mut effective_kv_override: Option<String> = opts.kv_cache_type.clone();
    let mut precomputed_benchmark: Option<Value> = None;
    let mut precomputed_ctx: Option<u32> = None;
    let mut safety_floor_md: Option<String> = None;
    let mut readiness_elapsed_ms: Option<u64> = None;
    let run_mode: &'static str;

    let explicit_subprocess = cfg_loaded.engine_mode.eq_ignore_ascii_case("subprocess")
        || cfg_loaded.engine_backend.eq_ignore_ascii_case("reference");

    if opts.hardware_only {
        run_mode = "hardware_only";
    } else if live_server_reachable {
        run_mode = "live_server";
        let (st_mp, st_cls, st_moe, st_emb) =
            query_live_status_model(&client, &active_url, active_token.as_deref()).await;
        if model_path.is_none() {
            model_path = st_mp.or_else(|| cfg_loaded.llama_server_model.clone().map(PathBuf::from));
        }
        arch_class = st_cls;
        has_routed_moe = st_moe;
        is_embedding_only = st_emb;
        if let Some(ref mp) = model_path {
            if let Ok(l) = inspect_gguf_layout(mp, false) {
                arch_class = l.capabilities.architecture_class_label();
                has_routed_moe = l.capabilities.has_routed_moe();
                is_embedding_only = l.capabilities.embedding.is_embedding_only;
                layout = Some(l);
            }
        }
    } else {
        if model_path.is_none() {
            model_path = cfg_loaded.llama_server_model.clone().map(PathBuf::from);
        }
        if let Some(ref mp) = model_path {
            let l = match inspect_gguf_layout(mp, false) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("GGUF inceleme hatası ({}): {e}", mp.display());
                    return 1;
                }
            };
            arch_class = l.capabilities.architecture_class_label();
            has_routed_moe = l.capabilities.has_routed_moe();
            is_embedding_only = l.capabilities.embedding.is_embedding_only;
            layout = Some(l);

            if !explicit_subprocess {
                let workload = match opts.mode.as_str() {
                    "embeddings" => "embeddings",
                    "chat" => "chat",
                    _ if is_embedding_only => "embeddings",
                    _ => "chat",
                };
                match native::run_native_share_bench(&opts, &cfg_loaded, mp, workload) {
                    Ok(out) => {
                        precomputed_ctx = Some(out.allocated_ctx);
                        effective_kv_override = Some(out.kv_dtype);
                        native_plan = Some(out.native_plan);
                        native_meta = out.native_meta;
                        precomputed_benchmark = Some(out.benchmark_val);
                        safety_floor_md = out.safety_floor_md;
                        run_mode = "native_inprocess";
                    }
                    Err(e) => {
                        eprintln!("Native in-process benchmark failed: {e}");
                        return 1;
                    }
                }
            } else {
                let port = match pick_ephemeral_port() {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("Geçici port seçilemedi: {e}");
                        return 1;
                    }
                };
                let mut ephem_cfg = cfg_loaded.clone();
                ephem_cfg.llama_server_model = Some(mp.to_string_lossy().into_owned());
                ephem_cfg.llama_server_port = port;
                ephem_cfg.num_ctx = opts.num_ctx.unwrap_or(AUTO_NUM_CTX);
                ephem_cfg.kv_cache_type =
                    opts.kv_cache_type.clone().unwrap_or_else(|| "auto".into());
                ephem_cfg.memory_fit_preflight = true;
                ephem_cfg.decode_profile = 1;
                ephem_cfg.vision_enabled = false;
                ephem_cfg.mmproj = None;

                let tel_now = collect_host_telemetry(true);
                let ram_mib = read_ram_metrics().map(|r| r.available_mib);
                let plan = match plan_llama_server_launch(
                    &ephem_cfg,
                    &tel_now.gpu,
                    ram_mib,
                    opts.repo_root.as_deref(),
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("Zwaan bellek/yerleşim planı reddedildi: {e}");
                        return 1;
                    }
                };

                let log_path = std::env::temp_dir().join(format!(
                    "zwaan-share-bench-{}-{port}.log",
                    std::process::id()
                ));
                let mut guard = match TempServerGuard::spawn(&plan, log_path.clone()) {
                    Ok(g) => g,
                    Err(e) => {
                        eprintln!("Geçici llama-server başlatılamadı: {e}");
                        return 1;
                    }
                };
                let ephem_url = format!("http://127.0.0.1:{port}");
                let health_url = format!("{ephem_url}/health");
                let t_ready0 = Instant::now();
                let deadline = t_ready0 + Duration::from_secs(180);
                let mut ready = false;
                while Instant::now() < deadline {
                    if let Some(reason) = guard.try_exited() {
                        let tail = crate::tail_file(&log_path, 20);
                        eprintln!("Geçici llama-server erken sonlandı ({reason}):\n{tail}");
                        return 1;
                    }
                    if let Ok(r) = client
                        .get(&health_url)
                        .timeout(Duration::from_millis(800))
                        .send()
                        .await
                    {
                        if r.status().is_success() {
                            readiness_elapsed_ms = Some(t_ready0.elapsed().as_millis() as u64);
                            ready = true;
                            break;
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
                if !ready {
                    let tail = crate::tail_file(&log_path, 20);
                    guard.stop_now();
                    eprintln!("Geçici llama-server 180s içinde hazır olmadı:\n{tail}");
                    return 1;
                }
                active_url = ephem_url;
                active_token = None;
                launch_plan = Some(plan);
                ephemeral_guard = Some(guard);
                run_mode = "standalone_ephemeral";
            }
        } else {
            run_mode = "hardware_only";
        }
    }

    let mut effective_workload = "hardware_only";
    let mut benchmark_val = Value::Null;
    let mut allocated_ctx: Option<u32> = precomputed_ctx.or_else(|| {
        launch_plan
            .as_ref()
            .and_then(|p| p.effective_memory_config.as_ref().map(|e| e.num_ctx))
    });

    if let Some(native_bench) = precomputed_benchmark {
        effective_workload = "chat";
        benchmark_val = native_bench;
        let nb = native_meta
            .get("backend_name")
            .or_else(|| native_meta.get("backend"))
            .and_then(Value::as_str);
        if should_wake_gpu_for_share_bench(
            opts.hardware_only,
            &cfg_loaded.device_mode,
            nb,
            live_server_reachable,
        ) {
            hw = discover_hardware_profile(true);
        }
    } else if run_mode != "hardware_only" {
        if allocated_ctx.is_none() {
            allocated_ctx =
                fetch_allocated_ctx(&client, &active_url, active_token.as_deref()).await;
        }
        effective_workload = match opts.mode.as_str() {
            "embeddings" => "embeddings",
            "chat" => "chat",
            _ if is_embedding_only => "embeddings",
            _ => "chat",
        };

        let tel_start = collect_host_telemetry(true);
        let swap_start = read_swap_used_mib();
        let temp_start = gpu_temp_now();
        let mut temp_peak = temp_start;
        let mut peak_vram_mib = tel_start.gpu.used_mib;
        let mut min_avail_ram_mib = tel_start
            .ram
            .as_ref()
            .map(|r| r.available_mib)
            .unwrap_or(0.0);
        let mut floor_tracker = SafetyFloorTracker::new(
            std::env::consts::OS,
            tel_start.ram.as_ref(),
            &tel_start.gpu,
            MemorySafetyFloorConfig {
                vram_reserve_bytes: cfg_loaded
                    .vram_reserve_mib
                    .map(|m| (m.max(0.0) * 1048576.0).round() as u64),
                readiness_timeout_ms: readiness_elapsed_ms.map(|_| 180_000),
                ..MemorySafetyFloorConfig::default()
            },
        );
        if let Some(ms) = readiness_elapsed_ms {
            floor_tracker.record_readiness_ms(ms);
        }
        let mut last_sample_at = Instant::now();
        let mut profiles_map = Map::new();
        let mut greedy_parity_ok: Option<bool> = None;

        if effective_workload == "embeddings" {
            for w in 0..opts.warmups {
                let txt = build_synthetic_prompt(opts.prompt_tokens.min(64), &format!("ew{w}"));
                if let Err(e) =
                    run_embedding_call(&client, &active_url, active_token.as_deref(), &txt).await
                {
                    if let Some(mut g) = ephemeral_guard {
                        g.stop_now();
                    }
                    eprintln!("Embedding warmup hatası: {e}");
                    return 1;
                }
            }
            let mut wall_ms_list = Vec::with_capacity(opts.repeats);
            let mut req_s_list = Vec::with_capacity(opts.repeats);
            let mut last_dim = 0usize;
            let mut last_prompt_toks = 0u64;
            for r_idx in 0..opts.repeats {
                let txt = build_synthetic_prompt(opts.prompt_tokens, &format!("emb_r{r_idx}"));
                match run_embedding_call(&client, &active_url, active_token.as_deref(), &txt).await
                {
                    Ok(m) => {
                        wall_ms_list.push(m.wall_ms);
                        req_s_list.push(if m.wall_ms > 0.0 {
                            1000.0 / m.wall_ms
                        } else {
                            0.0
                        });
                        last_dim = m.dim;
                        last_prompt_toks = m.prompt_tokens;
                    }
                    Err(e) => {
                        if let Some(mut g) = ephemeral_guard {
                            g.stop_now();
                        }
                        eprintln!("Embedding çağrısı başarısız (iter={r_idx}): {e}");
                        return 1;
                    }
                }
                if let Some(t) = gpu_temp_now() {
                    temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
                }
                let cur = collect_host_telemetry(true);
                peak_vram_mib = peak_vram_mib.max(cur.gpu.used_mib);
            }
            profiles_map.insert(
                "embeddings".into(),
                json!({
                    "mode": "embeddings",
                    "wall_ms": summarize_stats(&wall_ms_list),
                    "req_per_sec": summarize_stats(&req_s_list),
                    "vector_dim": last_dim,
                    "prompt_tokens_last": last_prompt_toks,
                }),
            );
        } else {
            let profiles: Vec<(String, Option<u32>)> = if has_routed_moe {
                let ks = match &opts.ks_explicit {
                    Some(v) if v.is_empty() => {
                        if let Some(mut g) = ephemeral_guard {
                            g.stop_now();
                        }
                        eprintln!("MoE modeli için --ks boş olamaz.");
                        return 2;
                    }
                    Some(v) => v.clone(),
                    None => {
                        let def_k = layout
                            .as_ref()
                            .map(|l| l.capabilities.experts.expert_used_default as u32)
                            .filter(|&k| k > 0)
                            .unwrap_or(8);
                        vec![def_k]
                    }
                };
                ks.into_iter().map(|k| (format!("K{k}"), Some(k))).collect()
            } else {
                vec![("native".into(), None)]
            };

            for (label, k_opt) in &profiles {
                for w in 0..opts.warmups {
                    let wp = build_synthetic_prompt(
                        opts.prompt_tokens.min(64),
                        &format!("w{label}_{w}"),
                    );
                    if let Err(e) = run_streaming_call(
                        &client,
                        StreamCallParams {
                            base_url: &active_url,
                            api_token: active_token.as_deref(),
                            prompt: &wp,
                            moe_top_k: *k_opt,
                            gen_tokens: 16,
                            thinking: opts.thinking,
                            cache_prompt: opts.cache_prompt,
                        },
                    )
                    .await
                    {
                        if let Some(mut g) = ephemeral_guard {
                            g.stop_now();
                        }
                        eprintln!("Warmup hatası ({label}): {e}");
                        return 1;
                    }
                }
                let _ = reset_remote_profile(
                    &client,
                    &active_url,
                    active_token.as_deref(),
                    true,
                    false,
                )
                .await;

                let mut decode_tps = Vec::with_capacity(opts.repeats);
                let mut prompt_tps = Vec::with_capacity(opts.repeats);
                let mut ttfts = Vec::with_capacity(opts.repeats);
                let mut wall_ms_list = Vec::with_capacity(opts.repeats);
                let mut prompt_n_last = 0u64;
                let mut cache_n_last = 0u64;
                let mut pred_n_last = 0u64;

                for r_idx in 0..opts.repeats {
                    let prompt =
                        build_synthetic_prompt(opts.prompt_tokens, &format!("{label}_r{r_idx}"));
                    match run_streaming_call(
                        &client,
                        StreamCallParams {
                            base_url: &active_url,
                            api_token: active_token.as_deref(),
                            prompt: &prompt,
                            moe_top_k: *k_opt,
                            gen_tokens: opts.gen_tokens,
                            thinking: opts.thinking,
                            cache_prompt: opts.cache_prompt,
                        },
                    )
                    .await
                    {
                        Ok(m) => {
                            decode_tps.push(m.decode_tok_s);
                            prompt_tps.push(m.prompt_tok_s);
                            ttfts.push(m.ttft_ms);
                            wall_ms_list.push(m.wall_ms);
                            prompt_n_last = m.prompt_n;
                            cache_n_last = m.cache_n;
                            pred_n_last = m.predicted_n;
                        }
                        Err(e) => {
                            if let Some(mut g) = ephemeral_guard {
                                g.stop_now();
                            }
                            eprintln!("Benchmark çağrısı başarısız ({label}, iter={r_idx}): {e}");
                            return 1;
                        }
                    }
                    if let Some(t) = gpu_temp_now() {
                        temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
                    }
                    let cur = collect_host_telemetry(true);
                    let now_s = Instant::now();
                    let dt_ms = now_s.duration_since(last_sample_at).as_millis() as u64;
                    last_sample_at = now_s;
                    floor_tracker.record_sample(cur.ram.as_ref(), &cur.gpu, "decode", dt_ms);
                    peak_vram_mib = peak_vram_mib.max(cur.gpu.used_mib);
                    if let Some(ram) = cur.ram {
                        if min_avail_ram_mib == 0.0 || ram.available_mib < min_avail_ram_mib {
                            min_avail_ram_mib = ram.available_mib;
                        }
                    }
                }

                let prof_zwaan =
                    fetch_remote_profile(&client, &active_url, active_token.as_deref())
                        .await
                        .ok()
                        .and_then(|v| v.get("zwaan").or_else(|| v.get("argus")).cloned())
                        .unwrap_or(Value::Null);
                let pcie_kib_tok = extract_pcie_kib_per_tok(&prof_zwaan);

                profiles_map.insert(
                    label.clone(),
                    json!({
                        "moe_top_k": k_opt,
                        "decode_tok_s": summarize_stats(&decode_tps),
                        "prompt_tok_s": summarize_stats(&prompt_tps),
                        "ttft_ms": summarize_stats(&ttfts),
                        "wall_ms": summarize_stats(&wall_ms_list),
                        "measured_prompt_tokens": prompt_n_last,
                        "cache_tokens": cache_n_last,
                        "predicted_tokens": pred_n_last,
                        "pcie_kib_per_tok": pcie_kib_tok,
                        "zwaan_runtime": sanitize_zwaan_runtime(&prof_zwaan),
                    }),
                );
            }

            if opts.check_parity {
                let p_fixed =
                    "Compute 17 * 23 and list three prime numbers after 10 in one short line.";
                let k_first = profiles.first().and_then(|(_, k)| *k);
                let r1 = run_streaming_call(
                    &client,
                    StreamCallParams {
                        base_url: &active_url,
                        api_token: active_token.as_deref(),
                        prompt: p_fixed,
                        moe_top_k: k_first,
                        gen_tokens: 32,
                        thinking: false,
                        cache_prompt: false,
                    },
                )
                .await;
                let r2 = run_streaming_call(
                    &client,
                    StreamCallParams {
                        base_url: &active_url,
                        api_token: active_token.as_deref(),
                        prompt: p_fixed,
                        moe_top_k: k_first,
                        gen_tokens: 32,
                        thinking: false,
                        cache_prompt: false,
                    },
                )
                .await;
                if let (Ok(m1), Ok(m2)) = (r1, r2) {
                    greedy_parity_ok = Some(m1.output_hash == m2.output_hash);
                }
            }
        }

        let swap_delta_mib = round1((read_swap_used_mib() - swap_start).max(0.0));
        let temp_end = gpu_temp_now();
        if let Some(t) = temp_end {
            temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
        }
        let thermal_drift = temp_peak
            .is_some_and(|p| p >= 83 || temp_start.is_some_and(|s| p.saturating_sub(s) >= 12));

        let floor_report = floor_tracker.finalize();
        safety_floor_md = Some(floor_report.render_safety_floor_markdown());
        let floor_json = serde_json::to_value(&floor_report).ok();
        benchmark_val = json!({
            "repeats": opts.repeats,
            "warmups": opts.warmups,
            "target_prompt_tokens": opts.prompt_tokens,
            "gen_tokens": opts.gen_tokens,
            "thinking": opts.thinking,
            "cache_prompt": opts.cache_prompt,
            "peak_vram_mib": round1(peak_vram_mib),
            "min_available_ram_mib": round1(min_avail_ram_mib),
            "swap_delta_mib": swap_delta_mib,
            "thermal": {
                "temp_start_c": temp_start,
                "temp_peak_c": temp_peak,
                "temp_end_c": temp_end,
                "thermal_drift": thermal_drift,
            },
            "greedy_parity_ok": greedy_parity_ok,
            "profiles": profiles_map,
        });
        if let (Some(obj), Some(sf)) = (benchmark_val.as_object_mut(), floor_json) {
            obj.insert("safety_floors".into(), sf);
        }
        // Refresh GPU profile while inference server keeps any Optimus/D3cold dGPU awake.
        hw = discover_hardware_profile(true);
    }

    if let Some(mut g) = ephemeral_guard {
        g.stop_now();
    }

    let report = json!({
        "schema": REPORT_SCHEMA,
        "zwaan_version": zwaan_core::VERSION,
        "build_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "date_utc": date_utc,
        "anonymized": true,
        "discussions_url": DISCUSSIONS_URL,
        "run_mode": run_mode,
        "effective_workload": effective_workload,
        "hardware": sanitize_hardware(&hw, ddr_bw_gbs),
        "model": sanitize_model(
            layout.as_ref(),
            model_path.as_deref(),
            &arch_class,
            has_routed_moe,
            is_embedding_only,
        ),
        "plan": native_plan.as_ref().map_or_else(
            || {
                sanitize_plan(
                    launch_plan.as_ref(),
                    allocated_ctx,
                    effective_kv_override.as_deref(),
                )
            },
            sanitize_native_plan,
        ),
        "explainability": sanitize_explainability(
            native_plan.as_ref().and_then(|np| np.explainability.as_ref()),
        ),
        "native": native_meta,
        "benchmark": benchmark_val,
    });

    let pretty_json = serde_json::to_string_pretty(&report).unwrap() + "\n";

    let written_path: Option<PathBuf> = if let Some(ref out_p) = opts.out_path {
        if let Some(parent) = out_p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Err(e) = fs::write(out_p, &pretty_json) {
            eprintln!("Rapor yazılamadı ({}): {e}", out_p.display());
            return 1;
        }
        Some(out_p.clone())
    } else if !opts.as_json && !opts.as_markdown {
        let default_p = PathBuf::from(format!("zwaan-hardware-report-{date_utc}.json"));
        match fs::write(&default_p, &pretty_json) {
            Ok(()) => Some(default_p),
            Err(e) => {
                eprintln!(
                    "Uyarı: varsayılan rapor dosyası yazılamadı ({}): {e}",
                    default_p.display()
                );
                None
            }
        }
    } else {
        None
    };

    let mut rendered_md = render_discussion_markdown(&report);
    if let Some(ref sf_md) = safety_floor_md {
        rendered_md.push_str(sf_md);
    }

    if opts.as_json {
        print!("{pretty_json}");
    } else if opts.as_markdown {
        print!("{rendered_md}");
    } else {
        println!("{rendered_md}");
        if let Some(p) = written_path {
            println!("Anonymous JSON saved to: {}", p.display());
        }
        if run_mode == "hardware_only" && !opts.hardware_only {
            println!(
                "Tip: pass `--model /path/to/model.gguf` (or start `zwaand`) to include live tok/s & HEA/KV metrics."
            );
        }
        println!("Share your report at: {DISCUSSIONS_URL}");
        println!(
            "Privacy: local-only (nothing uploaded); file paths, hostnames, IPs, PCI bus IDs, tokens, and prompt/output text are stripped."
        );
    }

    0
}

#[cfg(test)]
mod wake_tests {
    use super::should_wake_gpu_for_share_bench;

    #[test]
    fn share_bench_avoids_d3cold_wake_for_hw_only_cpu_and_live_server() {
        assert!(!should_wake_gpu_for_share_bench(
            true,
            "auto",
            Some("cuda"),
            false
        ));
        assert!(!should_wake_gpu_for_share_bench(
            false,
            "cpu",
            Some("cuda"),
            false
        ));
        assert!(!should_wake_gpu_for_share_bench(
            false,
            "auto",
            Some("cpu"),
            false
        ));
        assert!(!should_wake_gpu_for_share_bench(
            false,
            "auto",
            Some("CPU"),
            false
        ));
    }

    #[test]
    fn share_bench_reads_backend_name_key_from_native_meta() {
        let meta = serde_json::json!({ "backend_name": "cpu" });
        let nb = meta
            .get("backend_name")
            .or_else(|| meta.get("backend"))
            .and_then(serde_json::Value::as_str);
        assert_eq!(nb, Some("cpu"));
        assert!(!should_wake_gpu_for_share_bench(false, "auto", nb, false));
        let gpu_meta = serde_json::json!({ "backend_name": "cuda" });
        let gpu_nb = gpu_meta
            .get("backend_name")
            .or_else(|| gpu_meta.get("backend"))
            .and_then(serde_json::Value::as_str);
        assert!(should_wake_gpu_for_share_bench(
            false, "auto", gpu_nb, false
        ));
        assert!(!should_wake_gpu_for_share_bench(
            false,
            "auto",
            Some("cuda"),
            true
        ));
        assert!(should_wake_gpu_for_share_bench(
            false,
            "auto",
            Some("cuda"),
            false
        ));
        assert!(should_wake_gpu_for_share_bench(false, "auto", None, false));
    }
}
