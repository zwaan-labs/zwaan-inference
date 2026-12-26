//! Native `zwaan bench` command: architecture-aware reproducible throughput, TTFT,
//! embeddings, P3 prefill sweep, greedy parity, thermal/swap/PCIe telemetry, and Level-1/2
//! profiler benchmark runner (zero Python required).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::Client;
use serde_json::{json, Value};
use zwaan_core::gguf::inspect_gguf_layout;
use zwaan_core::hw_discovery::discover_hardware_profile;
use zwaan_core::p3_profiles::{
    build_p3_fingerprint, default_p3_profiles_path, P3CalibrationProfile, P3ProfileStore,
};
use zwaan_core::telemetry::collect_host_telemetry;

pub(crate) use crate::bench_client::{
    extract_pcie_kib_per_tok, run_embedding_call, run_streaming_call, summarize_stats,
    StatsSummary, StreamCallParams,
};
use crate::profile::{fetch_remote_profile, reset_remote_profile};
use crate::tuner::read_swap_used_mib;

#[path = "bench_prompt.rs"]
mod bench_prompt;
pub(crate) use bench_prompt::{build_synthetic_prompt, build_synthetic_prompt_calibrated};

pub struct BenchOptions {
    pub url: String,
    pub api_token: Option<String>,
    pub model_path: Option<PathBuf>,
    pub mode: String, // "auto" | "chat" | "embeddings"
    pub check_parity: bool,
    pub ks: Vec<u32>,
    pub repeats: usize,
    pub warmups: usize,
    pub prompt_tokens: usize,
    pub gen_tokens: u32,
    pub thinking: bool,
    pub cache_prompt: bool,
    pub p3_sweep: Vec<usize>,
    pub save_p3_profile: bool,
    pub load_mode: String,
    pub out_path: Option<PathBuf>,
    pub as_json: bool,
}

async fn detect_target_arch_flags(
    client: &Client,
    opts: &BenchOptions,
) -> (String, bool, bool, Option<PathBuf>) {
    let mut mp = opts.model_path.clone();
    if let Some(ref p) = mp {
        if let Ok(layout) = inspect_gguf_layout(p, false) {
            return (
                layout.capabilities.architecture_class_label(),
                layout.capabilities.has_routed_moe(),
                layout.capabilities.embedding.is_embedding_only,
                mp,
            );
        }
    }
    // Try querying /api/status from zwaand if running behind gateway
    let mut req = client
        .get(format!("{}/api/status", opts.url.trim_end_matches('/')))
        .timeout(Duration::from_millis(1500));
    if let Some(ref tok) = opts.api_token {
        req = req.bearer_auth(tok);
    }
    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            if let Ok(st) = resp.json::<Value>().await {
                if mp.is_none() {
                    if let Some(s) = st
                        .get("model_path")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        mp = Some(PathBuf::from(s));
                    }
                }
                if let Some(mc) = st.get("model_capabilities").filter(|v| v.is_object()) {
                    let cls = mc
                        .get("architecture_class")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Unknown")
                        .to_string();
                    let is_moe = mc
                        .get("has_routed_moe")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let is_emb = mc
                        .get("is_embedding_only")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    return (cls, is_moe, is_emb, mp);
                }
            }
        }
    }
    ("Unknown".into(), true, false, mp)
}

pub(crate) fn gpu_temp_now() -> Option<u32> {
    discover_hardware_profile(true)
        .primary_gpu()
        .and_then(|g| g.temperature_c)
}

pub async fn run_bench(opts: BenchOptions) -> i32 {
    if opts.repeats == 0 {
        eprintln!("--repeats >= 1 olmalıdır.");
        return 2;
    }
    let client = Client::new();
    let (arch_class, has_routed_moe, is_embedding_only, resolved_model) =
        detect_target_arch_flags(&client, &opts).await;
    let effective_mode = match opts.mode.as_str() {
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

    let mut per_k = serde_json::Map::new();
    let mut p3_sweep_results = Vec::new();
    let mut suggested_min_by_k: BTreeMap<u32, u32> = BTreeMap::new();
    let mut parity_report = Value::Null;

    if effective_mode == "embeddings" {
        for w in 0..opts.warmups {
            let txt = build_synthetic_prompt(opts.prompt_tokens.min(64), &format!("ew{w}"));
            if let Err(e) =
                run_embedding_call(&client, &opts.url, opts.api_token.as_deref(), &txt).await
            {
                eprintln!("Embedding warmup hatası: {e}");
                return 1;
            }
        }
        let mut wall_ms_list = Vec::with_capacity(opts.repeats);
        let mut req_s_list = Vec::with_capacity(opts.repeats);
        let mut last_dim = 0usize;
        let mut last_norm = 0.0f64;
        let mut last_prompt_toks = 0u64;
        for r_idx in 0..opts.repeats {
            let txt = build_synthetic_prompt(opts.prompt_tokens, &format!("emb_r{r_idx}"));
            match run_embedding_call(&client, &opts.url, opts.api_token.as_deref(), &txt).await {
                Ok(m) => {
                    wall_ms_list.push(m.wall_ms);
                    req_s_list.push(if m.wall_ms > 0.0 {
                        1000.0 / m.wall_ms
                    } else {
                        0.0
                    });
                    last_dim = m.dim;
                    last_norm = (m.l2_norm * 10_000.0).round() / 10_000.0;
                    last_prompt_toks = m.prompt_tokens;
                }
                Err(e) => {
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
        per_k.insert(
            "embeddings".into(),
            json!({
                "mode": "embeddings",
                "wall_ms": summarize_stats(&wall_ms_list),
                "req_per_sec": summarize_stats(&req_s_list),
                "vector_dim": last_dim,
                "l2_norm_last": last_norm,
                "prompt_tokens_last": last_prompt_toks,
            }),
        );
    } else {
        // Non-MoE models run a single native profile without sending moe_top_k (prevents HTTP 400).
        let profiles: Vec<(String, Option<u32>)> = if has_routed_moe {
            if opts.ks.is_empty() {
                eprintln!("MoE modeli için --ks boş olamaz.");
                return 2;
            }
            opts.ks
                .iter()
                .map(|&k| (format!("K{k}"), Some(k)))
                .collect()
        } else {
            vec![("native".into(), None)]
        };

        for (label, k_opt) in &profiles {
            for w in 0..opts.warmups {
                let wp =
                    build_synthetic_prompt(opts.prompt_tokens.min(64), &format!("w{label}_{w}"));
                if let Err(e) = run_streaming_call(
                    &client,
                    StreamCallParams {
                        base_url: &opts.url,
                        api_token: opts.api_token.as_deref(),
                        prompt: &wp,
                        moe_top_k: *k_opt,
                        gen_tokens: 16,
                        thinking: opts.thinking,
                        cache_prompt: opts.cache_prompt,
                    },
                )
                .await
                {
                    eprintln!("Warmup hatası ({label}): {e}");
                    return 1;
                }
            }

            let _ =
                reset_remote_profile(&client, &opts.url, opts.api_token.as_deref(), true, false)
                    .await;

            let mut decode_tps = Vec::with_capacity(opts.repeats);
            let mut prompt_tps = Vec::with_capacity(opts.repeats);
            let mut ttfts = Vec::with_capacity(opts.repeats);
            let mut wall_ms_list = Vec::with_capacity(opts.repeats);
            let mut prompt_ns = Vec::with_capacity(opts.repeats);
            let mut cache_ns = Vec::with_capacity(opts.repeats);
            let mut pred_ns = Vec::with_capacity(opts.repeats);

            for r_idx in 0..opts.repeats {
                let prompt =
                    build_synthetic_prompt(opts.prompt_tokens, &format!("{label}_r{r_idx}"));
                match run_streaming_call(
                    &client,
                    StreamCallParams {
                        base_url: &opts.url,
                        api_token: opts.api_token.as_deref(),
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
                        prompt_ns.push(m.prompt_n);
                        cache_ns.push(m.cache_n);
                        pred_ns.push(m.predicted_n);
                    }
                    Err(e) => {
                        eprintln!("Benchmark çağrısı başarısız ({label}, iter={r_idx}): {e}");
                        return 1;
                    }
                }
                if let Some(t) = gpu_temp_now() {
                    temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
                }
                let cur = collect_host_telemetry(true);
                peak_vram_mib = peak_vram_mib.max(cur.gpu.used_mib);
                if let Some(ram) = cur.ram {
                    if min_avail_ram_mib == 0.0 || ram.available_mib < min_avail_ram_mib {
                        min_avail_ram_mib = ram.available_mib;
                    }
                }
            }

            let prof_snap = fetch_remote_profile(&client, &opts.url, opts.api_token.as_deref())
                .await
                .ok();
            let prof_zwaan = prof_snap
                .as_ref()
                .and_then(|v| v.get("zwaan").or_else(|| v.get("argus")))
                .cloned()
                .unwrap_or(Value::Null);
            let pcie_kib_tok = extract_pcie_kib_per_tok(&prof_zwaan);

            per_k.insert(
                label.clone(),
                json!({
                    "moe_top_k": k_opt,
                    "decode_tok_s": summarize_stats(&decode_tps),
                    "prompt_tok_s": summarize_stats(&prompt_tps),
                    "ttft_ms": summarize_stats(&ttfts),
                    "wall_ms": summarize_stats(&wall_ms_list),
                    "prompt_n_last": prompt_ns.last().copied().unwrap_or(0),
                    "cache_n_last": cache_ns.last().copied().unwrap_or(0),
                    "predicted_n_last": pred_ns.last().copied().unwrap_or(0),
                    "pcie_kib_per_tok": pcie_kib_tok,
                    "zwaan_profile": prof_zwaan,
                }),
            );
        }

        if opts.check_parity {
            let p_fixed =
                "Compute 17 * 23 and list three prime numbers after 10 in one short line.";
            let k_first = if has_routed_moe {
                opts.ks.first().copied()
            } else {
                None
            };
            let r1 = run_streaming_call(
                &client,
                StreamCallParams {
                    base_url: &opts.url,
                    api_token: opts.api_token.as_deref(),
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
                    base_url: &opts.url,
                    api_token: opts.api_token.as_deref(),
                    prompt: p_fixed,
                    moe_top_k: k_first,
                    gen_tokens: 32,
                    thinking: false,
                    cache_prompt: false,
                },
            )
            .await;
            if let (Ok(m1), Ok(m2)) = (r1, r2) {
                parity_report = json!({
                    "parity_ok": m1.output_hash == m2.output_hash,
                    "hash_run1": m1.output_hash,
                    "hash_run2": m2.output_hash,
                });
            }
        }

        if !opts.p3_sweep.is_empty() && has_routed_moe {
            for &k in &opts.ks {
                let mut best_k_thresh: Option<u32> = None;
                for &ptok in &opts.p3_sweep {
                    let prompt = build_synthetic_prompt(ptok, &format!("p3_k{k}_{ptok}"));
                    let before_p3 =
                        fetch_remote_profile(&client, &opts.url, opts.api_token.as_deref())
                            .await
                            .ok()
                            .and_then(|v| {
                                v.pointer("/zwaan/p3_calls")
                                    .or_else(|| v.pointer("/argus/p3_calls"))
                                    .and_then(|c| c.as_u64())
                            })
                            .unwrap_or(0);
                    match run_streaming_call(
                        &client,
                        StreamCallParams {
                            base_url: &opts.url,
                            api_token: opts.api_token.as_deref(),
                            prompt: &prompt,
                            moe_top_k: Some(k),
                            gen_tokens: 16,
                            thinking: false,
                            cache_prompt: false,
                        },
                    )
                    .await
                    {
                        Ok(m) => {
                            let after_p3 =
                                fetch_remote_profile(&client, &opts.url, opts.api_token.as_deref())
                                    .await
                                    .ok()
                                    .and_then(|v| {
                                        v.pointer("/zwaan/p3_calls")
                                            .or_else(|| v.pointer("/argus/p3_calls"))
                                            .and_then(|c| c.as_u64())
                                    })
                                    .unwrap_or(before_p3);
                            if after_p3 > before_p3 && best_k_thresh.is_none() {
                                best_k_thresh = Some(m.prompt_n.min(u32::MAX as u64) as u32);
                            }
                            p3_sweep_results.push(json!({
                                "moe_top_k": k,
                                "target_prompt_tokens": ptok,
                                "actual_prompt_n": m.prompt_n,
                                "prompt_ms": (m.prompt_ms * 100.0).round() / 100.0,
                                "prompt_tok_s": (m.prompt_tok_s * 100.0).round() / 100.0,
                                "ttft_ms": (m.ttft_ms * 100.0).round() / 100.0,
                                "decode_tok_s": (m.decode_tok_s * 100.0).round() / 100.0,
                                "p3_calls_delta": after_p3.saturating_sub(before_p3),
                            }));
                        }
                        Err(e) => {
                            eprintln!("P3 sweep hatası (K={k}, ptok={ptok}): {e}");
                            return 1;
                        }
                    }
                }
                if let Some(th) = best_k_thresh {
                    suggested_min_by_k.insert(k, th);
                }
            }
        }
    }

    let mut saved_profile_path: Option<String> = None;
    if opts.save_p3_profile && has_routed_moe {
        if let Some(ref mp) = resolved_model {
            if let Ok(layout) = inspect_gguf_layout(mp, false) {
                let file_size = fs::metadata(mp).map(|m| m.len()).unwrap_or(0);
                let is_repack = opts.load_mode != "mmap";
                let lm_opt = if is_repack { "none" } else { "mmap" };
                let fp =
                    build_p3_fingerprint(&layout, file_size, &tel_start, Some(lm_opt), is_repack);
                let prof = P3CalibrationProfile {
                    fingerprint: fp,
                    min_tokens_by_k: suggested_min_by_k.clone(),
                    measured_at: Some(format!(
                        "unix:{}",
                        SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0)
                    )),
                    notes: Some("calibrated by zwaan bench".into()),
                };
                let store_path = default_p3_profiles_path();
                let mut store = P3ProfileStore::load_optional(&store_path);
                store.upsert(prof);
                if let Err(e) = store.save(&store_path) {
                    eprintln!("P3 profili kaydedilemedi: {e}");
                } else {
                    saved_profile_path = Some(store_path.to_string_lossy().into_owned());
                }
            }
        }
    }

    let tel_end = collect_host_telemetry(true);
    let swap_delta_mib = ((read_swap_used_mib() - swap_start).max(0.0) * 10.0).round() / 10.0;
    let temp_end = gpu_temp_now();
    if let Some(t) = temp_end {
        temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
    }
    let thermal_drift =
        temp_peak.is_some_and(|p| p >= 83 || temp_start.is_some_and(|s| p.saturating_sub(s) >= 12));
    let ts_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let report = json!({
        "tool": "zwaan-bench",
        "version": zwaan_core::VERSION,
        "timestamp_unix_s": ts_unix,
        "model_architecture_class": arch_class,
        "has_routed_moe": has_routed_moe,
        "is_embedding_only": is_embedding_only,
        "effective_mode": effective_mode,
        "config": {
            "url": opts.url,
            "model_path": resolved_model.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "mode": opts.mode,
            "ks": if has_routed_moe { opts.ks.clone() } else { Vec::new() },
            "repeats": opts.repeats,
            "warmups": opts.warmups,
            "prompt_tokens": opts.prompt_tokens,
            "gen_tokens": opts.gen_tokens,
            "thinking": opts.thinking,
            "cache_prompt": opts.cache_prompt,
            "p3_sweep": opts.p3_sweep,
        },
        "hardware": {
            "gpu_name": tel_start.gpu.gpu_name,
            "gpu_total_mib": tel_start.gpu.total_mib,
            "gpu_vram_start_mib": tel_start.gpu.used_mib,
            "gpu_vram_peak_mib": peak_vram_mib,
            "gpu_vram_end_mib": tel_end.gpu.used_mib,
            "ram_total_mib": tel_start.ram.as_ref().map(|r| r.total_mib),
            "ram_min_available_mib": min_avail_ram_mib,
            "swap_delta_mib": swap_delta_mib,
            "thermal": {
                "temp_start_c": temp_start,
                "temp_peak_c": temp_peak,
                "temp_end_c": temp_end,
                "thermal_drift": thermal_drift,
            },
            "cpu": tel_start.cpu,
        },
        "results": per_k,
        "greedy_parity": parity_report,
        "p3_sweep": p3_sweep_results,
        "saved_p3_profile": saved_profile_path,
    });

    if let Some(ref out_p) = opts.out_path {
        if let Some(parent) = out_p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(e) = fs::write(out_p, serde_json::to_string_pretty(&report).unwrap() + "\n") {
            eprintln!("Rapor yazılamadı ({}): {e}", Path::display(out_p));
            return 1;
        }
    }

    if opts.as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!(
            "Zwaan Bench ({}) | Class={} | Mode={} | GPU={} | Peak VRAM={:.0} MiB | SwapΔ={:.1} MiB | Temp={:?}->{:?}C",
            opts.url, arch_class, effective_mode, tel_start.gpu.gpu_name, peak_vram_mib, swap_delta_mib, temp_start, temp_peak
        );
        if effective_mode == "embeddings" {
            if let Some(entry) = report.pointer("/results/embeddings") {
                let lat = entry
                    .pointer("/wall_ms/median")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let rps = entry
                    .pointer("/req_per_sec/median")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let dim = entry
                    .pointer("/vector_dim")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                println!("  Embeddings | med={lat:6.2} ms ({rps:6.1} req/s) | dim={dim}");
            }
        } else if let Some(res_map) = report.get("results").and_then(|v| v.as_object()) {
            for (key, entry) in res_map {
                let d_med = entry
                    .pointer("/decode_tok_s/median")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let d_p95 = entry
                    .pointer("/decode_tok_s/p95")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let d_iqr = entry
                    .pointer("/decode_tok_s/iqr")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let ttft_med = entry
                    .pointer("/ttft_ms/median")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let p_med = entry
                    .pointer("/prompt_tok_s/median")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                println!(
                    "  {key:<6} | decode med={d_med:6.2} tok/s (p95={d_p95:6.2}, IQR={d_iqr:5.2}) | prefill={p_med:6.1} tok/s | TTFT={ttft_med:7.1} ms"
                );
            }
        }
        if let Some(ok) = parity_report.get("parity_ok").and_then(|v| v.as_bool()) {
            println!("  Greedy parity: ok={ok}");
        }
        if !p3_sweep_results.is_empty() {
            println!("  P3 Sweep ({} points recorded)", p3_sweep_results.len());
        }
        if let Some(ref p) = saved_profile_path {
            println!("  P3 kalibrasyon profili kaydedildi: {p}");
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_stats_computes_median_p95_iqr() {
        let s = summarize_stats(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert_eq!(s.n, 5);
        assert_eq!(s.median, 30.0);
        assert_eq!(s.mean, 30.0);
        assert_eq!(s.iqr, 20.0);
        assert_eq!(s.p95, 50.0);
        assert_eq!(s.min, 10.0);
        assert_eq!(s.max, 50.0);
    }
}
