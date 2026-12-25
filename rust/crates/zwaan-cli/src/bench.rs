//! Native `zwaan bench` command: architecture-aware reproducible throughput, TTFT,
//! embeddings, P3 prefill sweep, greedy parity, thermal/swap/PCIe telemetry, and Level-1/2
//! profiler benchmark runner (zero Python required).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use zwaan_core::gguf::inspect_gguf_layout;
use zwaan_core::hw_discovery::discover_hardware_profile;
use zwaan_core::p3_profiles::{
    build_p3_fingerprint, default_p3_profiles_path, P3CalibrationProfile, P3ProfileStore,
};
use zwaan_core::telemetry::collect_host_telemetry;

use crate::profile::{fetch_remote_profile, reset_remote_profile};
use crate::tuner::read_swap_used_mib;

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatsSummary {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub iqr: f64,
    pub iqr_pct: f64,
    pub stddev: f64,
    pub min: f64,
    pub max: f64,
    pub samples: Vec<f64>,
}

pub fn summarize_stats(samples: &[f64]) -> StatsSummary {
    if samples.is_empty() {
        return StatsSummary {
            n: 0,
            mean: 0.0,
            median: 0.0,
            p95: 0.0,
            iqr: 0.0,
            iqr_pct: 0.0,
            stddev: 0.0,
            min: 0.0,
            max: 0.0,
            samples: Vec::new(),
        };
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let mean = s.iter().sum::<f64>() / n as f64;
    let median = if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    };
    let q1 = s[((n.saturating_sub(1)) as f64 * 0.25) as usize];
    let q3 = s[((n.saturating_sub(1)) as f64 * 0.75) as usize];
    let iqr = q3 - q1;
    let p95_idx = ((0.95 * n as f64).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = s[p95_idx];
    let stddev = if n > 1 {
        let var = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    let r4 = |v: f64| (v * 10_000.0).round() / 10_000.0;
    StatsSummary {
        n,
        mean: r4(mean),
        median: r4(median),
        p95: r4(p95),
        iqr: r4(iqr),
        iqr_pct: if median.abs() > 1e-9 {
            ((iqr / median) * 100.0 * 1000.0).round() / 1000.0
        } else {
            0.0
        },
        stddev: r4(stddev),
        min: r4(s[0]),
        max: r4(s[n - 1]),
        samples: samples.iter().map(|&x| r4(x)).collect(),
    }
}

fn fnv1a_hex(text: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

pub(crate) fn build_synthetic_prompt(target_tokens: usize, tag: &str) -> String {
    let base = "Adaptive inference balances GPU attention, recurrent state, and host DDR bandwidth across PCIe latency boundaries. ";
    let reps = (target_tokens / 19).max(1);
    let mut s = String::with_capacity(reps * base.len() + 128);
    for i in 0..reps {
        s.push_str(&format!("[{tag}:{i}] {base}"));
    }
    s.push_str("\nSummarize the key hardware bottleneck in two concise sentences.");
    s
}

#[derive(Debug, Clone)]
pub struct SingleCallMetrics {
    pub ttft_ms: f64,
    pub wall_ms: f64,
    pub prompt_n: u64,
    pub cache_n: u64,
    pub predicted_n: u64,
    pub prompt_ms: f64,
    pub prompt_tok_s: f64,
    pub decode_tok_s: f64,
    pub output_hash: String,
}

pub struct StreamCallParams<'a> {
    pub base_url: &'a str,
    pub api_token: Option<&'a str>,
    pub prompt: &'a str,
    pub moe_top_k: Option<u32>,
    pub gen_tokens: u32,
    pub thinking: bool,
    pub cache_prompt: bool,
}

pub async fn run_streaming_call(
    client: &Client,
    params: StreamCallParams<'_>,
) -> Result<SingleCallMetrics, String> {
    let url = format!(
        "{}/v1/chat/completions",
        params.base_url.trim_end_matches('/')
    );
    let mut payload_map = serde_json::Map::new();
    payload_map.insert(
        "messages".into(),
        json!([{"role": "user", "content": params.prompt}]),
    );
    payload_map.insert("temperature".into(), json!(0.0));
    payload_map.insert("seed".into(), json!(42));
    payload_map.insert("max_tokens".into(), json!(params.gen_tokens));
    payload_map.insert("stream".into(), json!(true));
    payload_map.insert("stream_options".into(), json!({ "include_usage": true }));
    payload_map.insert("cache_prompt".into(), json!(params.cache_prompt));
    if let Some(k) = params.moe_top_k.filter(|&v| v > 0) {
        payload_map.insert("moe_top_k".into(), json!(k));
    }
    payload_map.insert(
        "chat_template_kwargs".into(),
        json!({ "enable_thinking": params.thinking }),
    );
    let payload = Value::Object(payload_map);

    let t0 = Instant::now();
    let mut req = client
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(300));
    if let Some(tok) = params.api_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("POST {url} hatası: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {code}: {txt}"));
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut ttft_ms: Option<f64> = None;
    let mut chunks_with_text: u64 = 0;
    let mut timings: Option<Value> = None;
    let mut usage: Option<Value> = None;
    let mut output_acc = String::new();

    while let Some(item) = stream.next().await {
        let bytes = item.map_err(|e| format!("SSE akış hatası: {e}"))?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf.drain(..=pos);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let raw = data.trim();
            if raw.is_empty() || raw == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(raw) {
                if let Some(t) = v.get("timings").filter(|t| t.is_object()) {
                    timings = Some(t.clone());
                }
                if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                    usage = Some(u.clone());
                }
                if let Some(d) = v
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                {
                    let c_txt = d.get("content").and_then(|s| s.as_str()).unwrap_or("");
                    let r_txt = d
                        .get("reasoning_content")
                        .and_then(|s| s.as_str())
                        .unwrap_or("");
                    if !c_txt.is_empty() || !r_txt.is_empty() {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        output_acc.push_str(r_txt);
                        output_acc.push_str(c_txt);
                        chunks_with_text += 1;
                    }
                }
            }
        }
    }

    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft = ttft_ms.unwrap_or(wall_ms);

    let (prompt_n, cache_n, predicted_n, prompt_ms, prompt_tok_s, _decode_ms, decode_tok_s) =
        if let Some(ref tim) = timings {
            let pn = tim.get("prompt_n").and_then(|v| v.as_u64()).unwrap_or(0);
            let cn = tim.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0);
            let gn = tim
                .get("predicted_n")
                .and_then(|v| v.as_u64())
                .unwrap_or(chunks_with_text);
            let pms = tim
                .get("prompt_ms")
                .and_then(|v| v.as_f64())
                .unwrap_or(ttft);
            let ptps = tim
                .get("prompt_per_second")
                .and_then(|v| v.as_f64())
                .unwrap_or(if pms > 0.0 {
                    pn as f64 * 1000.0 / pms
                } else {
                    0.0
                });
            let dms = tim
                .get("predicted_ms")
                .and_then(|v| v.as_f64())
                .unwrap_or((wall_ms - ttft).max(0.0));
            let dtps = tim
                .get("predicted_per_second")
                .and_then(|v| v.as_f64())
                .unwrap_or(if dms > 0.0 {
                    gn as f64 * 1000.0 / dms
                } else {
                    0.0
                });
            (pn, cn, gn, pms, ptps, dms, dtps)
        } else {
            let pn = usage
                .as_ref()
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let gn = usage
                .as_ref()
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(chunks_with_text);
            let dms = (wall_ms - ttft).max(1e-3);
            let dtps = if gn > 1 {
                (gn - 1) as f64 * 1000.0 / dms
            } else {
                0.0
            };
            let ptps = if ttft > 0.0 {
                pn as f64 * 1000.0 / ttft
            } else {
                0.0
            };
            (pn, 0, gn, ttft, ptps, dms, dtps)
        };

    Ok(SingleCallMetrics {
        ttft_ms: ttft,
        wall_ms,
        prompt_n,
        cache_n,
        predicted_n,
        prompt_ms,
        prompt_tok_s,
        decode_tok_s,
        output_hash: fnv1a_hex(&output_acc),
    })
}

#[derive(Debug, Clone)]
pub struct EmbeddingCallMetrics {
    pub wall_ms: f64,
    pub dim: usize,
    pub l2_norm: f64,
    pub prompt_tokens: u64,
}

pub async fn run_embedding_call(
    client: &Client,
    base_url: &str,
    api_token: Option<&str>,
    input: &str,
) -> Result<EmbeddingCallMetrics, String> {
    let url = format!("{}/v1/embeddings", base_url.trim_end_matches('/'));
    let payload = json!({
        "input": input,
        "encoding_format": "float",
    });
    let t0 = Instant::now();
    let mut req = client
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(120));
    if let Some(tok) = api_token.filter(|t| !t.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("POST {url} hatası: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {code}: {txt}"));
    }
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("embedding JSON decode hatası: {e}"))?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let emb = val
        .pointer("/data/0/embedding")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "missing /data/0/embedding array".to_string())?;
    let dim = emb.len();
    let l2_norm = emb
        .iter()
        .filter_map(|v| v.as_f64())
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let prompt_tokens = val
        .pointer("/usage/prompt_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    Ok(EmbeddingCallMetrics {
        wall_ms,
        dim,
        l2_norm,
        prompt_tokens,
    })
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

pub(crate) fn extract_pcie_kib_per_tok(zwaan_val: &Value) -> Option<f64> {
    let dp = zwaan_val
        .get("profile")
        .or_else(|| zwaan_val.get("decode_profile"))?
        .as_object()?;
    let h2d = dp
        .get("h2d_kib_per_tok")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let d2h = dp
        .get("d2h_kib_per_tok")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    Some(((h2d + d2h) * 100.0).round() / 100.0)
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

        // Optional P3 prefill length sweep (MoE only)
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
