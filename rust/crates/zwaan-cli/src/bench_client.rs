//! Streaming/embedding HTTP client helpers and summary statistics for `zwaan bench`.

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use zwaan_core::hw_discovery::fnv1a_64_hex;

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
        output_hash: fnv1a_64_hex(&output_acc),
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
