use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::Path;
use tokio::sync::watch;
use tokio_stream::wrappers::ReceiverStream;

use crate::api::AppState;
use crate::body_limit::parse_json_value;
use crate::request_id::{current_request_id, typed_json_error};

#[derive(Deserialize)]
pub struct ChatReq {
    pub messages: Vec<Value>,
    #[serde(default = "default_routing")]
    pub routing: String,
    #[serde(default = "default_think_k")]
    pub think_k: u32,
    #[serde(default = "default_temp")]
    pub temperature: f64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    pub lora_id: Option<i64>,
}

fn default_routing() -> String {
    "auto".into()
}
fn default_think_k() -> u32 {
    4
}
fn default_temp() -> f64 {
    0.6
}
fn default_max_tokens() -> u32 {
    2048
}

pub(crate) fn build_layer_k_profile(n_layers: usize, edge_k: u32, mid_k: u32) -> Vec<u32> {
    if n_layers == 0 {
        return Vec::new();
    }
    let edge = (n_layers / 4).max(1);
    (0..n_layers)
        .map(|il| {
            if il < edge || il >= n_layers.saturating_sub(edge) {
                edge_k
            } else {
                mid_k
            }
        })
        .collect()
}

use std::sync::atomic::Ordering;
use std::time::Duration;

fn sse_event(name: &str, data: Value) -> Result<Event, Infallible> {
    Ok(Event::default().event(name).data(data.to_string()))
}

pub(crate) struct ResolvedLoraIsolation {
    pub active_label: String,
    pub per_req_lora: Option<Vec<Value>>,
    pub lora_changed: bool,
}

/// Resolve per-request LoRA isolation (`lora_id` or explicit `lora` array) and track signature
/// transitions in `state.last_lora_sig` so KV prompt cache is invalidated across adapter switches.
pub(crate) async fn resolve_lora_isolation(
    state: &AppState,
    lora_id: Option<i64>,
    explicit_lora: Option<Vec<Value>>,
) -> ResolvedLoraIsolation {
    let mut active_label = String::new();
    let mut per_req_lora = explicit_lora;

    if per_req_lora.is_some() {
        active_label = "custom".into();
    } else {
        let model_sig = state
            .config
            .read()
            .await
            .llama_server_model
            .clone()
            .unwrap_or_default();
        if let Some(loaded) = state.cached_loras(&model_sig).await {
            if let Some(lid) = lora_id {
                if lid < 0 {
                    per_req_lora = Some(
                        loaded
                            .iter()
                            .filter_map(|a| {
                                let id = a.get("id")?.as_i64()?;
                                Some(json!({"id": id, "scale": 0.0}))
                            })
                            .collect(),
                    );
                    active_label = "Base".into();
                } else {
                    per_req_lora = Some(
                        loaded
                            .iter()
                            .filter_map(|a| {
                                let id = a.get("id")?.as_i64()?;
                                Some(json!({"id": id, "scale": if id == lid { 1.0 } else { 0.0 }}))
                            })
                            .collect(),
                    );
                    active_label = loaded
                        .iter()
                        .find(|a| a.get("id").and_then(|v| v.as_i64()) == Some(lid))
                        .and_then(|a| a.get("name").and_then(|v| v.as_str()))
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| format!("lora-{lid}"));
                }
            } else if !loaded.is_empty() {
                let active_names: Vec<String> = loaded
                    .iter()
                    .filter(|a| a.get("scale").and_then(|v| v.as_f64()).unwrap_or(0.0) > 0.0)
                    .filter_map(|a| {
                        a.get("name")
                            .and_then(|v| v.as_str())
                            .map(ToOwned::to_owned)
                    })
                    .collect();
                active_label = if active_names.is_empty() {
                    "Base".into()
                } else {
                    active_names.join("+")
                };
            }
        }
    }

    let cur_sig = per_req_lora
        .as_ref()
        .map(|v| serde_json::to_string(v).unwrap_or_default())
        .unwrap_or_else(|| format!("global:{active_label}"));
    let lora_changed = {
        let mut last = state.last_lora_sig.lock().await;
        let changed = match last.as_deref() {
            Some(prev) => prev != cur_sig,
            None => !active_label.is_empty(),
        };
        *last = Some(cur_sig);
        changed
    };

    ResolvedLoraIsolation {
        active_label,
        per_req_lora,
        lora_changed,
    }
}

pub async fn api_chat_stop(State(state): State<AppState>) -> Json<Value> {
    let stopped = state.trigger_cancel();
    Json(json!({ "ok": true, "stopped": stopped }))
}

pub async fn api_chat(State(state): State<AppState>, bytes: Bytes) -> Response {
    let raw = match parse_json_value(&bytes, false) {
        Ok(v) => v,
        Err(resp) => {
            state.metrics.record_invalid();
            return resp;
        }
    };
    let req: ChatReq = match serde_json::from_value(raw) {
        Ok(r) => r,
        Err(e) => {
            state.metrics.record_invalid();
            return typed_json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                format!("Invalid /api/chat payload: {e}"),
            );
        }
    };
    if req.messages.is_empty() {
        state.metrics.record_invalid();
        return typed_json_error(
            StatusCode::BAD_REQUEST,
            "invalid_value",
            "'messages' must contain at least one message",
        );
    }
    if req.max_tokens == 0 || req.max_tokens > state.max_tokens_limit {
        state.metrics.record_invalid();
        return typed_json_error(
            StatusCode::BAD_REQUEST,
            "invalid_value",
            format!(
                "'max_tokens' must be in 1..={} (got {})",
                state.max_tokens_limit, req.max_tokens
            ),
        );
    }
    if state.draining.load(Ordering::Acquire) {
        state.metrics.record_not_ready();
        let mut resp = typed_json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_draining",
            "Server is draining active requests for shutdown.",
        );
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
        return resp;
    }
    let permit = match state.queue_permits.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            state.metrics.record_queue_full();
            let mut resp = typed_json_error(
                StatusCode::TOO_MANY_REQUESTS,
                "queue_full",
                "Zwaan istek kuyruğu dolu; lütfen aktif isteğin bitmesini bekleyin.",
            );
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            return resp;
        }
    };
    if state.draining.load(Ordering::Acquire) {
        drop(permit);
        state.metrics.record_not_ready();
        let mut resp = typed_json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_draining",
            "Server is draining active requests for shutdown.",
        );
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
        return resp;
    }
    if let Some(ref rt) = state.inprocess {
        return crate::inprocess_http::handle_api_chat_inprocess(
            state.clone(),
            rt.clone(),
            req,
            permit,
        )
        .await;
    }

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel_rx = state.cancel_tx.subscribe();
    let cancel_epoch = *cancel_rx.borrow();
    let active_guard = state.begin_request_guard();
    let http_req_id = current_request_id();

    tokio::spawn(async move {
        let _permit = permit;
        let _active_guard = active_guard;
        let _slot = state.slot_lock.lock().await;

        let timeout_secs = state.config.read().await.request_timeout_secs.max(5);
        let req_timeout = state.effective_request_timeout(timeout_secs);
        let run = run_chat_stream(&state, req, &tx, cancel_rx, cancel_epoch);
        if tokio::time::timeout(req_timeout, run).await.is_err() {
            state.metrics.record_timed_out();
            let mut err = json!({
                "code": "request_timeout",
                "message": format!("İstek zaman aşımına uğradı ({:.1}s)", req_timeout.as_secs_f64()),
            });
            if let Some(ref id) = http_req_id {
                err["request_id"] = json!(id);
            }
            let _ = tx.send(sse_event("error", err)).await;
        }
    });

    let stream = ReceiverStream::new(rx);
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

async fn run_chat_stream(
    state: &AppState,
    req: ChatReq,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    mut cancel_rx: watch::Receiver<u64>,
    cancel_epoch: u64,
) {
    let lora_res = resolve_lora_isolation(state, req.lora_id, None).await;
    let active_lora_label = lora_res.active_label;
    let per_req_lora = lora_res.per_req_lora;
    let lora_changed = lora_res.lora_changed;

    let mut chosen_k: u32 = 0;
    let mut layer_profile: Option<Vec<u32>> = None;
    let mut enable_thinking = req.enable_thinking.unwrap_or(false);
    let mut meta = serde_json::Map::new();
    meta.insert("routing".into(), json!(req.routing));
    if !active_lora_label.is_empty() {
        meta.insert("lora".into(), json!(active_lora_label));
    }
    if lora_changed {
        meta.insert("kv_invalidated".into(), json!(true));
    }

    let is_moe = state
        .active_model_layout()
        .await
        .map(|l| l.capabilities.has_routed_moe())
        .unwrap_or(true);
    let native_voc = state
        .supervisor
        .status()
        .await
        .capabilities
        .as_ref()
        .map(|c| c.supports_native_voc)
        .unwrap_or(false)
        && is_moe;

    let mut forward_native_voc = false;
    if !is_moe {
        meta.insert("enable_thinking".into(), json!(enable_thinking));
    } else {
        match req.routing.as_str() {
            "fast" => {
                chosen_k = 2;
                enable_thinking = false;
                meta.insert("moe_top_k".into(), json!(2));
                meta.insert("enable_thinking".into(), json!(false));
            }
            "balanced" => {
                chosen_k = 4;
                enable_thinking = req.enable_thinking.unwrap_or(true);
                meta.insert("moe_top_k".into(), json!(4));
                meta.insert("enable_thinking".into(), json!(enable_thinking));
            }
            "deep" => {
                chosen_k = 8;
                enable_thinking = req.enable_thinking.unwrap_or(true);
                meta.insert("moe_top_k".into(), json!(8));
                meta.insert("enable_thinking".into(), json!(enable_thinking));
            }
            "hourglass" => {
                let mut n_layers = 30usize;
                if let Ok(pr) = state
                    .client
                    .get(format!("{}/props", state.upstream_base))
                    .timeout(Duration::from_millis(1500))
                    .send()
                    .await
                {
                    if let Ok(pv) = pr.json::<Value>().await {
                        if let Some(mp) = pv.get("model_path").and_then(|v| v.as_str()) {
                            if let Some(l) = state.cached_gguf_layout(Path::new(mp)).await {
                                if l.block_count > 0 {
                                    n_layers = l.block_count;
                                }
                            }
                        }
                    }
                }
                layer_profile = Some(build_layer_k_profile(n_layers, 4, 8));
                enable_thinking = req.enable_thinking.unwrap_or(true);
                meta.insert("moe_top_k".into(), json!(0));
                meta.insert("moe_top_k_layers".into(), json!(format!("4/8/{n_layers}L")));
                meta.insert("enable_thinking".into(), json!(enable_thinking));
            }
            "auto" => {
                if native_voc {
                    forward_native_voc = true;
                    meta.insert("native_voc".into(), json!(true));
                    meta.insert(
                        "think_k".into(),
                        json!(if req.think_k == 4 { 4 } else { 8 }),
                    );
                } else {
                    meta.insert("moe_top_k".into(), json!(0));
                    meta.insert("enable_thinking".into(), json!(enable_thinking));
                    meta.insert("voc_fallback".into(), json!(true));
                }
            }
            _ => {
                meta.insert("moe_top_k".into(), json!(0));
                meta.insert("enable_thinking".into(), json!(enable_thinking));
            }
        }
    }

    let normalized_effort = req
        .reasoning_effort
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "off" | "low" | "high" | "xhigh"));
    if let Some(ref eff) = normalized_effort {
        if eff == "off" {
            enable_thinking = false;
        } else {
            enable_thinking = true;
            meta.insert("reasoning_effort".into(), json!(eff));
        }
        meta.insert("enable_thinking".into(), json!(enable_thinking));
    }

    if tx
        .send(sse_event("meta", Value::Object(meta)))
        .await
        .is_err()
    {
        return;
    }

    let mut chat_template_kwargs = serde_json::Map::new();
    chat_template_kwargs.insert("enable_thinking".into(), json!(enable_thinking));
    if enable_thinking {
        if let Some(ref eff) = normalized_effort {
            if eff != "off" {
                chat_template_kwargs.insert("reasoning_effort".into(), json!(eff));
            }
        }
    }

    let mut timings = Value::Null;
    let mut cancelled = false;

    let mut payload = serde_json::Map::new();
    payload.insert("messages".into(), json!(req.messages));
    payload.insert("stream".into(), json!(true));
    payload.insert("temperature".into(), json!(req.temperature));
    payload.insert("max_tokens".into(), json!(req.max_tokens));
    payload.insert(
        "chat_template_kwargs".into(),
        Value::Object(chat_template_kwargs),
    );
    payload.insert("timings_per_token".into(), json!(false));
    if lora_changed {
        payload.insert("cache_prompt".into(), json!(false));
    }
    if chosen_k > 0 {
        payload.insert("moe_top_k".into(), json!(chosen_k));
    }
    if let Some(ref lp) = layer_profile {
        payload.insert("moe_top_k_layers".into(), json!(lp));
    }
    if forward_native_voc {
        payload.insert("voc".into(), json!(true));
        payload.insert(
            "think_k".into(),
            json!(if req.think_k == 4 { 4 } else { 8 }),
        );
    }
    if let Some(ref lora_vec) = per_req_lora {
        payload.insert("lora".into(), Value::Array(lora_vec.clone()));
    }

    let resp = match state
        .client
        .post(format!("{}/chat/completions", state.upstream_v1))
        .json(&Value::Object(payload))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            let _ = tx
                .send(sse_event(
                    "error",
                    json!({ "message": format!("Backend bağlantı hatası: {e}") }),
                ))
                .await;
            return;
        }
    };

    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        let snippet: String = body.chars().take(400).collect();
        let _ = tx
            .send(sse_event(
                "error",
                json!({ "message": format!("Backend HTTP {code}: {snippet}") }),
            ))
            .await;
        return;
    }

    let mut stream = resp.bytes_stream();
    let mut line_buf = String::new();

    loop {
        if *cancel_rx.borrow() != cancel_epoch || tx.is_closed() {
            cancelled = true;
            break;
        }
        let next_chunk = tokio::select! {
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() != cancel_epoch {
                    cancelled = true;
                    break;
                }
                continue;
            }
            _ = tx.closed() => {
                cancelled = true;
                break;
            }
            item = stream.next() => item,
        };

        let Some(chunk_res) = next_chunk else {
            break;
        };
        let bytes = match chunk_res {
            Ok(b) => b,
            Err(e) => {
                let _ = tx
                    .send(sse_event(
                        "error",
                        json!({ "message": format!("Akış okuma hatası: {e}") }),
                    ))
                    .await;
                return;
            }
        };
        line_buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = line_buf.find('\n') {
            let line = line_buf[..nl].trim().to_string();
            line_buf.drain(..=nl);
            let Some(raw) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if raw == "[DONE]" {
                break;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(raw) else {
                continue;
            };
            if let Some(t) = chunk.get("timings").filter(|v| v.is_object()) {
                timings = t.clone();
            }
            if let Some(voc_obj) = chunk.get("argus_voc").filter(|v| v.is_object()) {
                let mut vmeta = voc_obj.as_object().cloned().unwrap_or_default();
                vmeta.insert("routing".into(), json!(req.routing));
                if !active_lora_label.is_empty() {
                    vmeta.insert("lora".into(), json!(active_lora_label));
                }
                if tx
                    .send(sse_event("meta", Value::Object(vmeta)))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            let Some(delta) = chunk
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c0| c0.get("delta"))
            else {
                continue;
            };
            if let Some(r_tok) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                if !r_tok.is_empty()
                    && tx
                        .send(sse_event("thinking", json!({ "text": r_tok })))
                        .await
                        .is_err()
                {
                    return;
                }
            }
            if let Some(c_tok) = delta.get("content").and_then(|v| v.as_str()) {
                if !c_tok.is_empty()
                    && tx
                        .send(sse_event("token", json!({ "text": c_tok })))
                        .await
                        .is_err()
                {
                    return;
                }
            }
        }
    }

    if cancelled {
        let _ = tx
            .send(sse_event("done", json!({ "cancelled": true })))
            .await;
    } else {
        let tok_s = (timings
            .get("predicted_per_second")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            * 10.0)
            .round()
            / 10.0;
        let prompt_tok_s = (timings
            .get("prompt_per_second")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            * 10.0)
            .round()
            / 10.0;
        let _ = tx
            .send(sse_event(
                "done",
                json!({
                    "tok_s": tok_s,
                    "prompt_tok_s": prompt_tok_s,
                    "prompt_n": timings.get("prompt_n").and_then(|v| v.as_u64()).unwrap_or(0),
                    "cached_n": timings.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0),
                    "predicted_n": timings.get("predicted_n").and_then(|v| v.as_u64()).unwrap_or(0),
                }),
            ))
            .await;
    }
}
