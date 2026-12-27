//! OpenAI-compatible `/v1/*` gateway route handlers and SSE/JSON relay for `zwaand`.

use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use tokio::sync::{watch, OwnedSemaphorePermit};
use tokio_stream::wrappers::ReceiverStream;

use crate::api::AppState;
use crate::body_limit::parse_json_value;
use crate::chat_proxy::{build_layer_k_profile, resolve_lora_isolation};
pub use crate::openai_validate::openai_error;
use crate::openai_validate::{
    ensure_usage_object, openai_error_with_retry_after, reject_unknown_keys, validate_max_tokens,
    validate_messages_non_empty, validate_model_architecture_params, validate_response_format,
    validate_single_slot_n, validate_stream_options, validate_zwaan_routing_and_k,
    CHAT_ALLOWED_KEYS, COMPLETIONS_ALLOWED_KEYS, EMBEDDINGS_ALLOWED_KEYS,
};
use crate::request_id::current_request_id;

async fn apply_zwaan_extensions_and_isolation(
    state: &AppState,
    payload: &mut Map<String, Value>,
    allow_voc: bool,
) {
    let lora_id = payload.remove("lora_id").and_then(|v| v.as_i64());
    let explicit_lora = payload.remove("lora").and_then(|v| v.as_array().cloned());
    let lora_res = resolve_lora_isolation(state, lora_id, explicit_lora).await;
    if let Some(lora_vec) = lora_res.per_req_lora {
        payload.insert("lora".into(), Value::Array(lora_vec));
    }
    if lora_res.lora_changed {
        payload.insert("cache_prompt".into(), json!(false));
    }

    let routing = payload
        .remove("zwaan_routing")
        .or_else(|| payload.remove("argus_routing"))
        .and_then(|v| v.as_str().map(ToOwned::to_owned));
    let explicit_think = payload.remove("enable_thinking").and_then(|v| v.as_bool());
    let think_k = payload
        .remove("think_k")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or(4);

    if let Some(route) = routing.as_deref() {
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
        match route {
            "fast" if is_moe => {
                payload.entry("moe_top_k").or_insert_with(|| json!(2));
                if allow_voc && !payload.contains_key("chat_template_kwargs") {
                    payload.insert(
                        "chat_template_kwargs".into(),
                        json!({"enable_thinking": explicit_think.unwrap_or(false)}),
                    );
                }
            }
            "balanced" if is_moe => {
                payload.entry("moe_top_k").or_insert_with(|| json!(4));
                if allow_voc && !payload.contains_key("chat_template_kwargs") {
                    payload.insert(
                        "chat_template_kwargs".into(),
                        json!({"enable_thinking": explicit_think.unwrap_or(true)}),
                    );
                }
            }
            "deep" if is_moe => {
                payload.entry("moe_top_k").or_insert_with(|| json!(8));
                if allow_voc && !payload.contains_key("chat_template_kwargs") {
                    payload.insert(
                        "chat_template_kwargs".into(),
                        json!({"enable_thinking": explicit_think.unwrap_or(true)}),
                    );
                }
            }
            "hourglass" if is_moe => {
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
                payload
                    .entry("moe_top_k_layers")
                    .or_insert_with(|| json!(build_layer_k_profile(n_layers, 4, 8)));
                if allow_voc && !payload.contains_key("chat_template_kwargs") {
                    payload.insert(
                        "chat_template_kwargs".into(),
                        json!({"enable_thinking": explicit_think.unwrap_or(true)}),
                    );
                }
            }
            "auto" if allow_voc && native_voc => {
                payload.insert("voc".into(), json!(true));
                payload.insert("think_k".into(), json!(if think_k == 4 { 4 } else { 8 }));
            }
            _ => {
                if let Some(et) = explicit_think {
                    if allow_voc && !payload.contains_key("chat_template_kwargs") {
                        payload.insert(
                            "chat_template_kwargs".into(),
                            json!({"enable_thinking": et}),
                        );
                    }
                }
            }
        }
    } else if let Some(et) = explicit_think {
        if allow_voc && !payload.contains_key("chat_template_kwargs") {
            payload.insert(
                "chat_template_kwargs".into(),
                json!({"enable_thinking": et}),
            );
        }
    }

    if !payload.contains_key("max_tokens") {
        if let Some(mct) = payload.get("max_completion_tokens").cloned() {
            if !mct.is_null() {
                payload.insert("max_tokens".into(), mct);
            }
        }
    }
}

fn acquire_queue_permit(state: &AppState) -> Result<OwnedSemaphorePermit, Response> {
    if state.draining.load(Ordering::Acquire) {
        state.metrics.record_not_ready();
        return Err(openai_error_with_retry_after(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "server_draining",
            None,
            "Server is draining active requests for shutdown.",
            5,
        ));
    }
    let permit = state
        .queue_permits
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            state.metrics.record_queue_full();
            openai_error_with_retry_after(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "queue_full",
                None,
                "Zwaan request queue is full; retry after the active request finishes.",
                1,
            )
        })?;
    if state.draining.load(Ordering::Acquire) {
        drop(permit);
        state.metrics.record_not_ready();
        return Err(openai_error_with_retry_after(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "server_draining",
            None,
            "Server is draining active requests for shutdown.",
            5,
        ));
    }
    Ok(permit)
}

fn loaded_inprocess_n_ctx(state: &AppState) -> Option<u32> {
    state
        .inprocess
        .as_ref()
        .and_then(|rt| rt.try_status())
        .filter(|s| s.ready && s.n_ctx > 0)
        .map(|s| s.n_ctx)
}

async fn resolve_active_model_entries(state: &AppState) -> Vec<Value> {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Some(ref rt) = state.inprocess {
        let st = rt.status().await;
        if st.ready && !st.model_name.is_empty() {
            return vec![json!({
                "id": st.model_name,
                "object": "model",
                "created": created,
                "owned_by": "zwaan",
                "meta": {
                    "engine_mode": "inprocess",
                    "n_ctx": st.n_ctx,
                    "model_path": st.model_path,
                }
            })];
        }
        return Vec::new();
    }
    if let Ok(r) = state
        .client
        .get(format!("{}/v1/models", state.upstream_base))
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        if r.status().is_success() {
            if let Ok(mut v) = r.json::<Value>().await {
                if let Some(arr) = v.get_mut("data").and_then(|d| d.as_array_mut()) {
                    for item in arr.iter_mut() {
                        if let Some(obj) = item.as_object_mut() {
                            if let Some(raw_id) = obj
                                .get("id")
                                .and_then(|s| s.as_str())
                                .map(ToOwned::to_owned)
                            {
                                if raw_id.contains('/')
                                    && raw_id.to_ascii_lowercase().ends_with(".gguf")
                                {
                                    if let Some(stem) =
                                        Path::new(&raw_id).file_stem().and_then(|s| s.to_str())
                                    {
                                        obj.insert("id".into(), json!(stem));
                                        let meta = obj.entry("meta").or_insert_with(|| json!({}));
                                        if let Some(mobj) = meta.as_object_mut() {
                                            mobj.entry("model_path")
                                                .or_insert_with(|| json!(raw_id));
                                        }
                                    }
                                }
                            }
                            obj.entry("object").or_insert_with(|| json!("model"));
                            obj.entry("owned_by").or_insert_with(|| json!("zwaan"));
                            obj.entry("created").or_insert_with(|| json!(created));
                        }
                    }
                    if !arr.is_empty() {
                        return arr.clone();
                    }
                }
            }
        }
    }
    if let Ok(r) = state
        .client
        .get(format!("{}/props", state.upstream_base))
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        if r.status().is_success() {
            if let Ok(p) = r.json::<Value>().await {
                let mp = p
                    .get("model_path")
                    .or_else(|| p.get("model_alias"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("zwaan-local");
                let id = Path::new(mp)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(mp)
                    .to_string();
                let n_ctx = p
                    .get("default_generation_settings")
                    .and_then(|g| g.get("n_ctx"))
                    .and_then(|v| v.as_u64());
                return vec![json!({
                    "id": id,
                    "object": "model",
                    "created": created,
                    "owned_by": "zwaan",
                    "meta": { "n_ctx": n_ctx, "model_path": mp }
                })];
            }
        }
    }
    let cfg_model = state.config.read().await.llama_server_model.clone();
    if let Some(mp) = cfg_model {
        let id = Path::new(&mp)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&mp)
            .to_string();
        return vec![json!({
            "id": id,
            "object": "model",
            "created": created,
            "owned_by": "zwaan",
        })];
    }
    Vec::new()
}

pub async fn v1_models(State(state): State<AppState>) -> Json<Value> {
    let data = resolve_active_model_entries(&state).await;
    Json(json!({ "object": "list", "data": data }))
}

pub async fn v1_model_by_id(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
) -> Response {
    let data = resolve_active_model_entries(&state).await;
    if let Some(found) = data
        .into_iter()
        .find(|m| m.get("id").and_then(|v| v.as_str()) == Some(model_id.as_str()))
    {
        return (StatusCode::OK, Json(found)).into_response();
    }
    openai_error(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "model_not_found",
        Some("model"),
        format!("The model '{model_id}' does not exist or is not currently loaded."),
    )
}

async fn forward_openai_json_or_sse(
    state: AppState,
    upstream_url: String,
    mut payload: Map<String, Value>,
    stream_mode: bool,
    include_usage: bool,
    apply_isolation: Option<bool>,
    permit: OwnedSemaphorePermit,
) -> Response {
    let cancel_rx = state.cancel_tx.subscribe();
    let cancel_epoch = *cancel_rx.borrow();
    let timeout_secs = state.config.read().await.request_timeout_secs.max(5);
    let req_timeout = state.effective_request_timeout(timeout_secs);
    let http_req_id = current_request_id();

    if !stream_mode {
        let _permit = permit;
        let _guard = state.begin_request_guard();
        let _slot = state.slot_lock.lock().await;

        if let Some(allow_voc) = apply_isolation {
            apply_zwaan_extensions_and_isolation(&state, &mut payload, allow_voc).await;
        }

        let mut cancel_rx = cancel_rx;
        let send_fut = state
            .client
            .post(&upstream_url)
            .json(&Value::Object(payload))
            .send();

        let resp_res = tokio::select! {
            _ = cancel_rx.changed() => {
                state.metrics.record_cancelled();
                return openai_error(
                    StatusCode::from_u16(499).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
                    "server_error",
                    "request_cancelled",
                    None,
                    "Request cancelled before completion.",
                );
            }
            r = tokio::time::timeout(req_timeout, send_fut) => r,
        };

        let resp = match resp_res {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                state.metrics.record_failed();
                return openai_error(
                    StatusCode::BAD_GATEWAY,
                    "server_error",
                    "upstream_connection_error",
                    None,
                    format!("Backend connection error: {e}"),
                );
            }
            Err(_) => {
                state.metrics.record_timed_out();
                return openai_error(
                    StatusCode::GATEWAY_TIMEOUT,
                    "server_error",
                    "request_timeout",
                    None,
                    format!("Request timed out after {:.1}s", req_timeout.as_secs_f64()),
                );
            }
        };

        let status =
            StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                if v.get("error").is_some() {
                    return (status, Json(v)).into_response();
                }
            }
            let snippet: String = text.chars().take(400).collect();
            return openai_error(status, "server_error", "upstream_error", None, snippet);
        }
        return match serde_json::from_str::<Value>(&text) {
            Ok(mut v) => {
                ensure_usage_object(&mut v);
                (StatusCode::OK, Json(v)).into_response()
            }
            Err(_) => (StatusCode::OK, text).into_response(),
        };
    }

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    let active_guard = state.begin_request_guard();
    tokio::spawn(async move {
        let _permit = permit;
        let _guard = active_guard;
        let _slot = state.slot_lock.lock().await;

        if let Some(allow_voc) = apply_isolation {
            apply_zwaan_extensions_and_isolation(&state, &mut payload, allow_voc).await;
        }

        let run = relay_openai_sse(
            &state,
            &upstream_url,
            payload,
            include_usage,
            &tx,
            cancel_rx,
            cancel_epoch,
        );
        if tokio::time::timeout(req_timeout, run).await.is_err() {
            state.metrics.record_timed_out();
            let mut err = json!({
                "message": format!("Streaming request timed out after {:.1}s", req_timeout.as_secs_f64()),
                "type": "server_error",
                "code": "request_timeout",
            });
            if let Some(ref id) = http_req_id {
                err["request_id"] = json!(id);
            }
            let err_json = json!({ "error": err });
            let _ = tx
                .send(Ok(Event::default().data(err_json.to_string())))
                .await;
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        }
    });

    let mut resp = Sse::new(ReceiverStream::new(rx))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

async fn relay_openai_sse(
    state: &AppState,
    upstream_url: &str,
    payload: Map<String, Value>,
    include_usage: bool,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
    mut cancel_rx: watch::Receiver<u64>,
    cancel_epoch: u64,
) {
    let resp = match state
        .client
        .post(upstream_url)
        .json(&Value::Object(payload))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            let err = json!({"error": {"message": format!("Backend connection error: {e}"), "type": "server_error", "code": "upstream_connection_error"}});
            let _ = tx.send(Ok(Event::default().data(err.to_string()))).await;
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            return;
        }
    };

    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        let snippet: String = body.chars().take(400).collect();
        let err = json!({"error": {"message": format!("Backend HTTP {code}: {snippet}"), "type": "server_error", "code": "upstream_error"}});
        let _ = tx.send(Ok(Event::default().data(err.to_string()))).await;
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        return;
    }

    let mut stream = resp.bytes_stream();
    let mut line_buf = String::new();
    let mut saw_usage = false;
    let mut saw_done = false;
    let mut last_timings: Option<Value> = None;
    let mut last_id = "chatcmpl-zwaan".to_string();
    let mut last_model = "zwaan-local".to_string();

    loop {
        if *cancel_rx.borrow() != cancel_epoch || tx.is_closed() {
            return;
        }
        let next = tokio::select! {
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() != cancel_epoch {
                    return;
                }
                continue;
            }
            _ = tx.closed() => return,
            item = stream.next() => item,
        };

        let Some(chunk_res) = next else { break };
        let bytes = match chunk_res {
            Ok(b) => b,
            Err(e) => {
                let err = json!({"error": {"message": format!("Upstream stream error: {e}"), "type": "server_error", "code": "upstream_stream_error"}});
                let _ = tx.send(Ok(Event::default().data(err.to_string()))).await;
                break;
            }
        };
        line_buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = line_buf.find('\n') {
            let line = line_buf[..nl].trim().to_string();
            line_buf.drain(..=nl);
            let Some(raw) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if raw.is_empty() {
                continue;
            }
            if raw == "[DONE]" {
                if include_usage && !saw_usage {
                    if let Some(ref tim) = last_timings {
                        let p = tim.get("prompt_n").and_then(|v| v.as_u64()).unwrap_or(0)
                            + tim.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0);
                        let c = tim.get("predicted_n").and_then(|v| v.as_u64()).unwrap_or(0);
                        let usage_chunk = json!({
                            "id": last_id,
                            "object": "chat.completion.chunk",
                            "model": last_model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": p,
                                "completion_tokens": c,
                                "total_tokens": p + c,
                            }
                        });
                        if tx
                            .send(Ok(Event::default().data(usage_chunk.to_string())))
                            .await
                            .is_err()
                        {
                            return;
                        }
                        saw_usage = true;
                    }
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                saw_done = true;
                break;
            }
            if let Ok(v) = serde_json::from_str::<Value>(raw) {
                if v.get("usage").and_then(|u| u.as_object()).is_some() {
                    saw_usage = true;
                }
                if let Some(t) = v.get("timings").filter(|t| t.is_object()) {
                    last_timings = Some(t.clone());
                }
                if let Some(id) = v.get("id").and_then(|s| s.as_str()) {
                    last_id = id.to_string();
                }
                if let Some(m) = v.get("model").and_then(|s| s.as_str()) {
                    last_model = m.to_string();
                }
            }
            if tx.send(Ok(Event::default().data(raw))).await.is_err() {
                return;
            }
        }
        if saw_done {
            break;
        }
    }
    if !saw_done {
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    }
}

pub async fn v1_chat_completions(State(state): State<AppState>, bytes: Bytes) -> Response {
    let body = match parse_json_value(&bytes, true) {
        Ok(v) => v,
        Err(resp) => {
            state.metrics.record_invalid();
            return resp;
        }
    };
    let Some(obj) = body.as_object().cloned() else {
        state.metrics.record_invalid();
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
            None,
            "Request body must be a JSON object",
        );
    };
    if let Err(resp) = reject_unknown_keys(&obj, CHAT_ALLOWED_KEYS, "/v1/chat/completions") {
        state.metrics.record_invalid();
        return resp;
    }
    if let Err(resp) = validate_messages_non_empty(&obj) {
        state.metrics.record_invalid();
        return resp;
    }
    if let Err(resp) =
        validate_max_tokens(&obj, state.max_tokens_limit, loaded_inprocess_n_ctx(&state))
    {
        state.metrics.record_invalid();
        return resp;
    }
    if let Err(resp) = validate_single_slot_n(&obj, "/v1/chat/completions") {
        state.metrics.record_invalid();
        return resp;
    }
    if let Err(resp) = validate_response_format(&obj) {
        state.metrics.record_invalid();
        return resp;
    }
    if let Err(resp) = validate_zwaan_routing_and_k(&obj) {
        state.metrics.record_invalid();
        return resp;
    }
    if let Some(layout) = state.active_model_layout().await {
        if let Err(resp) = validate_model_architecture_params(
            &obj,
            layout.capabilities.has_routed_moe(),
            &layout.capabilities.architecture_class_label(),
        ) {
            state.metrics.record_invalid();
            return resp;
        }
    }
    let include_usage = match validate_stream_options(&obj) {
        Ok(u) => u,
        Err(resp) => {
            state.metrics.record_invalid();
            return resp;
        }
    };
    let stream_mode = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let permit = match acquire_queue_permit(&state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Some(ref rt) = state.inprocess {
        return crate::inprocess_http::handle_openai_inprocess(
            state.clone(),
            rt.clone(),
            obj,
            true,
            stream_mode,
            include_usage,
            permit,
        )
        .await;
    }
    let url = format!("{}/chat/completions", state.upstream_v1);
    forward_openai_json_or_sse(
        state,
        url,
        obj,
        stream_mode,
        include_usage,
        Some(true),
        permit,
    )
    .await
}

pub async fn v1_completions(State(state): State<AppState>, bytes: Bytes) -> Response {
    let body = match parse_json_value(&bytes, true) {
        Ok(v) => v,
        Err(resp) => {
            state.metrics.record_invalid();
            return resp;
        }
    };
    let Some(obj) = body.as_object().cloned() else {
        state.metrics.record_invalid();
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
            None,
            "Request body must be a JSON object",
        );
    };
    if let Err(resp) = reject_unknown_keys(&obj, COMPLETIONS_ALLOWED_KEYS, "/v1/completions") {
        state.metrics.record_invalid();
        return resp;
    }
    if obj.get("prompt").map(|v| v.is_null()).unwrap_or(true) {
        state.metrics.record_invalid();
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_required_parameter",
            Some("prompt"),
            "Missing required parameter: 'prompt'",
        );
    }
    if let Err(resp) =
        validate_max_tokens(&obj, state.max_tokens_limit, loaded_inprocess_n_ctx(&state))
    {
        state.metrics.record_invalid();
        return resp;
    }
    if let Err(resp) = validate_single_slot_n(&obj, "/v1/completions") {
        state.metrics.record_invalid();
        return resp;
    }
    if let Err(resp) = validate_zwaan_routing_and_k(&obj) {
        state.metrics.record_invalid();
        return resp;
    }
    if let Some(layout) = state.active_model_layout().await {
        if let Err(resp) = validate_model_architecture_params(
            &obj,
            layout.capabilities.has_routed_moe(),
            &layout.capabilities.architecture_class_label(),
        ) {
            state.metrics.record_invalid();
            return resp;
        }
    }
    let include_usage = match validate_stream_options(&obj) {
        Ok(u) => u,
        Err(resp) => {
            state.metrics.record_invalid();
            return resp;
        }
    };
    let stream_mode = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let permit = match acquire_queue_permit(&state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Some(ref rt) = state.inprocess {
        return crate::inprocess_http::handle_openai_inprocess(
            state.clone(),
            rt.clone(),
            obj,
            false,
            stream_mode,
            include_usage,
            permit,
        )
        .await;
    }
    let url = format!("{}/completions", state.upstream_v1);
    forward_openai_json_or_sse(
        state,
        url,
        obj,
        stream_mode,
        include_usage,
        Some(false),
        permit,
    )
    .await
}

pub async fn v1_embeddings(State(state): State<AppState>, bytes: Bytes) -> Response {
    let body = match parse_json_value(&bytes, true) {
        Ok(v) => v,
        Err(resp) => {
            state.metrics.record_invalid();
            return resp;
        }
    };
    let Some(obj) = body.as_object().cloned() else {
        state.metrics.record_invalid();
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
            None,
            "Request body must be a JSON object",
        );
    };
    if let Err(resp) = reject_unknown_keys(&obj, EMBEDDINGS_ALLOWED_KEYS, "/v1/embeddings") {
        return resp;
    }
    if obj.get("input").map(|v| v.is_null()).unwrap_or(true) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_required_parameter",
            Some("input"),
            "Missing required parameter: 'input'",
        );
    }
    if let Some(fmt) = obj.get("encoding_format").filter(|v| !v.is_null()) {
        if !matches!(fmt.as_str(), Some("float") | Some("base64")) {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some("encoding_format"),
                "Unsupported 'encoding_format' (supported: 'float', 'base64')",
            );
        }
    }
    if let Err(resp) = validate_zwaan_routing_and_k(&obj) {
        return resp;
    }
    if let Some(layout) = state.active_model_layout().await {
        if let Err(resp) = validate_model_architecture_params(
            &obj,
            layout.capabilities.has_routed_moe(),
            &layout.capabilities.architecture_class_label(),
        ) {
            return resp;
        }
    }
    if let Some(ref rt) = state.inprocess {
        let Some(attached) = rt.attached_encoder() else {
            return crate::inprocess_embeddings::missing_encoder_response(&state, rt);
        };
        let inputs = match crate::inprocess_embeddings::parse_embedding_inputs(obj.get("input")) {
            Ok(v) => v,
            Err(msg) => {
                state.metrics.record_invalid();
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_input",
                    Some("input"),
                    msg,
                );
            }
        };
        let as_base64 = obj
            .get("encoding_format")
            .and_then(|v| v.as_str())
            .is_some_and(|s| s == "base64");
        let permit = match acquire_queue_permit(&state) {
            Ok(p) => p,
            Err(resp) => return resp,
        };
        return crate::inprocess_embeddings::handle_inprocess_embeddings(
            state, attached, inputs, as_base64, permit,
        )
        .await;
    }
    let permit = match acquire_queue_permit(&state) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let url = format!("{}/embeddings", state.upstream_v1);
    forward_openai_json_or_sse(state, url, obj, false, false, None, permit).await
}
