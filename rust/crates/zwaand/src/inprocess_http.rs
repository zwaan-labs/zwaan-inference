//! HTTP / OpenAI SSE & JSON handlers backed directly by `InProcessRuntime` (`zwaan_core::scheduler`).
//!
//! Multiple HTTP/SSE clients execute concurrently without acquiring `state.slot_lock`.
//! Each request owns an independent `RequestCancelHandle` so client disconnect or timeout cancels
//! ONLY that request and never interferes with unrelated peers.

use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};
use tokio::sync::{mpsc, OwnedSemaphorePermit};
use zwaan_core::engine::SamplingParams;

use crate::api::AppState;
use crate::chat_proxy::ChatReq;
use crate::inprocess::{
    extract_chat_messages, CancelOnDropStream, GenerationEvent, GenerationRequest,
    InProcessRuntime, RequestCancelHandle, RuntimeSubmitError,
};
use crate::openai_validate::{openai_error, openai_error_with_retry_after};
use crate::request_id::current_request_id;

const RECLAIM_JOIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Cancels a non-streaming request immediately if the HTTP client disconnects before completion.
struct CancelGuard {
    cancel: Option<RequestCancelHandle>,
    finished: bool,
    metrics: Arc<crate::metrics::DaemonMetrics>,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if !self.finished {
            if let Some(tok) = self.cancel.take() {
                self.metrics.record_cancelled();
                tok.cancel();
            }
        }
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_stop_sequences(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

fn reject_unsupported_inprocess_params(obj: &Map<String, Value>) -> Option<Response> {
    for key in [
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "logit_bias",
        "top_logprobs",
        "reasoning_effort",
        "suffix",
        "voc",
        "moe_top_k",
        "moe_top_k_layers",
        "think_k",
        "lora_id",
        "lora",
        "zwaan_routing",
        "argus_routing",
    ] {
        if obj.get(key).is_some_and(|v| !v.is_null()) {
            return Some(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some(key),
                format!(
                    "Parameter '{key}' is not supported by the in-process native engine yet (fail-closed; no silent drop)."
                ),
            ));
        }
    }
    if obj.get("echo").and_then(|v| v.as_bool()).unwrap_or(false) {
        return Some(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_parameter",
            Some("echo"),
            "Parameter 'echo' is not supported by the in-process native engine yet (fail-closed; no silent drop).",
        ));
    }
    if obj
        .get("prompt")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| arr.len() != 1)
    {
        return Some(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_parameter",
            Some("prompt"),
            "Batched 'prompt' arrays with len != 1 are not supported by the in-process native engine yet (fail-closed; no silent drop).",
        ));
    }
    if obj
        .get("logprobs")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return Some(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_parameter",
            Some("logprobs"),
            "Parameter 'logprobs' is not supported by the in-process native engine yet (fail-closed; no silent drop).",
        ));
    }
    if let Some(rf) = obj.get("response_format").filter(|v| !v.is_null()) {
        let rf_type = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if rf_type != "text" {
            return Some(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some("response_format"),
                format!(
                    "response_format.type={rf_type:?} is not supported by the in-process native engine yet (only 'text' is supported; fail-closed)."
                ),
            ));
        }
    }
    None
}

fn parse_sampling(obj: &Map<String, Value>) -> (SamplingParams, f32, f32) {
    let mut sp = SamplingParams::default();
    if let Some(t) = obj.get("temperature").and_then(|v| v.as_f64()) {
        sp.temperature = t as f32;
    }
    if let Some(k) = obj.get("top_k").and_then(|v| v.as_i64()) {
        sp.top_k = k as i32;
    }
    if let Some(p) = obj.get("top_p").and_then(|v| v.as_f64()) {
        sp.top_p = p as f32;
    }
    if let Some(m) = obj.get("min_p").and_then(|v| v.as_f64()) {
        sp.min_p = m as f32;
    }
    if let Some(rp) = obj.get("repeat_penalty").and_then(|v| v.as_f64()) {
        sp.repeat_penalty = rp as f32;
    }
    if let Some(seed) = obj.get("seed").and_then(|v| v.as_u64()) {
        sp.seed = seed as u32;
    }
    let freq_pen = obj
        .get("frequency_penalty")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let pres_pen = obj
        .get("presence_penalty")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    (sp, freq_pen, pres_pen)
}

fn map_submit_error(state: &AppState, err: RuntimeSubmitError) -> Response {
    match err {
        RuntimeSubmitError::NotReady(m) => {
            state.metrics.record_not_ready();
            openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "model_not_ready",
                None,
                m,
            )
        }
        RuntimeSubmitError::QueueFull(m) => {
            state.metrics.record_queue_full();
            openai_error_with_retry_after(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "queue_full",
                None,
                m,
                1,
            )
        }
        RuntimeSubmitError::ContextExceeded(m) => {
            state.metrics.record_invalid();
            openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "context_length_exceeded",
                None,
                m,
            )
        }
        RuntimeSubmitError::ResourceExhausted(m) => {
            state.metrics.record_resource_reject();
            openai_error(
                StatusCode::INSUFFICIENT_STORAGE,
                "server_error",
                "resource_exhausted",
                None,
                m,
            )
        }
        RuntimeSubmitError::InvalidRequest(m) => {
            state.metrics.record_invalid();
            openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                None,
                m,
            )
        }
        RuntimeSubmitError::EngineInvalid(m) => {
            state.metrics.record_failed();
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inprocess_engine_error",
                None,
                m,
            )
        }
    }
}

fn sse_error_payload(code: &str, message: String, req_id: Option<&str>) -> Value {
    let mut err = json!({
        "message": message,
        "type": "server_error",
        "code": code,
    });
    if let Some(id) = req_id {
        err["request_id"] = json!(id);
    }
    json!({ "error": err })
}

pub async fn handle_openai_inprocess(
    state: AppState,
    rt: Arc<InProcessRuntime>,
    obj: Map<String, Value>,
    is_chat: bool,
    stream_mode: bool,
    include_usage: bool,
    permit: OwnedSemaphorePermit,
) -> Response {
    if state.draining.load(Ordering::Acquire) {
        state.metrics.record_not_ready();
        return openai_error_with_retry_after(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "server_draining",
            None,
            "Server is draining active requests for shutdown.",
            5,
        );
    }
    let st = rt.status().await;
    if !st.ready {
        state.metrics.record_not_ready();
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "model_not_ready",
            None,
            "In-process engine is not ready yet.",
        );
    }
    let model_id = st.model_name;
    let max_tokens = obj
        .get("max_tokens")
        .or_else(|| obj.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or_else(|| 512.min(state.max_tokens_limit));
    if let Some(err_resp) = reject_unsupported_inprocess_params(&obj) {
        state.metrics.record_invalid();
        return err_resp;
    }
    let (sampling, frequency_penalty, presence_penalty) = parse_sampling(&obj);
    let stop_sequences = parse_stop_sequences(obj.get("stop"));
    let req_timeout =
        state.effective_request_timeout(state.config.read().await.request_timeout_secs);
    let http_req_id = current_request_id();

    let gen_req = if is_chat {
        let msgs = obj
            .get("messages")
            .and_then(|v| v.as_array())
            .map(|arr| extract_chat_messages(arr))
            .unwrap_or_default();
        GenerationRequest {
            prompt: String::new(),
            messages: Some(msgs),
            sampling,
            frequency_penalty,
            presence_penalty,
            max_tokens,
            stop_sequences,
        }
    } else {
        let prompt = match obj.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .first()
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        };
        GenerationRequest {
            prompt,
            messages: None,
            sampling,
            frequency_penalty,
            presence_penalty,
            max_tokens,
            stop_sequences,
        }
    };

    let active_guard = state.begin_request_guard();
    if state
        .inprocess
        .as_ref()
        .and_then(|r| r.try_status())
        .is_some_and(|s| !s.ready)
    {
        state.metrics.record_not_ready();
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "model_not_ready",
            None,
            "In-process engine is not ready or is unloading.",
        );
    }
    let active = match rt.submit_runtime_request(gen_req).await {
        Ok(a) => a,
        Err(e) => return map_submit_error(&state, e),
    };
    state.metrics.record_admitted();
    let req_id = format!(
        "{}-zwaan-{}-{}",
        if is_chat { "chatcmpl" } else { "cmpl" },
        now_unix_secs(),
        active.req_id.0
    );
    let created = now_unix_secs();

    if !stream_mode {
        let _permit = permit;
        let _guard = active_guard;
        let cancel_handle = active.cancel.clone();
        let mut cancel_guard = CancelGuard {
            cancel: Some(cancel_handle.clone()),
            finished: false,
            metrics: state.metrics.clone(),
        };

        let (tx, mut rx) = mpsc::channel::<GenerationEvent>(64);
        let runner = tokio::spawn(async move {
            InProcessRuntime::stream_runtime_generation(active, tx).await;
        });

        let mut text = String::new();
        let mut final_stats = None;
        let mut cancelled = false;
        let mut err_msg = None;
        let collect = async {
            while let Some(ev) = rx.recv().await {
                match ev {
                    GenerationEvent::Delta(d) => text.push_str(&d),
                    GenerationEvent::Done(s) => final_stats = Some(s),
                    GenerationEvent::Cancelled(s) => {
                        cancelled = true;
                        final_stats = Some(s);
                    }
                    GenerationEvent::Error(e) => err_msg = Some(e),
                }
            }
        };

        if tokio::time::timeout(req_timeout, collect).await.is_err() {
            cancel_guard.finished = true;
            cancel_handle.cancel();
            let _ = tokio::time::timeout(RECLAIM_JOIN_TIMEOUT, runner).await;
            state.metrics.record_timed_out();
            return openai_error(
                StatusCode::GATEWAY_TIMEOUT,
                "server_error",
                "request_timeout",
                None,
                format!("Request timed out after {:.1}s", req_timeout.as_secs_f64()),
            );
        }
        cancel_guard.finished = true;
        let _ = runner.await;

        if let Some(e) = err_msg {
            state.metrics.record_failed();
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inprocess_engine_error",
                None,
                e,
            );
        }
        if cancelled {
            state.metrics.record_cancelled();
            return openai_error(
                StatusCode::from_u16(499).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
                "server_error",
                "request_cancelled",
                None,
                "Request cancelled before completion.",
            );
        }
        let s = final_stats.unwrap_or_default();
        state.metrics.record_completed(
            s.ttft_with_queue_ms,
            s.mean_itl_ms,
            s.queue_wait_ms + s.prompt_ms + s.predicted_ms,
        );
        let usage = json!({
            "prompt_tokens": s.prompt_tokens,
            "completion_tokens": s.completion_tokens,
            "total_tokens": s.prompt_tokens + s.completion_tokens,
        });
        let timings = json!({
            "prompt_n": s.prompt_tokens,
            "prompt_ms": s.prompt_ms,
            "predicted_n": s.completion_tokens,
            "predicted_ms": s.predicted_ms,
            "queue_wait_ms": s.queue_wait_ms,
            "ttft_with_queue_ms": s.ttft_with_queue_ms,
            "ttft_without_queue_ms": s.ttft_without_queue_ms,
            "mean_itl_ms": s.mean_itl_ms,
        });
        let body = if is_chat {
            json!({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": text },
                    "finish_reason": s.finish_reason,
                }],
                "usage": usage,
                "timings": timings,
            })
        } else {
            json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "finish_reason": s.finish_reason,
                }],
                "usage": usage,
                "timings": timings,
            })
        };
        return (StatusCode::OK, Json(body)).into_response();
    }

    // Streaming SSE mode: per-request CancelOnDropStream cancels ONLY this request on disconnect!
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel_on_drop = active.cancel.clone();
    let cancel_on_send_err = active.cancel.clone();
    let cancel_on_timeout = active.cancel.clone();
    tokio::spawn(async move {
        let _permit = permit;
        let _guard = active_guard;

        let (gen_tx, mut gen_rx) = mpsc::channel::<GenerationEvent>(64);
        let worker = tokio::spawn(async move {
            InProcessRuntime::stream_runtime_generation(active, gen_tx).await;
        });

        let mut terminal_recorded = false;
        let pump = async {
            while let Some(ev) = gen_rx.recv().await {
                match ev {
                    GenerationEvent::Delta(delta) => {
                        let chunk = if is_chat {
                            json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": delta },
                                    "finish_reason": Value::Null,
                                }],
                            })
                        } else {
                            json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "text": delta,
                                    "finish_reason": Value::Null,
                                }],
                            })
                        };
                        if sse_tx
                            .send(Ok(Event::default().data(chunk.to_string())))
                            .await
                            .is_err()
                        {
                            cancel_on_send_err.cancel();
                            if !terminal_recorded {
                                state.metrics.record_cancelled();
                                terminal_recorded = true;
                            }
                            break;
                        }
                    }
                    GenerationEvent::Done(s) => {
                        state.metrics.record_completed(
                            s.ttft_with_queue_ms,
                            s.mean_itl_ms,
                            s.queue_wait_ms + s.prompt_ms + s.predicted_ms,
                        );
                        terminal_recorded = true;
                        let finish_chunk = if is_chat {
                            json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": s.finish_reason,
                                }],
                                "timings": {
                                    "prompt_n": s.prompt_tokens,
                                    "prompt_ms": s.prompt_ms,
                                    "predicted_n": s.completion_tokens,
                                    "predicted_ms": s.predicted_ms,
                                    "queue_wait_ms": s.queue_wait_ms,
                                    "ttft_with_queue_ms": s.ttft_with_queue_ms,
                                    "ttft_without_queue_ms": s.ttft_without_queue_ms,
                                    "mean_itl_ms": s.mean_itl_ms,
                                }
                            })
                        } else {
                            json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "text": "",
                                    "finish_reason": s.finish_reason,
                                }],
                            })
                        };
                        let _ = sse_tx
                            .send(Ok(Event::default().data(finish_chunk.to_string())))
                            .await;
                        if include_usage {
                            let usage_chunk = json!({
                                "id": req_id,
                                "object": if is_chat { "chat.completion.chunk" } else { "text_completion" },
                                "created": created,
                                "model": model_id,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": s.prompt_tokens,
                                    "completion_tokens": s.completion_tokens,
                                    "total_tokens": s.prompt_tokens + s.completion_tokens,
                                }
                            });
                            let _ = sse_tx
                                .send(Ok(Event::default().data(usage_chunk.to_string())))
                                .await;
                        }
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    }
                    GenerationEvent::Cancelled(_) => {
                        if !terminal_recorded {
                            state.metrics.record_cancelled();
                            terminal_recorded = true;
                        }
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    }
                    GenerationEvent::Error(e) => {
                        state.metrics.record_failed();
                        terminal_recorded = true;
                        let err_json =
                            sse_error_payload("inprocess_engine_error", e, http_req_id.as_deref());
                        let _ = sse_tx
                            .send(Ok(Event::default().data(err_json.to_string())))
                            .await;
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    }
                }
            }
        };

        if tokio::time::timeout(req_timeout, pump).await.is_err() {
            cancel_on_timeout.cancel();
            if !terminal_recorded {
                state.metrics.record_timed_out();
            }
            let err_json = sse_error_payload(
                "request_timeout",
                format!(
                    "Streaming request timed out after {:.1}s",
                    req_timeout.as_secs_f64()
                ),
                http_req_id.as_deref(),
            );
            let _ = sse_tx
                .send(Ok(Event::default().data(err_json.to_string())))
                .await;
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
            let _ = tokio::time::timeout(RECLAIM_JOIN_TIMEOUT, worker).await;
            return;
        }
        let _ = worker.await;
    });

    let stream = CancelOnDropStream::new(sse_rx, Some(cancel_on_drop));
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

pub async fn handle_api_chat_inprocess(
    state: AppState,
    rt: Arc<InProcessRuntime>,
    req: ChatReq,
    permit: OwnedSemaphorePermit,
) -> Response {
    if state.draining.load(Ordering::Acquire) {
        state.metrics.record_not_ready();
        let mut resp = crate::request_id::typed_json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_draining",
            "Server is draining active requests for shutdown.",
        );
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
        return resp;
    }
    if rt.try_status().is_some_and(|s| !s.ready) {
        state.metrics.record_not_ready();
        return crate::request_id::typed_json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_not_ready",
            "In-process engine is not ready or is unloading.",
        );
    }
    let req_timeout =
        state.effective_request_timeout(state.config.read().await.request_timeout_secs);
    let http_req_id = current_request_id();
    let gen_req = GenerationRequest {
        prompt: String::new(),
        messages: Some(extract_chat_messages(&req.messages)),
        sampling: SamplingParams {
            temperature: req.temperature as f32,
            ..SamplingParams::default()
        },
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        max_tokens: req.max_tokens,
        stop_sequences: Vec::new(),
    };
    let active_guard = state.begin_request_guard();
    if rt.try_status().is_some_and(|s| !s.ready) {
        state.metrics.record_not_ready();
        return crate::request_id::typed_json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_not_ready",
            "In-process engine is not ready or is unloading.",
        );
    }
    let active = match rt.submit_runtime_request(gen_req).await {
        Ok(a) => a,
        Err(e) => return map_submit_error(&state, e),
    };
    state.metrics.record_admitted();

    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let cancel_on_drop = active.cancel.clone();
    let cancel_on_send_err = active.cancel.clone();
    let cancel_on_timeout = active.cancel.clone();
    let routing = req.routing;

    tokio::spawn(async move {
        let _permit = permit;
        let _guard = active_guard;

        let _ = sse_tx
            .send(Ok(Event::default().event("meta").data(
                json!({ "routing": routing, "engine": "inprocess", "req_id": active.req_id.0 })
                    .to_string(),
            )))
            .await;

        let (gen_tx, mut gen_rx) = mpsc::channel::<GenerationEvent>(64);
        let worker = tokio::spawn(async move {
            InProcessRuntime::stream_runtime_generation(active, gen_tx).await;
        });

        let mut terminal_recorded = false;
        let pump = async {
            while let Some(ev) = gen_rx.recv().await {
                match ev {
                    GenerationEvent::Delta(d) => {
                        if sse_tx
                            .send(Ok(Event::default()
                                .event("token")
                                .data(json!({ "content": d, "text": d }).to_string())))
                            .await
                            .is_err()
                        {
                            cancel_on_send_err.cancel();
                            if !terminal_recorded {
                                state.metrics.record_cancelled();
                                terminal_recorded = true;
                            }
                            break;
                        }
                    }
                    GenerationEvent::Done(s) => {
                        state.metrics.record_completed(
                            s.ttft_with_queue_ms,
                            s.mean_itl_ms,
                            s.queue_wait_ms + s.prompt_ms + s.predicted_ms,
                        );
                        terminal_recorded = true;
                        let tps = if s.predicted_ms > 0.0 {
                            s.completion_tokens as f64 / (s.predicted_ms / 1000.0)
                        } else {
                            0.0
                        };
                        let _ = sse_tx
                            .send(Ok(Event::default().event("done").data(
                                json!({
                                    "prompt_tokens": s.prompt_tokens,
                                    "completion_tokens": s.completion_tokens,
                                    "tps": tps,
                                    "finish_reason": s.finish_reason,
                                    "queue_wait_ms": s.queue_wait_ms,
                                    "ttft_with_queue_ms": s.ttft_with_queue_ms,
                                    "ttft_without_queue_ms": s.ttft_without_queue_ms,
                                    "mean_itl_ms": s.mean_itl_ms,
                                })
                                .to_string(),
                            )))
                            .await;
                    }
                    GenerationEvent::Cancelled(_) => {
                        if !terminal_recorded {
                            state.metrics.record_cancelled();
                            terminal_recorded = true;
                        }
                        let _ = sse_tx
                            .send(Ok(Event::default()
                                .event("done")
                                .data(json!({ "stopped": true }).to_string())))
                            .await;
                    }
                    GenerationEvent::Error(e) => {
                        state.metrics.record_failed();
                        terminal_recorded = true;
                        let mut err = json!({ "message": e });
                        if let Some(ref id) = http_req_id {
                            err["request_id"] = json!(id);
                        }
                        let _ = sse_tx
                            .send(Ok(Event::default().event("error").data(err.to_string())))
                            .await;
                    }
                }
            }
        };

        if tokio::time::timeout(req_timeout, pump).await.is_err() {
            cancel_on_timeout.cancel();
            if !terminal_recorded {
                state.metrics.record_timed_out();
            }
            let mut err = json!({
                "code": "request_timeout",
                "message": format!("Request timed out after {:.1}s", req_timeout.as_secs_f64()),
            });
            if let Some(ref id) = http_req_id {
                err["request_id"] = json!(id);
            }
            let _ = sse_tx
                .send(Ok(Event::default().event("error").data(err.to_string())))
                .await;
            let _ = tokio::time::timeout(RECLAIM_JOIN_TIMEOUT, worker).await;
            return;
        }
        let _ = worker.await;
    });

    let stream = CancelOnDropStream::new(sse_rx, Some(cancel_on_drop));
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

#[cfg(test)]
mod param_tests {
    use super::*;

    #[test]
    fn rejects_unsupported_openai_params_fail_closed() {
        for payload in [
            json!({"tools": []}),
            json!({"tool_choice": "auto"}),
            json!({"parallel_tool_calls": false}),
            json!({"logit_bias": {"1": 2.0}}),
            json!({"logprobs": true}),
            json!({"top_logprobs": 5}),
            json!({"reasoning_effort": "high"}),
            json!({"response_format": {"type": "json_object"}}),
            json!({"echo": true}),
            json!({"suffix": "end"}),
            json!({"lora_id": 0}),
            json!({"moe_top_k": 2}),
            json!({"zwaan_routing": "fast"}),
            json!({"prompt": ["a", "b"]}),
        ] {
            let obj = payload.as_object().unwrap();
            let resp = reject_unsupported_inprocess_params(obj)
                .expect("unsupported param must return 400");
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{payload}");
        }
        let ok_obj = json!({
            "response_format": {"type": "text"},
            "logprobs": false,
            "echo": false,
            "prompt": ["only-one"],
            "frequency_penalty": 0.3,
            "presence_penalty": 0.2,
        });
        assert!(reject_unsupported_inprocess_params(ok_obj.as_object().unwrap()).is_none());
        let (_sp, fp, pp) = parse_sampling(ok_obj.as_object().unwrap());
        assert!((fp - 0.3).abs() < 1e-6);
        assert!((pp - 0.2).abs() < 1e-6);
    }
}
