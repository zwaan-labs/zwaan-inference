//! Secondary operational gateway endpoints (`/api/loras`, `/api/profile`, `/api/profile/reset`).

use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::api::AppState;

pub(crate) async fn api_get_loras(State(state): State<AppState>) -> Json<Value> {
    let model_sig = state
        .config
        .read()
        .await
        .llama_server_model
        .clone()
        .unwrap_or_default();
    if let Some(adapters) = state.cached_loras(&model_sig).await {
        return Json(json!({ "adapters": adapters }));
    }
    Json(json!({ "adapters": [] }))
}

#[derive(Debug, Deserialize)]
pub(crate) struct LoraScaleReq {
    pub adapters: Vec<Value>,
}

pub(crate) async fn api_set_loras(
    State(state): State<AppState>,
    Json(req): Json<LoraScaleReq>,
) -> Response {
    if state.inprocess.is_some() {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({
                "detail": "runtime LoRA adapters are not supported in native in-process mode; pass explicit --engine subprocess --engine-backend reference for legacy transition support"
            })),
        )
            .into_response();
    }
    state.trigger_cancel();
    let _slot = state.slot_lock.lock().await;
    let res = state
        .client
        .post(format!("{}/lora-adapters", state.upstream_base))
        .json(&req.adapters)
        .timeout(Duration::from_secs(5))
        .send()
        .await;

    match res {
        Ok(r) if r.status().is_success() => {
            *state.last_lora_sig.lock().await = None;
            state.invalidate_lora_cache().await;
            let model_sig = state
                .config
                .read()
                .await
                .llama_server_model
                .clone()
                .unwrap_or_default();
            let adapters = state.cached_loras(&model_sig).await.unwrap_or(req.adapters);
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "adapters": adapters })),
            )
                .into_response()
        }
        Ok(r) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": format!("LoRA güncellenemedi: HTTP {}", r.status()) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": format!("LoRA güncellenemedi: {e}") })),
        )
            .into_response(),
    }
}

pub(crate) async fn api_profile(State(state): State<AppState>) -> Response {
    if let Some(ref rt) = state.inprocess {
        let st = rt.status().await;
        let etel = rt.telemetry_snapshot().await;
        let tel = state.telemetry.read().await.clone();
        return (
            StatusCode::OK,
            Json(json!({
                "engine_mode": "inprocess",
                "model_path": st.model_path,
                "zwaan": etel,
                "expert_stats": Value::Null,
                "gpu": tel.gpu,
                "ram": tel.ram,
            })),
        )
            .into_response();
    }

    let props_res = state
        .client
        .get(format!("{}/props", state.upstream_base))
        .timeout(Duration::from_secs(3))
        .send()
        .await;
    let props = match props_res {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.unwrap_or_else(|_| json!({})),
        Ok(r) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": format!("Backend /props HTTP {}", r.status()) })),
            )
                .into_response();
        }
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": format!("Backend /props erişilemedi: {e}") })),
            )
                .into_response();
        }
    };
    let expert_stats = match state
        .client
        .get(format!("{}/argus/expert-stats", state.upstream_base))
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
        _ => None,
    };
    let tel = state.telemetry.read().await.clone();
    (
        StatusCode::OK,
        Json(json!({
            "model_path": props.get("model_path").cloned().unwrap_or(Value::Null),
            "zwaan": props.get("argus").cloned().unwrap_or(Value::Null),
            "expert_stats": expert_stats,
            "gpu": tel.gpu,
            "ram": tel.ram,
        })),
    )
        .into_response()
}

pub(crate) async fn api_profile_reset(
    State(state): State<AppState>,
    body: Option<Json<Value>>,
) -> Response {
    if state.inprocess.is_some() {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({
                "ok": false,
                "engine_mode": "inprocess",
                "detail": "profile/expert counter reset is not implemented for in-process mode yet"
            })),
        )
            .into_response();
    }
    let payload = body
        .map(|Json(v)| v)
        .filter(|v| v.is_object() && !v.as_object().map(|m| m.is_empty()).unwrap_or(true))
        .unwrap_or_else(|| json!({ "profile": true }));
    match state
        .client
        .post(format!("{}/argus/reset", state.upstream_base))
        .json(&payload)
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => {
            let v = r.json::<Value>().await.unwrap_or_else(|_| json!({}));
            let zwaan = v.get("argus").cloned();
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "zwaan": zwaan, "response": v })),
            )
                .into_response()
        }
        Ok(r) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": format!("Backend HTTP {}", r.status()) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": format!("Profiler sıfırlanamadı: {e}") })),
        )
            .into_response(),
    }
}
