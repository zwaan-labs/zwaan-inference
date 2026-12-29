//! Readiness probe (`/ready`) and model lifecycle endpoints (`/api/models`, `/api/models/switch`,
//! `/api/models/unload`).

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tracing::{error, info};
use zwaan_core::config::{LoraScaleEntry, AUTO_NUM_CTX, VRAM_PROFILES};
use zwaan_core::lora::{plan_multi_lora_scales, MultiLoraPlanRequest};
use zwaan_core::model_registry::{
    default_model_scan_dirs, list_local_models_with_inspector, match_mmproj_for_model,
};

use crate::api::AppState;
use crate::request_id::{current_request_id, typed_json_error};
use crate::supervisor::ensure_valid_gguf_switch_path;

fn with_req_id(mut val: Value) -> Value {
    if let Some(id) = current_request_id() {
        val["request_id"] = json!(id);
    }
    val
}

/// Unauthenticated readiness probe (`/ready`). Returns 200 ONLY when the runtime is not draining
/// and a model is loaded and admission-ready; otherwise returns 503 with a typed JSON reason.
/// Never leaks local filesystem paths or secrets.
pub(crate) async fn ready(State(state): State<AppState>) -> Response {
    let engine_mode = if state.inprocess.is_some() {
        "inprocess"
    } else {
        "subprocess"
    };
    if state.draining.load(Ordering::Acquire) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(with_req_id(json!({
                "ready": false,
                "status": "not_ready",
                "reason": "draining",
                "engine_mode": engine_mode,
            }))),
        )
            .into_response();
    }

    if let Some(ref rt) = state.inprocess {
        let Some(st) = rt.try_status() else {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(with_req_id(json!({
                    "ready": false,
                    "status": "not_ready",
                    "reason": "model_loading",
                    "engine_mode": engine_mode,
                }))),
            )
                .into_response();
        };
        if st.ready && st.state == "READY" {
            return (
                StatusCode::OK,
                Json(with_req_id(json!({
                    "ready": true,
                    "status": "ready",
                    "reason": "ok",
                    "engine_mode": engine_mode,
                    "model_name": st.model_name,
                    "n_ctx": st.n_ctx,
                    "queue_available": state.queue_permits.available_permits(),
                }))),
            )
                .into_response();
        }
        let reason = match st.state.as_str() {
            "STARTING" => "model_loading",
            "STOPPING" => "model_unloading",
            "ERROR" => "model_error",
            "STOPPED" => "model_unloaded",
            _ => "model_not_loaded",
        };
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(with_req_id(json!({
                "ready": false,
                "status": "not_ready",
                "reason": reason,
                "state": st.state,
                "engine_mode": engine_mode,
            }))),
        )
            .into_response();
    }

    if state.backend_healthy.load(Ordering::Acquire) {
        (
            StatusCode::OK,
            Json(with_req_id(json!({
                "ready": true,
                "status": "ready",
                "reason": "ok",
                "engine_mode": engine_mode,
                "queue_available": state.queue_permits.available_permits(),
            }))),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(with_req_id(json!({
                "ready": false,
                "status": "not_ready",
                "reason": "backend_not_ready",
                "engine_mode": engine_mode,
            }))),
        )
            .into_response()
    }
}

pub(crate) async fn api_models(State(state): State<AppState>) -> Json<Value> {
    let cfg = state.config.read().await.clone();
    let repo_root = state.repo_root.clone();
    let cache = state.cache.clone();
    let models = tokio::task::spawn_blocking(move || {
        let dirs = default_model_scan_dirs(repo_root.as_deref(), cfg.model_dirs.as_deref());
        list_local_models_with_inspector(&dirs, cfg.llama_server_model.as_deref(), |p| {
            // Check read lock first and perform GGUF disk parsing OUTSIDE the cache lock
            // so concurrent /api/status and /api/chat requests are never stalled.
            if let Some(hit) = cache.blocking_read().peek_fresh_gguf(p) {
                return Some(hit);
            }
            let parsed = zwaan_core::gguf::inspect_gguf_layout(p, false).ok()?;
            cache.blocking_write().insert_gguf(p, parsed.clone());
            Some(parsed)
        })
    })
    .await
    .unwrap_or_default();
    Json(json!({ "models": models }))
}

#[derive(Debug, Deserialize)]
pub struct ModelSwitchReq {
    pub model_path: String,
    #[serde(default = "default_true")]
    pub enable_vision: bool,
    pub num_ctx: Option<u32>,
    pub vram_profile: Option<String>,
}

fn default_true() -> bool {
    true
}

pub(crate) async fn api_unload_model(State(state): State<AppState>) -> Response {
    let _switch_guard = state.switch_lock.lock().await;
    state.backend_healthy.store(false, Ordering::Release);
    if let Some(ref rt) = state.inprocess {
        rt.mark_stopping().await;
    }
    state.trigger_cancel();
    wait_active_drain_briefly(&state, std::time::Duration::from_secs(2)).await;
    let _slot_guard = state.slot_lock.lock().await;

    if let Some(ref rt) = state.inprocess {
        rt.unload().await;
    } else {
        state.supervisor.stop_child().await;
    }
    state.invalidate_all_caches().await;
    info!("model unloaded cleanly; readiness transitioned to not_ready");
    (
        StatusCode::OK,
        Json(with_req_id(json!({
            "ok": true,
            "ready": false,
            "state": "STOPPED",
        }))),
    )
        .into_response()
}

async fn wait_active_drain_briefly(state: &AppState, timeout: std::time::Duration) {
    let _ = tokio::time::timeout(timeout, async {
        loop {
            let notified = state.drain_notify.notified();
            if state.active_requests.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    })
    .await;
}

pub(crate) async fn api_switch_model(
    State(state): State<AppState>,
    Json(req): Json<ModelSwitchReq>,
) -> Response {
    let canon = match ensure_valid_gguf_switch_path(&req.model_path) {
        Ok(p) => p,
        Err(msg) => {
            return typed_json_error(StatusCode::BAD_REQUEST, "invalid_model_path", msg);
        }
    };
    if let Some(ref prof) = req.vram_profile {
        if !VRAM_PROFILES.contains(&prof.as_str()) {
            return typed_json_error(
                StatusCode::BAD_REQUEST,
                "invalid_vram_profile",
                format!(
                    "Geçersiz vram_profile: {prof:?} (izin verilen: {})",
                    VRAM_PROFILES.join(", ")
                ),
            );
        }
    }

    // Serialize model switches before checking/cancelling active work.
    let _switch_guard = state.switch_lock.lock().await;

    let prev_cfg = state.config.read().await.clone();
    let mut next_cfg = prev_cfg.clone();
    next_cfg.llama_server_model = Some(canon.to_string_lossy().into_owned());
    let mmproj = if req.enable_vision {
        match_mmproj_for_model(&canon)
    } else {
        None
    };
    next_cfg.mmproj = mmproj.clone();
    next_cfg.vision_enabled = req.enable_vision;
    if let Some(ctx) = req.num_ctx {
        if ctx != AUTO_NUM_CTX && ctx < 4096 {
            return typed_json_error(
                StatusCode::BAD_REQUEST,
                "invalid_num_ctx",
                format!("Geçersiz num_ctx: {ctx} (minimum 4096 veya 'auto')"),
            );
        }
        if ctx != AUTO_NUM_CTX {
            next_cfg.num_ctx = ctx;
        }
    }
    if let Some(prof) = req.vram_profile {
        next_cfg.vram_profile = prof;
    }
    if next_cfg.load_mode.is_none() {
        next_cfg.load_mode = Some("auto".into());
    }
    next_cfg.spec_type = None;

    let tel = state.telemetry.read().await.clone();
    let free_ram = tel.ram.as_ref().map(|r| r.effective_available_mib());
    // Run canonical placement/feature admission preflight on in-process native mode BEFORE
    // cancelling active requests, overwriting config.json, or unloading the live model.
    if let Some(ref rt) = state.inprocess {
        if let Err(err) = rt
            .preflight_config(&next_cfg, &tel.gpu, free_ram, state.repo_root.as_deref())
            .await
        {
            error!(error = %err, "in-process model switch rejected by admission preflight");
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(with_req_id(json!({
                    "ok": false,
                    "rejected": true,
                    "rolled_back": false,
                    "detail": err,
                }))),
            )
                .into_response();
        }
    }

    state.trigger_cancel();
    if state.inprocess.is_some() {
        wait_active_drain_briefly(&state, std::time::Duration::from_secs(2)).await;
    }
    let _slot_guard = state.slot_lock.lock().await;

    // The shared launcher resolves context/KV before planning adapter memory.
    // Don't estimate adapter VRAM here using unresolved auto sentinels.
    if !next_cfg.uses_auto_memory_config() {
        let extra_lora_dirs: Vec<PathBuf> = next_cfg
            .lora_dirs
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(PathBuf::from)
            .collect();
        let kv_for_lora = if next_cfg.engine_backend == "native" {
            next_cfg.effective_native_kv_cache_type()
        } else {
            next_cfg.kv_cache_type.as_str()
        };
        let planned = plan_multi_lora_scales(
            &canon,
            &MultiLoraPlanRequest {
                free_vram_mib: tel.gpu.available.then_some(tel.gpu.free_mib),
                num_ctx: next_cfg.num_ctx,
                kv_cache_type: kv_for_lora,
                configured_lora_scales: next_cfg.lora_scales.as_deref(),
                configured_lora_paths: next_cfg.lora_paths.as_deref(),
                extra_dirs: &extra_lora_dirs,
                repo_root: state.repo_root.as_deref(),
                max_adapters: next_cfg.lora_max_adapters,
                vram_reserve_mib: next_cfg.vram_reserve_mib.unwrap_or(512.0),
            },
        );
        if !planned.is_empty() {
            next_cfg.lora_scales = Some(
                planned
                    .into_iter()
                    .map(|(p, s)| LoraScaleEntry::Pair(p, s))
                    .collect(),
            );
            next_cfg.lora_paths = None;
        } else {
            next_cfg.lora_scales = None;
            next_cfg.lora_paths = None;
        }
    } else if prev_cfg.llama_server_model.as_deref() != next_cfg.llama_server_model.as_deref() {
        // Clear previous model's explicit LoRAs so the auto launcher re-discovers for the new GGUF.
        next_cfg.lora_scales = None;
        next_cfg.lora_paths = None;
    }

    if let Err(e) = next_cfg.save_atomic(&state.config_path) {
        return typed_json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "config_save_failed",
            format!("Config kaydedilemedi: {e}"),
        );
    }
    *state.config.write().await = next_cfg.clone();
    *state.last_lora_sig.lock().await = None;
    state.invalidate_all_caches().await;

    if let Some(ref rt) = state.inprocess {
        let load_res = rt
            .load_from_config(&next_cfg, &tel.gpu, free_ram, state.repo_root.as_deref())
            .await;
        if let Err(err) = load_res {
            error!(error = %err, "in-process model switch failed; attempting rollback");
            let mut rolled_back = false;
            if prev_cfg.save_atomic(&state.config_path).is_ok() {
                *state.config.write().await = prev_cfg.clone();
                if prev_cfg.llama_server_model.is_some() {
                    rolled_back = rt
                        .load_from_config(&prev_cfg, &tel.gpu, free_ram, state.repo_root.as_deref())
                        .await
                        .is_ok();
                } else {
                    rt.unload().await;
                    rolled_back = true;
                }
            }
            state.backend_healthy.store(
                rolled_back && prev_cfg.llama_server_model.is_some(),
                Ordering::Release,
            );
            let detail = if rolled_back {
                format!("In-process model yüklenemedi ({err}); önceki konfigürasyona dönüldü.")
            } else {
                format!("In-process model yüklenemedi ({err}); önceki model yeniden yüklenemedi.")
            };
            return (
                StatusCode::BAD_GATEWAY,
                Json(with_req_id(json!({
                    "ok": false,
                    "rolled_back": rolled_back,
                    "detail": detail,
                }))),
            )
                .into_response();
        }
        state.backend_healthy.store(true, Ordering::Release);
    } else if state.supervisor.is_managed() {
        let launch_res = state
            .supervisor
            .launch_from_config(
                &next_cfg,
                &tel.gpu,
                free_ram,
                &state.client,
                &state.upstream_base,
                state.switch_ready_timeout,
            )
            .await;

        if let Err(err) = launch_res {
            error!(error = %err, "model switch failed; rolling back to previous working config");
            let mut rolled_back = false;
            if prev_cfg.save_atomic(&state.config_path).is_ok() {
                *state.config.write().await = prev_cfg.clone();
                if prev_cfg.llama_server_model.is_some() {
                    rolled_back = state
                        .supervisor
                        .launch_from_config(
                            &prev_cfg,
                            &tel.gpu,
                            free_ram,
                            &state.client,
                            &state.upstream_base,
                            state.switch_ready_timeout,
                        )
                        .await
                        .is_ok();
                } else {
                    state.supervisor.stop_child().await;
                    rolled_back = true;
                }
            }
            return (
                StatusCode::BAD_GATEWAY,
                Json(with_req_id(json!({
                    "ok": false,
                    "rolled_back": rolled_back,
                    "detail": format!("Yeni model başlatılamadı ({err}); önceki konfigürasyona dönüldü."),
                }))),
            )
                .into_response();
        }
    }

    let model_name = canon
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    info!(model = %model_name, profile = %next_cfg.vram_profile, "model switch complete");
    (
        StatusCode::OK,
        Json(with_req_id(json!({
            "ok": true,
            "model_name": model_name,
            "vram_profile": next_cfg.vram_profile,
            "mmproj": mmproj,
        }))),
    )
        .into_response()
}
