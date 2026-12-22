use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{watch, Mutex, RwLock, Semaphore};
use tracing::{error, info, warn};
use zwaan_core::config::{LoraScaleEntry, ZwaanConfig, AUTO_NUM_CTX, VRAM_PROFILES};
use zwaan_core::gguf::GgufLayout;
use zwaan_core::hw_discovery::{discover_hardware_profile, HardwareProfile};
use zwaan_core::lora::{plan_multi_lora_scales, MultiLoraPlanRequest};
use zwaan_core::model_registry::{
    default_model_scan_dirs, list_local_models_with_inspector, match_mmproj_for_model,
};
use zwaan_core::telemetry::{
    collect_host_telemetry, detect_cpu_features, GpuTelemetry, HostTelemetry,
};

use crate::api_ops::{api_get_loras, api_profile, api_profile_reset, api_set_loras};
use crate::cache::MetadataCache;
use crate::chat_proxy::{api_chat, api_chat_stop};
use crate::inprocess::InProcessRuntime;
use crate::openai::{
    openai_error, v1_chat_completions, v1_completions, v1_embeddings, v1_model_by_id, v1_models,
};
use crate::supervisor::{
    ensure_valid_gguf_switch_path, probe_capabilities_from_props, ProcessSupervisor,
};

#[derive(Debug, Clone)]
pub struct DaemonOptions {
    pub config: ZwaanConfig,
    pub config_path: PathBuf,
    pub runtime_dir: PathBuf,
    pub repo_root: Option<PathBuf>,
    pub upstream_v1: String,
    pub manage_backend: bool,
    pub disable_live_telemetry: bool,
    pub switch_ready_timeout: Duration,
}

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<RwLock<ZwaanConfig>>,
    pub config_path: PathBuf,
    pub repo_root: Option<PathBuf>,
    pub upstream_v1: String,
    pub upstream_base: String,
    pub client: reqwest::Client,
    pub supervisor: Arc<ProcessSupervisor>,
    pub inprocess: Option<Arc<InProcessRuntime>>,
    pub telemetry: Arc<RwLock<HostTelemetry>>,
    pub hardware_profile: Arc<HardwareProfile>,
    pub queue_permits: Arc<Semaphore>,
    pub active_requests: Arc<AtomicUsize>,
    pub slot_lock: Arc<Mutex<()>>,
    pub switch_lock: Arc<Mutex<()>>,
    pub cancel_tx: Arc<watch::Sender<u64>>,
    pub last_lora_sig: Arc<Mutex<Option<String>>>,
    pub cache: Arc<RwLock<MetadataCache>>,
    pub backend_healthy: Arc<AtomicBool>,
    pub switch_ready_timeout: Duration,
}

impl AppState {
    pub fn new(opts: DaemonOptions) -> Self {
        let up_v1 = opts.upstream_v1.trim_end_matches('/').to_string();
        let up_base = up_v1.strip_suffix("/v1").unwrap_or(&up_v1).to_string();
        let max_q = opts.config.max_queue_depth.max(1);
        let (cancel_tx, _) = watch::channel(0u64);
        let initial_tel = HostTelemetry {
            gpu: GpuTelemetry::cpu_only(),
            ram: zwaan_core::telemetry::read_ram_metrics(),
            cpu: detect_cpu_features(),
        };
        let is_inprocess = opts.config.engine_mode == "inprocess";
        let supervisor = ProcessSupervisor::new(
            opts.manage_backend && !is_inprocess,
            opts.runtime_dir,
            opts.repo_root.clone(),
        );
        let eng_impl = zwaan_core::engine::EngineImplementation::parse(&opts.config.engine_backend)
            .unwrap_or(zwaan_core::engine::EngineImplementation::Native);
        let inprocess =
            is_inprocess.then(|| Arc::new(InProcessRuntime::with_implementation(eng_impl)));
        let mut client_builder =
            reqwest::Client::builder().connect_timeout(Duration::from_secs(10));
        if let Some(key) = supervisor.backend_api_key() {
            let mut headers = reqwest::header::HeaderMap::new();
            if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}")) {
                headers.insert(reqwest::header::AUTHORIZATION, val);
                client_builder = client_builder.default_headers(headers);
            }
        }
        let client = client_builder.build().expect("reqwest client build");

        Self {
            config: Arc::new(RwLock::new(opts.config)),
            config_path: opts.config_path,
            repo_root: opts.repo_root,
            upstream_v1: up_v1,
            upstream_base: up_base,
            client,
            supervisor,
            inprocess,
            telemetry: Arc::new(RwLock::new(initial_tel)),
            hardware_profile: Arc::new(discover_hardware_profile(false)),
            queue_permits: Arc::new(Semaphore::new(max_q)),
            active_requests: Arc::new(AtomicUsize::new(0)),
            slot_lock: Arc::new(Mutex::new(())),
            switch_lock: Arc::new(Mutex::new(())),
            cancel_tx: Arc::new(cancel_tx),
            last_lora_sig: Arc::new(Mutex::new(None)),
            cache: Arc::new(RwLock::new(MetadataCache::default())),
            backend_healthy: Arc::new(AtomicBool::new(false)),
            switch_ready_timeout: opts.switch_ready_timeout,
        }
    }

    pub async fn cached_gguf_layout(&self, path: &Path) -> Option<GgufLayout> {
        if let Some(hit) = self.cache.read().await.peek_fresh_gguf(path) {
            return Some(hit);
        }
        let owned = path.to_path_buf();
        let parsed = tokio::task::spawn_blocking(move || {
            zwaan_core::gguf::inspect_gguf_layout(&owned, false).ok()
        })
        .await
        .ok()
        .flatten()?;
        self.cache.write().await.insert_gguf(path, parsed.clone());
        Some(parsed)
    }

    pub async fn active_model_layout(&self) -> Option<GgufLayout> {
        let mp = self.config.read().await.llama_server_model.clone()?;
        let p = Path::new(&mp);
        if !p.is_file() {
            return None;
        }
        self.cached_gguf_layout(p).await
    }

    pub async fn cached_loras(&self, model_sig: &str) -> Option<Vec<Value>> {
        let trimmed = model_sig.trim();
        let norm_sig = if trimmed.is_empty() {
            String::new()
        } else {
            std::fs::canonicalize(trimmed)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| trimmed.to_string())
        };
        {
            let mut cache = self.cache.write().await;
            if let Some(hit) = cache.get_cached_loras(&norm_sig) {
                return Some(hit);
            }
        }
        let resp = self
            .client
            .get(format!("{}/lora-adapters", self.upstream_base))
            .timeout(Duration::from_millis(1500))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let raw = resp.json::<Value>().await.ok()?;
        let mut cache = self.cache.write().await;
        Some(cache.put_loras(norm_sig, &raw))
    }

    pub async fn invalidate_lora_cache(&self) {
        self.cache.write().await.invalidate_loras();
    }

    pub async fn invalidate_all_caches(&self) {
        self.cache.write().await.invalidate_all();
    }

    pub fn trigger_cancel(&self) -> bool {
        let next = self.cancel_tx.borrow().wrapping_add(1);
        let _ = self.cancel_tx.send(next);
        let native_cancelled = self
            .inprocess
            .as_ref()
            .map(|rt| rt.cancel_active())
            .unwrap_or(false);
        native_cancelled || self.active_requests.load(Ordering::SeqCst) > 0
    }

    /// Background hardware telemetry loop completely isolated from HTTP request latency.
    pub fn spawn_telemetry_poller(&self, mut shutdown_rx: watch::Receiver<bool>) {
        let state = self.clone();
        tokio::spawn(async move {
            loop {
                let poll_secs = state.config.read().await.telemetry_poll_secs.max(1);
                let allow_wake = state.backend_healthy.load(Ordering::Relaxed);
                match tokio::task::spawn_blocking(move || collect_host_telemetry(allow_wake)).await
                {
                    Ok(snapshot) => {
                        *state.telemetry.write().await = snapshot;
                    }
                    Err(err) => {
                        warn!(error = %err, "background telemetry probe failed (non-fatal)");
                    }
                }
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_secs(poll_secs)) => {}
                }
            }
        });
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn api_auth_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let required = state.config.read().await.api_token.clone();
    if let Some(expected) = required.filter(|t| !t.trim().is_empty()) {
        let auth = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "));
        match auth {
            Some(got) if constant_time_eq(got.as_bytes(), expected.as_bytes()) => {}
            _ => {
                if req.uri().path().starts_with("/v1/") {
                    return openai_error(
                        StatusCode::UNAUTHORIZED,
                        "authentication_error",
                        "invalid_api_key",
                        None,
                        "Missing or invalid Bearer token",
                    );
                }
                return (
                    StatusCode::UNAUTHORIZED,
                    Json(json!({"error": "unauthorized", "message": "Missing or invalid Bearer token"})),
                )
                    .into_response();
            }
        }
    }
    next.run(req).await
}

async fn engine_index() -> Json<Value> {
    Json(json!({
        "engine": "zwaan",
        "service": "zwaand",
        "version": zwaan_core::VERSION,
        "openai_base": "/v1",
        "health": "/health"
    }))
}

pub fn build_router(state: AppState) -> Router {
    let api_routes = Router::new()
        .route("/api/status", get(api_status))
        .route("/api/capabilities", get(api_capabilities))
        .route("/api/models", get(api_models))
        .route("/api/models/switch", post(api_switch_model))
        .route("/api/loras", get(api_get_loras).post(api_set_loras))
        .route("/api/chat", post(api_chat))
        .route("/api/chat/stop", post(api_chat_stop))
        .route("/api/profile", get(api_profile))
        .route("/api/profile/reset", post(api_profile_reset))
        .route("/v1/models", get(v1_models))
        .route("/v1/models/{model_id}", get(v1_model_by_id))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/completions", post(v1_completions))
        .route("/v1/embeddings", post(v1_embeddings))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            api_auth_middleware,
        ));

    Router::new()
        .route("/health", get(health))
        .route("/", get(engine_index))
        .merge(api_routes)
        .with_state(state)
}

pub(crate) fn enrich_loras(raw: &Value) -> Vec<Value> {
    let Some(arr) = raw.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            let mut obj = item.as_object()?.clone();
            let path_s = obj.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let name = if !path_s.is_empty() {
                Path::new(path_s)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("lora")
                    .to_string()
            } else {
                let id = obj.get("id").and_then(|v| v.as_i64()).unwrap_or(idx as i64);
                format!("lora-{id}")
            };
            obj.insert("name".into(), Value::String(name));
            Some(Value::Object(obj))
        })
        .collect()
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let busy = state.active_requests.load(Ordering::Relaxed) > 0;
    let engine_mode = if state.inprocess.is_some() {
        "inprocess"
    } else {
        "subprocess"
    };
    Json(json!({
        "status": "ok",
        "service": "zwaand",
        "version": zwaan_core::VERSION,
        "engine_mode": engine_mode,
        "upstream": if let Some(ref rt) = state.inprocess {
            format!("inprocess://{}", rt.implementation().lib_label())
        } else {
            state.upstream_v1.clone()
        },
        "busy": busy,
    }))
}

fn model_capabilities_summary(layout: &GgufLayout) -> Value {
    let caps = &layout.capabilities;
    json!({
        "architecture": layout.architecture,
        "architecture_class": caps.architecture_class_label(),
        "model_kind": format!("{:?}", caps.model_kind),
        "has_routed_moe": caps.has_routed_moe(),
        "has_recurrent": caps.has_recurrent(),
        "has_attention": caps.has_attention(),
        "is_embedding_only": caps.embedding.is_embedding_only,
        "has_vision": caps.vision.has_vision_encoder || caps.vision.paired_mmproj_path.is_some(),
        "detection_confidence": format!("{:?}", caps.detection_confidence),
        "n_experts": caps.experts.expert_count,
        "n_experts_used": caps.experts.expert_used_default,
        "attention_layers": caps.attention.full_attn_layers + caps.attention.swa_layers,
        "sliding_window_layers": caps.attention.swa_layers,
        "recurrent_layers": caps.recurrent.recurrent_layers,
        "recurrent_state_mib": (caps.recurrent.state_bytes_per_seq as f64 / 1_048_576.0 * 10.0).round() / 10.0,
    })
}

fn hardware_profile_summary(hw: &HardwareProfile) -> Value {
    json!({
        "fingerprint": hw.fingerprint,
        "primary_backend": format!("{:?}", hw.primary_backend),
        "cpu_model": hw.cpu.model_name,
        "physical_cores": hw.cpu.physical_cores,
        "logical_cores": hw.cpu.logical_cores,
        "is_hybrid": hw.cpu.is_hybrid_pe,
        "numa_nodes": hw.cpu.numa_nodes,
        "gpus": hw.gpus.iter().map(|g| json!({
            "vendor": g.vendor_name,
            "name": g.name,
            "backend": format!("{:?}", g.backend),
            "usable": g.usable,
            "supported_backends": g.supported_backends.iter().map(|b| b.as_str()).collect::<Vec<_>>(),
            "is_unified_memory": g.is_unified_memory,
            "vram_total_mib": g.total_vram_mib,
            "cuda_usable": g.cuda_usable,
            "pcie_max_bw_gbs": g.pcie_max_bw_gbs,
        })).collect::<Vec<_>>(),
    })
}

async fn api_capabilities(State(state): State<AppState>) -> Json<Value> {
    let active_layout = state.active_model_layout().await;
    let model_caps = active_layout.as_ref().map(model_capabilities_summary);
    if let Some(ref rt) = state.inprocess {
        let st = rt.status().await;
        return Json(json!({
            "ok": st.ready,
            "engine_mode": "inprocess",
            "capabilities": st.capabilities,
            "model_capabilities": model_caps,
            "calibrated": false,
        }));
    }
    let sup = state.supervisor.status().await;
    if let Some(caps) = sup.capabilities {
        return Json(json!({
            "ok": true,
            "capabilities": caps,
            "model_capabilities": model_caps,
            "calibrated": sup.calibrated,
        }));
    }
    let props = state
        .client
        .get(format!("{}/props", state.upstream_base))
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .ok()
        .filter(|r| r.status().is_success());
    let has_loras = state
        .client
        .get(format!("{}/lora-adapters", state.upstream_base))
        .timeout(Duration::from_secs(1))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false);
    if let Some(resp) = props {
        if let Ok(pval) = resp.json::<Value>().await {
            let bin = state
                .config
                .read()
                .await
                .llama_server_bin
                .clone()
                .unwrap_or_else(|| "llama-server".into());
            let is_moe = active_layout
                .as_ref()
                .map(|l| l.capabilities.has_routed_moe());
            let caps = probe_capabilities_from_props(bin, &pval, has_loras, is_moe);
            state.supervisor.set_capabilities(caps.clone()).await;
            return Json(json!({
                "ok": true,
                "capabilities": caps,
                "model_capabilities": model_caps,
                "calibrated": sup.calibrated,
            }));
        }
    }
    Json(json!({
        "ok": false,
        "capabilities": null,
        "model_capabilities": model_caps,
        "calibrated": sup.calibrated,
    }))
}

async fn api_status(State(state): State<AppState>) -> Json<Value> {
    let mut backend_ok = false;
    let mut model_name = "Yüklü değil".to_string();
    let mut model_path = String::new();
    let mut n_ctx: Option<Value> = None;
    let mut n_layers: usize = 0;
    let mut vision_enabled = false;
    let mut engine_tel: Option<Value> = None;
    let mut scheduler_tel: Option<Value> = None;
    let mut loras: Vec<Value> = Vec::new();
    let mut inspected_layout: Option<GgufLayout> = None;

    if let Some(ref rt) = state.inprocess {
        let ist = rt.status().await;
        backend_ok = ist.ready;
        if !ist.model_name.is_empty() {
            model_name = ist.model_name;
        }
        model_path = ist.model_path;
        if ist.n_ctx > 0 {
            n_ctx = Some(json!(ist.n_ctx));
        }
        n_layers = ist.n_layers.max(0) as usize;
        if let Some(etel) = rt.telemetry_snapshot().await {
            engine_tel = Some(json!(etel));
        }
        if let Some(snap) = rt.scheduler_snapshot().await {
            scheduler_tel = Some(json!(snap));
        }
        state.backend_healthy.store(backend_ok, Ordering::Relaxed);
    } else if let Ok(hr) = state
        .client
        .get(format!("{}/health", state.upstream_base))
        .timeout(Duration::from_millis(1500))
        .send()
        .await
    {
        backend_ok = hr.status().is_success();
    }
    state.backend_healthy.store(backend_ok, Ordering::Relaxed);

    if backend_ok && state.inprocess.is_none() {
        if let Ok(pr) = state
            .client
            .get(format!("{}/props", state.upstream_base))
            .timeout(Duration::from_millis(1500))
            .send()
            .await
        {
            if pr.status().is_success() {
                if let Ok(pdata) = pr.json::<Value>().await {
                    model_path = pdata
                        .get("model_path")
                        .or_else(|| pdata.get("model_alias"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    model_name = if !model_path.is_empty() {
                        Path::new(&model_path)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("llama-server")
                            .to_string()
                    } else {
                        "llama-server".into()
                    };
                    n_ctx = pdata
                        .get("default_generation_settings")
                        .and_then(|g| g.get("n_ctx"))
                        .cloned();
                    vision_enabled = pdata
                        .get("modalities")
                        .and_then(|m| m.get("vision"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if let Some(a) = pdata.get("argus").filter(|v| v.is_object()) {
                        engine_tel = Some(a.clone());
                    }
                    if !model_path.is_empty() && Path::new(&model_path).is_file() {
                        if let Some(layout) = state.cached_gguf_layout(Path::new(&model_path)).await
                        {
                            n_layers = layout.block_count;
                            inspected_layout = Some(layout);
                        }
                    }
                    if inspected_layout.is_none() {
                        if let Some(layout) = state.active_model_layout().await {
                            n_layers = layout.block_count;
                            inspected_layout = Some(layout);
                        }
                    }
                    let has_loras = if let Some(cached) = state.cached_loras(&model_path).await {
                        loras = cached;
                        true
                    } else {
                        false
                    };
                    let bin = state
                        .config
                        .read()
                        .await
                        .llama_server_bin
                        .clone()
                        .unwrap_or_else(|| "llama-server".into());
                    let is_moe = inspected_layout
                        .as_ref()
                        .map(|l| l.capabilities.has_routed_moe());
                    let caps = probe_capabilities_from_props(bin, &pdata, has_loras, is_moe);
                    state.supervisor.set_capabilities(caps).await;
                }
            }
        }
    }

    let tel = state.telemetry.read().await.clone();
    let cfg = state.config.read().await.clone();
    let sup = state.supervisor.status().await;
    let vram_json = if tel.gpu.available {
        json!({
            "used_mib": tel.gpu.used_mib.round() as u64,
            "total_mib": tel.gpu.total_mib.round() as u64,
            "free_mib": tel.gpu.free_mib.round() as u64,
            "gpu_name": tel.gpu.gpu_name,
            "source": tel.gpu.source,
            "gpus": tel.gpu.gpus,
        })
    } else {
        json!({})
    };
    let ram_json = tel
        .ram
        .as_ref()
        .map(|r| {
            json!({
                "total_gib": r.total_gib,
                "used_gib": r.used_gib,
                "available_mib": r.available_mib,
            })
        })
        .unwrap_or_else(|| json!({}));

    let configured_model = cfg
        .llama_server_model
        .as_deref()
        .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
        .map(|s| s.to_string());

    if inspected_layout.is_none() {
        inspected_layout = state.active_model_layout().await;
    }
    let model_caps_json = inspected_layout.as_ref().map(model_capabilities_summary);
    let hw_summary = hardware_profile_summary(&state.hardware_profile);

    Json(json!({
        "backend_ok": backend_ok,
        "engine_mode": cfg.engine_mode,
        "model_name": model_name,
        "configured_model": configured_model,
        "model_path": model_path,
        "context_length": n_ctx,
        "n_layers": n_layers,
        "vision_enabled": vision_enabled,
        "vram_profile": cfg.vram_profile,
        "zwaan": engine_tel,
        "scheduler": scheduler_tel,
        "model_capabilities": model_caps_json,
        "hardware_profile": hw_summary,
        "calibrated": sup.calibrated,
        "loras": loras,
        "voc": sup.capabilities.as_ref().and_then(|c| c.supports_native_voc.then_some(json!({"native": true}))),
        "vram": vram_json,
        "ram": ram_json,
        "cpu": tel.cpu,
        "supervisor": sup,
        "busy": state.active_requests.load(Ordering::Relaxed) > 0,
    }))
}

async fn api_models(State(state): State<AppState>) -> Json<Value> {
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

async fn api_switch_model(
    State(state): State<AppState>,
    Json(req): Json<ModelSwitchReq>,
) -> Response {
    let canon = match ensure_valid_gguf_switch_path(&req.model_path) {
        Ok(p) => p,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
        }
    };
    if let Some(ref prof) = req.vram_profile {
        if !VRAM_PROFILES.contains(&prof.as_str()) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "detail": format!(
                        "Geçersiz vram_profile: {prof:?} (izin verilen: {})",
                        VRAM_PROFILES.join(", ")
                    )
                })),
            )
                .into_response();
        }
    }

    // Serialize model switches and cancel/drain active requests cleanly.
    let _switch_guard = state.switch_lock.lock().await;
    state.trigger_cancel();
    let _slot_guard = state.slot_lock.lock().await;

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
    if let Some(ctx) = req.num_ctx.filter(|&c| c >= 4096 && c != AUTO_NUM_CTX) {
        next_cfg.num_ctx = ctx;
    }
    if let Some(prof) = req.vram_profile {
        next_cfg.vram_profile = prof;
    }
    if next_cfg.load_mode.is_none() {
        next_cfg.load_mode = Some("auto".into());
    }
    next_cfg.spec_type = None;

    let tel = state.telemetry.read().await.clone();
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
        let planned = plan_multi_lora_scales(
            &canon,
            &MultiLoraPlanRequest {
                free_vram_mib: tel.gpu.available.then_some(tel.gpu.free_mib),
                num_ctx: next_cfg.num_ctx,
                kv_cache_type: &next_cfg.kv_cache_type,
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
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": format!("Config kaydedilemedi: {e}") })),
        )
            .into_response();
    }
    *state.config.write().await = next_cfg.clone();
    *state.last_lora_sig.lock().await = None;
    state.invalidate_all_caches().await;

    if let Some(ref rt) = state.inprocess {
        let load_res = rt
            .load_from_config(
                &next_cfg,
                &tel.gpu,
                tel.ram.as_ref().map(|r| r.available_mib),
                state.repo_root.as_deref(),
            )
            .await;
        if let Err(err) = load_res {
            error!(error = %err, "in-process model switch failed; rolling back");
            let _ = prev_cfg.save_atomic(&state.config_path);
            *state.config.write().await = prev_cfg.clone();
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "ok": false,
                    "rolled_back": true,
                    "detail": format!("In-process model yüklenemedi ({err}); önceki konfigürasyona dönüldü."),
                })),
            )
                .into_response();
        }
    } else if state.supervisor.is_managed() {
        let launch_res = state
            .supervisor
            .launch_from_config(
                &next_cfg,
                &tel.gpu,
                tel.ram.as_ref().map(|r| r.available_mib),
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
                            tel.ram.as_ref().map(|r| r.available_mib),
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
                Json(json!({
                    "ok": false,
                    "rolled_back": rolled_back,
                    "detail": format!("Yeni model başlatılamadı ({err}); önceki konfigürasyona dönüldü."),
                })),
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
        Json(json!({
            "ok": true,
            "model_name": model_name,
            "vram_profile": next_cfg.vram_profile,
            "mmproj": mmproj,
        })),
    )
        .into_response()
}
