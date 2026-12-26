use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::middleware;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::{watch, Mutex, Notify, RwLock, Semaphore};
use tracing::warn;
use zwaan_core::config::ZwaanConfig;
use zwaan_core::gguf::GgufLayout;
use zwaan_core::hw_discovery::{discover_hardware_profile, HardwareProfile};
use zwaan_core::telemetry::{
    collect_host_telemetry, detect_cpu_features, GpuTelemetry, HostTelemetry,
};

use crate::api_models::{api_models, api_switch_model, api_unload_model, ready};
use crate::api_ops::{api_get_loras, api_profile, api_profile_reset, api_set_loras};
use crate::auth::api_auth_middleware;
use crate::body_limit::{body_limit_middleware, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_TOKENS_LIMIT};
use crate::cache::MetadataCache;
use crate::chat_proxy::{api_chat, api_chat_stop};
use crate::inprocess::InProcessRuntime;
use crate::metrics::{api_metrics, prometheus_metrics, DaemonMetrics};
use crate::openai::{
    v1_chat_completions, v1_completions, v1_embeddings, v1_model_by_id, v1_models,
};
use crate::request_id::request_id_middleware;
use crate::supervisor::{probe_capabilities_from_props, ProcessSupervisor};

pub const DEFAULT_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);

pub(crate) struct ActiveRequestGuard {
    active: Arc<AtomicUsize>,
    notify: Arc<Notify>,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.notify.notify_waiters();
        }
    }
}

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
    pub max_queue_depth: usize,
    pub active_requests: Arc<AtomicUsize>,
    pub draining: Arc<AtomicBool>,
    pub drain_notify: Arc<Notify>,
    pub metrics: Arc<DaemonMetrics>,
    pub slot_lock: Arc<Mutex<()>>,
    pub switch_lock: Arc<Mutex<()>>,
    pub cancel_tx: Arc<watch::Sender<u64>>,
    pub last_lora_sig: Arc<Mutex<Option<String>>>,
    pub cache: Arc<RwLock<MetadataCache>>,
    pub backend_healthy: Arc<AtomicBool>,
    pub switch_ready_timeout: Duration,
    pub request_timeout_override: Option<Duration>,
    pub drain_timeout: Duration,
    pub max_body_bytes: usize,
    pub max_tokens_limit: u32,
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
            max_queue_depth: max_q,
            active_requests: Arc::new(AtomicUsize::new(0)),
            draining: Arc::new(AtomicBool::new(false)),
            drain_notify: Arc::new(Notify::new()),
            metrics: Arc::new(DaemonMetrics::new()),
            slot_lock: Arc::new(Mutex::new(())),
            switch_lock: Arc::new(Mutex::new(())),
            cancel_tx: Arc::new(cancel_tx),
            last_lora_sig: Arc::new(Mutex::new(None)),
            cache: Arc::new(RwLock::new(MetadataCache::default())),
            backend_healthy: Arc::new(AtomicBool::new(false)),
            switch_ready_timeout: opts.switch_ready_timeout,
            request_timeout_override: None,
            drain_timeout: DEFAULT_DRAIN_TIMEOUT,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_tokens_limit: DEFAULT_MAX_TOKENS_LIMIT,
        }
    }

    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout_override = Some(timeout);
        self
    }

    pub fn with_drain_timeout(mut self, timeout: Duration) -> Self {
        self.drain_timeout = timeout;
        self
    }

    pub fn with_max_body_bytes(mut self, max_bytes: usize) -> Self {
        self.max_body_bytes = max_bytes.max(1);
        self
    }

    pub fn with_max_tokens_limit(mut self, limit: u32) -> Self {
        self.max_tokens_limit = limit.max(1);
        self
    }

    pub fn effective_request_timeout(&self, cfg_timeout_secs: u64) -> Duration {
        self.request_timeout_override
            .unwrap_or_else(|| Duration::from_secs(cfg_timeout_secs.max(5)))
    }

    pub(crate) fn begin_request_guard(&self) -> ActiveRequestGuard {
        self.active_requests.fetch_add(1, Ordering::AcqRel);
        ActiveRequestGuard {
            active: self.active_requests.clone(),
            notify: self.drain_notify.clone(),
        }
    }

    /// Enter draining mode (fails `/ready` and rejects new inference requests with 503),
    /// wait up to `timeout` for in-flight requests to complete, then cancel any stragglers.
    /// Returns `true` if all requests drained cleanly before timeout.
    pub async fn begin_shutdown_drain(&self, timeout: Duration) -> bool {
        self.draining.store(true, Ordering::Release);
        let drained = tokio::time::timeout(timeout, async {
            loop {
                let notified = self.drain_notify.notified();
                if self.active_requests.load(Ordering::Acquire) == 0 {
                    return;
                }
                notified.await;
            }
        })
        .await
        .is_ok();

        if !drained {
            warn!(
                remaining = self.active_requests.load(Ordering::Acquire),
                timeout_ms = timeout.as_millis() as u64,
                "shutdown drain timed out; cancelling remaining active requests"
            );
            self.trigger_cancel();
            let _ = tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    let notified = self.drain_notify.notified();
                    if self.active_requests.load(Ordering::Acquire) == 0 {
                        return;
                    }
                    notified.await;
                }
            })
            .await;
        }
        drained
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
                        if let Some(ref rt) = state.inprocess {
                            rt.observe_telemetry(&snapshot);
                        }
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

async fn engine_index() -> Json<Value> {
    Json(json!({
        "engine": "zwaan",
        "service": "zwaand",
        "version": zwaan_core::VERSION,
        "openai_base": "/v1",
        "health": "/health",
        "ready": "/ready",
        "metrics": "/metrics"
    }))
}

pub fn build_router(state: AppState) -> Router {
    let api_routes = Router::new()
        .route("/api/status", get(api_status))
        .route("/api/capabilities", get(api_capabilities))
        .route("/api/metrics", get(api_metrics))
        .route("/metrics", get(prometheus_metrics))
        .route("/api/models", get(api_models))
        .route("/api/models/switch", post(api_switch_model))
        .route("/api/models/unload", post(api_unload_model))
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
        .layer(axum::extract::DefaultBodyLimit::disable())
        .layer(middleware::from_fn_with_state(
            state.clone(),
            body_limit_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            api_auth_middleware,
        ));

    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/", get(engine_index))
        .merge(api_routes)
        .layer(middleware::from_fn(request_id_middleware))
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
