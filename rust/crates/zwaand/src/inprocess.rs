//! In-process inference runtime for `zwaand --engine inprocess` (default in Z5.1).
//!
//! Routes all requests through the single authoritative `zwaan_core::scheduler` worker thread
//! (`SchedulerWorker` + `NativeBatchEngine`), enabling genuine continuous batching, chunked
//! prefill, fair scheduling, bounded backpressure, and per-request cancellation without holding
//! any global lock across HTTP/SSE network I/O.
//!
//! Safety note: in-process execution shares the `zwaand` process address space with CUDA/GGML;
//! `libzwaan_native_engine` enforces a C++ exception firewall, but cannot isolate native driver
//! segfaults (pass `--engine subprocess --engine-backend reference` for process isolation).

use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::task::{Context, Poll};
use std::time::Instant;

use futures_util::Stream;
use tokio::sync::{mpsc, RwLock};
use tokio_stream::wrappers::ReceiverStream;
use tracing::info;
use zwaan_core::adaptive_control::ControllerConfig;
use zwaan_core::config::ZwaanConfig;
use zwaan_core::engine::{
    ChatMessage, EngineCapabilities, EngineImplementation, EngineParams, EngineTelemetry,
    NativeEngine, NativeModel, SamplingExParams, SamplingParams, StreamTextFilter,
};
use zwaan_core::scheduler::{
    start_scheduler_worker_with_headroom, AdmissionError, EventSink, HardwareExecutionSnapshot,
    NativeBatchEngine, PushResult, RequestId, RequestSpec, SafetyFloorHeadroom,
    SafetyFloorHeadroomSnapshot, SchedulerConfig, SchedulerEvent, SchedulerHandle,
    SchedulerSnapshot, SchedulerWorker, SubmitError,
};
use zwaan_core::telemetry::{collect_host_telemetry, GpuTelemetry, HostTelemetry};

use crate::inprocess_plan::{
    build_controller_config, clamp_post_init_gpu_free_vram, preflight_inprocess_plan,
    resolve_inprocess_params, validate_inprocess_features, ClosedLoopBridge,
};
pub use crate::inprocess_plan::{
    extract_chat_messages, format_fallback_chat, render_chat_prompt, TextCodec,
};

/// Per-request cancellation handle tied strictly to ONE scheduled request.
/// Dropping `CancelOnDropStream` before natural completion cancels ONLY that request
/// (fixes the previous global `active_cancel` cross-request disconnect bug).
#[derive(Clone)]
pub struct RequestCancelHandle {
    handle: SchedulerHandle,
    req_id: RequestId,
    flag: Arc<AtomicBool>,
}

impl RequestCancelHandle {
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
        self.handle.cancel(self.req_id);
    }
}

/// Wraps a `ReceiverStream` so dropping it before natural completion (e.g., HTTP/SSE client
/// disconnect) cancels ONLY this request's generation in `SchedulerWorker`.
pub struct CancelOnDropStream<T> {
    inner: ReceiverStream<T>,
    cancel: Option<RequestCancelHandle>,
    finished: bool,
}

impl<T> CancelOnDropStream<T> {
    pub fn new(rx: mpsc::Receiver<T>, cancel: Option<RequestCancelHandle>) -> Self {
        Self {
            inner: ReceiverStream::new(rx),
            cancel,
            finished: false,
        }
    }
}

impl<T> Stream for CancelOnDropStream<T> {
    type Item = T;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match Pin::new(&mut this.inner).poll_next(cx) {
            Poll::Ready(None) => {
                this.finished = true;
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

impl<T> Drop for CancelOnDropStream<T> {
    fn drop(&mut self) {
        if !self.finished {
            if let Some(tok) = self.cancel.take() {
                tok.cancel();
            }
        }
    }
}

/// Non-blocking bounded tokio event sink plugged into `zwaan_core::scheduler::Scheduler`.
struct TokioEventSink {
    tx: mpsc::Sender<SchedulerEvent>,
}

impl EventSink for TokioEventSink {
    fn try_send(&self, event: SchedulerEvent) -> PushResult {
        match self.tx.try_send(event) {
            Ok(()) => PushResult::Sent,
            Err(mpsc::error::TrySendError::Full(_)) => PushResult::Full,
            Err(mpsc::error::TrySendError::Closed(_)) => PushResult::Closed,
        }
    }

    fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

#[derive(Debug, Clone, Default)]
pub struct InProcessStatus {
    pub ready: bool,
    pub state: String,
    pub model_path: String,
    pub model_name: String,
    pub n_ctx: u32,
    pub n_layers: i32,
    pub plan_summary: String,
    pub last_error: Option<String>,
    pub capabilities: Option<EngineCapabilities>,
    pub context_recreations: u64,
    pub scheduler_config: Option<SchedulerConfig>,
    pub hardware: Option<HardwareExecutionSnapshot>,
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub prompt: String,
    pub messages: Option<Vec<ChatMessage>>,
    pub sampling: SamplingParams,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub max_tokens: u32,
    pub stop_sequences: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum GenerationEvent {
    Delta(String),
    Done(GenerationStats),
    Cancelled(GenerationStats),
    Error(String),
}

#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub prompt_ms: f64,
    pub predicted_ms: f64,
    pub queue_wait_ms: f64,
    pub ttft_with_queue_ms: f64,
    pub ttft_without_queue_ms: f64,
    pub mean_itl_ms: f64,
    pub context_recreated: bool,
}

#[derive(Debug, Clone)]
pub enum RuntimeSubmitError {
    NotReady(String),
    InvalidRequest(String),
    ContextExceeded(String),
    QueueFull(String),
    ResourceExhausted(String),
    EngineInvalid(String),
}

pub struct ActiveGeneration {
    pub req_id: RequestId,
    pub cancel: RequestCancelHandle,
    pub model: Arc<NativeModel>,
    pub rx: mpsc::Receiver<SchedulerEvent>,
    pub stop_sequences: Vec<String>,
}

pub(crate) struct RuntimeGeneration {
    pub req_id: RequestId,
    pub cancel: RequestCancelHandle,
    pub codec: Arc<dyn TextCodec>,
    pub rx: mpsc::Receiver<SchedulerEvent>,
    pub stop_sequences: Vec<String>,
}

enum LoadedBackend {
    Native {
        model: Arc<NativeModel>,
        has_chat_template: bool,
        handle: SchedulerHandle,
        worker: Option<SchedulerWorker>,
        output_buffer_capacity: usize,
    },
    Custom {
        codec: Arc<dyn TextCodec>,
        has_chat_template: bool,
        handle: SchedulerHandle,
        worker: Option<SchedulerWorker>,
        output_buffer_capacity: usize,
    },
}

impl LoadedBackend {
    fn handle(&self) -> SchedulerHandle {
        match self {
            Self::Native { handle, .. } | Self::Custom { handle, .. } => handle.clone(),
        }
    }

    fn has_chat_template(&self) -> bool {
        match self {
            Self::Native {
                has_chat_template, ..
            }
            | Self::Custom {
                has_chat_template, ..
            } => *has_chat_template,
        }
    }

    fn output_buffer_capacity(&self) -> usize {
        match self {
            Self::Native {
                output_buffer_capacity,
                ..
            }
            | Self::Custom {
                output_buffer_capacity,
                ..
            } => *output_buffer_capacity,
        }
    }

    fn codec(&self) -> Arc<dyn TextCodec> {
        match self {
            Self::Native { model, .. } => Arc::clone(model) as Arc<dyn TextCodec>,
            Self::Custom { codec, .. } => Arc::clone(codec),
        }
    }

    fn take_worker(&mut self) -> Option<SchedulerWorker> {
        match self {
            Self::Native { worker, .. } | Self::Custom { worker, .. } => worker.take(),
        }
    }
}

pub struct AttachedEncoder {
    pub model_id: String,
    pub codec: Arc<dyn TextCodec>,
    pub encoder: Arc<StdMutex<zwaan_core::ext_ffi::EncodeContext>>,
}

pub struct InProcessRuntime {
    implementation: EngineImplementation,
    engine: StdMutex<Option<NativeEngine>>,
    active_handle: StdMutex<Option<SchedulerHandle>>,
    loaded: Arc<RwLock<Option<LoadedBackend>>>,
    encoder: StdMutex<Option<Arc<AttachedEncoder>>>,
    status: Arc<RwLock<InProcessStatus>>,
    safety_floor_headroom: Arc<SafetyFloorHeadroom>,
    closed_loop: StdMutex<Option<ClosedLoopBridge>>,
}

impl Default for InProcessRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl InProcessRuntime {
    pub fn new() -> Self {
        Self::with_implementation(EngineImplementation::Native)
    }

    pub fn implementation(&self) -> EngineImplementation {
        self.implementation
    }

    pub fn with_implementation(implementation: EngineImplementation) -> Self {
        Self {
            implementation,
            engine: StdMutex::new(None),
            active_handle: StdMutex::new(None),
            loaded: Arc::new(RwLock::new(None)),
            encoder: StdMutex::new(None),
            status: Arc::new(RwLock::new(InProcessStatus {
                state: "IDLE".into(),
                ..InProcessStatus::default()
            })),
            safety_floor_headroom: Arc::new(SafetyFloorHeadroom::new()),
            closed_loop: StdMutex::new(None),
        }
    }

    pub fn safety_floor_headroom(&self) -> Arc<SafetyFloorHeadroom> {
        Arc::clone(&self.safety_floor_headroom)
    }

    pub fn attach_encoder(&self, enc: AttachedEncoder) {
        *self.encoder.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(enc));
    }

    pub fn clear_encoder(&self) {
        *self.encoder.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn attached_encoder(&self) -> Option<Arc<AttachedEncoder>> {
        self.encoder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn init_closed_loop(
        &self,
        cfg: ControllerConfig,
        vram_reserve_bytes: Option<u64>,
    ) -> Result<(), String> {
        let bridge = ClosedLoopBridge::new(cfg, vram_reserve_bytes)?;
        *self.closed_loop.lock().unwrap_or_else(|e| e.into_inner()) = Some(bridge);
        self.safety_floor_headroom
            .update(SafetyFloorHeadroomSnapshot::default());
        Ok(())
    }

    /// Evaluate one background telemetry sample off the inference hot path and publish
    /// the resulting pressure/headroom snapshot into the wait-free `SafetyFloorHeadroom` bridge.
    pub fn observe_telemetry(&self, host: &HostTelemetry) {
        let sched_snap = self.try_scheduler_snapshot();
        let mut guard = self.closed_loop.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut cl) = *guard {
            cl.observe_and_publish(host, sched_snap.as_ref(), &self.safety_floor_headroom);
        }
    }

    fn ensure_engine(&self) -> Result<NativeEngine, String> {
        let mut guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref eng) = *guard {
            return Ok(eng.clone());
        }
        let eng = NativeEngine::open_with_implementation(
            self.implementation,
            &EngineParams {
                quiet_logs: true,
                enable_timing: false,
            },
        )
        .map_err(|e| e.to_string())?;
        *guard = Some(eng.clone());
        Ok(eng)
    }

    pub async fn status(&self) -> InProcessStatus {
        let mut st = self.status.read().await.clone();
        if let Some(ref loaded) = *self.loaded.read().await {
            st.context_recreations = loaded.handle().snapshot().context_recreations;
        }
        st
    }

    /// Non-blocking status read for `/ready` and `/metrics` off the hot path.
    pub fn try_status(&self) -> Option<InProcessStatus> {
        self.status.try_read().ok().map(|g| g.clone())
    }

    pub async fn scheduler_snapshot(&self) -> Option<SchedulerSnapshot> {
        self.loaded
            .read()
            .await
            .as_ref()
            .map(|l| l.handle().snapshot())
    }

    /// Non-blocking scheduler snapshot read for `/metrics` off the hot path.
    pub fn try_scheduler_snapshot(&self) -> Option<SchedulerSnapshot> {
        self.loaded
            .try_read()
            .ok()
            .and_then(|g| g.as_ref().map(|l| l.handle().snapshot()))
    }

    pub async fn telemetry_snapshot(&self) -> Option<EngineTelemetry> {
        let snap = self.scheduler_snapshot().await?;
        Some(EngineTelemetry {
            eval_prefill_calls: snap.prefill_only_steps,
            eval_decode_calls: snap
                .decode_only_steps
                .saturating_add(snap.mixed_batch_steps),
            tokens_prefilled: snap.tokens_prefilled_total,
            tokens_decoded: snap.tokens_decoded_total,
            last_eval_us: snap.last_step.as_ref().map(|s| s.eval_us).unwrap_or(0),
            last_logits_view_us: snap.last_step.as_ref().map(|s| s.d2h_us).unwrap_or(0),
            kv_total_cells: snap.kv_tokens_capacity as u64,
            ..EngineTelemetry::default()
        })
    }

    pub fn cancel_active(&self) -> bool {
        let handle = self
            .active_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(h) = handle {
            h.cancel_all();
            return true;
        }
        false
    }

    pub async fn unload(&self) {
        *self.active_handle.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.clear_encoder();
        *self.closed_loop.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.safety_floor_headroom
            .update(SafetyFloorHeadroomSnapshot::default());
        let taken = self.loaded.write().await.take();
        if let Some(mut loaded) = taken {
            if let Some(worker) = loaded.take_worker() {
                let _ = tokio::task::spawn_blocking(move || worker.shutdown()).await;
            }
        }
        let mut st = self.status.write().await;
        st.ready = false;
        st.state = "STOPPED".into();
        st.model_path.clear();
        st.model_name.clear();
        st.n_ctx = 0;
        st.n_layers = 0;
        st.plan_summary.clear();
        st.capabilities = None;
        st.context_recreations = 0;
        st.scheduler_config = None;
        st.hardware = None;
    }

    /// Validate feature support and canonical `plan_native_placement` admission before unloading
    /// any currently running model or mutating `config.json`.
    pub async fn preflight_config(
        &self,
        cfg: &ZwaanConfig,
        gpu: &GpuTelemetry,
        free_ram_mib: Option<f64>,
        _repo_root: Option<&Path>,
    ) -> Result<String, String> {
        let model_path_str = cfg
            .llama_server_model
            .clone()
            .ok_or_else(|| "no model configured (llama_server_model is empty)".to_string())?;
        let model_path = PathBuf::from(&model_path_str);
        if !model_path.is_file() {
            return Err(format!("model file not found: {}", model_path.display()));
        }
        let implementation = self.implementation;
        let cfg_owned = cfg.clone();
        let gpu_owned = gpu.clone();
        tokio::task::spawn_blocking(move || {
            preflight_inprocess_plan(
                implementation,
                &cfg_owned,
                &gpu_owned,
                free_ram_mib,
                &model_path,
            )
            .map(|opt| {
                opt.map(|np| np.summary)
                    .unwrap_or_else(|| "deferred post-CUDA-init (dGPU suspended)".into())
            })
        })
        .await
        .map_err(|e| format!("inprocess preflight task join failed: {e}"))?
    }

    /// Transition status to `STOPPING` so `/ready` rejects new admissions before drain.
    pub async fn mark_stopping(&self) {
        let mut st = self.status.write().await;
        st.ready = false;
        st.state = "STOPPING".into();
    }

    /// Test-only seam to attach a real `SchedulerWorker` backed by a deterministic mock
    /// `BatchEngine` and `TextCodec` without requiring a GPU or GGUF fixture.
    #[doc(hidden)]
    pub async fn attach_scheduler_for_test(
        &self,
        model_name: String,
        n_ctx: u32,
        codec: Arc<dyn TextCodec>,
        has_chat_template: bool,
        worker: SchedulerWorker,
        output_buffer_capacity: usize,
    ) {
        self.unload().await;
        let handle = worker.handle();
        *self.active_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle.clone());
        *self.loaded.write().await = Some(LoadedBackend::Custom {
            codec,
            has_chat_template,
            handle,
            worker: Some(worker),
            output_buffer_capacity: output_buffer_capacity.max(1),
        });
        let mut st = self.status.write().await;
        st.ready = true;
        st.state = "READY".into();
        st.model_name = model_name;
        st.model_path = String::new();
        st.n_ctx = n_ctx;
        st.n_layers = 0;
        st.last_error = None;
    }

    pub async fn load_from_config(
        &self,
        cfg: &ZwaanConfig,
        gpu: &GpuTelemetry,
        free_ram_mib: Option<f64>,
        repo_root: Option<&Path>,
    ) -> Result<String, String> {
        let model_path_str = cfg
            .llama_server_model
            .clone()
            .ok_or_else(|| "no model configured (llama_server_model is empty)".to_string())?;
        let model_path = PathBuf::from(&model_path_str);
        if !model_path.is_file() {
            return Err(format!("model file not found: {}", model_path.display()));
        }
        validate_inprocess_features(self.implementation, cfg)?;
        // Run admission preflight BEFORE unloading any currently healthy model.
        let cfg_pf = cfg.clone();
        let gpu_pf = gpu.clone();
        let path_pf = model_path.clone();
        let imp = self.implementation;
        let pre_plan = tokio::task::spawn_blocking(move || {
            preflight_inprocess_plan(imp, &cfg_pf, &gpu_pf, free_ram_mib, &path_pf)
        })
        .await
        .map_err(|e| format!("inprocess preflight task join failed: {e}"))??;

        let engine = self.ensure_engine()?;
        let caps = engine.capabilities().map_err(|e| e.to_string())?;
        let engine_devices = engine.discover_devices().unwrap_or_default();

        // Reconcile placement on post-CUDA-init VRAM BEFORE unloading any healthy model.
        let cfg_rec = cfg.clone();
        let gpu_rec = gpu.clone();
        let path_rec = model_path.clone();
        let repo_rec = repo_root.map(Path::to_path_buf);
        let caps_rec = caps.clone();
        let plan_res = tokio::task::spawn_blocking(move || {
            let is_native = caps_rec.implementation_name.contains("native");
            let is_cpu = caps_rec.backend_name.eq_ignore_ascii_case("cpu");
            let (post_gpu, post_ram) =
                if is_native && !is_cpu && !cfg_rec.device_mode.eq_ignore_ascii_case("cpu") {
                    let mut live = collect_host_telemetry(true);
                    clamp_post_init_gpu_free_vram(&mut live.gpu, &engine_devices);
                    let ram = live
                        .ram
                        .as_ref()
                        .map(|r| r.effective_available_mib())
                        .or(free_ram_mib);
                    (live.gpu, ram)
                } else {
                    (gpu_rec, free_ram_mib)
                };
            resolve_inprocess_params(
                &cfg_rec,
                &post_gpu,
                post_ram,
                repo_rec.as_deref(),
                &path_rec,
                &caps_rec,
                pre_plan.as_ref(),
            )
        })
        .await
        .map_err(|e| format!("inprocess reconciliation task join failed: {e}"))?;
        let resolved = plan_res?;

        // Cleanly stop any previous scheduler worker only after post-init reconciliation passes.
        self.unload().await;

        {
            let mut st = self.status.write().await;
            st.ready = false;
            st.state = "STARTING".into();
            st.last_error = None;
        }

        let ctrl_cfg =
            build_controller_config(cfg, &resolved.sched_cfg, resolved.ctx_params.n_ubatch);
        let vram_floor_bytes = resolved.vram_reserve_bytes;
        let headroom = Arc::clone(&self.safety_floor_headroom);
        let load_res = tokio::task::spawn_blocking(move || {
            let model_params = resolved.model_params;
            let ctx_params = resolved.ctx_params;
            let paged_params = resolved.paged_params;
            let sched_cfg = resolved.sched_cfg;
            let summary = resolved.summary;
            let hw_snap = resolved.hw_snap;
            let weight_split_bytes = resolved.weight_split_bytes;
            let internal_policy = resolved.internal_policy;
            let model = Arc::new(
                engine
                    .load_model_with_policy(&model_path, &model_params, &internal_policy)
                    .map_err(|e| e.to_string())?,
            );
            let model_info = model.info().map_err(|e| e.to_string())?;
            let ctx = if let Some(ref pkv) = paged_params {
                model
                    .create_context_paged_with_policy(&ctx_params, pkv, &internal_policy)
                    .map_err(|e| e.to_string())?
            } else {
                model
                    .create_context_with_policy(&ctx_params, &internal_policy)
                    .map_err(|e| e.to_string())?
            };
            let mut batch_engine = NativeBatchEngine::new(
                Arc::clone(&model),
                ctx,
                ctx_params.clone(),
                paged_params,
                caps.backend_name.clone(),
            )
            .map_err(|e| e.to_string())?;
            if let Some((gpu_w, host_w)) = weight_split_bytes {
                batch_engine = batch_engine.with_weight_split(gpu_w, host_w);
            }
            let out_cap = sched_cfg.output_buffer_capacity;
            let worker = start_scheduler_worker_with_headroom(
                batch_engine,
                sched_cfg.clone(),
                Some(headroom),
            )?;
            let handle = worker.handle();
            let model_id = model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("zwaan-local")
                .to_string();
            Ok::<_, String>((
                LoadedBackend::Native {
                    model,
                    has_chat_template: model_info.has_chat_template,
                    handle,
                    worker: Some(worker),
                    output_buffer_capacity: out_cap,
                },
                model_path,
                model_id,
                model_info,
                ctx_params,
                sched_cfg,
                summary,
                hw_snap,
                caps,
            ))
        })
        .await
        .map_err(|e| format!("inprocess load task join failed: {e}"))?;

        match load_res {
            Ok((
                loaded,
                model_path,
                model_id,
                model_info,
                ctx_params,
                sched_cfg,
                summary,
                hw_snap,
                caps,
            )) => {
                if let Err(err) = self.init_closed_loop(ctrl_cfg, vram_floor_bytes) {
                    tracing::warn!(error = %err, "closed-loop adaptation controller init skipped");
                }
                *self.active_handle.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(loaded.handle());
                *self.loaded.write().await = Some(loaded);
                {
                    let mut st = self.status.write().await;
                    st.ready = true;
                    st.state = "READY".into();
                    st.model_path = model_path.to_string_lossy().into_owned();
                    st.model_name = model_id;
                    st.n_ctx = ctx_params.n_ctx;
                    st.n_layers = model_info.n_layers;
                    st.plan_summary = summary.clone();
                    st.last_error = None;
                    st.capabilities = Some(caps);
                    st.scheduler_config = Some(sched_cfg);
                    st.hardware = Some(hw_snap);
                }
                info!(summary = %summary, "in-process continuous-batching scheduler ready (no llama-server spawned)");
                Ok(summary)
            }
            Err(err) => {
                let mut st = self.status.write().await;
                st.ready = false;
                st.state = "ERROR".into();
                st.last_error = Some(err.clone());
                Err(err)
            }
        }
    }

    /// Tokenize and submit a request directly to the continuous-batching scheduler without
    /// acquiring any global generation slot lock.
    pub async fn submit_request(
        &self,
        req: GenerationRequest,
    ) -> Result<ActiveGeneration, RuntimeSubmitError> {
        let (model, has_chat_template, handle, out_cap) = {
            let guard = self.loaded.read().await;
            match guard.as_ref() {
                Some(LoadedBackend::Native {
                    model,
                    has_chat_template,
                    handle,
                    output_buffer_capacity,
                    ..
                }) => (
                    Arc::clone(model),
                    *has_chat_template,
                    handle.clone(),
                    *output_buffer_capacity,
                ),
                Some(LoadedBackend::Custom { .. }) => {
                    return Err(RuntimeSubmitError::EngineInvalid(
                        "Active backend is a non-native test scheduler".into(),
                    ));
                }
                None => {
                    return Err(RuntimeSubmitError::NotReady(
                        "In-process engine has no loaded model".into(),
                    ));
                }
            }
        };

        let codec: Arc<dyn TextCodec> = Arc::clone(&model) as Arc<dyn TextCodec>;
        let rt_gen =
            Self::submit_with_codec(codec, has_chat_template, handle, out_cap, req).await?;
        Ok(ActiveGeneration {
            req_id: rt_gen.req_id,
            cancel: rt_gen.cancel,
            model,
            rx: rt_gen.rx,
            stop_sequences: rt_gen.stop_sequences,
        })
    }

    pub(crate) async fn submit_runtime_request(
        &self,
        req: GenerationRequest,
    ) -> Result<RuntimeGeneration, RuntimeSubmitError> {
        let (codec, has_chat_template, handle, out_cap) = {
            let guard = self.loaded.read().await;
            let Some(ref loaded) = *guard else {
                return Err(RuntimeSubmitError::NotReady(
                    "In-process engine has no loaded model".into(),
                ));
            };
            (
                loaded.codec(),
                loaded.has_chat_template(),
                loaded.handle(),
                loaded.output_buffer_capacity(),
            )
        };
        Self::submit_with_codec(codec, has_chat_template, handle, out_cap, req).await
    }

    async fn submit_with_codec(
        codec: Arc<dyn TextCodec>,
        has_chat_template: bool,
        handle: SchedulerHandle,
        out_cap: usize,
        req: GenerationRequest,
    ) -> Result<RuntimeGeneration, RuntimeSubmitError> {
        let parse_special = req.messages.is_some();
        let prompt_text = if let Some(ref msgs) = req.messages {
            render_chat_prompt(codec.as_ref(), has_chat_template, msgs, true)
                .map_err(RuntimeSubmitError::InvalidRequest)?
                .0
        } else {
            req.prompt.clone()
        };

        let tok_codec = Arc::clone(&codec);
        let tokens = tokio::task::spawn_blocking(move || {
            tok_codec.tokenize(&prompt_text, true, parse_special)
        })
        .await
        .map_err(|e| RuntimeSubmitError::EngineInvalid(format!("tokenize join failed: {e}")))?
        .map_err(|e| RuntimeSubmitError::InvalidRequest(format!("tokenize failed: {e}")))?;

        let sampling_ex = SamplingExParams {
            base: req.sampling,
            frequency_penalty: req.frequency_penalty,
            presence_penalty: req.presence_penalty,
            ..SamplingExParams::default()
        };
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let mut spec = RequestSpec::new(tokens, sampling_ex, req.max_tokens);
        spec.arrived_at = Instant::now();
        spec.cancel_flag = Arc::clone(&cancel_flag);

        let (tx, rx) = mpsc::channel::<SchedulerEvent>(out_cap.max(1));
        let sink = Box::new(TokioEventSink { tx });
        let req_id = handle.submit(spec, sink).map_err(|e| match e {
            SubmitError::Shutdown => RuntimeSubmitError::NotReady("Scheduler shutting down".into()),
            SubmitError::Admission(ae) => match ae {
                AdmissionError::QueueFull { .. } => RuntimeSubmitError::QueueFull(ae.to_string()),
                AdmissionError::ContextExceeded { .. } => {
                    RuntimeSubmitError::ContextExceeded(ae.to_string())
                }
                AdmissionError::MemoryBudgetExceeded { .. } => {
                    RuntimeSubmitError::ResourceExhausted(ae.to_string())
                }
                AdmissionError::EngineInvalid(m) => RuntimeSubmitError::EngineInvalid(m),
                other => RuntimeSubmitError::InvalidRequest(other.to_string()),
            },
        })?;

        Ok(RuntimeGeneration {
            req_id,
            cancel: RequestCancelHandle {
                handle,
                req_id,
                flag: cancel_flag,
            },
            codec,
            rx,
            stop_sequences: req.stop_sequences,
        })
    }

    /// Drive an already-submitted `ActiveGeneration` into decoded UTF-8 `GenerationEvent`s.
    pub async fn stream_generation(active: ActiveGeneration, tx: mpsc::Sender<GenerationEvent>) {
        let rt_gen = RuntimeGeneration {
            req_id: active.req_id,
            cancel: active.cancel,
            codec: active.model,
            rx: active.rx,
            stop_sequences: active.stop_sequences,
        };
        Self::stream_runtime_generation(rt_gen, tx).await;
    }

    pub(crate) async fn stream_runtime_generation(
        mut active: RuntimeGeneration,
        tx: mpsc::Sender<GenerationEvent>,
    ) {
        let mut filter = StreamTextFilter::new(active.stop_sequences);
        while let Some(ev) = active.rx.recv().await {
            match ev {
                SchedulerEvent::Token { token_id, .. } => {
                    match active.codec.token_to_piece_bytes(token_id, false) {
                        Ok(piece) => {
                            let delta = filter.push_bytes(&piece);
                            if !delta.is_empty()
                                && tx.send(GenerationEvent::Delta(delta)).await.is_err()
                            {
                                active.cancel.cancel();
                                return;
                            }
                            if filter.is_stopped() {
                                active.cancel.cancel();
                                let mut emitted_terminal = false;
                                while let Some(tail) = active.rx.recv().await {
                                    match tail {
                                        SchedulerEvent::Completed(s)
                                        | SchedulerEvent::Cancelled(s) => {
                                            let _ = tx
                                                .send(GenerationEvent::Done(GenerationStats {
                                                    prompt_tokens: s.prompt_tokens,
                                                    completion_tokens: s.completion_tokens,
                                                    finish_reason: "stop".into(),
                                                    prompt_ms: s.prefill_ms,
                                                    predicted_ms: s.decode_ms,
                                                    queue_wait_ms: s.queue_wait_ms,
                                                    ttft_with_queue_ms: s.ttft_with_queue_ms,
                                                    ttft_without_queue_ms: s.ttft_without_queue_ms,
                                                    mean_itl_ms: s.mean_itl_ms,
                                                    context_recreated: s.context_recreated,
                                                }))
                                                .await;
                                            emitted_terminal = true;
                                            break;
                                        }
                                        SchedulerEvent::Failed { error, .. } => {
                                            let _ = tx.send(GenerationEvent::Error(error)).await;
                                            emitted_terminal = true;
                                            break;
                                        }
                                        SchedulerEvent::Token { .. } => {}
                                    }
                                }
                                if !emitted_terminal {
                                    let _ = tx
                                        .send(GenerationEvent::Done(GenerationStats {
                                            finish_reason: "stop".into(),
                                            ..GenerationStats::default()
                                        }))
                                        .await;
                                }
                                return;
                            }
                        }
                        Err(e) => {
                            active.cancel.cancel();
                            let _ = tx.send(GenerationEvent::Error(e)).await;
                            return;
                        }
                    }
                }
                SchedulerEvent::Completed(s) => {
                    let tail = filter.finish();
                    if !tail.is_empty() {
                        let _ = tx.send(GenerationEvent::Delta(tail)).await;
                    }
                    let _ = tx
                        .send(GenerationEvent::Done(GenerationStats {
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.completion_tokens,
                            finish_reason: s.finish_reason,
                            prompt_ms: s.prefill_ms,
                            predicted_ms: s.decode_ms,
                            queue_wait_ms: s.queue_wait_ms,
                            ttft_with_queue_ms: s.ttft_with_queue_ms,
                            ttft_without_queue_ms: s.ttft_without_queue_ms,
                            mean_itl_ms: s.mean_itl_ms,
                            context_recreated: s.context_recreated,
                        }))
                        .await;
                    return;
                }
                SchedulerEvent::Cancelled(s) => {
                    let _ = tx
                        .send(GenerationEvent::Cancelled(GenerationStats {
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.completion_tokens,
                            finish_reason: "cancelled".into(),
                            prompt_ms: s.prefill_ms,
                            predicted_ms: s.decode_ms,
                            queue_wait_ms: s.queue_wait_ms,
                            ttft_with_queue_ms: s.ttft_with_queue_ms,
                            ttft_without_queue_ms: s.ttft_without_queue_ms,
                            mean_itl_ms: s.mean_itl_ms,
                            context_recreated: s.context_recreated,
                        }))
                        .await;
                    return;
                }
                SchedulerEvent::Failed { error, .. } => {
                    let _ = tx.send(GenerationEvent::Error(error)).await;
                    return;
                }
            }
        }
    }
}
