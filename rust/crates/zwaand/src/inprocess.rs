//! In-process inference runtime for `zwaand --engine inprocess`.
//!
//! Routes all requests through the single authoritative `zwaan_core::scheduler` worker thread
//! (`SchedulerWorker` + `NativeBatchEngine`), enabling genuine continuous batching, chunked
//! prefill, fair scheduling, bounded backpressure, and per-request cancellation without holding
//! any global lock across HTTP/SSE network I/O.
//!
//! Safety note: in-process execution shares the `zwaand` process address space with CUDA/GGML;
//! `libzwaan_native_engine` enforces a C++ exception firewall, but cannot isolate native driver
//! segfaults (`--engine subprocess` remains the default).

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
use zwaan_core::command::{default_cpu_threads, plan_llama_server_launch};
use zwaan_core::config::{ZwaanConfig, AUTO_NUM_CTX};
use zwaan_core::engine::ffi::ZWAAN_CAP_P3_LAYER_MAJOR;
use zwaan_core::engine::{
    ChatMessage, ContextParams, EngineCapabilities, EngineImplementation, EngineParams,
    EngineTelemetry, KvDtype, LazyMode, LoadMode, ModelParams, NativeEngine, NativeModel,
    PagedKvParams, PrefillMode, SamplingExParams, SamplingParams, StreamTextFilter,
};
use zwaan_core::hw_discovery::GpuBackendKind;
use zwaan_core::planner::PlacementMode;
use zwaan_core::scheduler::{
    cached_hardware_snapshot, conservative_defaults_for, start_scheduler_worker, AdmissionError,
    EventSink, HardwareExecutionSnapshot, NativeBatchEngine, PushResult, RequestId, RequestSpec,
    SchedulerConfig, SchedulerEvent, SchedulerHandle, SchedulerSnapshot, SchedulerWorker,
    SubmitError,
};
use zwaan_core::telemetry::GpuTelemetry;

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
    pub context_recreated: bool,
}

#[derive(Debug, Clone)]
pub enum RuntimeSubmitError {
    NotReady(String),
    InvalidRequest(String),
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

struct LoadedSchedulerState {
    model: Arc<NativeModel>,
    handle: SchedulerHandle,
    worker: Option<SchedulerWorker>,
    output_buffer_capacity: usize,
}

pub struct InProcessRuntime {
    implementation: EngineImplementation,
    engine: StdMutex<Option<NativeEngine>>,
    loaded: Arc<RwLock<Option<LoadedSchedulerState>>>,
    status: Arc<RwLock<InProcessStatus>>,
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
            loaded: Arc::new(RwLock::new(None)),
            status: Arc::new(RwLock::new(InProcessStatus {
                state: "IDLE".into(),
                ..InProcessStatus::default()
            })),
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
            st.context_recreations = loaded.handle.snapshot().context_recreations;
        }
        st
    }

    pub async fn scheduler_snapshot(&self) -> Option<SchedulerSnapshot> {
        self.loaded
            .read()
            .await
            .as_ref()
            .map(|l| l.handle.snapshot())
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
        if let Ok(guard) = self.loaded.try_read() {
            if let Some(ref loaded) = *guard {
                loaded.handle.cancel_all();
                return true;
            }
        }
        false
    }

    pub async fn unload(&self) {
        let taken = self.loaded.write().await.take();
        if let Some(mut loaded) = taken {
            if let Some(worker) = loaded.worker.take() {
                let _ = tokio::task::spawn_blocking(move || worker.shutdown()).await;
            }
        }
        let mut st = self.status.write().await;
        st.ready = false;
        st.state = "STOPPED".into();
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
        // Fail closed on features not yet implemented in native in-process mode (zero silent omission).
        if self.implementation == EngineImplementation::Native {
            if cfg.embeddings {
                return Err("embeddings/pooling mode is not supported in native in-process mode yet; use explicit --engine subprocess --engine-backend reference".into());
            }
            if cfg.draft_model.is_some() || cfg.adaptive_mtp {
                return Err("speculative drafting / Adaptive MTP is not supported in native in-process mode yet; use explicit --engine subprocess --engine-backend reference".into());
            }
            if cfg.vision_enabled && cfg.mmproj.is_some() {
                return Err("multimodal vision projector (mmproj) is not supported in native in-process mode yet; disable vision or use explicit --engine subprocess --engine-backend reference".into());
            }
            if cfg.lora_paths.as_ref().is_some_and(|v| !v.is_empty()) {
                return Err("runtime LoRA adapters are not supported in native in-process mode yet; use explicit --engine subprocess --engine-backend reference".into());
            }
        }

        // Cleanly stop any previous scheduler worker before reloading.
        self.unload().await;

        {
            let mut st = self.status.write().await;
            st.ready = false;
            st.state = "STARTING".into();
            st.last_error = None;
        }

        let engine = self.ensure_engine()?;
        let caps = engine.capabilities().map_err(|e| e.to_string())?;
        let cfg_owned = cfg.clone();
        let gpu_owned = gpu.clone();
        let repo_owned = repo_root.map(Path::to_path_buf);

        let load_res = tokio::task::spawn_blocking(move || {
            let (model_params, ctx_params, paged_params, sched_cfg, summary, hw_snap) =
                resolve_inprocess_params(
                    &cfg_owned,
                    &gpu_owned,
                    free_ram_mib,
                    repo_owned.as_deref(),
                    &model_path,
                    &caps,
                )?;
            let model = Arc::new(
                engine
                    .load_model(&model_path, &model_params)
                    .map_err(|e| e.to_string())?,
            );
            let model_info = model.info().map_err(|e| e.to_string())?;
            let ctx = if let Some(ref pkv) = paged_params {
                model
                    .create_context_paged(&ctx_params, pkv)
                    .map_err(|e| e.to_string())?
            } else {
                model
                    .create_context(&ctx_params)
                    .map_err(|e| e.to_string())?
            };
            let batch_engine = NativeBatchEngine::new(
                Arc::clone(&model),
                ctx,
                ctx_params.clone(),
                paged_params,
                caps.backend_name.clone(),
            )
            .map_err(|e| e.to_string())?;
            let out_cap = sched_cfg.output_buffer_capacity;
            let worker = start_scheduler_worker(batch_engine, sched_cfg.clone())?;
            let handle = worker.handle();
            let model_id = model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("zwaan-local")
                .to_string();
            Ok::<_, String>((
                LoadedSchedulerState {
                    model,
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
                *self.loaded.write().await = Some(loaded);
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
        let (model, handle, out_cap) = {
            let guard = self.loaded.read().await;
            let Some(ref loaded) = *guard else {
                return Err(RuntimeSubmitError::NotReady(
                    "In-process engine has no loaded model".into(),
                ));
            };
            (
                Arc::clone(&loaded.model),
                loaded.handle.clone(),
                loaded.output_buffer_capacity,
            )
        };

        let parse_special = req.messages.is_some();
        let prompt_text = if let Some(ref msgs) = req.messages {
            match model.apply_chat_template(None, msgs, true) {
                Ok(rendered) => rendered,
                Err(_) => format_fallback_chat(msgs),
            }
        } else {
            req.prompt.clone()
        };

        let tok_model = Arc::clone(&model);
        let tokens = tokio::task::spawn_blocking(move || {
            tok_model.tokenize(&prompt_text, true, parse_special)
        })
        .await
        .map_err(|e| RuntimeSubmitError::EngineInvalid(format!("tokenize join failed: {e}")))?
        .map_err(|e| RuntimeSubmitError::InvalidRequest(format!("tokenize failed: {e}")))?;

        let sampling_ex = SamplingExParams {
            base: req.sampling,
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
                AdmissionError::MemoryBudgetExceeded { .. } => {
                    RuntimeSubmitError::ResourceExhausted(ae.to_string())
                }
                AdmissionError::EngineInvalid(m) => RuntimeSubmitError::EngineInvalid(m),
                other => RuntimeSubmitError::InvalidRequest(other.to_string()),
            },
        })?;

        Ok(ActiveGeneration {
            req_id,
            cancel: RequestCancelHandle {
                handle,
                req_id,
                flag: cancel_flag,
            },
            model,
            rx,
            stop_sequences: req.stop_sequences,
        })
    }

    /// Drive an already-submitted `ActiveGeneration` into decoded UTF-8 `GenerationEvent`s.
    pub async fn stream_generation(
        mut active: ActiveGeneration,
        tx: mpsc::Sender<GenerationEvent>,
    ) {
        let mut filter = StreamTextFilter::new(active.stop_sequences);
        while let Some(ev) = active.rx.recv().await {
            match ev {
                SchedulerEvent::Token { token_id, .. } => {
                    match active.model.token_to_piece_bytes(token_id, false) {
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
                                // Continue briefly to await terminal stat event from scheduler.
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
                                                    context_recreated: s.context_recreated,
                                                }))
                                                .await;
                                            return;
                                        }
                                        SchedulerEvent::Failed { error, .. } => {
                                            let _ = tx.send(GenerationEvent::Error(error)).await;
                                            return;
                                        }
                                        SchedulerEvent::Token { .. } => {}
                                    }
                                }
                                return;
                            }
                        }
                        Err(e) => {
                            active.cancel.cancel();
                            let _ = tx.send(GenerationEvent::Error(e.to_string())).await;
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

fn format_fallback_chat(msgs: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in msgs {
        out.push_str(&m.role);
        out.push_str(": ");
        out.push_str(&m.content);
        out.push('\n');
    }
    out.push_str("assistant: ");
    out
}

type NativeLoadPlan = (
    ModelParams,
    ContextParams,
    Option<PagedKvParams>,
    SchedulerConfig,
    String,
    HardwareExecutionSnapshot,
);

fn resolve_inprocess_params(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    repo_root: Option<&Path>,
    _model_path: &Path,
    caps: &EngineCapabilities,
) -> Result<NativeLoadPlan, String> {
    let (def_threads, def_threads_batch) = default_cpu_threads();
    let explicit_backend = GpuBackendKind::parse_device_mode(&cfg.device_mode);
    let selected_gpu = if explicit_backend == Some(GpuBackendKind::CpuOnly) {
        None
    } else {
        gpu.select_gpu(cfg.gpu_device.as_deref(), explicit_backend)
    };
    let pci_bus_id = selected_gpu
        .map(|g| g.bus_id.clone())
        .filter(|s| !s.is_empty());

    let lp =
        plan_llama_server_launch(cfg, gpu, free_ram_mib, repo_root).map_err(|e| e.to_string())?;
    let eff_ctx = lp
        .effective_memory_config
        .as_ref()
        .map(|e| e.num_ctx)
        .unwrap_or(if cfg.num_ctx == AUTO_NUM_CTX {
            8192
        } else {
            cfg.num_ctx
        });
    let is_native = caps.implementation_name.contains("native");
    let eff_kv = lp
        .effective_memory_config
        .as_ref()
        .map(|e| e.kv_cache_type.clone())
        .unwrap_or_else(|| {
            if is_native {
                cfg.effective_native_kv_cache_type().to_string()
            } else {
                cfg.kv_cache_type.clone()
            }
        });
    let summary = lp.summary;
    let placement = lp.placement;

    let mut mp = ModelParams {
        n_gpu_layers: cfg.n_gpu_layers.unwrap_or(99),
        n_cpu_moe: cfg.n_cpu_moe.map(|v| v as i32).unwrap_or(-1),
        load_mode: match cfg.load_mode.as_deref() {
            Some("none") | Some("repack") => LoadMode::None,
            Some("mmap") => LoadMode::Mmap,
            _ => LoadMode::Auto,
        },
        lazy_mode: match cfg.lazy_mode.as_deref() {
            Some("on") => LazyMode::On,
            Some("off") => LazyMode::Off,
            _ => LazyMode::Auto,
        },
        no_host: cfg.no_host.unwrap_or(false),
        use_mlock: false,
        pci_bus_id: pci_bus_id.clone(),
        tensor_overrides: cfg.tensor_overrides.clone().unwrap_or_default(),
    };

    let is_cpu_backend = caps.backend_name.eq_ignore_ascii_case("cpu");
    let hw_snap = cached_hardware_snapshot(&caps.backend_name, false);

    let default_seqs = if is_native {
        if is_cpu_backend {
            2
        } else {
            4
        }
    } else {
        1
    };
    let n_seq_max = cfg
        .inprocess_max_active_seqs
        .unwrap_or(default_seqs)
        .clamp(1, 64) as u32;
    let n_ctx = eff_ctx.max(512);
    let n_ubatch = cfg.ubatch_size.unwrap_or(512).min(n_ctx);

    let kv_dt = KvDtype::parse_strict(&eff_kv)?;
    let mut cp = ContextParams {
        n_ctx,
        n_batch: cfg.batch_size.unwrap_or(n_ctx.clamp(512, 8192)),
        n_ubatch,
        n_seq_max,
        n_threads: cfg.threads.unwrap_or(def_threads) as i32,
        n_threads_batch: cfg.threads_batch.unwrap_or(def_threads_batch) as i32,
        kv_offload: cfg.kv_offload.resolve_explicit().unwrap_or(true),
        flash_attn: cfg.flash_attn != "off",
        kv_type_k: kv_dt,
        kv_type_v: kv_dt,
        prefill_mode: PrefillMode::Auto,
        p3_buffers: cfg.p3_buffers.explicit().map(u32::from).unwrap_or(0),
        p3_chunk_mib: cfg.p3_chunk_mib.unwrap_or(0),
        vram_margin_bytes: cfg
            .vram_reserve_mib
            .filter(|&m| m > 0.0)
            .map(|m| (m * 1_048_576.0) as u64)
            .unwrap_or(0),
        ram_reserve_bytes: cfg
            .ram_reserve
            .map(|g| u64::from(g) * 1_073_741_824)
            .unwrap_or(0),
        auto_policy: true,
        adaptive_mtp: cfg.adaptive_mtp,
        pci_bus_id,
        ..ContextParams::default()
    };

    if let Some(pl) = placement {
        mp.n_gpu_layers = pl.n_gpu_layers;
        if let Some(ncm) = pl.n_cpu_moe {
            mp.n_cpu_moe = ncm as i32;
        }
        mp.no_host = pl.no_host;
        mp.load_mode = match pl.load_mode.as_deref() {
            Some("none") => LoadMode::None,
            Some("mmap") => LoadMode::Mmap,
            _ => LoadMode::Auto,
        };
        if !pl.tensor_overrides.is_empty() && mp.tensor_overrides.is_empty() {
            mp.tensor_overrides = pl.tensor_overrides;
        }
        cp.kv_offload = pl.kv_offload;
        cp.prefill_mode =
            if pl.p3_enabled && (caps.capability_flags & ZWAAN_CAP_P3_LAYER_MAJOR) != 0 {
                PrefillMode::LayerMajorP3
            } else if pl.mode == PlacementMode::HeteroMoe && !pl.p3_enabled {
                PrefillMode::BatchMajor
            } else {
                PrefillMode::Auto
            };
        if cp.p3_buffers == 0 {
            cp.p3_buffers = u32::from(pl.p3_buffers);
        }
    }

    if is_cpu_backend {
        mp.n_gpu_layers = 0;
        mp.pci_bus_id = None;
        cp.kv_offload = false;
        cp.pci_bus_id = None;
        cp.p3_buffers = 0;
        cp.prefill_mode = PrefillMode::Auto;
    }

    let paged_params = if cfg.inprocess_paged_kv && is_native {
        let bs = cfg.inprocess_paged_block_size.unwrap_or(16).max(1);
        let cap_aligned = if !is_cpu_backend && cp.kv_offload && cp.flash_attn {
            n_ctx.div_ceil(256) * 256
        } else {
            n_ctx
        };
        let total_blks = cap_aligned.div_ceil(bs);
        let mut pkv = PagedKvParams::with_block_size(bs);
        pkv.gpu_blocks = if !is_cpu_backend && cp.kv_offload {
            total_blks
        } else {
            0
        };
        pkv.host_blocks = if !is_cpu_backend && cp.kv_offload {
            8.min(total_blks)
        } else {
            total_blks
        };
        Some(pkv)
    } else {
        None
    };

    let mut sched_cfg =
        conservative_defaults_for(&caps.backend_name, n_ubatch as usize, n_seq_max as usize);
    sched_cfg.max_active_seqs = n_seq_max as usize;
    if let Some(mb) = cfg.inprocess_max_batch_tokens {
        sched_cfg.max_batch_tokens = mb.min(n_ubatch as usize).max(1);
    }
    if let Some(pc) = cfg.inprocess_prefill_chunk_size {
        sched_cfg.prefill_chunk_size = pc.min(sched_cfg.max_batch_tokens).max(1);
    }
    if let Some(mx) = cfg.inprocess_mixed_batch {
        sched_cfg.enable_mixed_batch = mx;
    }
    sched_cfg.max_queue_depth = cfg.max_queue_depth.clamp(1, 256);
    sched_cfg.paged_kv = paged_params.is_some();
    sched_cfg.paged_block_size = paged_params.as_ref().map(|p| p.block_size).unwrap_or(16);

    Ok((mp, cp, paged_params, sched_cfg, summary, hw_snap))
}
