//! Native placement resolution, fail-closed feature/admission validation, and chat-prompt /
//! tokenization helpers shared by `inprocess` and parity tests.

use std::path::Path;

use serde_json::Value;
use zwaan_core::adaptive_control::{
    ClosedLoopController, ControllerConfig, ExplicitControlBounds, RuntimeControlExtras,
    RuntimeControlObservation,
};
use zwaan_core::config::{ZwaanConfig, AUTO_NUM_CTX};
use zwaan_core::engine::ffi::ZWAAN_CAP_P3_LAYER_MAJOR;
use zwaan_core::engine::{
    ChatMessage, ContextParams, DeviceInfo, DeviceKind, EngineCapabilities, EngineImplementation,
    KvDtype, LazyMode, LoadMode, ModelParams, NativeModel, PagedKvParams, PrefillMode,
};
use zwaan_core::hw_discovery::providers::normalize_pci_bus_id;
use zwaan_core::planner::{
    default_cpu_threads, plan_native_placement, reconcile_native_placement_after_init,
    NativeExecutionPlan, NativeRuntimeCaps, PlacementMode,
};
use zwaan_core::policy::config_policy::resolve_internal_policy_from_process_env;
use zwaan_core::policy::internal_abi::ZwaanInternalPolicyV1;
use zwaan_core::safety_floor::{MemorySafetyFloorConfig, SafetyFloorTracker};
use zwaan_core::scheduler::{
    cached_hardware_snapshot, conservative_defaults_for, HardwareExecutionSnapshot,
    SafetyFloorHeadroom, SchedulerConfig, SchedulerSnapshot,
};
use zwaan_core::telemetry::{GpuTelemetry, HostTelemetry};

pub(crate) struct ClosedLoopBridge {
    controller: ClosedLoopController,
    start_instant: std::time::Instant,
    vram_reserve_bytes: Option<u64>,
    prev_swap_used_bytes: Option<u64>,
    prev_major_page_faults: Option<u64>,
}

impl ClosedLoopBridge {
    pub(crate) fn new(
        cfg: ControllerConfig,
        vram_reserve_bytes: Option<u64>,
    ) -> Result<Self, String> {
        Ok(Self {
            controller: ClosedLoopController::new(cfg)?,
            start_instant: std::time::Instant::now(),
            vram_reserve_bytes,
            prev_swap_used_bytes: None,
            prev_major_page_faults: None,
        })
    }

    pub(crate) fn observe_and_publish(
        &mut self,
        host: &HostTelemetry,
        sched_snap: Option<&SchedulerSnapshot>,
        target: &SafetyFloorHeadroom,
    ) {
        let is_linux = std::env::consts::OS.eq_ignore_ascii_case("linux");
        let cur_swap_used = if is_linux {
            host.ram.as_ref().and_then(|r| {
                (r.swap_total_mib > 0.0).then(|| {
                    ((r.swap_total_mib - r.swap_free_mib.min(r.swap_total_mib)) * 1_048_576.0)
                        .round() as u64
                })
            })
        } else {
            None
        };
        let cur_majflt = host.ram.as_ref().and_then(|r| r.major_page_faults);
        let extras = RuntimeControlExtras {
            linux_swap_delta_bytes: cur_swap_used
                .zip(self.prev_swap_used_bytes)
                .map(|(cur, prev)| cur.saturating_sub(prev)),
            major_page_faults_delta: cur_majflt
                .zip(self.prev_major_page_faults)
                .map(|(cur, prev)| cur.saturating_sub(prev)),
            ..RuntimeControlExtras::default()
        };
        self.prev_swap_used_bytes = cur_swap_used;
        self.prev_major_page_faults = cur_majflt;

        let report = SafetyFloorTracker::new(
            std::env::consts::OS,
            host.ram.as_ref(),
            &host.gpu,
            MemorySafetyFloorConfig {
                vram_reserve_bytes: self.vram_reserve_bytes,
                ..MemorySafetyFloorConfig::default()
            },
        )
        .finalize();
        let ts_ms = self.start_instant.elapsed().as_millis() as u64;
        let obs = RuntimeControlObservation::from_sources(
            ts_ms,
            &report,
            host,
            sched_snap,
            Some(&extras),
        );
        let action = self.controller.observe(&obs);
        self.controller.publish_headroom(target, &action);
    }
}

pub(crate) struct ResolvedInProcessPlan {
    pub model_params: ModelParams,
    pub ctx_params: ContextParams,
    pub paged_params: Option<PagedKvParams>,
    pub sched_cfg: SchedulerConfig,
    pub summary: String,
    pub hw_snap: HardwareExecutionSnapshot,
    pub vram_reserve_bytes: Option<u64>,
    pub weight_split_bytes: Option<(u64, u64)>,
    pub internal_policy: ZwaanInternalPolicyV1,
}

/// Minimal tokenizer/chat-template adapter so unit/integration tests can exercise the full
/// `InProcessRuntime` HTTP/SSE/scheduler lifecycle without needing a live GGUF/GPU fixture.
pub trait TextCodec: Send + Sync {
    fn tokenize(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<i32>, String>;
    fn token_to_piece_bytes(&self, token: i32, special: bool) -> Result<Vec<u8>, String>;
    fn apply_chat_template(
        &self,
        tmpl_override: Option<&str>,
        messages: &[ChatMessage],
        add_assistant: bool,
    ) -> Result<String, String>;
}

impl TextCodec for NativeModel {
    fn tokenize(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<i32>, String> {
        NativeModel::tokenize(self, text, add_special, parse_special).map_err(|e| e.to_string())
    }

    fn token_to_piece_bytes(&self, token: i32, special: bool) -> Result<Vec<u8>, String> {
        NativeModel::token_to_piece_bytes(self, token, special).map_err(|e| e.to_string())
    }

    fn apply_chat_template(
        &self,
        tmpl_override: Option<&str>,
        messages: &[ChatMessage],
        add_assistant: bool,
    ) -> Result<String, String> {
        NativeModel::apply_chat_template(self, tmpl_override, messages, add_assistant)
            .map_err(|e| e.to_string())
    }
}

pub fn extract_chat_messages(raw: &[Value]) -> Vec<ChatMessage> {
    raw.iter()
        .map(|m| {
            let role = m
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let content = match m.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            ChatMessage { role, content }
        })
        .collect()
}

pub fn format_fallback_chat(msgs: &[ChatMessage]) -> String {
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

/// Render chat messages using the model's native chat template.
/// Fails closed if the model declares `has_chat_template == true` and rendering fails
/// (never silently corrupting the prompt format).
pub fn render_chat_prompt(
    codec: &dyn TextCodec,
    has_chat_template: bool,
    msgs: &[ChatMessage],
    add_assistant: bool,
) -> Result<(String, bool), String> {
    match codec.apply_chat_template(None, msgs, add_assistant) {
        Ok(rendered) => Ok((rendered, false)),
        Err(e) if has_chat_template => Err(format!(
            "chat template rendering failed for model declaring has_chat_template=true: {e}"
        )),
        Err(e) => {
            tracing::warn!(error = %e, "model lacks chat template; using deterministic fallback chat formatter");
            Ok((format_fallback_chat(msgs), true))
        }
    }
}

/// Guard opt-in `inprocess_paged_kv` against architectures whose Z7.2 paged KV contract
/// is not yet implemented behind the native C ABI (SWA ring, hybrid/recurrent, routed MoE).
pub(crate) fn validate_paged_kv_model_compat(
    cfg: &ZwaanConfig,
    is_native: bool,
    model_path: &Path,
) -> Result<(), String> {
    if !cfg.inprocess_paged_kv || !is_native || !model_path.is_file() {
        return Ok(());
    }
    let layout = zwaan_core::gguf::inspect_gguf_layout(model_path, false).map_err(|e| {
        format!(
            "inprocess_paged_kv=true requires readable GGUF metadata to verify architecture compatibility ({e}); fix the GGUF file or disable inprocess_paged_kv"
        )
    })?;
    let caps = &layout.capabilities;
    if caps.has_recurrent() {
        return Err(format!(
            "inprocess_paged_kv=true is unsupported for hybrid/recurrent architecture '{}' in native mode until Z7.2 joint paged checkpointing lands; disable inprocess_paged_kv",
            layout.architecture
        ));
    }
    if caps.attention.swa_layers > 0 {
        return Err(format!(
            "inprocess_paged_kv=true is unsupported for sliding-window attention architecture '{}' ({} SWA layers) in native mode until Z7.2 paged SWA ring lands; disable inprocess_paged_kv",
            layout.architecture, caps.attention.swa_layers
        ));
    }
    if caps.has_routed_moe() {
        return Err(format!(
            "inprocess_paged_kv=true is unsupported for routed MoE architecture '{}' in native mode until G4 MoE ABI routing lands; disable inprocess_paged_kv",
            layout.architecture
        ));
    }
    Ok(())
}

/// Fail closed on features not implemented in native in-process mode (zero silent omission).
pub(crate) fn validate_inprocess_features(
    implementation: EngineImplementation,
    cfg: &ZwaanConfig,
) -> Result<(), String> {
    if implementation == EngineImplementation::Native {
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
    Ok(())
}

pub(crate) fn should_compute_pre_init_plan(cfg: &ZwaanConfig, pre_gpu: &GpuTelemetry) -> bool {
    cfg.device_mode.eq_ignore_ascii_case("cpu")
        || (!pre_gpu.all_suspended && !pre_gpu.gpus.iter().any(|g| g.runtime_status == "suspended"))
}

/// Never overestimate post-CUDA-init VRAM if `engine_devices` reports lower live free memory.
pub(crate) fn clamp_post_init_gpu_free_vram(gpu: &mut GpuTelemetry, engine_devices: &[DeviceInfo]) {
    for dev in engine_devices {
        if dev.device_kind == DeviceKind::Cpu || dev.free_vram_bytes == 0 {
            continue;
        }
        let dev_free_mib = (dev.free_vram_bytes as f64 / 1_048_576.0 * 10.0).round() / 10.0;
        let norm_dev_bus = normalize_pci_bus_id(&dev.pci_bus_id);
        let matched_idx = (!norm_dev_bus.is_empty() && norm_dev_bus != "unknown")
            .then(|| {
                gpu.gpus
                    .iter()
                    .position(|g| normalize_pci_bus_id(&g.bus_id) == norm_dev_bus)
            })
            .flatten();
        if let Some(idx) = matched_idx {
            if dev_free_mib < gpu.gpus[idx].free_mib {
                gpu.gpus[idx].free_mib = dev_free_mib;
            }
            if idx == 0 && dev_free_mib < gpu.free_mib {
                gpu.free_mib = dev_free_mib;
            }
        } else if gpu.gpus.len() == 1 {
            if dev_free_mib < gpu.gpus[0].free_mib {
                gpu.gpus[0].free_mib = dev_free_mib;
            }
            if dev_free_mib < gpu.free_mib {
                gpu.free_mib = dev_free_mib;
            }
        }
    }
}

/// Run canonical `plan_native_placement` admission preflight without unloading any running model
/// or requiring a live `NativeEngine` handle. Rejects `UnknownUpstreamFit` on native mode.
pub(crate) fn preflight_inprocess_plan(
    implementation: EngineImplementation,
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    model_path: &Path,
) -> Result<Option<NativeExecutionPlan>, String> {
    validate_inprocess_features(implementation, cfg)?;
    let is_native = implementation == EngineImplementation::Native;
    validate_paged_kv_model_compat(cfg, is_native, model_path)?;
    if is_native && !should_compute_pre_init_plan(cfg, gpu) {
        return Ok(None);
    }
    let np =
        plan_native_placement(cfg, gpu, free_ram_mib, model_path).map_err(|e| e.to_string())?;
    if is_native
        && (np.placement.use_upstream_fit || np.placement.mode == PlacementMode::UnknownUpstreamFit)
    {
        return Err(format!(
            "Native placement admission rejected unsupported plan (mode={}): native in-process serving cannot delegate to upstream --fit",
            np.placement.mode.as_str()
        ));
    }
    Ok(Some(np))
}

pub(crate) fn build_controller_config(
    cfg: &ZwaanConfig,
    sched_cfg: &SchedulerConfig,
    n_ubatch: u32,
) -> ControllerConfig {
    let base_n_ubatch = (n_ubatch as usize).clamp(1, 8192);
    let base_max_batch_tokens = sched_cfg.max_batch_tokens.clamp(1, base_n_ubatch);
    let base_prefill_chunk_size = sched_cfg.prefill_chunk_size.clamp(1, base_max_batch_tokens);
    let base_max_active_seqs = sched_cfg.max_active_seqs.clamp(1, 64);
    ControllerConfig {
        base_max_active_seqs,
        base_prefill_chunk_size,
        base_max_batch_tokens,
        base_n_ubatch,
        base_enable_mixed_batch: sched_cfg.enable_mixed_batch,
        explicit_bounds: ExplicitControlBounds {
            num_ctx: (cfg.num_ctx != AUTO_NUM_CTX).then_some(cfg.num_ctx as usize),
            n_gpu_layers: cfg.n_gpu_layers,
            kv_cache_type_explicit: cfg.kv_cache_type_explicit,
            threads: cfg.threads,
            vram_reserve_bytes: cfg
                .vram_reserve_mib
                .filter(|m| m.is_finite() && *m >= 0.0)
                .map(|m| (m * 1_048_576.0).round() as u64),
            ram_reserve_bytes: cfg.ram_reserve.map(|g| u64::from(g) * 1_073_741_824),
            max_active_seqs: cfg.inprocess_max_active_seqs,
            prefill_chunk_size: cfg.inprocess_prefill_chunk_size,
            max_batch_tokens: cfg.inprocess_max_batch_tokens,
            n_ubatch: cfg.ubatch_size.map(|v| v as usize),
            ..ExplicitControlBounds::default()
        },
        ..ControllerConfig::default()
    }
}

pub(crate) fn resolve_inprocess_params(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    _repo_root: Option<&Path>,
    model_path: &Path,
    caps: &EngineCapabilities,
    pre_init_plan: Option<&NativeExecutionPlan>,
) -> Result<ResolvedInProcessPlan, String> {
    let (def_threads, def_threads_batch) = default_cpu_threads();
    let is_native = caps.implementation_name.contains("native");
    validate_paged_kv_model_compat(cfg, is_native, model_path)?;

    let np = if is_native {
        reconcile_native_placement_after_init(
            cfg,
            pre_init_plan,
            gpu,
            free_ram_mib,
            model_path,
            NativeRuntimeCaps::g3_dense_native(),
        )
        .map_err(|e| e.to_string())?
    } else {
        plan_native_placement(cfg, gpu, free_ram_mib, model_path).map_err(|e| e.to_string())?
    };
    if is_native
        && (np.placement.use_upstream_fit || np.placement.mode == PlacementMode::UnknownUpstreamFit)
    {
        return Err(format!(
            "Native placement admission rejected unsupported plan (mode={}): native in-process serving cannot delegate to upstream --fit",
            np.placement.mode.as_str()
        ));
    }
    let pci_bus_id = np.selected_gpu_bus_id;
    let eff_ctx = np.effective_num_ctx;
    let eff_kv = if is_native || np.effective_memory_config.is_some() {
        np.effective_kv_cache_type
    } else {
        cfg.kv_cache_type.clone()
    };
    let mut summary = np.summary;
    if let Some(ref rec) = np.vram_reconciliation {
        if let Some(delta_b) = rec.headroom_delta_bytes {
            summary.push_str(&format!(
                " | cuda_init_delta={:+.1} MiB ({})",
                delta_b as f64 / 1_048_576.0,
                rec.reason
            ));
        }
    }
    let placement = Some(np.placement);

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
            .map(|m| (m * 1_048_576.0).round() as u64)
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

    let mut planned_vram_reserve_bytes = cfg
        .vram_reserve_mib
        .filter(|m| m.is_finite() && *m > 0.0)
        .map(|m| (m * 1_048_576.0).round() as u64);

    let mut weight_split_bytes: Option<(u64, u64)> = None;
    if let Some(pl) = placement {
        let gpu_w = pl.resource_budget.gpu_weights_bytes;
        let host_w = if pl.host_weights_mib.is_finite() && pl.host_weights_mib > 0.0 {
            (pl.host_weights_mib * 1_048_576.0).round() as u64
        } else {
            0
        };
        if gpu_w > 0 || host_w > 0 {
            weight_split_bytes = Some((gpu_w, host_w));
        }
        mp.n_gpu_layers = pl.n_gpu_layers;
        if let Some(explicit) = cfg.n_cpu_moe {
            mp.n_cpu_moe = explicit as i32;
        } else if pl.mode == PlacementMode::FullGpu
            && pl.n_cpu_moe == Some(0)
            && pl.tensor_overrides.is_empty()
        {
            // All MoE layers fit resident on GPU; keep C ABI n_cpu_moe=-1 so G3 dense guard accepts it.
            mp.n_cpu_moe = -1;
        } else if let Some(ncm) = pl.n_cpu_moe {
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
        if pl.mode != PlacementMode::CpuOnly
            && pl.vram_reserve_mib.is_finite()
            && pl.vram_reserve_mib > 0.0
        {
            planned_vram_reserve_bytes = Some((pl.vram_reserve_mib * 1_048_576.0).round() as u64);
        }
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
        planned_vram_reserve_bytes = None;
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

    let mut internal_policy = resolve_internal_policy_from_process_env();
    internal_policy.rust_admission_evaluated = 1;
    internal_policy.rust_p3_plan_kind = match cp.prefill_mode {
        PrefillMode::LayerMajorP3 => {
            if cp.p3_buffers == 1 {
                1
            } else {
                2
            }
        }
        PrefillMode::BatchMajor | PrefillMode::Auto => 0,
    };

    Ok(ResolvedInProcessPlan {
        model_params: mp,
        ctx_params: cp,
        paged_params,
        sched_cfg,
        summary,
        hw_snap,
        vram_reserve_bytes: planned_vram_reserve_bytes,
        weight_split_bytes,
        internal_policy,
    })
}

#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::io::Write;

    use tempfile::TempDir;
    use zwaan_core::hw_discovery::GpuBackendKind;
    use zwaan_core::scheduler::PressureBand;
    use zwaan_core::telemetry::{HostTelemetry, RamMetrics};

    use super::*;
    use crate::inprocess::InProcessRuntime;

    fn write_test_gguf(
        path: &Path,
        arch: &str,
        layers: u32,
        extra_u32: &[(&str, u32)],
        min_bytes: u64,
    ) {
        let mut buf = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&((4 + extra_u32.len()) as u64).to_le_bytes());
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, arch);
        for (k, v) in [
            (format!("{arch}.block_count"), layers),
            (format!("{arch}.embedding_length"), 2048u32),
            (format!("{arch}.attention.head_count_kv"), 4u32),
        ]
        .into_iter()
        .chain(extra_u32.iter().map(|(k, v)| ((*k).to_string(), *v)))
        {
            push_str(&mut buf, &k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        push_str(&mut buf, "blk.0.ffn_gate.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2048u64.to_le_bytes());
        buf.extend_from_slice(&2048u64.to_le_bytes());
        buf.extend_from_slice(&12u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .unwrap();
        f.write_all(&buf).unwrap();
        if min_bytes > buf.len() as u64 {
            f.set_len(min_bytes).unwrap();
        }
    }

    fn native_cuda_caps() -> EngineCapabilities {
        EngineCapabilities {
            capability_flags: 0,
            implementation_name: "zwaan_native_engine".into(),
            backend_name: "cuda".into(),
        }
    }

    #[test]
    fn reconcile_reports_cuda_init_delta_and_full_gpu_moe_uses_minus_one() {
        let tmp = TempDir::new().unwrap();
        let moe_path = tmp.path().join("olmoe.gguf");
        write_test_gguf(
            &moe_path,
            "olmoe",
            16,
            &[("olmoe.expert_count", 64), ("olmoe.expert_used_count", 8)],
            256 * 1_048_576,
        );
        let cfg = ZwaanConfig {
            device_mode: "gpu".into(),
            num_ctx: 2048,
            kv_cache_type: "f16".into(),
            kv_cache_type_explicit: true,
            ..Default::default()
        };
        let pre_gpu = GpuTelemetry::simulated(8192.0, GpuBackendKind::Cuda, false);
        let post_gpu = GpuTelemetry::simulated(8192.0 - 87.9, GpuBackendKind::Cuda, false);
        let pre = preflight_inprocess_plan(
            EngineImplementation::Native,
            &cfg,
            &pre_gpu,
            Some(32_768.0),
            &moe_path,
        )
        .unwrap();
        let resolved = resolve_inprocess_params(
            &cfg,
            &post_gpu,
            Some(32_768.0),
            None,
            &moe_path,
            &native_cuda_caps(),
            pre.as_ref(),
        )
        .unwrap();
        assert_eq!(resolved.model_params.n_cpu_moe, -1);
        assert!(
            resolved.summary.contains("-87.9 MiB"),
            "summary={}",
            resolved.summary
        );

        // Explicit vram_reserve_mib + n_gpu_layers invalidated by post-CUDA-init VRAM drop fails closed.
        let strict_cfg = ZwaanConfig {
            vram_reserve_mib: Some(4096.0),
            n_gpu_layers: Some(16),
            ..cfg
        };
        let strict_pre = preflight_inprocess_plan(
            EngineImplementation::Native,
            &strict_cfg,
            &pre_gpu,
            Some(32_768.0),
            &moe_path,
        )
        .unwrap();
        let tightened_post = GpuTelemetry::simulated(3500.0, GpuBackendKind::Cuda, false);
        let err = resolve_inprocess_params(
            &strict_cfg,
            &tightened_post,
            Some(32_768.0),
            None,
            &moe_path,
            &native_cuda_caps(),
            strict_pre.as_ref(),
        )
        .err()
        .expect("explicit reserve drop must fail closed");
        assert!(
            err.contains("Post-CUDA-init")
                || err.contains("VRAM")
                || err.contains("reserve")
                || err.contains("memory"),
            "err={err}"
        );
    }

    #[test]
    fn closed_loop_bridge_publishes_critical_on_host_floor_breach_and_stays_uma_safe() {
        let rt = InProcessRuntime::new();
        let cfg = ZwaanConfig::default();
        let sched_cfg = SchedulerConfig::default();
        rt.init_closed_loop(build_controller_config(&cfg, &sched_cfg, 512), None)
            .unwrap();

        let uma_host = HostTelemetry {
            gpu: GpuTelemetry::simulated(8192.0, GpuBackendKind::Metal, true),
            ram: Some(RamMetrics {
                total_mib: 16_384.0,
                available_mib: 256.0,
                ..Default::default()
            }),
            cpu: zwaan_core::telemetry::detect_cpu_features(),
        };
        rt.observe_telemetry(&uma_host);
        let snap = rt.safety_floor_headroom().snapshot();
        assert_eq!(snap.pressure_band, PressureBand::Critical);
        assert!(!snap.allows_admission());
        assert!(snap.is_unified_memory);
        assert_eq!(snap.vram_headroom_bytes, None);
    }

    #[test]
    fn direct_zwaand_defaults_legacy_kv_to_f16_and_enforces_reserves() {
        let tmp = TempDir::new().unwrap();
        let dense_path = tmp.path().join("dense.gguf");
        write_test_gguf(&dense_path, "qwen2", 8, &[], 64 * 1_048_576);
        let cpu_caps = EngineCapabilities {
            capability_flags: 0,
            implementation_name: "zwaan_native_engine".into(),
            backend_name: "cpu".into(),
        };
        let cfg_default = ZwaanConfig {
            device_mode: "cpu".into(),
            num_ctx: 2048,
            ..Default::default()
        };
        let resolved_def = resolve_inprocess_params(
            &cfg_default,
            &GpuTelemetry::cpu_only(),
            Some(16_384.0),
            None,
            &dense_path,
            &cpu_caps,
            None,
        )
        .unwrap();
        assert_eq!(resolved_def.ctx_params.kv_type_k, KvDtype::F16);
        assert_eq!(resolved_def.ctx_params.kv_type_v, KvDtype::F16);

        let cfg_explicit_q4 = ZwaanConfig {
            kv_cache_type: "q4_0".into(),
            kv_cache_type_explicit: true,
            ..cfg_default.clone()
        };
        let resolved_q4 = resolve_inprocess_params(
            &cfg_explicit_q4,
            &GpuTelemetry::cpu_only(),
            Some(16_384.0),
            None,
            &dense_path,
            &cpu_caps,
            None,
        )
        .unwrap();
        assert_eq!(resolved_q4.ctx_params.kv_type_k, KvDtype::Q4_0);
        assert_eq!(resolved_q4.ctx_params.kv_type_v, KvDtype::Q4_0);

        let cfg_bad_ram = ZwaanConfig {
            ram_reserve: Some(99_999),
            ..cfg_default
        };
        let err_ram = preflight_inprocess_plan(
            EngineImplementation::Native,
            &cfg_bad_ram,
            &GpuTelemetry::cpu_only(),
            Some(16_384.0),
            &dense_path,
        )
        .expect_err("impossible ram_reserve must fail closed");
        assert!(err_ram.contains("Host RAM reserve guard"), "err={err_ram}");

        let cfg_bad_vram = ZwaanConfig {
            device_mode: "cuda".into(),
            num_ctx: 2048,
            vram_reserve_mib: Some(999_999.0),
            ..Default::default()
        };
        let gpu = GpuTelemetry::simulated(4_096.0, GpuBackendKind::Cuda, false);
        let err_vram = preflight_inprocess_plan(
            EngineImplementation::Native,
            &cfg_bad_vram,
            &gpu,
            Some(16_384.0),
            &dense_path,
        )
        .expect_err("explicit cuda + huge vram_reserve_mib must fail closed");
        assert!(err_vram.contains("VRAM reserve conflict"), "err={err_vram}");
    }
}
