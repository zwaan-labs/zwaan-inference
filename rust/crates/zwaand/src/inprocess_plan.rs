//! Native placement resolution, fail-closed feature/admission validation, and chat-prompt /
//! tokenization helpers shared by `inprocess` and parity tests.

use std::path::Path;

use serde_json::Value;
use zwaan_core::config::ZwaanConfig;
use zwaan_core::engine::ffi::ZWAAN_CAP_P3_LAYER_MAJOR;
use zwaan_core::engine::{
    ChatMessage, ContextParams, EngineCapabilities, EngineImplementation, KvDtype, LazyMode,
    LoadMode, ModelParams, NativeModel, PagedKvParams, PrefillMode,
};
use zwaan_core::planner::{default_cpu_threads, plan_native_placement, PlacementMode};
use zwaan_core::scheduler::{
    cached_hardware_snapshot, conservative_defaults_for, HardwareExecutionSnapshot, SchedulerConfig,
};
use zwaan_core::telemetry::GpuTelemetry;

pub(crate) type NativeLoadPlan = (
    ModelParams,
    ContextParams,
    Option<PagedKvParams>,
    SchedulerConfig,
    String,
    HardwareExecutionSnapshot,
);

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

/// Run canonical `plan_native_placement` admission preflight without unloading any running model
/// or requiring a live `NativeEngine` handle. Rejects `UnknownUpstreamFit` on native mode.
pub(crate) fn preflight_inprocess_placement(
    implementation: EngineImplementation,
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    model_path: &Path,
) -> Result<String, String> {
    validate_inprocess_features(implementation, cfg)?;
    let is_native = implementation == EngineImplementation::Native;
    validate_paged_kv_model_compat(cfg, is_native, model_path)?;
    let np =
        plan_native_placement(cfg, gpu, free_ram_mib, model_path).map_err(|e| e.to_string())?;
    if implementation == EngineImplementation::Native
        && (np.placement.use_upstream_fit || np.placement.mode == PlacementMode::UnknownUpstreamFit)
    {
        return Err(format!(
            "Native placement admission rejected unsupported plan (mode={}): native in-process serving cannot delegate to upstream --fit",
            np.placement.mode.as_str()
        ));
    }
    Ok(np.summary)
}

pub(crate) fn resolve_inprocess_params(
    cfg: &ZwaanConfig,
    gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    _repo_root: Option<&Path>,
    model_path: &Path,
    caps: &EngineCapabilities,
) -> Result<NativeLoadPlan, String> {
    let (def_threads, def_threads_batch) = default_cpu_threads();
    let is_native = caps.implementation_name.contains("native");
    validate_paged_kv_model_compat(cfg, is_native, model_path)?;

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
    let pci_bus_id = np.selected_gpu_bus_id;
    let eff_ctx = np.effective_num_ctx;
    let eff_kv = if is_native || np.effective_memory_config.is_some() {
        np.effective_kv_cache_type
    } else {
        cfg.kv_cache_type.clone()
    };
    let summary = np.summary;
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
