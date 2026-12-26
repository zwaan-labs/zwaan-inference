//! Direct in-process `zwaan bench --share` runner over `NativeEngine` (zero `llama-server`).
//! Never falls back silently to subprocess or reference execution.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{json, Map, Value};
use zwaan_core::config::{ZwaanConfig, AUTO_NUM_CTX, DEFAULT_NUM_CTX};
use zwaan_core::engine::{
    ChatMessage, ContextParams, DeviceInfo, DeviceKind, EngineParams, KvDtype, LazyMode, LoadMode,
    ModelParams, NativeEngine, SamplingParams,
};
use zwaan_core::hw_discovery::providers::normalize_pci_bus_id;
use zwaan_core::planner::{
    plan_native_placement, reconcile_native_placement_after_init, NativeExecutionPlan,
    NativeRuntimeCaps,
};
use zwaan_core::safety_floor::{MemorySafetyFloorConfig, SafetyFloorTracker};
use zwaan_core::telemetry::{collect_host_telemetry, GpuTelemetry};

use super::sanitize::round1;
use super::ShareBenchOptions;
use crate::bench::{build_synthetic_prompt_calibrated, gpu_temp_now, summarize_stats};
use crate::tuner::read_swap_used_mib;

pub struct NativeShareOutput {
    pub allocated_ctx: u32,
    pub kv_dtype: String,
    pub native_plan: NativeExecutionPlan,
    pub native_meta: Value,
    pub benchmark_val: Value,
    pub safety_floor_md: Option<String>,
}

fn sha256_via_tool(bytes: Option<&[u8]>, file_path: Option<&Path>) -> String {
    let candidates: &[(&str, &[&str])] = &[("sha256sum", &[]), ("shasum", &["-a", "256"])];
    for (bin, base_args) in candidates {
        let mut cmd = Command::new(bin);
        cmd.args(*base_args);
        if let Some(p) = file_path {
            cmd.arg(p);
        } else {
            cmd.stdin(Stdio::piped());
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::null());
        let Ok(mut child) = cmd.spawn() else {
            continue;
        };
        if let Some(data) = bytes {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(data);
            }
        }
        if let Ok(out) = child.wait_with_output() {
            if out.status.success() {
                if let Ok(s) = String::from_utf8(out.stdout) {
                    if let Some(hex) = s.split_whitespace().next() {
                        if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                            return hex.to_ascii_lowercase();
                        }
                    }
                }
            }
        }
    }
    "unavailable".into()
}

pub fn validate_native_share_request(
    effective_workload: &str,
    ks_explicit: Option<&[u32]>,
) -> Result<(), String> {
    if effective_workload == "embeddings" {
        return Err(
            "Native in-process mode does not support embeddings benchmarks yet; use --mode chat or configure engine_mode=subprocess with the reference backend.".into(),
        );
    }
    if ks_explicit.is_some() {
        return Err(
            "Native in-process mode does not support runtime --ks overrides (C ABI v1 runs the model's default expert count); omit --ks or use engine_mode=subprocess.".into(),
        );
    }
    Ok(())
}

fn fnv1a_tokens(tokens: &[i32]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &tok in tokens {
        for b in tok.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

struct NativeCallMetrics {
    decode_tok_s: f64,
    prompt_tok_s: f64,
    ttft_ms: f64,
    wall_ms: f64,
    prompt_n: u64,
    predicted_n: u64,
    output_hash: String,
}

fn run_single_native_call(
    model: &zwaan_core::engine::NativeModel,
    ctx: &mut zwaan_core::engine::NativeContext,
    user_prompt: &str,
    gen_tokens: u32,
) -> Result<NativeCallMetrics, String> {
    let msgs = [ChatMessage {
        role: "user".into(),
        content: user_prompt.to_string(),
    }];
    let rendered = model
        .apply_chat_template(None, &msgs, true)
        .unwrap_or_else(|_| format!("user: {user_prompt}\nassistant: "));
    let prompt_toks = model
        .tokenize(&rendered, true, true)
        .map_err(|e| format!("tokenize failed: {e}"))?;
    if prompt_toks.is_empty() {
        return Err("tokenized prompt is empty".into());
    }

    ctx.reset()
        .map_err(|e| format!("context reset failed: {e}"))?;
    let t_start = Instant::now();
    ctx.eval_prefill(0, &prompt_toks, 0, true)
        .map_err(|e| format!("prefill failed: {e}"))?;
    let prefill_s = t_start.elapsed().as_secs_f64();

    let sp = SamplingParams {
        temperature: 0.0,
        seed: 42,
        ..SamplingParams::default()
    };
    let mut generated = Vec::with_capacity(gen_tokens as usize);
    let mut ttft_ms = prefill_s * 1000.0;
    let mut decode_start: Option<Instant> = None;
    let mut pos = prompt_toks.len() as i32;

    for step in 0..gen_tokens {
        let tok = ctx
            .sample_next(-1, &sp, &generated)
            .map_err(|e| format!("sample failed: {e}"))?;
        if step == 0 {
            ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            decode_start = Some(Instant::now());
        }
        if model.is_eog(tok) {
            break;
        }
        generated.push(tok);
        if step + 1 < gen_tokens {
            ctx.eval_decode(0, tok, pos, true)
                .map_err(|e| format!("decode failed: {e}"))?;
            pos += 1;
        }
    }

    let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let prompt_n = prompt_toks.len() as u64;
    let predicted_n = generated.len() as u64;
    let prompt_tok_s = if prefill_s > 0.0 {
        prompt_n as f64 / prefill_s
    } else {
        0.0
    };
    let decode_s = decode_start
        .map(|t| t.elapsed().as_secs_f64())
        .unwrap_or(0.0);
    let decode_tok_s = if decode_s > 0.0 && predicted_n > 1 {
        (predicted_n - 1) as f64 / decode_s
    } else {
        0.0
    };
    Ok(NativeCallMetrics {
        decode_tok_s,
        prompt_tok_s,
        ttft_ms,
        wall_ms,
        prompt_n,
        predicted_n,
        output_hash: fnv1a_tokens(&generated),
    })
}

pub(crate) fn planned_vram_reserve_bytes(engine_has_gpu: bool, reserve_mib: f64) -> Option<u64> {
    (engine_has_gpu && reserve_mib.is_finite() && reserve_mib > 0.0)
        .then(|| (reserve_mib * 1_048_576.0).round() as u64)
}

pub(crate) fn build_native_share_plan_cfg(
    cfg: &ZwaanConfig,
    opts: &ShareBenchOptions,
    model_path: &Path,
    engine_has_gpu: bool,
) -> ZwaanConfig {
    let mut plan_cfg = cfg.clone();
    plan_cfg.llama_server_model = Some(model_path.to_string_lossy().into_owned());
    if !engine_has_gpu {
        plan_cfg.device_mode = "cpu".into();
    }
    if let Some(n) = opts.num_ctx {
        plan_cfg.num_ctx = n.max(512);
    } else if plan_cfg.num_ctx == DEFAULT_NUM_CTX || plan_cfg.num_ctx == AUTO_NUM_CTX {
        plan_cfg.num_ctx = AUTO_NUM_CTX;
    } else {
        plan_cfg.num_ctx = plan_cfg.num_ctx.max(512);
    }
    if let Some(ref kv) = opts.kv_cache_type {
        plan_cfg.kv_cache_type = kv.clone();
        plan_cfg.kv_cache_type_explicit = true;
    }
    plan_cfg
}

pub(crate) fn apply_native_plan_params(
    np: &NativeExecutionPlan,
    plan_cfg: &ZwaanConfig,
    engine_has_gpu: bool,
    pci_bus_id: Option<String>,
) -> Result<(ModelParams, ContextParams, Option<u64>), String> {
    let pl = &np.placement;
    let kv_dtype = KvDtype::parse_strict(&np.effective_kv_cache_type).map_err(|e| {
        format!(
            "invalid planned KV cache type {:?}: {e}",
            np.effective_kv_cache_type
        )
    })?;
    let load_mode = match pl.load_mode.as_deref() {
        Some("none") | Some("repack") => LoadMode::None,
        Some("mmap") => LoadMode::Mmap,
        _ => LoadMode::Auto,
    };
    let lazy_mode = match pl.lazy_mode.as_deref() {
        Some("on") => LazyMode::On,
        Some("off") => LazyMode::Off,
        _ => LazyMode::Auto,
    };
    let tensor_overrides = if !pl.tensor_overrides.is_empty() {
        pl.tensor_overrides.clone()
    } else {
        plan_cfg.tensor_overrides.clone().unwrap_or_default()
    };
    let use_gpu = engine_has_gpu && pl.mode != zwaan_core::planner::PlacementMode::CpuOnly;
    let effective_bus_id = use_gpu.then_some(pci_bus_id).flatten();
    let n_gpu_layers = if use_gpu { pl.n_gpu_layers } else { 0 };
    let n_cpu_moe = if let Some(explicit) = plan_cfg.n_cpu_moe {
        explicit as i32
    } else if pl.mode == zwaan_core::planner::PlacementMode::FullGpu
        && pl.n_cpu_moe == Some(0)
        && pl.tensor_overrides.is_empty()
    {
        // All MoE layers fit resident on GPU; keep C ABI n_cpu_moe=-1 so G3 dense guard accepts it.
        -1
    } else {
        pl.n_cpu_moe.map(|v| v as i32).unwrap_or(-1)
    };
    let mp = ModelParams {
        n_gpu_layers,
        n_cpu_moe,
        load_mode,
        lazy_mode,
        no_host: pl.no_host,
        use_mlock: false,
        pci_bus_id: effective_bus_id.clone(),
        tensor_overrides,
    };
    let n_ctx = np.effective_num_ctx.max(512);
    let vram_reserve_bytes = planned_vram_reserve_bytes(use_gpu, pl.vram_reserve_mib);
    let cp = ContextParams {
        n_ctx,
        n_batch: plan_cfg.batch_size.unwrap_or(n_ctx.clamp(512, 4096)),
        n_ubatch: plan_cfg.ubatch_size.unwrap_or(512).min(n_ctx),
        n_threads: np.threads as i32,
        n_threads_batch: np.threads_batch as i32,
        kv_offload: use_gpu && pl.kv_offload,
        flash_attn: plan_cfg.flash_attn != "off",
        kv_type_k: kv_dtype,
        kv_type_v: kv_dtype,
        vram_margin_bytes: vram_reserve_bytes.unwrap_or(0),
        pci_bus_id: effective_bus_id,
        ..ContextParams::default()
    };
    Ok((mp, cp, vram_reserve_bytes))
}

pub(crate) fn should_compute_pre_init_plan(engine_has_gpu: bool, pre_gpu: &GpuTelemetry) -> bool {
    engine_has_gpu
        && !pre_gpu.all_suspended
        && !pre_gpu.gpus.iter().any(|g| g.runtime_status == "suspended")
}

/// Never overestimate post-CUDA-init VRAM if `engine_devices` reports lower live free memory.
/// Matches by normalized PCI bus ID; for a single unmatched GPU, clamps both `gpus[0]` and top-level.
pub(crate) fn clamp_post_init_gpu_free_vram(gpu: &mut GpuTelemetry, engine_devices: &[DeviceInfo]) {
    for dev in engine_devices {
        if dev.device_kind == DeviceKind::Cpu || dev.free_vram_bytes == 0 {
            continue;
        }
        let dev_free_mib = round1(dev.free_vram_bytes as f64 / 1_048_576.0);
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

pub fn run_native_share_bench(
    opts: &ShareBenchOptions,
    cfg: &ZwaanConfig,
    model_path: &Path,
    effective_workload: &str,
) -> Result<NativeShareOutput, String> {
    validate_native_share_request(effective_workload, opts.ks_explicit.as_deref())?;

    let pre_init_tel = collect_host_telemetry(true);
    let pre_ram_mib = pre_init_tel
        .ram
        .as_ref()
        .map(|r| r.effective_available_mib());

    let engine = NativeEngine::open(&EngineParams {
        quiet_logs: true,
        enable_timing: true,
    })
    .map_err(|e| format!("native engine load failed: {e}"))?;
    let caps = engine
        .capabilities()
        .map_err(|e| format!("native capabilities failed: {e}"))?;
    let engine_devices = engine
        .discover_devices()
        .map_err(|e| format!("native discover_devices failed: {e}"))?;
    let engine_has_gpu = !caps.backend_name.eq_ignore_ascii_case("cpu")
        || engine_devices
            .iter()
            .any(|d| d.device_kind != DeviceKind::Cpu);

    let plan_cfg = build_native_share_plan_cfg(cfg, opts, model_path, engine_has_gpu);
    let runtime_caps = NativeRuntimeCaps::g3_dense_native();
    let pre_plan = should_compute_pre_init_plan(engine_has_gpu, &pre_init_tel.gpu)
        .then(|| plan_native_placement(&plan_cfg, &pre_init_tel.gpu, pre_ram_mib, model_path))
        .transpose()
        .map_err(|e| format!("native placement plan failed: {e}"))?;

    let mut tel_start = collect_host_telemetry(true);
    clamp_post_init_gpu_free_vram(&mut tel_start.gpu, &engine_devices);
    let free_ram_mib = tel_start.ram.as_ref().map(|r| r.effective_available_mib());
    let np = reconcile_native_placement_after_init(
        &plan_cfg,
        pre_plan.as_ref(),
        &tel_start.gpu,
        free_ram_mib,
        model_path,
        runtime_caps,
    )
    .map_err(|e| format!("native placement reconciliation failed: {e}"))?;
    let pci_bus_id = if engine_has_gpu {
        np.selected_gpu_bus_id.clone().filter(|id| {
            engine_devices.is_empty()
                || engine_devices
                    .iter()
                    .any(|d| d.pci_bus_id.eq_ignore_ascii_case(id))
        })
    } else {
        None
    };
    let (mp, cp, vram_reserve_bytes) =
        apply_native_plan_params(&np, &plan_cfg, engine_has_gpu, pci_bus_id)?;
    let allocated_ctx = cp.n_ctx;
    let eff_kv = np.effective_kv_cache_type.to_ascii_lowercase();

    let model = engine
        .load_model(model_path, &mp)
        .map_err(|e| format!("native model load failed: {e}"))?;
    let mut ctx = model
        .create_context(&cp)
        .map_err(|e| format!("native context creation failed: {e}"))?;

    let swap_start = read_swap_used_mib();
    let temp_start = gpu_temp_now();
    let mut temp_peak = temp_start;
    let mut peak_vram_mib = tel_start.gpu.used_mib;
    let mut min_avail_ram_mib = tel_start
        .ram
        .as_ref()
        .map(|r| r.available_mib)
        .unwrap_or(0.0);
    let mut last_sample_at = Instant::now();
    let mut floor_tracker = SafetyFloorTracker::new(
        std::env::consts::OS,
        tel_start.ram.as_ref(),
        &tel_start.gpu,
        MemorySafetyFloorConfig {
            vram_reserve_bytes,
            ..MemorySafetyFloorConfig::default()
        },
    );

    let count_rendered = |prompt: &str| -> Option<usize> {
        let msgs = [ChatMessage {
            role: "user".into(),
            content: prompt.to_string(),
        }];
        let rendered = model
            .apply_chat_template(None, &msgs, true)
            .unwrap_or_else(|_| format!("user: {prompt}\nassistant: "));
        model.tokenize(&rendered, true, true).ok().map(|t| t.len())
    };
    for w in 0..opts.warmups {
        let wp = build_synthetic_prompt_calibrated(
            opts.prompt_tokens.min(64),
            &format!("nw{w}"),
            count_rendered,
        );
        run_single_native_call(&model, &mut ctx, &wp, 16)
            .map_err(|e| format!("native warmup {w} failed: {e}"))?;
    }

    let mut decode_tps = Vec::with_capacity(opts.repeats);
    let mut prompt_tps = Vec::with_capacity(opts.repeats);
    let mut ttfts = Vec::with_capacity(opts.repeats);
    let mut wall_ms_list = Vec::with_capacity(opts.repeats);
    let mut prompt_n_last = 0u64;
    let mut pred_n_last = 0u64;
    let first_prompt =
        build_synthetic_prompt_calibrated(opts.prompt_tokens, "native_r0", count_rendered);

    for r_idx in 0..opts.repeats {
        let prompt = if r_idx == 0 {
            first_prompt.clone()
        } else {
            build_synthetic_prompt_calibrated(
                opts.prompt_tokens,
                &format!("native_r{r_idx}"),
                count_rendered,
            )
        };
        let m = run_single_native_call(&model, &mut ctx, &prompt, opts.gen_tokens)
            .map_err(|e| format!("native benchmark iter {r_idx} failed: {e}"))?;
        decode_tps.push(m.decode_tok_s);
        prompt_tps.push(m.prompt_tok_s);
        ttfts.push(m.ttft_ms);
        wall_ms_list.push(m.wall_ms);
        prompt_n_last = m.prompt_n;
        pred_n_last = m.predicted_n;

        if let Some(t) = gpu_temp_now() {
            temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
        }
        let cur = collect_host_telemetry(true);
        let now_s = Instant::now();
        let dt_ms = now_s.duration_since(last_sample_at).as_millis() as u64;
        last_sample_at = now_s;
        floor_tracker.record_sample(cur.ram.as_ref(), &cur.gpu, "decode", dt_ms);
        peak_vram_mib = peak_vram_mib.max(cur.gpu.used_mib);
        if let Some(ram) = cur.ram {
            if min_avail_ram_mib == 0.0 || ram.available_mib < min_avail_ram_mib {
                min_avail_ram_mib = ram.available_mib;
            }
        }
    }

    let greedy_parity_ok = if opts.check_parity {
        let p_fixed = "Compute 17 * 23 and list three prime numbers after 10 in one short line.";
        let r1 = run_single_native_call(&model, &mut ctx, p_fixed, 32);
        let r2 = run_single_native_call(&model, &mut ctx, p_fixed, 32);
        match (r1, r2) {
            (Ok(a), Ok(b)) => Some(a.output_hash == b.output_hash),
            _ => None,
        }
    } else {
        None
    };

    let mut runtime_map = Map::new();
    if let Ok(t) = ctx.telemetry() {
        runtime_map.insert("p3_ready".into(), json!(t.p3_ready));
        runtime_map.insert("p3_calls".into(), json!(t.p3_calls));
        runtime_map.insert("kv_mirror_cells".into(), json!(t.kv_mirror_cells));
        runtime_map.insert("kv_total_cells".into(), json!(t.kv_total_cells));
    }
    if let Some(es) = ctx.exec_stats() {
        runtime_map.insert("using_flash_attn".into(), json!(es.using_flash_attn));
        runtime_map.insert("using_gpu_argmax".into(), json!(es.using_gpu_argmax));
        runtime_map.insert("paged_kv_active".into(), json!(es.paged_kv_active));
        runtime_map.insert("graph_reuses".into(), json!(es.graph_reuses));
    }

    let mut profiles_map = Map::new();
    profiles_map.insert(
        "native".into(),
        json!({
            "moe_top_k": Value::Null,
            "decode_tok_s": summarize_stats(&decode_tps),
            "prompt_tok_s": summarize_stats(&prompt_tps),
            "ttft_ms": summarize_stats(&ttfts),
            "wall_ms": summarize_stats(&wall_ms_list),
            "measured_prompt_tokens": prompt_n_last,
            "cache_tokens": 0u64,
            "predicted_tokens": pred_n_last,
            "pcie_kib_per_tok": Value::Null,
            "zwaan_runtime": if runtime_map.is_empty() { Value::Null } else { Value::Object(runtime_map) },
        }),
    );

    let swap_delta_mib = round1((read_swap_used_mib() - swap_start).max(0.0));
    let temp_end = gpu_temp_now();
    if let Some(t) = temp_end {
        temp_peak = Some(temp_peak.map_or(t, |p| p.max(t)));
    }
    let thermal_drift =
        temp_peak.is_some_and(|p| p >= 83 || temp_start.is_some_and(|s| p.saturating_sub(s) >= 12));

    let model_sha256 = sha256_via_tool(None, Some(model_path));
    let prompt_sha256 = sha256_via_tool(Some(first_prompt.as_bytes()), None);

    let native_meta = json!({
        "artifact_version": zwaan_core::VERSION,
        "implementation_name": caps.implementation_name,
        "backend_name": caps.backend_name,
        "device_count": engine_devices.len(),
        "kv_dtype": eff_kv,
        "model_sha256": model_sha256,
        "prompt_sha256": prompt_sha256,
        "vram_reconciliation": np.vram_reconciliation,
    });

    let floor_report = floor_tracker.finalize();
    let safety_floor_md = Some(floor_report.render_safety_floor_markdown());
    let floor_json = serde_json::to_value(&floor_report).ok();

    let mut benchmark_val = json!({
        "repeats": opts.repeats,
        "warmups": opts.warmups,
        "target_prompt_tokens": opts.prompt_tokens,
        "gen_tokens": opts.gen_tokens,
        "thinking": false,
        "cache_prompt": false,
        "peak_vram_mib": round1(peak_vram_mib),
        "min_available_ram_mib": round1(min_avail_ram_mib),
        "swap_delta_mib": swap_delta_mib,
        "thermal": {
            "temp_start_c": temp_start,
            "temp_peak_c": temp_peak,
            "temp_end_c": temp_end,
            "thermal_drift": thermal_drift,
        },
        "greedy_parity_ok": greedy_parity_ok,
        "profiles": profiles_map,
    });
    if let (Some(obj), Some(sf)) = (benchmark_val.as_object_mut(), floor_json) {
        obj.insert("safety_floors".into(), sf);
    }

    Ok(NativeShareOutput {
        allocated_ctx,
        kv_dtype: eff_kv,
        native_plan: np,
        native_meta,
        benchmark_val,
        safety_floor_md,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_opts() -> ShareBenchOptions {
        ShareBenchOptions {
            cfg_path: std::path::PathBuf::from("/nonexistent/config.json"),
            repo_root: None,
            url: "http://127.0.0.1:8090".into(),
            url_explicit: false,
            api_token: None,
            model_override: None,
            num_ctx: None,
            kv_cache_type: None,
            mode: "chat".into(),
            hardware_only: false,
            ks_explicit: None,
            repeats: 1,
            warmups: 0,
            prompt_tokens: 64,
            gen_tokens: 16,
            thinking: false,
            cache_prompt: false,
            check_parity: false,
            out_path: None,
            as_json: false,
            as_markdown: false,
        }
    }

    #[test]
    fn build_native_share_plan_cfg_preserves_explicit_and_maps_default_to_auto() {
        let mut cfg = ZwaanConfig::default();
        let mut opts = sample_opts();
        let p_cfg = build_native_share_plan_cfg(&cfg, &opts, Path::new("/m.gguf"), true);
        assert_eq!(p_cfg.num_ctx, AUTO_NUM_CTX);
        assert_eq!(p_cfg.device_mode, "auto");

        let p_cpu = build_native_share_plan_cfg(&cfg, &opts, Path::new("/m.gguf"), false);
        assert_eq!(p_cpu.device_mode, "cpu");

        opts.num_ctx = Some(16_384);
        opts.kv_cache_type = Some("q8_0".into());
        let p_exp = build_native_share_plan_cfg(&cfg, &opts, Path::new("/m.gguf"), true);
        assert_eq!(p_exp.num_ctx, 16_384);
        assert_eq!(p_exp.kv_cache_type, "q8_0");
        assert!(p_exp.kv_cache_type_explicit);

        opts.num_ctx = None;
        cfg.num_ctx = 6144;
        let p_cfg_ctx = build_native_share_plan_cfg(&cfg, &opts, Path::new("/m.gguf"), true);
        assert_eq!(p_cfg_ctx.num_ctx, 6144);
    }

    #[test]
    fn planned_vram_reserve_bytes_skips_cpu_and_non_positive() {
        assert_eq!(planned_vram_reserve_bytes(false, 512.0), None);
        assert_eq!(planned_vram_reserve_bytes(true, 0.0), None);
        assert_eq!(planned_vram_reserve_bytes(true, -32.0), None);
        assert_eq!(planned_vram_reserve_bytes(true, f64::NAN), None);
        assert_eq!(planned_vram_reserve_bytes(true, 512.0), Some(512u64 << 20));
    }

    #[test]
    fn apply_native_plan_params_forwards_all_planned_fields() {
        let cfg = ZwaanConfig {
            device_mode: "cpu".into(),
            num_ctx: 4096,
            kv_cache_type: "f16".into(),
            kv_cache_type_explicit: true,
            ..Default::default()
        };
        let gpu = zwaan_core::telemetry::GpuTelemetry::cpu_only();
        let mut np =
            plan_native_placement(&cfg, &gpu, Some(16_384.0), Path::new("/no.gguf")).unwrap();
        np.effective_num_ctx = 8192;
        np.effective_kv_cache_type = "q8_0".into();
        np.threads = 6;
        np.threads_batch = 8;
        np.placement.mode = zwaan_core::planner::PlacementMode::PartialGpu;
        np.placement.n_gpu_layers = 23;
        np.placement.n_cpu_moe = Some(4);
        np.placement.load_mode = Some("none".into());
        np.placement.lazy_mode = Some("on".into());
        np.placement.no_host = true;
        np.placement.kv_offload = false;
        np.placement.vram_reserve_mib = 512.0;
        np.placement.tensor_overrides = vec!["blk\\.0\\.ffn_.*=CPU".into()];
        let (mp, cp, res) =
            apply_native_plan_params(&np, &cfg, true, Some("0000:01:00.0".into())).unwrap();
        assert_eq!(mp.n_gpu_layers, 23);
        assert_eq!(mp.n_cpu_moe, 4);
        assert_eq!(mp.load_mode, LoadMode::None);
        assert_eq!(mp.lazy_mode, LazyMode::On);
        assert!(mp.no_host);
        assert_eq!(mp.pci_bus_id.as_deref(), Some("0000:01:00.0"));
        assert_eq!(mp.tensor_overrides, vec!["blk\\.0\\.ffn_.*=CPU"]);
        assert_eq!(cp.n_ctx, 8192);
        assert!(!cp.kv_offload);
        assert_eq!(cp.kv_type_k, KvDtype::Q8_0);
        assert_eq!(cp.kv_type_v, KvDtype::Q8_0);
        assert_eq!(cp.n_threads, 6);
        assert_eq!(cp.n_threads_batch, 8);
        assert_eq!(res, Some(512u64 << 20));
        assert_eq!(cp.vram_margin_bytes, 512u64 << 20);

        // FullGpu MoE plan (n_cpu_moe=Some(0), no overrides, no explicit cfg.n_cpu_moe) passes -1 to C ABI.
        np.placement.mode = zwaan_core::planner::PlacementMode::FullGpu;
        np.placement.n_cpu_moe = Some(0);
        np.placement.tensor_overrides.clear();
        let (mp_fg, _, _) =
            apply_native_plan_params(&np, &cfg, true, Some("0000:01:00.0".into())).unwrap();
        assert_eq!(mp_fg.n_cpu_moe, -1);

        // CpuOnly plan on a GPU-capable engine must disable GPU offload, bus pinning, and VRAM reserve.
        np.placement.mode = zwaan_core::planner::PlacementMode::CpuOnly;
        np.placement.kv_offload = true;
        let (mp_cpu, cp_cpu, res_cpu) =
            apply_native_plan_params(&np, &cfg, true, Some("0000:01:00.0".into())).unwrap();
        assert_eq!(mp_cpu.n_gpu_layers, 0);
        assert_eq!(mp_cpu.pci_bus_id, None);
        assert!(!cp_cpu.kv_offload);
        assert_eq!(cp_cpu.pci_bus_id, None);
        assert_eq!(res_cpu, None);
        assert_eq!(cp_cpu.vram_margin_bytes, 0);
    }

    #[test]
    fn native_share_rejects_embeddings_and_explicit_ks() {
        assert!(validate_native_share_request("embeddings", None).is_err());
        assert!(validate_native_share_request("chat", Some(&[4, 8])).is_err());
        assert!(validate_native_share_request("chat", None).is_ok());
    }

    #[test]
    fn skips_pre_init_plan_when_any_gpu_is_d3cold_suspended() {
        let active = GpuTelemetry::simulated(
            3783.1,
            zwaan_core::hw_discovery::GpuBackendKind::Cuda,
            false,
        );
        assert!(should_compute_pre_init_plan(true, &active));
        assert!(!should_compute_pre_init_plan(false, &active));

        let mut optimus_susp = active.clone();
        optimus_susp
            .gpus
            .push(zwaan_core::telemetry::GpuDeviceMetrics {
                index: 1,
                bus_id: "0000:01:00.0".into(),
                uuid: None,
                name: "NVIDIA dGPU [D3cold]".into(),
                backend: zwaan_core::hw_discovery::GpuBackendKind::Cuda,
                supported_backends: vec![zwaan_core::hw_discovery::GpuBackendKind::Cuda],
                is_unified_memory: false,
                runtime_status: "suspended".into(),
                used_mib: 0.0,
                free_mib: 0.0,
                total_mib: 4096.0,
                utilization_pct: 0.0,
                temperature_c: None,
                pcie_max_bw_gbs: 0.0,
            });
        assert!(!should_compute_pre_init_plan(true, &optimus_susp));

        let mut all_susp = active;
        all_susp.all_suspended = true;
        assert!(!should_compute_pre_init_plan(true, &all_susp));
    }

    #[test]
    fn clamp_post_init_normalizes_pci_bus_id_and_updates_gpus_zero() {
        let mk_dev = |bus: &str, free_mib: u64| DeviceInfo {
            device_kind: DeviceKind::DiscreteGpu,
            backend_kind: zwaan_core::engine::BackendKind::Cuda,
            supports_async: true,
            supports_events: true,
            supports_pinned_host: true,
            supports_p3_async_dma: false,
            free_vram_bytes: free_mib << 20,
            total_vram_bytes: 4096 << 20,
            pci_bus_id: bus.into(),
            name: "Test CUDA".into(),
        };

        // Domain-prefixed bus ID matches normalized host bus ID and clamps both fields.
        let mut g_dom = GpuTelemetry::simulated(
            3800.0,
            zwaan_core::hw_discovery::GpuBackendKind::Cuda,
            false,
        );
        g_dom.gpus[0].bus_id = "01:00.0".into();
        clamp_post_init_gpu_free_vram(&mut g_dom, &[mk_dev("00000000:01:00.0", 3695)]);
        assert!((g_dom.gpus[0].free_mib - 3695.0).abs() < 0.1);
        assert!((g_dom.free_mib - 3695.0).abs() < 0.1);

        // Empty pci_bus_id on single GPU still clamps BOTH gpus[0].free_mib and top-level free_mib.
        let mut g_empty = GpuTelemetry::simulated(
            3800.0,
            zwaan_core::hw_discovery::GpuBackendKind::Cuda,
            false,
        );
        g_empty.gpus[0].bus_id = "0000:01:00.0".into();
        clamp_post_init_gpu_free_vram(&mut g_empty, &[mk_dev("", 3600)]);
        assert!((g_empty.gpus[0].free_mib - 3600.0).abs() < 0.1);
        assert!((g_empty.free_mib - 3600.0).abs() < 0.1);

        // Higher device free VRAM never inflates host telemetry.
        clamp_post_init_gpu_free_vram(&mut g_empty, &[mk_dev("0000:01:00.0", 3900)]);
        assert!((g_empty.gpus[0].free_mib - 3600.0).abs() < 0.1);
        assert!((g_empty.free_mib - 3600.0).abs() < 0.1);
    }

    #[test]
    fn sha256_via_tool_matches_known_digest_when_available() {
        let digest = sha256_via_tool(Some(b"abc"), None);
        if digest != "unavailable" {
            assert_eq!(
                digest,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            );
        }
    }

    #[test]
    fn native_report_markdown_includes_engine_metadata_and_no_pii() {
        let report = json!({
            "schema": super::super::sanitize::REPORT_SCHEMA,
            "zwaan_version": zwaan_core::VERSION,
            "date_utc": "2026-12-22",
            "run_mode": "native_inprocess",
            "hardware": {
                "os": "linux",
                "arch": "x86_64",
                "cpu": { "model_name": "Test CPU", "isa": "avx2", "measured_ddr_bw_gbs": 32.0 },
                "memory": { "ram_total_gib": 32.0 }
            },
            "model": super::super::sanitize::sanitize_model(
                None,
                Some(Path::new("/home/alice/secret/qwen.gguf")),
                "Dense",
                false,
                false,
            ),
            "plan": super::super::sanitize::sanitize_plan(None, Some(4096), Some("f16")),
            "native": {
                "artifact_version": zwaan_core::VERSION,
                "implementation_name": "zwaan-native",
                "backend_name": "cpu",
                "device_count": 1,
                "kv_dtype": "f16",
                "model_sha256": "deadbeef",
                "prompt_sha256": "cafebabe"
            }
        });
        let md = super::super::sanitize::render_discussion_markdown(&report);
        assert!(md.contains("zwaan-native"));
        assert!(md.contains("native_inprocess"));
        assert!(!md.contains("alice"));
        assert!(!md.contains("/home/"));
    }
}
