//! Direct in-process `zwaan bench --share` runner over `NativeEngine` (zero `llama-server`).
//! Never falls back silently to subprocess or reference execution.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{json, Map, Value};
use zwaan_core::config::{ZwaanConfig, AUTO_NUM_CTX, DEFAULT_NUM_CTX};
use zwaan_core::engine::{
    ChatMessage, ContextParams, DeviceKind, EngineParams, KvDtype, ModelParams, NativeEngine,
    SamplingParams,
};
use zwaan_core::safety_floor::{MemorySafetyFloorConfig, SafetyFloorTracker};
use zwaan_core::telemetry::collect_host_telemetry;

use super::sanitize::round1;
use super::ShareBenchOptions;
use crate::bench::{build_synthetic_prompt, gpu_temp_now, summarize_stats};
use crate::tuner::read_swap_used_mib;

pub struct NativeShareOutput {
    pub allocated_ctx: u32,
    pub kv_dtype: String,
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

pub(crate) fn resolve_native_ctx(
    explicit_num_ctx: Option<u32>,
    cfg_num_ctx: u32,
    engine_has_gpu: bool,
    ctx_train: u32,
) -> u32 {
    if let Some(n) = explicit_num_ctx {
        return n.max(512);
    }
    let train_cap = if ctx_train > 0 { ctx_train } else { 8192 };
    if cfg_num_ctx == AUTO_NUM_CTX || cfg_num_ctx == DEFAULT_NUM_CTX {
        let cap = if engine_has_gpu { 8192 } else { 4096 };
        return train_cap.min(cap).max(512);
    }
    cfg_num_ctx.max(512)
}

pub fn run_native_share_bench(
    opts: &ShareBenchOptions,
    cfg: &ZwaanConfig,
    model_path: &Path,
    effective_workload: &str,
) -> Result<NativeShareOutput, String> {
    validate_native_share_request(effective_workload, opts.ks_explicit.as_deref())?;

    let kv_str = opts
        .kv_cache_type
        .as_deref()
        .unwrap_or_else(|| cfg.effective_native_kv_cache_type());
    let kv_dtype = KvDtype::parse_strict(kv_str)
        .map_err(|e| format!("invalid KV cache type {kv_str:?}: {e}"))?;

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

    let tel_start = collect_host_telemetry(true);
    let pci_bus_id = if engine_has_gpu {
        tel_start
            .gpu
            .select_gpu(cfg.gpu_device.as_deref(), None)
            .map(|g| g.bus_id.clone())
            .filter(|s| !s.is_empty())
            .filter(|id| {
                engine_devices.is_empty()
                    || engine_devices
                        .iter()
                        .any(|d| d.pci_bus_id.eq_ignore_ascii_case(id))
            })
    } else {
        None
    };

    let n_gpu_layers = if engine_has_gpu {
        cfg.n_gpu_layers.unwrap_or(99)
    } else {
        0
    };
    let model = engine
        .load_model(
            model_path,
            &ModelParams {
                n_gpu_layers,
                n_cpu_moe: cfg.n_cpu_moe.map(|v| v as i32).unwrap_or(-1),
                pci_bus_id: pci_bus_id.clone(),
                ..ModelParams::default()
            },
        )
        .map_err(|e| format!("native model load failed: {e}"))?;

    let ctx_train = model
        .info()
        .ok()
        .and_then(|i| u32::try_from(i.n_ctx_train).ok())
        .unwrap_or(0);
    let allocated_ctx = resolve_native_ctx(opts.num_ctx, cfg.num_ctx, engine_has_gpu, ctx_train);
    let mut ctx = model
        .create_context(&ContextParams {
            n_ctx: allocated_ctx,
            n_batch: cfg.batch_size.unwrap_or(allocated_ctx.clamp(512, 4096)),
            n_ubatch: cfg.ubatch_size.unwrap_or(512),
            kv_offload: engine_has_gpu,
            kv_type_k: kv_dtype,
            kv_type_v: kv_dtype,
            pci_bus_id,
            ..ContextParams::default()
        })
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
            vram_reserve_bytes: cfg
                .vram_reserve_mib
                .map(|m| (m.max(0.0) * 1048576.0).round() as u64),
            ..MemorySafetyFloorConfig::default()
        },
    );

    for w in 0..opts.warmups {
        let wp = build_synthetic_prompt(opts.prompt_tokens.min(64), &format!("nw{w}"));
        run_single_native_call(&model, &mut ctx, &wp, 16)
            .map_err(|e| format!("native warmup {w} failed: {e}"))?;
    }

    let mut decode_tps = Vec::with_capacity(opts.repeats);
    let mut prompt_tps = Vec::with_capacity(opts.repeats);
    let mut ttfts = Vec::with_capacity(opts.repeats);
    let mut wall_ms_list = Vec::with_capacity(opts.repeats);
    let mut prompt_n_last = 0u64;
    let mut pred_n_last = 0u64;
    let first_prompt = build_synthetic_prompt(opts.prompt_tokens, "native_r0");

    for r_idx in 0..opts.repeats {
        let prompt = if r_idx == 0 {
            first_prompt.clone()
        } else {
            build_synthetic_prompt(opts.prompt_tokens, &format!("native_r{r_idx}"))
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
        "kv_dtype": kv_str.to_ascii_lowercase(),
        "model_sha256": model_sha256,
        "prompt_sha256": prompt_sha256,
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
        kv_dtype: kv_str.to_ascii_lowercase(),
        native_meta,
        benchmark_val,
        safety_floor_md,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_native_ctx_caps_defaults_and_preserves_explicit() {
        assert_eq!(resolve_native_ctx(None, DEFAULT_NUM_CTX, false, 8192), 4096);
        assert_eq!(resolve_native_ctx(None, DEFAULT_NUM_CTX, true, 8192), 8192);
        assert_eq!(resolve_native_ctx(None, AUTO_NUM_CTX, true, 2048), 2048);
        assert_eq!(
            resolve_native_ctx(Some(16384), DEFAULT_NUM_CTX, false, 8192),
            16384
        );
        assert_eq!(resolve_native_ctx(None, 6144, false, 8192), 6144);
    }

    #[test]
    fn native_share_rejects_embeddings_and_explicit_ks() {
        assert!(validate_native_share_request("embeddings", None).is_err());
        assert!(validate_native_share_request("chat", Some(&[4, 8])).is_err());
        assert!(validate_native_share_request("chat", None).is_ok());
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
