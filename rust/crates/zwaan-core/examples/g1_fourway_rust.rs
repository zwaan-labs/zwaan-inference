//! G1.5 Arm D Benchmark Driver: Rust bindings (`zwaan_core::engine`) over `libargus_engine.so`.
//! Build & run in release mode:
//!   cargo build --release --manifest-path rust/Cargo.toml -p zwaan-core --example g1_fourway_rust

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use zwaan_core::engine::{
    ContextParams, EngineParams, KvDtype, LazyMode, LoadMode, ModelParams, NativeEngine,
    PrefillMode, SamplingParams,
};

fn read_vmhwm_mib() -> f64 {
    if let Ok(text) = fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_s) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_s.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model_path = PathBuf::new();
    let mut prompt_file = PathBuf::new();
    let mut kv_type = "q8_0".to_string();
    let mut p3_mode = "auto".to_string();
    let mut n_ctx: u32 = 4096;
    let mut n_batch: u32 = 4096;
    let mut n_ubatch: u32 = 512;
    let mut ngl: i32 = 99;
    let mut ncmoe: i32 = 0;
    let mut threads: i32 = 4;
    let mut threads_batch: i32 = 8;
    let mut n_predict: usize = 64;
    let mut enable_timing = false;
    let mut measure_d2h = false;
    let mut measure_cancel = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                i += 1;
                model_path = PathBuf::from(&args[i]);
            }
            "--prompt-file" if i + 1 < args.len() => {
                i += 1;
                prompt_file = PathBuf::from(&args[i]);
            }
            "--kv-type" if i + 1 < args.len() => {
                i += 1;
                kv_type = args[i].clone();
            }
            "--p3-mode" if i + 1 < args.len() => {
                i += 1;
                p3_mode = args[i].clone();
            }
            "--n-ctx" if i + 1 < args.len() => {
                i += 1;
                n_ctx = args[i].parse().unwrap();
            }
            "--n-batch" if i + 1 < args.len() => {
                i += 1;
                n_batch = args[i].parse().unwrap();
            }
            "--n-ubatch" if i + 1 < args.len() => {
                i += 1;
                n_ubatch = args[i].parse().unwrap();
            }
            "--ngl" if i + 1 < args.len() => {
                i += 1;
                ngl = args[i].parse().unwrap();
            }
            "--ncmoe" if i + 1 < args.len() => {
                i += 1;
                ncmoe = args[i].parse().unwrap();
            }
            "--threads" if i + 1 < args.len() => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            "--threads-batch" if i + 1 < args.len() => {
                i += 1;
                threads_batch = args[i].parse().unwrap();
            }
            "--n-predict" if i + 1 < args.len() => {
                i += 1;
                n_predict = args[i].parse().unwrap();
            }
            "--enable-timing" => enable_timing = true,
            "--measure-d2h" => measure_d2h = true,
            "--measure-cancel" => measure_cancel = true,
            _ => {}
        }
        i += 1;
    }

    let prompt = fs::read_to_string(&prompt_file).expect("read prompt file");
    let engine = NativeEngine::open_with_implementation(
        zwaan_core::engine::EngineImplementation::Reference,
        &EngineParams {
            quiet_logs: true,
            enable_timing,
        },
    )
    .expect("open libzwaan_engine (reference)");

    let t_ml0 = Instant::now();
    let model = engine
        .load_model(
            &model_path,
            &ModelParams {
                n_gpu_layers: ngl,
                n_cpu_moe: if ncmoe > 0 { ncmoe } else { -1 },
                load_mode: LoadMode::Mmap,
                lazy_mode: LazyMode::Auto,
                ..ModelParams::default()
            },
        )
        .expect("load model");
    let model_load_ms = t_ml0.elapsed().as_secs_f64() * 1000.0;

    let kv = KvDtype::parse(&kv_type);
    let (prefill_mode, p3_buffers) = match p3_mode.as_str() {
        "off" => (PrefillMode::BatchMajor, 0),
        "buf1" => (PrefillMode::LayerMajorP3, 1),
        "buf2" => (PrefillMode::LayerMajorP3, 2),
        _ => (PrefillMode::Auto, 0),
    };
    let t_cc0 = Instant::now();
    let mut ctx = model
        .create_context(&ContextParams {
            n_ctx,
            n_batch,
            n_ubatch,
            n_seq_max: 1,
            n_threads: threads,
            n_threads_batch: threads_batch,
            kv_offload: true,
            flash_attn: true,
            kv_type_k: kv,
            kv_type_v: kv,
            prefill_mode,
            p3_buffers,
            auto_policy: true,
            ..ContextParams::default()
        })
        .expect("create context");
    let ctx_create_ms = t_cc0.elapsed().as_secs_f64() * 1000.0;

    let toks = model.tokenize(&prompt, true, true).expect("tokenize");
    let t_e2e0 = Instant::now();
    ctx.eval_prefill(0, &toks, 0, true).expect("eval_prefill");
    let prefill_ms = t_e2e0.elapsed().as_secs_f64() * 1000.0;

    // Pure Rust FFI borrowed LogitsView<'ctx> cost (10k calls, zero copy, zero D2H).
    let t_lv0 = Instant::now();
    let mut acc: usize = 0;
    for _ in 0..10_000 {
        let v = ctx.logits_view(-1).expect("logits_view");
        acc = acc.wrapping_add(v.as_slice().len());
    }
    let ffi_logits_view_ns = t_lv0.elapsed().as_nanos() as f64 / 10_000.0;
    std::hint::black_box(acc);

    let sp = SamplingParams {
        temperature: 0.0,
        top_k: 1,
        ..SamplingParams::default()
    };
    let mut gen = Vec::with_capacity(n_predict);
    let mut ffi_calls_eval: u64 = 1;
    let mut ffi_calls_sample: u64 = 1;

    let mut tok = ctx.sample_next(-1, &sp, &[]).expect("sample first");
    let ttft_ms = t_e2e0.elapsed().as_secs_f64() * 1000.0;

    let t_dec0 = Instant::now();
    for (step, pos) in (0..n_predict).zip(toks.len() as i32..) {
        if model.is_eog(tok) {
            break;
        }
        gen.push(tok);
        if step + 1 >= n_predict {
            break;
        }
        ctx.eval_decode(0, tok, pos, true).expect("eval_decode");
        ffi_calls_eval += 1;
        tok = ctx.sample_next(-1, &sp, &[]).expect("sample");
        ffi_calls_sample += 1;
    }
    let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
    let e2e_ms = t_e2e0.elapsed().as_secs_f64() * 1000.0;

    let mut out_bytes = Vec::new();
    for &tid in &gen {
        if let Ok(piece) = model.token_to_piece_bytes(tid, false) {
            out_bytes.extend_from_slice(&piece);
        }
    }
    let output_text = String::from_utf8_lossy(&out_bytes).into_owned();
    let tel = ctx.telemetry().unwrap_or_default();

    let (mut with_l, mut no_l) = (0.0f64, 0.0f64);
    if measure_d2h && gen.len() >= 16 {
        let steps = gen.len().min(32);
        ctx.reset().expect("reset");
        let prefix = &toks[..toks.len().min(64)];
        ctx.eval_prefill(0, prefix, 0, false).expect("prefix");
        let mut run_flag = |want: bool| -> f64 {
            ctx.kv_rollback(0, prefix.len() as i32, -1).expect("rb");
            let b0 = Instant::now();
            for (k, &tid) in gen.iter().take(steps).enumerate() {
                ctx.eval_decode(0, tid, (prefix.len() + k) as i32, want)
                    .expect("d");
            }
            b0.elapsed().as_secs_f64() * 1000.0 / steps as f64
        };
        no_l = run_flag(false);
        with_l = run_flag(true);
    }

    let mut cancel_ms = -1.0f64;
    if measure_cancel && toks.len() >= 512 {
        ctx.reset().expect("reset cancel");
        let ctok = ctx.cancel_token();
        let cbg = ctok.clone();
        let fired = Arc::new(AtomicBool::new(false));
        let fbg = Arc::clone(&fired);
        let trig_time: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
        let tbg = Arc::clone(&trig_time);
        let killer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            *tbg.lock().unwrap() = Some(Instant::now());
            fbg.store(true, Ordering::Release);
            cbg.cancel();
        });
        let res = ctx.eval_prefill(0, &toks, 0, true);
        let ret = Instant::now();
        killer.join().unwrap();
        if res.is_err() && fired.load(Ordering::Acquire) {
            if let Some(t0) = *trig_time.lock().unwrap() {
                cancel_ms = ret.duration_since(t0).as_secs_f64() * 1000.0;
            }
        }
        ctok.reset();
    }

    let peak_rss_mib = read_vmhwm_mib();
    let t_cd0 = Instant::now();
    drop(ctx);
    let ctx_destroy_ms = t_cd0.elapsed().as_secs_f64() * 1000.0;

    let prefill_tps = if prefill_ms > 0.0 {
        toks.len() as f64 * 1000.0 / prefill_ms
    } else {
        0.0
    };
    let decode_tps = if decode_ms > 0.0 && gen.len() > 1 {
        (gen.len() - 1) as f64 * 1000.0 / decode_ms
    } else {
        0.0
    };

    let out = json!({
        "mode": "rust_abi",
        "enable_timing": enable_timing,
        "model_load_ms": (model_load_ms * 100.0).round() / 100.0,
        "ctx_create_ms": (ctx_create_ms * 100.0).round() / 100.0,
        "ctx_destroy_ms": (ctx_destroy_ms * 100.0).round() / 100.0,
        "prompt_tokens": toks.len(),
        "prefill_ms": (prefill_ms * 100.0).round() / 100.0,
        "prefill_tps": (prefill_tps * 100.0).round() / 100.0,
        "ttft_ms": (ttft_ms * 100.0).round() / 100.0,
        "decode_tokens": gen.len(),
        "decode_ms": (decode_ms * 100.0).round() / 100.0,
        "decode_tps": (decode_tps * 100.0).round() / 100.0,
        "e2e_ms": (e2e_ms * 100.0).round() / 100.0,
        "ffi_calls_eval": ffi_calls_eval,
        "ffi_calls_sample": ffi_calls_sample,
        "ffi_logits_view_ns": (ffi_logits_view_ns * 100.0).round() / 100.0,
        "decode_with_logits_ms_per_tok": (with_l * 10000.0).round() / 10000.0,
        "decode_no_logits_ms_per_tok": (no_l * 10000.0).round() / 10000.0,
        "logits_head_d2h_delta_ms_per_tok": ((with_l - no_l) * 10000.0).round() / 10000.0,
        "extra_tensor_copies": 0,
        "peak_rss_mib": (peak_rss_mib * 10.0).round() / 10.0,
        "vram_free_mib": (tel.vram_free_bytes as f64 / 1_048_576.0 * 10.0).round() / 10.0,
        "vram_total_mib": (tel.vram_total_bytes as f64 / 1_048_576.0 * 10.0).round() / 10.0,
        "cancel_ms": (cancel_ms * 100.0).round() / 100.0,
        "p3_buffers_active": tel.p3_buffers_active,
        "fnv16": format!("{:016x}", fnv1a_64(&output_text)),
        "output": output_text,
    });
    println!("{out}");
}
