//! Integration tests for `zwaan_core::engine` Rust RAII bindings over `libargus_engine.so`.
//! Run live GPU tests with:
//!   ZWAAN_LIVE_MODEL=scratch/models/gemma-4-E4B-it-Q4_K_M.gguf \
//!     cargo test -p zwaan-core --test native_engine_live -- live_native_engine_lifecycle_cancel_and_concurrency --exact --ignored --nocapture

use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use zwaan_core::engine::{
    ChatMessage, ContextParams, EngineError, EngineParams, EngineStatus, KvDtype, ModelParams,
    NativeContext, NativeEngine, PrefillMode, SamplingParams,
};

#[test]
fn native_context_is_send_and_not_sync() {
    // Disambiguation trick: `IsSync::is_sync` returns true only for `T: Sync`.
    trait NotSync {
        fn is_sync() -> bool {
            false
        }
    }
    impl<T> NotSync for T {}
    struct Wrapper<T>(std::marker::PhantomData<T>);
    impl<T: Sync> Wrapper<T> {
        fn is_sync() -> bool {
            true
        }
    }
    assert!(Wrapper::<NativeEngine>::is_sync());
    assert!(!<Wrapper<NativeContext> as NotSync>::is_sync());
}

fn required_reference_model() -> PathBuf {
    let model = PathBuf::from(
        std::env::var_os("ZWAAN_LIVE_MODEL")
            .or_else(|| std::env::var_os("ARGUS_LIVE_MODEL"))
            .expect(
                "ZWAAN_LIVE_MODEL must point to a local GGUF when a reference live test is selected",
            ),
    );
    assert!(
        model.is_file(),
        "Model fixture missing: {}",
        model.display()
    );
    model
}

#[test]
#[ignore = "requires ZWAAN_LIVE_MODEL and a built reference engine"]
fn live_native_engine_lifecycle_cancel_and_concurrency() {
    let model_path = required_reference_model();
    let ngl: i32 = std::env::var("ZWAAN_LIVE_NGL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let ncmoe: i32 = std::env::var("ZWAAN_LIVE_NCMOE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let engine = NativeEngine::open_with_implementation(
        zwaan_core::engine::EngineImplementation::Reference,
        &EngineParams {
            quiet_logs: true,
            enable_timing: true,
        },
    )
    .expect("open libzwaan_engine (reference)");
    assert_eq!(engine.abi_version(), 1);

    let caps = engine.capabilities().expect("capabilities");
    assert_eq!(caps.implementation_name, "llama_ref_engine");
    let devs = engine.discover_devices().expect("discover_devices");
    assert!(!devs.is_empty());

    // Nonexistent path returns clean Native error (no crash / exception leak).
    let err = engine
        .load_model(
            PathBuf::from("/nonexistent/model.gguf").as_path(),
            &ModelParams::default(),
        )
        .err()
        .expect("missing file should error");
    assert!(matches!(err, EngineError::Native { .. }));

    let model = engine
        .load_model(
            Path::new(&model_path),
            &ModelParams {
                n_gpu_layers: ngl,
                n_cpu_moe: ncmoe,
                ..ModelParams::default()
            },
        )
        .expect("load model");
    let info = model.info().expect("model info");
    assert!(info.vocab_size > 1000 && info.n_layers > 0);

    // Tokenizer & chat template parity check.
    let prompt = "The calibration key is ORBIT-7319. Repeat the key:";
    let toks = model.tokenize(prompt, true, false).expect("tokenize");
    assert!(toks.len() >= 8);
    let roundtrip = model.detokenize(&toks, false, false).expect("detokenize");
    assert!(roundtrip.contains("ORBIT-7319"));

    if info.has_chat_template {
        let rendered = model
            .apply_chat_template(
                None,
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "Reply OK.".to_string(),
                }],
                true,
            )
            .expect("apply_chat_template");
        assert!(rendered.contains("Reply OK."));
    }

    let cp = ContextParams {
        n_ctx: 2048,
        n_batch: 2048,
        n_ubatch: 512,
        n_threads: 2,
        n_threads_batch: 4,
        kv_offload: true,
        kv_type_k: KvDtype::Q8_0,
        kv_type_v: KvDtype::Q8_0,
        prefill_mode: PrefillMode::LayerMajorP3,
        ..ContextParams::default()
    };
    let mut ctx = model.create_context(&cp).expect("create_context");
    assert!(!ctx.is_invalid());

    // Prefill + borrowed LogitsView + argmax + decode parity.
    ctx.eval_prefill(0, &toks, 0, true).expect("prefill");
    let expected_tok = {
        let view = ctx.logits_view(-1).expect("logits_view");
        assert_eq!(view.as_slice().len(), info.vocab_size as usize);
        assert!(view.generation() > 0);
        view.argmax().expect("argmax")
    };
    let sampled = ctx
        .sample_next(-1, &SamplingParams::default(), &[])
        .expect("sample_next");
    assert_eq!(expected_tok, sampled);

    ctx.eval_decode(0, sampled, toks.len() as i32, true)
        .expect("eval_decode");
    let tok2 = ctx
        .sample_next(-1, &SamplingParams::default(), &[sampled])
        .expect("sample tok2");
    assert!(tok2 >= 0 && tok2 < info.vocab_size);

    let tel = ctx.telemetry().expect("telemetry");
    assert_eq!(tel.eval_prefill_calls, 1);
    assert_eq!(tel.eval_decode_calls, 1);
    assert!(!tel.context_invalid);

    // Mid-prefill cancellation via CancelToken + state rollback + bit-exact reuse.
    ctx.reset().expect("reset");
    let mut long_toks = Vec::with_capacity(1400);
    while long_toks.len() < 1400 {
        long_toks.extend_from_slice(&toks);
    }
    long_toks.truncate(1400);

    let cancel = ctx.cancel_token();
    let cancel_bg = cancel.clone();
    let killer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        cancel_bg.cancel();
    });
    let res = ctx.eval_prefill(0, &long_toks, 0, true);
    killer.join().expect("join killer");
    assert!(
        matches!(
            res,
            Err(EngineError::Native {
                status: EngineStatus::Cancelled,
                ..
            })
        ),
        "expected Cancelled, got {:?}",
        res
    );
    assert!(!ctx.is_invalid(), "rollback should keep context valid");
    cancel.reset();
    assert_eq!(ctx.kv_seq_pos_max(0).expect("pos_max"), -1);

    // Bit-exact recovery after cancellation.
    ctx.eval_prefill(0, &toks, 0, true)
        .expect("reuse prefill after cancel");
    let recovered = ctx
        .sample_next(-1, &SamplingParams::default(), &[])
        .expect("sample recovered");
    assert_eq!(recovered, expected_tok);

    // CancelToken drop safety: drop context BEFORE calling cancel() on surviving token.
    drop(ctx);
    cancel.cancel();

    // Concurrent independent contexts on 2 threads sharing the same NativeModel.
    let cp_small = ContextParams {
        n_ctx: 512,
        n_batch: 512,
        n_ubatch: 256,
        n_threads: 2,
        n_threads_batch: 2,
        kv_offload: true,
        kv_type_k: KvDtype::Q8_0,
        kv_type_v: KvDtype::Q8_0,
        prefill_mode: PrefillMode::BatchMajor,
        ..ContextParams::default()
    };
    let m1 = model.clone();
    let m2 = model.clone();
    let t1_toks = toks.clone();
    let t2_toks = toks.clone();
    let cp_small_1 = cp_small.clone();
    let h1 = thread::spawn(move || {
        let mut c = m1.create_context(&cp_small_1).expect("c1");
        c.eval_prefill(0, &t1_toks, 0, true).expect("c1 prefill");
        c.sample_next(-1, &SamplingParams::default(), &[])
            .expect("c1 sample")
    });
    let h2 = thread::spawn(move || {
        let mut c = m2.create_context(&cp_small).expect("c2");
        c.eval_prefill(0, &t2_toks, 0, true).expect("c2 prefill");
        c.sample_next(-1, &SamplingParams::default(), &[])
            .expect("c2 sample")
    });
    let r1 = h1.join().expect("h1");
    let r2 = h2.join().expect("h2");
    assert_eq!(r1, expected_tok);
    assert_eq!(r2, expected_tok);
}

/// G2.8 Permanent Regressions & Thread-Migration Safety:
/// 1. RTLD_LOCAL TLS propagation (auto_policy + kv_offload=false activates S1/K1 inside libllama.so).
/// 2. Gemma-4 32K SWA bounded KV allocation (cp.swa_full = false; no 3.4 GiB over-allocation).
/// 3. NativeContext: Send + !Sync cross-thread migration (Create on T1 -> perturb TLS & execute/cancel/
///    rollback/telemetry on T2 -> Drop on T4 with 0 VRAM leak and bit-exact greedy parity).
/// 4. CancelToken / context Drop race stress + borrowed logits generation monotonicity + repeated load/unload.
#[test]
#[ignore = "requires ZWAAN_LIVE_MODEL and a built reference engine"]
fn g28_regressions_thread_migration_tls_swa_and_cancel_race() {
    let model_path = required_reference_model();
    let ngl: i32 = std::env::var("ZWAAN_LIVE_NGL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let ncmoe: i32 = std::env::var("ZWAAN_LIVE_NCMOE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    let engine = NativeEngine::open_with_implementation(
        zwaan_core::engine::EngineImplementation::Reference,
        &EngineParams {
            quiet_logs: true,
            enable_timing: true,
        },
    )
    .expect("open libzwaan_engine (reference)");
    let devs = engine.discover_devices().expect("discover_devices");
    let gpu_pci = devs
        .iter()
        .find(|d| !d.pci_bus_id.is_empty())
        .map(|d| d.pci_bus_id.clone());

    // 1. Repeated load/unload cycle (2x)
    for _ in 0..2 {
        let m_tmp = engine
            .load_model(
                &model_path,
                &ModelParams {
                    n_gpu_layers: ngl,
                    n_cpu_moe: ncmoe,
                    pci_bus_id: gpu_pci.clone(),
                    ..ModelParams::default()
                },
            )
            .expect("repeated load_model");
        assert!(m_tmp.info().expect("info").n_layers > 0);
    }

    let model = engine
        .load_model(
            Path::new(&model_path),
            &ModelParams {
                n_gpu_layers: ngl,
                n_cpu_moe: ncmoe,
                pci_bus_id: gpu_pci.clone(),
                ..ModelParams::default()
            },
        )
        .expect("load model");
    let toks = model
        .tokenize(
            "Calibration beacon ZETA-4092. Repeat the beacon:",
            true,
            false,
        )
        .expect("tokenize");
    assert!(toks.len() >= 8);

    // 2. Regression: RTLD_LOCAL TLS propagation across libargus_engine.so -> libllama.so
    // Opening via Rust libloading uses RTLD_LOCAL; with auto_policy=true and kv_offload=false (-nkvo),
    // libllama.so MUST receive ZwaanConfig and register S1/K1 KV cells (kv_total_cells > 0).
    {
        let cp_s1 = ContextParams {
            n_ctx: 1024,
            n_batch: 1024,
            n_ubatch: 256,
            n_threads: 2,
            n_threads_batch: 4,
            kv_offload: false,
            kv_type_k: KvDtype::Q8_0,
            kv_type_v: KvDtype::Q8_0,
            auto_policy: true,
            prefill_mode: PrefillMode::BatchMajor,
            pci_bus_id: gpu_pci.clone(),
            ..ContextParams::default()
        };
        let mut ctx_s1 = model.create_context(&cp_s1).expect("create S1 context");
        ctx_s1.eval_prefill(0, &toks, 0, true).expect("S1 prefill");
        let tel_s1 = ctx_s1.telemetry().expect("S1 telemetry");
        assert!(
            tel_s1.kv_total_cells > 0,
            "RTLD_LOCAL TLS regression: auto_policy=true + kv_offload=false did not reach libllama (kv_total_cells=0)"
        );
    }

    // 3. Regression: Gemma SWA bounded KV allocation (cp.swa_full = false) at 32K context.
    // Before 22422b5, 32K Q8_0 on Gemma-4 tried to allocate ~3.4 GiB full-context SWA KV and OOMed 4 GB GPUs.
    {
        let cp_swa = ContextParams {
            n_ctx: 32768,
            n_batch: 1024,
            n_ubatch: 512,
            n_threads: 2,
            n_threads_batch: 4,
            kv_offload: true,
            kv_type_k: KvDtype::Q8_0,
            kv_type_v: KvDtype::Q8_0,
            auto_policy: true,
            prefill_mode: PrefillMode::BatchMajor,
            pci_bus_id: gpu_pci.clone(),
            ..ContextParams::default()
        };
        let mut ctx_swa = model
            .create_context(&cp_swa)
            .expect("32K SWA context must fit cleanly with cp.swa_full=false");
        ctx_swa
            .eval_prefill(0, &toks, 0, true)
            .expect("32K SWA prefill");
        let _tok = ctx_swa
            .sample_next(-1, &SamplingParams::default(), &[])
            .expect("32K SWA sample");
    }

    // 4. NativeContext: Send + !Sync cross-thread migration (T1 create -> T2 exec/cancel/rollback -> T4 drop).
    let vram_before_migrate = engine
        .discover_devices()
        .ok()
        .and_then(|ds| {
            ds.into_iter()
                .find(|d| d.total_vram_bytes > 0)
                .map(|d| d.free_vram_bytes)
        })
        .unwrap_or(0);

    let cp_mig = ContextParams {
        n_ctx: 2048,
        n_batch: 2048,
        n_ubatch: 512,
        n_threads: 2,
        n_threads_batch: 4,
        kv_offload: true,
        kv_type_k: KvDtype::Q8_0,
        kv_type_v: KvDtype::Q8_0,
        auto_policy: true,
        prefill_mode: PrefillMode::LayerMajorP3,
        pci_bus_id: gpu_pci.clone(),
        ..ContextParams::default()
    };

    // Thread 1: create context, run baseline prefill, verify logits generation counter, then Send to T2.
    let m_t1 = model.clone();
    let toks_t1 = toks.clone();
    let cp_t1 = cp_mig.clone();
    let (migrated_ctx, baseline_tok, baseline_logits_top) = thread::spawn(move || {
        let mut ctx = m_t1.create_context(&cp_t1).expect("T1 create_context");
        ctx.eval_prefill(0, &toks_t1, 0, true).expect("T1 prefill");
        let (tok, top_val, gen1) = {
            let v = ctx.logits_view(-1).expect("T1 logits");
            let t = v.argmax().expect("T1 argmax");
            (t, v.as_slice()[t as usize], v.generation())
        };
        // Borrowed logits generation counter MUST advance monotonically on every mutating call.
        ctx.eval_decode(0, tok, toks_t1.len() as i32, true)
            .expect("T1 decode");
        let gen2 = ctx.logits_view(-1).expect("T1 logits2").generation();
        assert!(
            gen2 > gen1,
            "logits generation did not advance: {gen1} -> {gen2}"
        );
        ctx.reset().expect("T1 reset");
        (ctx, tok, top_val)
    })
    .join()
    .expect("join T1");

    // Thread 2: intentionally perturb Thread 2's TLS with an unrelated opposite-config context first,
    // then run prefill, mid-prefill cancel (triggered from Thread 3!), rollback, telemetry & bit-exact recovery!
    let m_t2 = model.clone();
    let toks_t2 = toks.clone();
    let migrated_for_drop = thread::spawn(move || {
        // Perturb T2 TLS with opposite config (auto_policy=false, BatchMajor, no PCI)
        {
            let cp_noise = ContextParams {
                n_ctx: 256,
                n_batch: 256,
                n_ubatch: 128,
                kv_offload: true,
                auto_policy: false,
                prefill_mode: PrefillMode::BatchMajor,
                pci_bus_id: None,
                ..ContextParams::default()
            };
            let _noise = m_t2.create_context(&cp_noise).expect("T2 noise ctx");
        }

        let mut ctx = migrated_ctx;
        ctx.eval_prefill(0, &toks_t2, 0, true)
            .expect("T2 migrated prefill");
        let (t2_tok, t2_top_val) = {
            let v = ctx.logits_view(-1).expect("T2 logits");
            let t = v.argmax().expect("T2 argmax");
            (t, v.as_slice()[t as usize])
        };
        assert_eq!(
            t2_tok, baseline_tok,
            "cross-thread migrated greedy token diverged"
        );
        assert!(
            (t2_top_val - baseline_logits_top).abs() < 1e-3,
            "cross-thread migrated top logit diverged: {t2_top_val} vs {baseline_logits_top}"
        );

        let tel = ctx.telemetry().expect("T2 telemetry");
        assert!(!tel.context_invalid);
        assert_eq!(tel.eval_prefill_calls, 2);
        assert!(tel.vram_total_bytes > 0);

        // Trigger mid-prefill cancel from Thread 3 while Thread 2 runs migrated context
        ctx.reset().expect("T2 reset before cancel");
        let mut long_toks = Vec::with_capacity(1400);
        while long_toks.len() < 1400 {
            long_toks.extend_from_slice(&toks_t2);
        }
        long_toks.truncate(1400);
        let tok_cancel = ctx.cancel_token();
        let bg = tok_cancel.clone();
        let t3 = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            bg.cancel();
        });
        let cres = ctx.eval_prefill(0, &long_toks, 0, true);
        t3.join().expect("join T3");
        assert!(matches!(
            cres,
            Err(EngineError::Native {
                status: EngineStatus::Cancelled,
                ..
            })
        ));
        assert!(!ctx.is_invalid());
        tok_cancel.reset();
        ctx.eval_prefill(0, &toks_t2, 0, true)
            .expect("T2 post-cancel recovery");
        let rec_tok = ctx
            .sample_next(-1, &SamplingParams::default(), &[])
            .expect("T2 post-cancel sample");
        assert_eq!(rec_tok, baseline_tok);
        ctx
    })
    .join()
    .expect("join T2");

    // Thread 4: Drop migrated context on yet another thread!
    thread::spawn(move || {
        drop(migrated_for_drop);
    })
    .join()
    .expect("join T4 drop");

    let vram_after_migrate = engine
        .discover_devices()
        .ok()
        .and_then(|ds| {
            ds.into_iter()
                .find(|d| d.total_vram_bytes > 0)
                .map(|d| d.free_vram_bytes)
        })
        .unwrap_or(0);
    if vram_before_migrate > 0 && vram_after_migrate > 0 {
        let delta_mib =
            (vram_before_migrate as i64 - vram_after_migrate as i64).abs() as f64 / 1_048_576.0;
        assert!(
            delta_mib < 64.0,
            "migrated context teardown leaked VRAM: delta={delta_mib:.1} MiB"
        );
    }

    // 5. CancelToken / NativeContext::drop race stress test (concurrent cancel hammering during Drop).
    let cp_tiny = ContextParams {
        n_ctx: 256,
        n_batch: 256,
        n_ubatch: 128,
        kv_offload: true,
        auto_policy: false,
        prefill_mode: PrefillMode::BatchMajor,
        ..ContextParams::default()
    };
    for _ in 0..8 {
        let ctx = model.create_context(&cp_tiny).expect("race ctx");
        let cancel = ctx.cancel_token();
        let hammer = thread::spawn(move || {
            for _ in 0..2000 {
                cancel.cancel();
            }
        });
        thread::yield_now();
        drop(ctx);
        hammer.join().expect("join cancel hammer");
    }
}

fn loaded_images_contain_libllama() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/maps")
            .expect("read /proc/self/maps")
            .contains("libllama")
    }
    #[cfg(target_os = "macos")]
    {
        use std::ffi::CStr;
        extern "C" {
            fn _dyld_image_count() -> u32;
            fn _dyld_get_image_name(image_index: u32) -> *const std::os::raw::c_char;
        }
        // SAFETY: dyld APIs return static NUL-terminated image names valid while images remain loaded; pointers are null-checked.
        unsafe {
            let count = _dyld_image_count();
            for i in 0..count {
                let ptr = _dyld_get_image_name(i);
                if !ptr.is_null() {
                    if let Ok(name) = CStr::from_ptr(ptr).to_str() {
                        if name.contains("libllama") {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        false
    }
}

#[test]
#[ignore = "requires ZWAAN_G3_NATIVE_MODEL and a built native engine"]
fn g3_native_engine_end_to_end_zero_libllama() {
    use zwaan_core::engine::EngineImplementation;

    let model_path = PathBuf::from(
        std::env::var_os("ZWAAN_G3_NATIVE_MODEL")
            .or_else(|| std::env::var_os("ARGUS_G3_NATIVE_MODEL"))
            .expect(
                "ZWAAN_G3_NATIVE_MODEL must point to a local Qwen2 GGUF for the native live test",
            ),
    );
    assert!(
        model_path.is_file(),
        "Model fixture missing: {}",
        model_path.display()
    );
    let gpu_layers: i32 = std::env::var("ZWAAN_G3_NATIVE_NGL")
        .map(|value| {
            value
                .parse()
                .expect("ZWAAN_G3_NATIVE_NGL must be an integer")
        })
        .unwrap_or(99);
    assert!(gpu_layers >= 0, "ZWAAN_G3_NATIVE_NGL must be nonnegative");
    let engine = NativeEngine::open_with_implementation(
        EngineImplementation::Native,
        &EngineParams {
            quiet_logs: true,
            enable_timing: true,
        },
    )
    .expect("open libzwaan_native_engine");

    // 1. Capabilities report zwaan_native (or legacy argus_native) and process memory contains ZERO libllama.so
    let caps = engine.capabilities().expect("native capabilities");
    assert!(
        caps.implementation_name == "zwaan_native" || caps.implementation_name == "argus_native",
        "unexpected native implementation_name: {}",
        caps.implementation_name
    );
    assert!(
        !loaded_images_contain_libllama(),
        "libllama must NOT be loaded in process memory when running native backend!"
    );

    // 2. Unsupported architecture must return EngineStatus::Unsupported (zero silent fallback)
    if let Ok(other_model) = std::env::var("ZWAAN_G3_UNSUPPORTED_MODEL") {
        let err = engine
            .load_model(Path::new(&other_model), &ModelParams::default())
            .err()
            .expect("unsupported model must fail cleanly");
        assert!(
            matches!(
                err,
                EngineError::Native {
                    status: EngineStatus::Unsupported,
                    ..
                }
            ),
            "expected Unsupported for non-Qwen2 model, got {err:?}"
        );
    }

    // 3. Load Qwen2.5-0.5B natively, check metadata, tokenize, prefill, greedy decode & thread migration
    let model = engine
        .load_model(
            &model_path,
            &ModelParams {
                n_gpu_layers: gpu_layers,
                ..ModelParams::default()
            },
        )
        .expect("load Qwen2.5 via libzwaan_native_engine");
    let info = model.info().expect("model info");
    assert_eq!(info.arch_name, "qwen2");
    assert_eq!(info.n_layers, 24);
    assert!(info.has_chat_template);

    let prompt = "Explain in one clear sentence why memory bandwidth limits LLM token generation:";
    let toks = model
        .tokenize(prompt, true, false)
        .expect("native tokenize");
    assert_eq!(
        toks,
        vec![
            840, 20772, 304, 825, 2797, 11652, 3170, 4938, 33394, 13388, 444, 10994, 3950, 9471, 25
        ]
    );

    let cp = ContextParams {
        n_ctx: 512,
        n_batch: 256,
        n_ubatch: 256,
        kv_offload: gpu_layers > 0,
        flash_attn: true,
        kv_type_k: KvDtype::F16,
        kv_type_v: KvDtype::F16,
        ..ContextParams::default()
    };
    let mut ctx = model.create_context(&cp).expect("create native context");
    ctx.eval_prefill(0, &toks, 0, true).expect("native prefill");

    // Invalid sampling parameters must be rejected explicitly
    let bad_sample = ctx.sample_next(
        -1,
        &SamplingParams {
            temperature: -0.5,
            ..SamplingParams::default()
        },
        &[],
    );
    assert!(matches!(
        bad_sample,
        Err(EngineError::Native {
            status: EngineStatus::InvalidArgument,
            ..
        })
    ));

    // Stochastic sampling determinism with explicit per-sequence seed (Z1.0)
    let stoch = SamplingParams {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.05,
        repeat_penalty: 1.1,
        repeat_last_n: 16,
        seed: 12345,
    };
    let st_a = ctx
        .sample_next(-1, &stoch, &toks)
        .expect("stochastic sample A");
    ctx.seq_set_seed(0, 12345).expect("reseed seq 0");
    let st_b = ctx
        .sample_next(-1, &stoch, &toks)
        .expect("stochastic sample B");
    assert_eq!(
        st_a, st_b,
        "identical seed must reproduce stochastic sample"
    );

    // Greedy token 0 must match golden 330 (with greedy fast path)
    let tok0 = ctx
        .sample_next(-1, &SamplingParams::default(), &[])
        .expect("native greedy sample");
    assert_eq!(tok0, 330);

    // Move context to a different OS thread, decode 5 tokens, rollback, verify recovery
    let toks_len = toks.len() as i32;
    let ctx_back = thread::spawn(move || {
        let mut c = ctx;
        let mut cur = tok0;
        for pos in (toks_len..).take(5) {
            c.eval_decode(0, cur, pos, true)
                .expect("migrated native decode");
            cur = c
                .sample_next(-1, &SamplingParams::default(), &[])
                .expect("migrated native sample");
        }
        assert_eq!(c.kv_seq_pos_max(0).expect("pos_max"), toks_len + 4);
        c.kv_rollback(0, toks_len, -1).expect("tail rollback");
        assert_eq!(
            c.kv_seq_pos_max(0).expect("pos_max after rollback"),
            toks_len - 1
        );
        c
    })
    .join()
    .expect("join native migration thread");

    // Multi-sequence Z1.1 single-graph batched execution on shared weights
    {
        drop(ctx_back);
        let m_cp = ContextParams { n_seq_max: 2, ..cp };
        let mut mctx = model
            .create_context(&m_cp)
            .expect("create multi-seq context");
        let seq1 = mctx.seq_create(None).expect("create seq 1");
        assert_eq!(seq1, 1);
        let p2 = "List the first three prime numbers:";
        let toks2 = model.tokenize(p2, true, false).expect("tokenize p2");

        // Serial reference for p2 on seq 1 alone
        mctx.eval_prefill(seq1, &toks2, 0, true)
            .expect("prefill seq1");
        let p2_tok0 = mctx
            .sample_next(-1, &SamplingParams::default(), &[])
            .expect("sample seq1");
        mctx.seq_reset(seq1).expect("reset seq1");

        // Batched prefill (interleaved tokens from seq 0 and seq 1 in one eval_batch graph)
        let mut b_toks = Vec::with_capacity(toks.len() + toks2.len());
        let mut b_pos = Vec::with_capacity(toks.len() + toks2.len());
        let mut b_seqs = Vec::with_capacity(toks.len() + toks2.len());
        let mut b_mask = Vec::with_capacity(toks.len() + toks2.len());
        for (i, &t) in toks.iter().enumerate() {
            b_toks.push(t);
            b_pos.push(i as i32);
            b_seqs.push(0);
            b_mask.push(u8::from(i + 1 == toks.len()));
        }
        for (i, &t) in toks2.iter().enumerate() {
            b_toks.push(t);
            b_pos.push(i as i32);
            b_seqs.push(seq1);
            b_mask.push(u8::from(i + 1 == toks2.len()));
        }
        mctx.eval_batch(&b_toks, &b_pos, Some(&b_seqs), Some(&b_mask))
            .expect("batched multi-seq eval_batch");
        let got0 = mctx
            .sample_next(0, &SamplingParams::default(), &[])
            .expect("batched seq 0 sample");
        let got1 = mctx
            .sample_next(1, &SamplingParams::default(), &[])
            .expect("batched seq 1 sample");
        assert_eq!(got0, tok0);
        assert_eq!(got1, p2_tok0);
        assert_eq!(mctx.kv_seq_pos_max(0).unwrap(), (toks.len() as i32) - 1);
        assert_eq!(mctx.kv_seq_pos_max(seq1).unwrap(), (toks2.len() as i32) - 1);

        // Destroying seq1 reclaims ID while seq 0 remains intact
        mctx.seq_destroy(seq1).expect("destroy seq1");
        assert_eq!(mctx.kv_seq_pos_max(0).unwrap(), (toks.len() as i32) - 1);
        let reused = mctx.seq_create(None).expect("reuse seq1 slot");
        assert_eq!(reused, 1);
    }

    // Re-verify still zero libllama after full end-to-end execution
    assert!(!loaded_images_contain_libllama());
}
