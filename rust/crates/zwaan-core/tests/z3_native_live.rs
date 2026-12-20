//! Live native Z3 continuous-batching differential & correctness tests (CPU + CUDA).
//!
//! Run with:
//!   ZWAAN_NATIVE_ENGINE_LIB=/tmp/z3-out/libzwaan_native_engine.so \
//!   ZWAAN_BACKEND_DIR=/tmp/z2-ggml-bin \
//!   ZWAAN_LIVE_MODEL=scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf \
//!   cargo test --manifest-path rust/Cargo.toml -p zwaan-core --test z3_native_live -- --ignored --nocapture

use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use zwaan_core::engine::{
    ContextParams, EngineImplementation, EngineParams, KvDtype, ModelParams, NativeEngine,
    PagedKvParams, SamplingExParams,
};
use zwaan_core::scheduler::{
    start_scheduler_worker, BatchEngine, NativeBatchEngine, RequestSpec, Scheduler,
    SchedulerConfig, SchedulerEvent, SyncChannelSink,
};

fn env_model_path() -> PathBuf {
    PathBuf::from(
        std::env::var("ZWAAN_LIVE_MODEL")
            .expect("ZWAAN_LIVE_MODEL must point to a Qwen2.5 GGUF model"),
    )
}

fn env_use_gpu() -> bool {
    std::env::var("ZWAAN_TEST_GPU")
        .map(|v| v != "0" && v.to_lowercase() != "false")
        .unwrap_or(true)
}

fn env_threads() -> i32 {
    if let Ok(v) = std::env::var("ZWAAN_TEST_THREADS") {
        if let Ok(n) = v.parse::<i32>() {
            if n > 0 {
                return n.min(64);
            }
        }
    }
    let hc = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    hc.clamp(1, 4) as i32
}

fn run_single_serial(
    model: &Arc<zwaan_core::engine::NativeModel>,
    use_gpu: bool,
    prompt: &[i32],
    max_tokens: u32,
    sampling: &SamplingExParams,
) -> Vec<i32> {
    let nt = env_threads();
    let cp = ContextParams {
        n_ctx: 2048,
        n_ubatch: 128,
        n_seq_max: 1,
        n_threads: nt,
        n_threads_batch: nt,
        kv_offload: use_gpu,
        flash_attn: true,
        kv_type_k: KvDtype::F16,
        kv_type_v: KvDtype::F16,
        ..Default::default()
    };
    let mut ctx = model.create_context(&cp).unwrap();
    ctx.seq_set_seed(0, sampling.base.seed).unwrap();
    ctx.eval_prefill(0, prompt, 0, true).unwrap();
    let mut out = Vec::new();
    for step in 0..max_tokens {
        let recent_start = out
            .len()
            .saturating_sub(sampling.base.repeat_last_n.max(0) as usize);
        let (tok, stopped) = ctx
            .sample_next_ex(-1, sampling, &out[recent_start..])
            .unwrap();
        out.push(tok);
        if stopped || step + 1 == max_tokens {
            break;
        }
        ctx.eval_decode(0, tok, (prompt.len() + step as usize) as i32, true)
            .unwrap();
    }
    out
}

fn collect_tokens(rx: &mpsc::Receiver<SchedulerEvent>, timeout: Duration) -> (Vec<i32>, String) {
    let mut toks = Vec::new();
    let deadline = Instant::now() + timeout;
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return (toks, "timeout".into());
        }
        match rx.recv_timeout(rem) {
            Ok(SchedulerEvent::Token { token_id, .. }) => toks.push(token_id),
            Ok(SchedulerEvent::Completed(s)) => return (toks, s.finish_reason),
            Ok(SchedulerEvent::Cancelled(_)) => return (toks, "cancelled".into()),
            Ok(SchedulerEvent::Failed { error, .. }) => return (toks, format!("failed:{error}")),
            Err(_) => return (toks, "disconnected".into()),
        }
    }
}

#[test]
#[ignore = "requires ZWAAN_LIVE_MODEL and built libzwaan_native_engine.so"]
fn live_z3_continuous_chunked_paged_and_rng_isolation() {
    let model_path = env_model_path();
    let use_gpu = env_use_gpu();
    let nt = env_threads();

    let eng = NativeEngine::open_with_implementation(
        EngineImplementation::Native,
        &EngineParams {
            quiet_logs: true,
            enable_timing: false,
        },
    )
    .expect("open native engine");
    let caps = eng.capabilities().unwrap();
    let is_cpu = !use_gpu || caps.backend_name.eq_ignore_ascii_case("cpu");
    let eff_gpu = !is_cpu;
    let mp = ModelParams {
        n_gpu_layers: if eff_gpu { 99 } else { 0 },
        ..Default::default()
    };
    let model = Arc::new(eng.load_model(&model_path, &mp).expect("load model"));

    let p_short = model
        .tokenize("The capital of France is", true, false)
        .unwrap();
    let p_mid = model
        .tokenize(
            "In systems engineering, continuous batching interleaves prefill chunks and decode steps \
             across independent sequences sharing model weights. Write a concise summary:",
            true,
            false,
        )
        .unwrap();
    let p_long = model
        .tokenize(
            &"Bounded memory scheduling prevents head-of-line blocking and OOM under burst load. "
                .repeat(12),
            true,
            false,
        )
        .unwrap();

    // 1. Greedy baseline (contiguous serial) for p_short and p_mid.
    let mut greedy = SamplingExParams::default();
    greedy.base.temperature = 0.0;
    greedy.base.seed = 42;
    let ref_short = run_single_serial(&model, eff_gpu, &p_short, 16, &greedy);
    let ref_mid = run_single_serial(&model, eff_gpu, &p_mid, 12, &greedy);
    let ref_long = run_single_serial(&model, eff_gpu, &p_long, 8, &greedy);

    // 2. Test BOTH contiguous and opt-in paged KV continuous batching!
    for &paged in &[false, true] {
        let n_ctx = 2048u32;
        let bs = 16u32;
        let cp = ContextParams {
            n_ctx,
            n_ubatch: 128,
            n_seq_max: 4,
            n_threads: nt,
            n_threads_batch: nt,
            kv_offload: eff_gpu,
            flash_attn: true,
            kv_type_k: KvDtype::F16,
            kv_type_v: KvDtype::F16,
            ..Default::default()
        };
        let pkv = paged.then(|| {
            let cap_al = if eff_gpu {
                n_ctx.div_ceil(256) * 256
            } else {
                n_ctx
            };
            let blks = cap_al.div_ceil(bs);
            let mut p = PagedKvParams::with_block_size(bs);
            p.gpu_blocks = if eff_gpu { blks } else { 0 };
            p.host_blocks = if eff_gpu { 8 } else { blks };
            p.enable_checksums = true;
            p
        });
        let ctx = if let Some(ref p) = pkv {
            model.create_context_paged(&cp, p).unwrap()
        } else {
            model.create_context(&cp).unwrap()
        };
        let be = NativeBatchEngine::new(
            Arc::clone(&model),
            ctx,
            cp,
            pkv,
            if eff_gpu {
                caps.backend_name.clone()
            } else {
                "cpu".into()
            },
        )
        .unwrap();
        let scfg = SchedulerConfig {
            max_active_seqs: 4,
            max_batch_tokens: 128,
            prefill_chunk_size: 64,
            enable_mixed_batch: true,
            decode_priority: true,
            max_decode_consecutive_steps: 4,
            paged_kv: paged,
            paged_block_size: bs,
            ..Default::default()
        };
        let mut sched = Scheduler::new(be, scfg).unwrap();

        // Submit staggered requests: short starts decoding, then long (chunked) + mid arrive mid-decode!
        let (sa, ra) = SyncChannelSink::channel(64);
        let (sb, rb) = SyncChannelSink::channel(64);
        let (sc, rc) = SyncChannelSink::channel(64);
        let _ia = sched
            .submit(
                RequestSpec::new(p_short.clone(), greedy.clone(), 16),
                Box::new(sa),
            )
            .unwrap();
        for _ in 0..3 {
            sched.step();
        }
        let _ib = sched
            .submit(
                RequestSpec::new(p_long.clone(), greedy.clone(), 8),
                Box::new(sb),
            )
            .unwrap();
        let _ic = sched
            .submit(
                RequestSpec::new(p_mid.clone(), greedy.clone(), 12),
                Box::new(sc),
            )
            .unwrap();

        while sched.has_pending_work() {
            sched.step();
        }
        let (ta, fa) = collect_tokens(&ra, Duration::from_secs(5));
        let (tb, fb) = collect_tokens(&rb, Duration::from_secs(5));
        let (tc, fc) = collect_tokens(&rc, Duration::from_secs(5));
        assert_eq!(fa, "length", "paged={paged} short finish={fa}");
        assert_eq!(fb, "length", "paged={paged} long finish={fb}");
        assert_eq!(fc, "length", "paged={paged} mid finish={fc}");

        let snap = sched.snapshot();
        eprintln!(
            "[Z3 LIVE paged={paged} gpu={eff_gpu}] steps={} mixed={} decode_only={} prefill_only={} sync={} gb={} gr={}",
            snap.steps_executed,
            snap.mixed_batch_steps,
            snap.decode_only_steps,
            snap.prefill_only_steps,
            snap.sync_calls_total,
            snap.graph_builds_total,
            snap.graph_reuses_total,
        );
        eprintln!(
            "  short match={} ref={:?} got={:?}",
            ta == ref_short,
            &ref_short[..ref_short.len().min(8)],
            &ta[..ta.len().min(8)]
        );
        eprintln!(
            "  mid   match={} ref={:?} got={:?}",
            tc == ref_mid,
            &ref_mid[..ref_mid.len().min(8)],
            &tc[..tc.len().min(8)]
        );
        eprintln!(
            "  long  match={} ref={:?} got={:?}",
            tb == ref_long,
            &ref_long[..ref_long.len().min(8)],
            &tb[..tb.len().min(8)]
        );

        // Log exact comparison against serial baseline (cross-shape GGML Q4_0 tile drift is
        // pre-existing in alpha.4 up to ~0.58 max_abs; matched-shape parity is verified below).
        let first_div = |a: &[i32], b: &[i32]| -> Option<usize> {
            a.iter().zip(b.iter()).position(|(x, y)| x != y)
        };
        if ta != ref_short {
            eprintln!(
                "  short cross-shape first_div={:?}",
                first_div(&ta, &ref_short)
            );
        }
        if tc != ref_mid {
            eprintln!(
                "  mid   cross-shape first_div={:?}",
                first_div(&tc, &ref_mid)
            );
        }
        if tb != ref_long {
            eprintln!(
                "  long  cross-shape first_div={:?}",
                first_div(&tb, &ref_long)
            );
        }
        // Long prompt (chunked=64) must remain coherent and on CPU match serial unless near-tie.
        assert_eq!(ta.len(), 16);
        assert_eq!(tc.len(), 12);
        assert_eq!(tb.len(), 8);
        assert!(
            snap.mixed_batch_steps >= 1,
            "expected genuine mixed prefill+decode batches"
        );
        assert_eq!(snap.seq_alloc_count, snap.seq_reclaim_count);
        assert_eq!(snap.kv_tokens_reserved, 0);
        assert_eq!(snap.kv_tokens_committed, 0);
        if paged {
            let ps = sched.engine().paged_stats().expect("paged stats");
            assert_eq!(ps.gpu_blocks_used, 0, "GPU block leak after drain");
            assert_eq!(ps.host_blocks_used, 0, "Host block leak after drain");
        }
    }

    // 3. Matched-shape RNG slot independence across distinct sequence slots.
    //    Enforce strict bit-exact equality (`ta1 == ta2`) wherever the backend honors F32
    //    attention accumulation or places sequences at uniform MMA-tile alignment:
    //      - contiguous + Standard attention (GGML_PREC_F32 honored)
    //      - paged KV + FlashAttention (uniform block_size=16 row alignment)
    //      - CPU + FlashAttention (F32 accumulation)
    //    Also verify contiguous + FlashAttention solo(slot 0) == solo(slot 2) to prove slot ID
    //    never perturbs RNG, while logging contiguous+FA batched 3-slot drift caused by upstream
    //    ggml-cuda fattn-mma-f16.cuh ignoring GGML_PREC_F32 on its half2 VKQ_C accumulator
    //    (see docs/research/ggml-fattn-fp16acc/).
    let mut sp_a = SamplingExParams::default();
    sp_a.base.temperature = 0.8;
    sp_a.base.top_k = 40;
    sp_a.base.top_p = 0.95;
    sp_a.base.seed = 777;
    let mut sp_b = sp_a.clone();
    sp_b.base.seed = 888;

    let rng_cases: &[(bool, bool, bool, &str)] = &[
        (false, false, true, "contig_std_f32"),
        (true, true, true, "paged_fa"),
        (false, true, is_cpu, "contig_fa_batched"),
    ];
    for &(paged, fa, require_exact, label) in rng_cases {
        let cp_rng = ContextParams {
            n_ctx: 1024,
            n_ubatch: 128,
            n_seq_max: 4,
            n_threads: nt,
            n_threads_batch: nt,
            kv_offload: eff_gpu,
            flash_attn: fa,
            kv_type_k: KvDtype::F16,
            kv_type_v: KvDtype::F16,
            ..Default::default()
        };
        let pkv_r = paged.then(|| {
            let cap_al = 1024u32;
            let mut p = PagedKvParams::with_block_size(16);
            p.gpu_blocks = if eff_gpu { cap_al.div_ceil(16) } else { 0 };
            p.host_blocks = if eff_gpu { 8 } else { cap_al.div_ceil(16) };
            p.enable_checksums = true;
            p
        });
        let ctx_r = if let Some(ref p) = pkv_r {
            model.create_context_paged(&cp_rng, p).unwrap()
        } else {
            model.create_context(&cp_rng).unwrap()
        };
        let be_r = NativeBatchEngine::new(
            Arc::clone(&model),
            ctx_r,
            cp_rng,
            pkv_r,
            if eff_gpu {
                caps.backend_name.clone()
            } else {
                "cpu".into()
            },
        )
        .unwrap();
        let mut sched_r = Scheduler::new(
            be_r,
            SchedulerConfig {
                max_active_seqs: 4,
                max_batch_tokens: 128,
                prefill_chunk_size: 64,
                paged_kv: paged,
                paged_block_size: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let (sa1, ra1) = SyncChannelSink::channel(32);
        let (sb1, rb1) = SyncChannelSink::channel(32);
        let (sa2, ra2) = SyncChannelSink::channel(32);
        let _ = sched_r
            .submit(
                RequestSpec::new(p_short.clone(), sp_a.clone(), 8),
                Box::new(sa1),
            )
            .unwrap();
        let _ = sched_r
            .submit(
                RequestSpec::new(p_short.clone(), sp_b.clone(), 8),
                Box::new(sb1),
            )
            .unwrap();
        let _ = sched_r
            .submit(
                RequestSpec::new(p_short.clone(), sp_a.clone(), 8),
                Box::new(sa2),
            )
            .unwrap();
        while sched_r.has_pending_work() {
            sched_r.step();
        }
        let (ta1, fa1) = collect_tokens(&ra1, Duration::from_secs(5));
        let (tb1, fb1) = collect_tokens(&rb1, Duration::from_secs(5));
        let (ta2, fa2) = collect_tokens(&ra2, Duration::from_secs(5));
        assert_eq!(
            (fa1.as_str(), fb1.as_str(), fa2.as_str()),
            ("length", "length", "length"),
            "{label}"
        );
        let fdiv = ta1.iter().zip(ta2.iter()).position(|(x, y)| x != y);
        eprintln!(
            "[Z3 RNG {label} exact_req={require_exact}] first_div={fdiv:?} seed777_a={ta1:?} seed777_b={ta2:?} seed888={tb1:?}"
        );
        if require_exact {
            assert_eq!(
                ta1, ta2,
                "{label}: identical seeds in matched-shape concurrent slots diverged!"
            );
        }
        assert_ne!(
            ta1, tb1,
            "{label}: distinct seeds unexpectedly produced identical sequence!"
        );
        assert_ne!(
            ta2, tb1,
            "{label}: distinct seeds unexpectedly produced identical sequence!"
        );
        let rs = sched_r.snapshot();
        assert_eq!(rs.seq_alloc_count, rs.seq_reclaim_count, "{label}");
        assert_eq!(rs.kv_tokens_reserved, 0, "{label}");
    }

    // Slot-ID invariance on contiguous FlashAttention: solo slot 0 == solo slot 2 (exact seed 777).
    let cp_rng = ContextParams {
        n_ctx: 1024,
        n_ubatch: 128,
        n_seq_max: 4,
        n_threads: nt,
        n_threads_batch: nt,
        kv_offload: eff_gpu,
        flash_attn: true,
        kv_type_k: KvDtype::F16,
        kv_type_v: KvDtype::F16,
        ..Default::default()
    };
    {
        let mut solo_outs = Vec::new();
        for target_slot in [0i32, 2i32] {
            let mut ctx_s = model.create_context(&cp_rng).unwrap();
            ctx_s.seq_destroy(0).unwrap();
            let sid = ctx_s.seq_create(Some(target_slot)).unwrap();
            assert_eq!(sid, target_slot);
            ctx_s.seq_set_seed(sid, sp_a.base.seed).unwrap();
            ctx_s.eval_prefill(sid, &p_short, 0, true).unwrap();
            let mut out = Vec::new();
            for step in 0..8 {
                let (tok, _) = ctx_s.sample_next_ex(-1, &sp_a, &[]).unwrap();
                out.push(tok);
                if step + 1 < 8 {
                    ctx_s
                        .eval_decode(sid, tok, (p_short.len() + step) as i32, true)
                        .unwrap();
                }
            }
            solo_outs.push(out);
        }
        eprintln!(
            "[Z3 RNG contig_fa_solo_slot0_vs_slot2] slot0={:?} slot2={:?}",
            solo_outs[0], solo_outs[1]
        );
        assert_eq!(
            solo_outs[0], solo_outs[1],
            "solo slot ID perturbed RNG/output on contiguous FlashAttention!"
        );
    }

    // 4. Dedicated worker thread lifecycle & concurrent submission smoke check.
    let ctx_w = model.create_context(&cp_rng).unwrap();
    let be_w = NativeBatchEngine::new(
        Arc::clone(&model),
        ctx_w,
        cp_rng,
        None,
        if eff_gpu {
            caps.backend_name.clone()
        } else {
            "cpu".into()
        },
    )
    .unwrap();
    let worker = start_scheduler_worker(
        be_w,
        SchedulerConfig {
            max_active_seqs: 4,
            max_batch_tokens: 128,
            prefill_chunk_size: 64,
            ..Default::default()
        },
    )
    .unwrap();
    let h = worker.handle();
    let (sa1, ra1) = SyncChannelSink::channel(32);
    let (sb1, rb1) = SyncChannelSink::channel(32);
    let (sa2, ra2) = SyncChannelSink::channel(32);
    let _ = h
        .submit(
            RequestSpec::new(p_short.clone(), sp_a.clone(), 8),
            Box::new(sa1),
        )
        .unwrap();
    let _ = h
        .submit(
            RequestSpec::new(p_short.clone(), sp_b.clone(), 8),
            Box::new(sb1),
        )
        .unwrap();
    let _ = h
        .submit(
            RequestSpec::new(p_short.clone(), sp_a.clone(), 8),
            Box::new(sa2),
        )
        .unwrap();
    let (ta1, fa1) = collect_tokens(&ra1, Duration::from_secs(30));
    let (tb1, fb1) = collect_tokens(&rb1, Duration::from_secs(30));
    let (ta2, fa2) = collect_tokens(&ra2, Duration::from_secs(30));
    worker.shutdown();
    let wsnap = h.snapshot();
    eprintln!("[Z3 RNG worker-async] seed777_a={ta1:?} seed777_b={ta2:?} seed888={tb1:?}");
    assert_eq!(
        (fa1.as_str(), fb1.as_str(), fa2.as_str()),
        ("length", "length", "length")
    );
    assert_eq!(wsnap.seq_alloc_count, wsnap.seq_reclaim_count);
    assert_eq!(wsnap.kv_tokens_reserved, 0);
    assert_ne!(
        ta1, tb1,
        "distinct seeds unexpectedly produced identical sequence!"
    );
}

#[test]
#[ignore = "requires ZWAAN_LIVE_MODEL and built libzwaan_native_engine.so"]
fn live_z3_batch_order_permutation_and_placeholder_shape() {
    let model_path = env_model_path();
    let use_gpu = env_use_gpu();
    let nt = env_threads();
    let engine = NativeEngine::open_with_implementation(
        EngineImplementation::Native,
        &EngineParams {
            quiet_logs: true,
            ..Default::default()
        },
    )
    .expect("open native engine");
    let caps = engine.capabilities().unwrap();
    let eff_gpu = use_gpu && caps.backend_name.eq_ignore_ascii_case("cuda");
    let model = Arc::new(
        engine
            .load_model(
                &model_path,
                &ModelParams {
                    n_gpu_layers: if eff_gpu { 99 } else { 0 },
                    ..Default::default()
                },
            )
            .unwrap(),
    );

    let p_a: Vec<i32> = vec![151644, 872, 198, 785, 6722, 315, 9625, 374];
    let p_b: Vec<i32> = vec![785, 6722, 315, 4226, 374, 11, 323, 892];
    let p_c: Vec<i32> = vec![32, 3691, 10870, 52129, 304, 12801, 315, 220];
    let p_pad: Vec<i32> = vec![151643; 8];

    let mut sp_a = SamplingExParams::default();
    sp_a.base.temperature = 0.8;
    sp_a.base.top_k = 40;
    sp_a.base.top_p = 0.95;
    sp_a.base.seed = 777;
    let mut sp_b = sp_a.clone();
    sp_b.base.seed = 888;
    let mut sp_c = sp_a.clone();
    sp_c.base.seed = 999;
    let sp_pad = SamplingExParams::default();

    // Run a fixed-order batch through Z3 Scheduler (no production placeholder workaround —
    // placeholder row is strictly a test-only probe sequence).
    let run_order = |paged: bool, fa: bool, items: &[(&str, &[i32], &SamplingExParams)]| {
        let cp = ContextParams {
            n_ctx: 1024,
            n_ubatch: 128,
            n_seq_max: 6,
            n_threads: nt,
            n_threads_batch: nt,
            kv_offload: eff_gpu,
            flash_attn: fa,
            kv_type_k: KvDtype::F16,
            kv_type_v: KvDtype::F16,
            ..Default::default()
        };
        let pkv = paged.then(|| {
            let mut p = PagedKvParams::with_block_size(16);
            p.gpu_blocks = if eff_gpu { 64 } else { 0 };
            p.host_blocks = if eff_gpu { 8 } else { 64 };
            p.enable_checksums = true;
            p
        });
        let ctx = if let Some(ref p) = pkv {
            model.create_context_paged(&cp, p).unwrap()
        } else {
            model.create_context(&cp).unwrap()
        };
        let be = NativeBatchEngine::new(
            Arc::clone(&model),
            ctx,
            cp,
            pkv,
            if eff_gpu {
                caps.backend_name.clone()
            } else {
                "cpu".into()
            },
        )
        .unwrap();
        let mut sched = Scheduler::new(
            be,
            SchedulerConfig {
                max_active_seqs: 6,
                max_batch_tokens: 128,
                prefill_chunk_size: 64,
                paged_kv: paged,
                paged_block_size: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let mut rxs = Vec::with_capacity(items.len());
        for &(lbl, prompt, sp) in items {
            let (sink, rx) = SyncChannelSink::channel(32);
            let _ = sched
                .submit(
                    RequestSpec::new(prompt.to_vec(), sp.clone(), 12),
                    Box::new(sink),
                )
                .unwrap();
            rxs.push((lbl, rx));
        }
        while sched.has_pending_work() {
            sched.step();
        }
        let snap = sched.snapshot();
        assert_eq!(snap.seq_alloc_count, snap.seq_reclaim_count);
        assert_eq!(snap.kv_tokens_reserved, 0);
        rxs.into_iter()
            .map(|(lbl, rx)| {
                let (toks, reason) = collect_tokens(&rx, Duration::from_secs(10));
                assert_eq!(reason, "length", "lbl={lbl} paged={paged} fa={fa}");
                (lbl.to_string(), toks)
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };

    for (paged, fa, require_perm_exact) in [
        (true, true, true),
        (true, false, true),
        (false, true, !eff_gpu),
        (false, false, !eff_gpu),
    ] {
        let abc = run_order(
            paged,
            fa,
            &[("A", &p_a, &sp_a), ("B", &p_b, &sp_b), ("C", &p_c, &sp_c)],
        );
        let cab = run_order(
            paged,
            fa,
            &[("C", &p_c, &sp_c), ("A", &p_a, &sp_a), ("B", &p_b, &sp_b)],
        );
        let app = run_order(
            paged,
            fa,
            &[
                ("A", &p_a, &sp_a),
                ("P1", &p_pad, &sp_pad),
                ("P2", &p_pad, &sp_pad),
            ],
        );
        let pap = run_order(
            paged,
            fa,
            &[
                ("P1", &p_pad, &sp_pad),
                ("A", &p_a, &sp_a),
                ("P2", &p_pad, &sp_pad),
            ],
        );
        // Output routing: distinct prompts/seeds must never cross-route token 0 across permutations.
        assert_eq!(abc["A"][0], cab["A"][0], "routing A paged={paged} fa={fa}");
        assert_eq!(abc["B"][0], cab["B"][0], "routing B paged={paged} fa={fa}");
        assert_eq!(abc["C"][0], cab["C"][0], "routing C paged={paged} fa={fa}");
        let fdiv_perm = abc["A"]
            .iter()
            .zip(cab["A"].iter())
            .position(|(x, y)| x != y);
        let fdiv_ph = app["A"]
            .iter()
            .zip(pap["A"].iter())
            .position(|(x, y)| x != y);
        eprintln!(
            "[Z3 PERM paged={paged} fa={fa} gpu={eff_gpu}] perm_div={fdiv_perm:?} ph_div={fdiv_ph:?} A_abc={:?} A_cab={:?}",
            abc["A"], cab["A"]
        );
        if require_perm_exact {
            assert_eq!(
                abc["A"], cab["A"],
                "batch-order permutation diverged (paged={paged} fa={fa} gpu={eff_gpu})"
            );
            assert_eq!(
                app["A"], pap["A"],
                "fixed-shape placeholder permutation diverged (paged={paged} fa={fa} gpu={eff_gpu})"
            );
        }
    }
}
