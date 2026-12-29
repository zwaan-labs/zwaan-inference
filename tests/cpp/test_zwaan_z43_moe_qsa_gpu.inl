// Included directly by test_zwaan_z43_moe_qsa.cpp (Z10B-20 split; zero CMakeLists change).

void test_qsa_gpu_flash_attn_and_unsupported(ggml_backend_dev_t gpu_dev) {
    std::printf("\n--- QSA GPU FlashAttention, qsa_f16_mask & Unsupported Rejection ---\n");
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_z43_qsafa_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for QSA FA fixture");
    if (!dptr) { return; }
    const std::string dir(dptr);

    // 1. Explicit unsupported-capability handling: hd=16 with FlashAttn requested must fail closed.
    {
        const std::string unsup_path = write_qwen4_qsa_fixture(dir, /*top_k=*/16, /*kpool=*/4, /*n_ctx_train=*/4096);
        WeightMaterializeOptions mo{};
        mo.n_gpu_layers = 99;
        mo.gpu_device = gpu_dev;
        std::unique_ptr<NativeWeightModel> model;
        auto lr = NativeWeightModel::load(unsup_path, mo, model);
        check(lr.ok, "load hd=16 QSA fixture: " + lr.error);
        if (lr.ok) {
            Qwen2ContextConfig cc{};
            cc.n_ctx = 256;
            cc.n_ubatch = 64;
            cc.paged_kv = true;
            cc.paged_block_size = 16;
            cc.kv_offload = true;
            cc.attn_dispatch = AttentionDispatch::FlashAttn;
            std::unique_ptr<Qwen2Runner> runner;
            auto cr = Qwen2Runner::create(*model, cc, runner);
            check(cr.status == ExecStatus::Unsupported && runner == nullptr,
                  "GPU FlashAttn on unsupported hd=16 must return Unsupported (no silent Standard fallback)");
        }
    }

    // 2. Supported GPU FlashAttention (hd=64) + Lightning Indexer (idx_dim=128, n_head=4) -> qsa_f16_mask=true.
    {
        const std::string fa_path = write_qwen4_qsa_fixture(
            dir, /*top_k=*/16, /*kpool=*/4, /*n_ctx_train=*/4096,
            /*hd=*/64, /*idx_dim=*/128, /*rsec0=*/16, /*rsec1=*/16);
        WeightMaterializeOptions mo{};
        mo.n_gpu_layers = 99;
        mo.gpu_device = gpu_dev;
        std::unique_ptr<NativeWeightModel> model;
        auto lr = NativeWeightModel::load(fa_path, mo, model);
        check(lr.ok, "load FA QSA fixture (hd=64, idx_dim=128): " + lr.error);
        if (lr.ok) {
            const std::vector<int32_t> chunks = {4, 4, 4, 4, 8, 5, 1};
            std::vector<int32_t> ref_toks;
            std::vector<float> ref_logits;
            for (int run = 0; run < 2; ++run) {
                Qwen2ContextConfig cc{};
                cc.n_ctx = 256;
                cc.n_ubatch = 64;
                cc.paged_kv = true;
                cc.paged_block_size = 16;
                cc.kv_offload = true;
                cc.attn_dispatch = AttentionDispatch::FlashAttn;
                std::unique_ptr<Qwen2Runner> runner;
                auto cr = Qwen2Runner::create(*model, cc, runner);
                check(cr.ok() && runner != nullptr, "create GPU FA QSA runner: " + cr.error);
                if (!cr.ok() || !runner) { break; }

                check(runner->stats().using_flash_attn, "GPU FA QSA runner must keep FlashAttn enabled");
                check(runner->qsa_active(), "GPU FA QSA runner must have qsa_active=true");
                check(runner->qsa_uses_f16_mask(), "GPU FA QSA runner must use qsa_f16_mask=true");
                const StateCompatDescriptor sc = runner->state_compat();
                check(sc.attn_semantics.impl == AttentionImplKind::FlashAttn &&
                      sc.attn_semantics.flash_attn_on &&
                      sc.attn_semantics.qsa_enabled,
                      "GPU FA QSA compat metadata records FlashAttn + qsa_enabled");
                check(sc.attn_semantics.effective_accum == AccumPrecision::Unknown,
                      "GPU FA effective_accum must be AccumPrecision::Unknown");
                check(evaluate_state_compatibility(sc, sc, StateTransitionKind::ReuseInPlace).compatible(),
                      "GPU FA QSA compat self-match");
                auto sc_f16 = sc;
                sc_f16.attn_semantics.effective_accum = AccumPrecision::F16;
                check(evaluate_state_compatibility(sc, sc_f16, StateTransitionKind::ReuseInPlace).verdict ==
                      StateCompatVerdict::IncompatibleAttention,
                      "GPU FA Unknown vs F16 must be IncompatibleAttention");
                auto sc_f32 = sc;
                sc_f32.attn_semantics.effective_accum = AccumPrecision::F32;
                check(evaluate_state_compatibility(sc, sc_f32, StateTransitionKind::ReuseInPlace).verdict ==
                      StateCompatVerdict::IncompatibleAttention,
                      "GPU FA Unknown vs F32 must be IncompatibleAttention");

                // First 4 steps keep (n_tokens=4, n_seqs=1, n_kv=16, n_out=1) identical while n_pool grows 1->2->3->4.
                std::vector<int32_t> out;
                uint32_t prev_buckets = runner->stats().graph_bucket_count;
                int32_t pos = 0;
                for (size_t ci = 0; ci < chunks.size(); ++ci) {
                    const int32_t ch = chunks[ci];
                    std::vector<int32_t> in(static_cast<size_t>(ch));
                    for (int32_t i = 0; i < ch; ++i) { in[static_cast<size_t>(i)] = 7 + ((pos + i) % 37); }
                    auto er = runner->eval_seq_tokens(0, in.data(), in.size(), pos, true);
                    check(er.ok(), "GPU FA QSA eval pos=" + std::to_string(pos) + ": " + er.error);
                    const uint32_t cur_buckets = runner->stats().graph_bucket_count;
                    if (ci < 4) {
                        check(cur_buckets == prev_buckets + 1,
                              "GraphShapeKey must separate qsa_n_pool steps at constant n_kv=16 (step " +
                              std::to_string(ci) + ": " + std::to_string(prev_buckets) + " -> " +
                              std::to_string(cur_buckets) + ")");
                    }
                    prev_buckets = cur_buckets;
                    pos += ch;
                    int32_t tok = -1;
                    check(runner->sample_greedy(-1, tok).ok() && tok >= 0, "GPU FA QSA sample");
                    out.push_back(tok);
                }
                const int32_t nv = runner->vocab_size();
                const float * lg = runner->logits_data();
                std::vector<float> cur_logits(lg, lg + nv);
                if (run == 0) {
                    ref_toks = out;
                    ref_logits = cur_logits;
                } else {
                    check(out == ref_toks, "GPU FA QSA deterministic greedy tokens across runs");
                    const float mad = max_abs_diff(cur_logits.data(), ref_logits.data(), static_cast<size_t>(nv));
                    check(mad == 0.0f, "GPU FA QSA bit-exact logits across runs (mad=" + std::to_string(mad) + ")");
                }
            }
            std::printf("[QSA GPU FA qsa_f16_mask=1 accum=Unknown key_sep=1 chunks=4,4,4,4,8,5,1] PASS\n");
        }
    }

    std::filesystem::remove_all(dir);
}

void test_moe_streamer_gates(const std::string & model_path, ggml_backend_dev_t gpu_dev) {
    std::printf("\n--- NativeMoEStreamer Unit & Failure Gates (%s) ---\n", model_path.c_str());
    WeightMaterializeOptions mo{};
    mo.n_gpu_layers = 99;
    mo.offload_routed_experts = false;
    mo.gpu_device = gpu_dev;
    std::unique_ptr<NativeWeightModel> model;
    auto lr = NativeWeightModel::load(model_path, mo, model);
    check(lr.ok, "load MoE model (non-expert GPU): " + lr.error);
    if (!lr.ok) { return; }

    ggml_backend_t cbe = ggml_backend_dev_init(gpu_dev, nullptr);
    check(cbe != nullptr, "init GPU backend for streamer test");
    if (!cbe) { return; }

    NativeMoEStreamer strm;
    check(strm.init(*model, gpu_dev, cbe, 128ULL << 20, nullptr) == MoEStreamStatus::Ok, "streamer init");

    // 1. OutOfBudget fail-closed check
    std::vector<MoEStreamLayerPlan> plans;
    for (int64_t il = 0; il < model->arch().n_layers; ++il) {
        MoEStreamLayerPlan lp{};
        lp.layer_idx = static_cast<int32_t>(il);
        lp.residence = MoEStreamTier::HostMmap;
        plans.push_back(lp);
    }
    MoEStreamConfig tiny_cfg{};
    tiny_cfg.vram_stage_budget_bytes = 1024; // impossibly tiny
    tiny_cfg.ring_slots = 2;
    std::string err;
    check(strm.plan_layers(plans, tiny_cfg, &err) == MoEStreamStatus::OutOfBudget, "reject OutOfBudget ring: " + err);

    // 2. InvalidLayer & duplicate layer_idx fail-closed checks
    auto bad_plans = plans;
    bad_plans[0].layer_idx = 9999;
    check(strm.plan_layers(bad_plans, tiny_cfg, &err) == MoEStreamStatus::InvalidLayer, "reject InvalidLayer");
    auto dup_plans = plans;
    dup_plans.push_back(plans[0]);
    check(strm.plan_layers(dup_plans, tiny_cfg, &err) == MoEStreamStatus::InvalidLayer, "reject duplicate layer_idx");

    // 2b. Overflow-safe ring_slots * max_layer_bytes check
    MoEStreamConfig ovf_cfg{};
    ovf_cfg.vram_stage_budget_bytes = UINT64_MAX;
    ovf_cfg.ring_slots = UINT32_MAX;
    check(strm.plan_layers(plans, ovf_cfg, &err) == MoEStreamStatus::OutOfBudget, "reject overflow ring_slots");

    // 2c. Explicit host_pin_budget_bytes == 0 allocates ZERO pinned host staging bytes
    MoEStreamConfig nopin_cfg{};
    nopin_cfg.vram_stage_budget_bytes = 1024ULL << 20;
    nopin_cfg.host_pin_budget_bytes = 0;
    nopin_cfg.ring_slots = 2;
    check(strm.plan_layers(plans, nopin_cfg, &err) == MoEStreamStatus::Ok, "plan valid ring without host pinning");
    check(strm.extended_stats().host_pin_bytes_alloc == 0, "host_pin_budget=0 allocates 0 pinned staging bytes");

    // 3. Valid double-buffered ring with explicit pinned host budget + cancel + injected transfer failure
    MoEStreamConfig ok_cfg{};
    ok_cfg.vram_stage_budget_bytes = 1024ULL << 20;
    ok_cfg.host_pin_budget_bytes = 1024ULL << 20;
    ok_cfg.ring_slots = 2;
    ok_cfg.async_prefetch = true;
    check(strm.plan_layers(plans, ok_cfg, &err) == MoEStreamStatus::Ok, "plan valid double-buffered ring: " + err);
    check(strm.enabled(), "streamer enabled");
    const uint64_t pin_once = strm.extended_stats().vram_pinned_bytes_alloc;
    check(strm.plan_layers(plans, ok_cfg, &err) == MoEStreamStatus::Ok, "re-plan valid double-buffered ring");
    check(strm.extended_stats().vram_pinned_bytes_alloc == pin_once, "re-plan resets vram_pinned_bytes_alloc");

    strm.set_fail_next_transfer_for_test(true);
    check(strm.prefetch_layer(0, &err) == MoEStreamStatus::TransferFailed, "injected transfer failure returns TransferFailed");

    strm.cancel();
    check(strm.prefetch_layer(0, &err) == MoEStreamStatus::Cancelled, "cancel returns Cancelled");
    ggml_tensor * g = nullptr, * u = nullptr, * d = nullptr, * gu = nullptr;
    check(strm.wait_layer(0, g, u, d, gu, &err) == MoEStreamStatus::Cancelled, "cancel during wait_layer returns Cancelled");
    strm.reset_cancel();

    // 4. Prefetch + wait + eviction + slot reuse roundtrip across 6 layers on 2-slot ring
    for (int32_t li = 0; li < 6; ++li) {
        check(strm.prefetch_layer(li, &err) == MoEStreamStatus::Ok, "prefetch layer " + std::to_string(li));
        if (li + 1 < 6) {
            check(strm.prefetch_layer(li + 1, &err) == MoEStreamStatus::Ok, "overlap prefetch layer " + std::to_string(li + 1));
        }
        check(strm.wait_layer(li, g, u, d, gu, &err) == MoEStreamStatus::Ok && d != nullptr,
              "wait layer " + std::to_string(li) + " returns GPU tensor");
        strm.release_layer(li);
    }

    auto xs = strm.extended_stats();
    std::printf("[STREAMER GATES] ring_slots=%u vram_stage=%llu MiB h2d=%llu MiB xfer_us=%llu wait_us=%llu overlap_us=%llu bw=%.2f GB/s events_rec=%llu events_wait=%llu\n",
                xs.active_ring_slots,
                static_cast<unsigned long long>(xs.vram_stage_bytes_alloc >> 20),
                static_cast<unsigned long long>(xs.base.dma_bytes_h2d >> 20),
                static_cast<unsigned long long>(xs.total_transfer_us),
                static_cast<unsigned long long>(xs.base.dma_wait_us),
                static_cast<unsigned long long>(xs.overlap_us),
                xs.effective_h2d_gbps,
                static_cast<unsigned long long>(xs.sync_events_recorded),
                static_cast<unsigned long long>(xs.sync_events_waited));
    check(xs.base.dma_bytes_h2d > 0 && xs.sync_events_recorded >= 4, "DMA bytes & sync events recorded");
    strm.reset();
    strm.destroy();

    // 5. Zero-usable-VRAM admission guard & vram_pinned_bytes_alloc reset on early OutOfBudget
    if (!gpu_dev) {
        check(false, "test_moe_streamer_gates requires a GPU device");
        ggml_backend_free(cbe);
        return;
    }
    NativeMoEStreamer zero_strm;
    size_t df = 0, dt = 0;
    ggml_backend_dev_memory(gpu_dev, &df, &dt);
    const uint64_t huge_reserve = (dt > 0 ? static_cast<uint64_t>(dt) : (1ULL << 40));
    check(zero_strm.init(*model, gpu_dev, cbe, huge_reserve, &err) == MoEStreamStatus::Ok, "init zero-usable-VRAM streamer");
    std::vector<MoEStreamLayerPlan> mixed_plans = plans;
    if (!mixed_plans.empty()) { mixed_plans[0].residence = MoEStreamTier::VramPinned; }
    check(zero_strm.plan_layers(mixed_plans, ok_cfg, &err) == MoEStreamStatus::OutOfBudget,
          "zero-usable-VRAM rejects streaming ring with OutOfBudget");
    check(zero_strm.extended_stats().vram_pinned_bytes_alloc == 0,
          "early OutOfBudget resets vram_pinned_bytes_alloc to 0");
    zero_strm.destroy();

    // 6. NativeMemoryEstimate includes QSA/recurrent bytes and saturates on overflow
    NativeMemoryEstimate ovf_est{};
    ovf_est.kv_cache_bytes = UINT64_MAX - 16;
    ovf_est.qsa_kpool_bytes = 64;
    ovf_est.recurrent_state_bytes = 32;
    check(ovf_est.total_vram_required() == UINT64_MAX, "total_vram_required saturates on overflow");
    NativeMemoryEstimate inc_est{};
    inc_est.recurrent_state_bytes = 4096;
    inc_est.qsa_kpool_bytes = 8192;
    check(inc_est.total_vram_required() == 12288, "total_vram_required includes recurrent + qsa_kpool bytes");
    strm.destroy(); // idempotent double-destroy check
    ggml_backend_free(cbe);
}

void bench_real_moe_model(
        const std::string &  name,
        const std::string &  model_path,
        const std::string &  prompt_text,
        int32_t              n_ctx,
        int32_t              n_gen,
        ggml_backend_dev_t   gpu_dev,
        bool                 run_stream_mode,
        uint64_t             vram_stage_budget_bytes,
        bool                 run_oracle) {
    std::printf("\n============================================================\n");
    std::printf("REAL MODEL: %s\nPATH: %s\n", name.c_str(), model_path.c_str());
    std::printf("============================================================\n");

    const auto t_load0 = std::chrono::steady_clock::now();
    WeightMaterializeOptions mo{};
    mo.n_gpu_layers = gpu_dev ? 999 : 0; // offload non-expert trunk only when a GPU device is present
    mo.offload_routed_experts = false; // routed experts stay zero-copy HostMmap (4 GB VRAM fits trunk!)
    mo.gpu_device = gpu_dev;
    mo.vram_reserve_bytes = gpu_dev ? (256ULL << 20) : 0;
    std::unique_ptr<NativeWeightModel> model;
    auto lr = NativeWeightModel::load(model_path, mo, model);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
    check(lr.ok, name + " load: " + lr.error);
    if (!lr.ok) { return; }

    const auto & arch = model->arch();
    const auto & ms = model->stats();
    std::printf("[LOAD] arch=%s layers=%lld n_exp=%lld top_k=%lld load_ms=%.1f gpu_alloc=%.1f MiB cpu_mmap=%.1f MiB rss=%llu MiB\n",
                arch_kind_name(arch.kind),
                static_cast<long long>(arch.n_layers),
                static_cast<long long>(arch.moe.n_expert),
                static_cast<long long>(arch.moe.n_expert_used),
                load_ms,
                static_cast<double>(ms.gpu_alloc_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ms.cpu_zero_copy_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(read_rss_mib()));
    std::printf("[DTYPES]");
    for (const auto & kv : arch.tensor_dtype_counts) {
        std::printf(" %s=%u", kv.first.c_str(), kv.second);
    }
    std::printf("\n");

    std::unique_ptr<ZwaanTokenizer> tok;
    std::vector<int32_t> prompt_ids;
    auto tr = ZwaanTokenizer::load(model->gguf(), tok);
    if (tr.ok && tok) {
        prompt_ids = tok->encode(prompt_text, arch.add_bos_token, false);
        std::printf("[TOKENIZER] model=%s pre=%s prompt_tokens=%zu first5=[",
                    arch.tokenizer_model.c_str(), arch.tokenizer_pre.c_str(), prompt_ids.size());
        for (size_t i = 0; i < std::min<size_t>(5, prompt_ids.size()); ++i) {
            std::printf("%s%d", i ? "," : "", prompt_ids[i]);
        }
        std::printf("]\n");
    } else {
        std::printf("[TOKENIZER] load failed: %s\n", tr.error.c_str());
    }
    if (prompt_ids.empty()) {
        prompt_ids = {1, 100, 200, 300, 400, 500, 600, 700};
    }

    std::vector<float> cpu_exp_logits;
    std::vector<int32_t> cpu_exp_gen;

    auto run_mode = [&](const char * mode_label, MoEPlacementPolicy policy, uint64_t stage_bytes, bool save_ref) {
        Qwen2ContextConfig cc{};
        cc.n_ctx = n_ctx;
        cc.n_ubatch = std::min<int32_t>(n_ctx, 256);
        cc.paged_kv = true;
        cc.paged_block_size = 16;
        cc.n_threads = 4;
        cc.n_threads_batch = 8;
        cc.kv_type_k = GGML_TYPE_F16;
        cc.kv_type_v = GGML_TYPE_F16;
        cc.attn_dispatch = AttentionDispatch::Auto;
        cc.moe_policy = policy;
        cc.moe_vram_stage_budget_bytes = stage_bytes;
        cc.moe_host_pin_budget_bytes = stage_bytes;
        cc.moe_ring_slots = 2;
        cc.moe_async_prefetch = true;
        cc.vram_reserve_bytes = 256ULL << 20;

        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*model, cc, runner);
        if (!cr.ok()) {
            std::printf("[%s %s] create rejected: %s\n", name.c_str(), mode_label, cr.error.c_str());
            return;
        }
        auto est = runner->memory_estimate();
        size_t vf = 0, vt = 0;
        if (gpu_dev) {
            ggml_backend_dev_memory(gpu_dev, &vf, &vt);
        }
        std::printf("[%s %s] MEM non_exp_gpu=%.1fMiB exp_mmap=%.1fMiB ple_mmap=%.1fMiB ring=%.1fMiB kv=%.1fMiB recr=%.1fMiB qsa=%.1fMiB ws_gpu=%.1fMiB free_vram=%.1fMiB qsa_on=%d\n",
                    name.c_str(), mode_label,
                    est.non_expert_gpu_bytes / 1048576.0,
                    est.routed_experts_cpu_mmap / 1048576.0,
                    est.ple_table_mmap_bytes / 1048576.0,
                    est.staging_vram_ring_bytes / 1048576.0,
                    est.kv_cache_bytes / 1048576.0,
                    est.recurrent_state_bytes / 1048576.0,
                    est.qsa_kpool_bytes / 1048576.0,
                    est.compute_workspace_gpu / 1048576.0,
                    vf / 1048576.0,
                    runner->qsa_active() ? 1 : 0);

        // Prefill (TTFT)
        const auto tp0 = std::chrono::steady_clock::now();
        auto pr = runner->eval_seq_tokens(0, prompt_ids.data(), prompt_ids.size(), 0, true);
        const double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        check(pr.ok(), name + " " + mode_label + " prefill: " + pr.error);
        if (!pr.ok()) { return; }

        const int32_t nv = runner->vocab_size();
        const float * lg = runner->logits_data();
        std::vector<float> cur_logits(lg, lg + nv);
        int32_t next_tok = -1;
        check(runner->sample_greedy(-1, next_tok).ok(), name + " " + mode_label + " sample0");
        if (save_ref) {
            cpu_exp_logits = cur_logits;
        } else if (!cpu_exp_logits.empty()) {
            const float mad = max_abs_diff(cur_logits.data(), cpu_exp_logits.data(), static_cast<size_t>(nv));
            std::printf("[%s %s] parity vs CpuExperts: max_abs=%.3e argmax=%d vs %d\n",
                        name.c_str(), mode_label, mad, next_tok, argmax_f32(cpu_exp_logits.data(), static_cast<size_t>(nv)));
        }

        // Decode n_gen tokens
        std::vector<int32_t> gen_toks;
        gen_toks.push_back(next_tok);
        const auto td0 = std::chrono::steady_clock::now();
        int32_t pos = static_cast<int32_t>(prompt_ids.size());
        for (int32_t step = 0; step < n_gen - 1; ++step) {
            auto dr = runner->eval_seq_tokens(0, &next_tok, 1, pos++, true);
            if (!dr.ok()) {
                check(false, name + " " + mode_label + " decode step " + std::to_string(step) + ": " + dr.error);
                break;
            }
            runner->sample_greedy(-1, next_tok);
            gen_toks.push_back(next_tok);
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        const double dec_tps = (gen_toks.size() > 1 && dec_ms > 0.0) ? ((gen_toks.size() - 1) * 1000.0 / dec_ms) : 0.0;
        const double pp_tps = (ttft_ms > 0.0) ? (prompt_ids.size() * 1000.0 / ttft_ms) : 0.0;

        if (save_ref) { cpu_exp_gen = gen_toks; }
        std::printf("[%s %s] prefill=%zu toks %.1f ms (%.2f tok/s) | decode=%zu toks %.1f ms (%.2f tok/s) | rss=%llu MiB hwm=%llu MiB | gen=[",
                    name.c_str(), mode_label,
                    prompt_ids.size(), ttft_ms, pp_tps,
                    gen_toks.size(), dec_ms, dec_tps,
                    static_cast<unsigned long long>(read_rss_mib()),
                    static_cast<unsigned long long>(read_hwm_mib()));
        for (size_t i = 0; i < std::min<size_t>(8, gen_toks.size()); ++i) {
            std::printf("%s%d", i ? "," : "", gen_toks[i]);
        }
        std::printf("]\n");
        if (runner->moe_streamer()) {
            auto xs = runner->moe_streamer()->extended_stats();
            if (xs.base.dma_bytes_h2d > 0) {
                std::printf("[%s %s] STREAMER dma_h2d=%.1f MiB xfer_us=%llu wait_us=%llu overlap_us=%llu eff_bw=%.2f GB/s hits=%llu misses=%llu\n",
                            name.c_str(), mode_label,
                            xs.base.dma_bytes_h2d / 1048576.0,
                            static_cast<unsigned long long>(xs.total_transfer_us),
                            static_cast<unsigned long long>(xs.base.dma_wait_us),
                            static_cast<unsigned long long>(xs.overlap_us),
                            xs.effective_h2d_gbps,
                            static_cast<unsigned long long>(xs.base.stage_hits),
                            static_cast<unsigned long long>(xs.base.stage_misses));
            }
        }
    };

    run_mode("CpuExperts", MoEPlacementPolicy::CpuExperts, 0, true);
    if (run_stream_mode) {
        run_mode("GpuStreamLM", MoEPlacementPolicy::GpuStreamLayerMajor, vram_stage_budget_bytes, false);
        run_mode("Mixed", MoEPlacementPolicy::Mixed, vram_stage_budget_bytes, false);
    }

    // Drop native model BEFORE running oracle so peak RAM stays within 32 GB box!
    model.reset();

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    if (run_oracle && !cpu_exp_logits.empty()) {
        std::vector<float> ref_logits;
        double ref_ms = 0.0;
        if (run_llama_oracle_tokens(model_path, prompt_ids, n_ctx, 0, 256, true, ref_logits, ref_ms)) {
            const float mad = max_abs_diff(cpu_exp_logits.data(), ref_logits.data(), cpu_exp_logits.size());
            const int32_t zw_top = argmax_f32(cpu_exp_logits.data(), cpu_exp_logits.size());
            const int32_t rf_top = argmax_f32(ref_logits.data(), ref_logits.size());
            std::printf("[%s ORACLE llama.cpp 1579b02 CPU] prefill=%.1f ms (%.2f tok/s) | max_abs=%.3e | argmax zw=%d ref=%d\n",
                        name.c_str(), ref_ms, prompt_ids.size() * 1000.0 / ref_ms, mad, zw_top, rf_top);
            check(zw_top == rf_top || mad < 0.25f, name + " oracle parity check");
        }
    }
#else
    (void)run_oracle;
#endif
}

