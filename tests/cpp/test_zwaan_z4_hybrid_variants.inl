// Included directly by test_zwaan_z4_hybrid.cpp (Z10B-20 split; zero CMakeLists change).

void test_hybrid_variant(const HybridFixtureSpec & hs, const std::string & label, ggml_backend_dev_t gpu_dev, bool use_gpu) {
    const std::string fp = tmp_dir().file(label + ".gguf");
    check(write_hybrid_gguf(hs, fp), label + " write fixture");

    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{};
    wo.gpu_device = use_gpu ? gpu_dev : nullptr;
    wo.n_gpu_layers = use_gpu ? 99 : 0;
    auto mr = NativeWeightModel::load(fp, wo, wm);
    check(mr.ok, label + " load: " + mr.error);
    if (!mr.ok) { std::filesystem::remove(fp); return; }

    const std::vector<int32_t> prompt = {5, 11, 2, 7, 13, 19, 3, 23, 29, 31};
    auto run_once = [&](bool paged, AttentionDispatch ad, std::vector<float> & logits,
                        std::vector<int32_t> & greedy, std::unique_ptr<Qwen2Runner> * keep_runner = nullptr,
                        std::map<std::string, std::vector<float>> * obs = nullptr) -> bool {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 1024; cc.n_ubatch = 64; cc.n_seq_max = 4;
        cc.kv_type_k = GGML_TYPE_F16; cc.kv_type_v = GGML_TYPE_F16;
        cc.kv_offload = use_gpu; cc.attn_dispatch = ad;
        cc.paged_kv = paged; cc.paged_block_size = 16;
        std::unique_ptr<Qwen2Runner> r;
        if (!Qwen2Runner::create(*wm, cc, r).ok()) { return false; }
        if (obs) {
            r->set_node_observer([obs](const std::string & name, const ggml_tensor * t) {
                if (t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) <= 65536) {
                    std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
                    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
                    std::string key = name;
                    if (obs->count(key)) {
                        for (int k = 2; k <= 8; ++k) {
                            std::string k2 = key + "#" + std::to_string(k);
                            if (!obs->count(k2)) { key = k2; break; }
                        }
                    }
                    (*obs)[key] = std::move(v);
                }
            });
        }
        auto er = r->eval_tokens(prompt.data(), prompt.size(), 0, true);
        if (!er.ok()) { return false; }
        if (obs) { r->set_node_observer({}); } // keep prompt-only intermediate observations!
        const float * lg = r->logits_data(-1);
        logits.assign(lg, lg + hs.n_vocab);
        int32_t tok = -1;
        for (int g = 0; g < 6; ++g) {
            if (!r->sample_greedy(-1, tok).ok()) { return false; }
            greedy.push_back(tok);
            if (g + 1 < 6) {
                if (!r->eval_tokens(&tok, 1, static_cast<int32_t>(prompt.size()) + g, true).ok()) { return false; }
            }
        }
        if (keep_runner) { *keep_runner = std::move(r); }
        return true;
    };

    const char * be_tag = use_gpu ? "GPU" : "CPU";
    std::vector<float> lg_c, lg_p, lg_p256;
    std::vector<int32_t> gr_c, gr_p, gr_p256;
    std::map<std::string, std::vector<float>> obs_zw;
    std::unique_ptr<Qwen2Runner> runner;
    // Compare contig vs paged WITHOUT node observer hook (observer disables host_embd and alters CUDA sched splits).
    check(run_once(false, AttentionDispatch::Standard, lg_c, gr_c), label + " " + be_tag + " contig STD");
    check(run_once(true,  AttentionDispatch::Standard, lg_p, gr_p, &runner), label + " " + be_tag + " paged bs16 STD");
#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    {
        std::vector<float> lg_obs; std::vector<int32_t> gr_obs;
        run_once(false, AttentionDispatch::Standard, lg_obs, gr_obs, nullptr, &obs_zw);
    }
#endif
    float mean_pc = 0.0f;
    const float max_pc = max_abs_diff(lg_c.data(), lg_p.data(), lg_c.size(), &mean_pc);
    // Matched-shape bs=256 check (NativeKvCache pads active_kv_pad to kKvPadQuantum=256 on GPU STD).
    {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 1024; cc.n_ubatch = 64; cc.n_seq_max = 4;
        cc.kv_type_k = GGML_TYPE_F16; cc.kv_type_v = GGML_TYPE_F16;
        cc.kv_offload = use_gpu; cc.attn_dispatch = AttentionDispatch::Standard;
        cc.paged_kv = true; cc.paged_block_size = 256;
        std::unique_ptr<Qwen2Runner> r256;
        check(Qwen2Runner::create(*wm, cc, r256).ok() && r256->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(),
              label + " " + be_tag + " paged bs256 STD");
        if (r256) {
            const float * l256 = r256->logits_data(-1);
            lg_p256.assign(l256, l256 + hs.n_vocab);
            const float max_256 = max_abs_diff(lg_c.data(), lg_p256.data(), lg_c.size());
            std::printf("[PAGED %s %s] cross_shape(bs16_vs_256)=%.3e matched_shape(bs256_vs_256)=%.3e\n",
                        label.c_str(), be_tag, max_pc, max_256);
            check(max_256 < 1e-4f, label + " " + be_tag + " matched bs256 paged_vs_contig=" + std::to_string(max_256));
        }
    }
    check(gr_c == gr_p, label + " " + be_tag + " greedy paged==contig");

    // Independent llama.cpp 1579b02 differential oracle check!
#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    std::vector<float> ref_lg;
    int32_t ref_nv = 0;
    std::map<std::string, std::vector<float>> obs_ref;
    if (run_llama_ref(fp, prompt, 1024, use_gpu, false, ref_lg, ref_nv, &obs_ref)) {
        float mean_r = 0.0f;
        const float mx_r = max_abs_diff(lg_c.data(), ref_lg.data(), static_cast<size_t>(hs.n_vocab), &mean_r);
        std::printf("[DIFF %s %s] matched_shape max_abs=%.3e mean_abs=%.3e", label.c_str(), be_tag, mx_r, mean_r);
        // Check intermediate tensor parity where names match directly.
        float worst_inter = 0.0f;
        int matched_inter = 0;
        for (const auto & kv : obs_zw) {
            auto it = obs_ref.find(kv.first);
            if (it != obs_ref.end() && it->second.size() == kv.second.size()) {
                const float d = max_abs_diff(kv.second.data(), it->second.data(), kv.second.size());
                if (d > worst_inter) { worst_inter = d; }
                if (d > 1e-4f) {
                    std::printf("\n  [INTER-DIFF %s] name=%s n=%zu max=%.3e zw[0]=%.5f ref[0]=%.5f",
                                label.c_str(), kv.first.c_str(), kv.second.size(), d, kv.second[0], it->second[0]);
                }
                matched_inter++;
            }
        }
        std::printf("\n  inter_matched=%d inter_max=%.3e\n", matched_inter, worst_inter);
        check(mx_r < 2e-3f, label + " " + be_tag + " vs 1579b02 max_abs=" + std::to_string(mx_r));
    } else {
        std::printf("[REF-SKIP %s %s] llama.cpp 1579b02 loader declined fixture\n", label.c_str(), be_tag);
    }
#endif

    // Verify runner transactional properties on the live hybrid PagedKV + RecurrentStateStore instance.
    if (runner) {
        const auto rst = runner->stats();
        std::printf("[STATS %s %s] kv=%llu B recr_total=%llu B recr_seq=%llu B\n",
                    label.c_str(), be_tag,
                    (unsigned long long)rst.kv_cache_bytes,
                    (unsigned long long)rst.recurrent_bytes_total,
                    (unsigned long long)rst.recurrent_bytes_seq);
        // Confirm hybrid KV skips recurrent layers (3/4 recurrent -> only 1/4 attention layers allocated!).
        check(runner->paged_kv_cache().owns_kv_at(hs.n_layers - 1), label + " attn layer owns KV");
        check(!runner->paged_kv_cache().owns_kv_at(0), label + " recurrent layer skips KV slab");

        // Reset + seeded sampling determinism + batch permutation + cancel/rollback + fork + migration.
        check(runner->reset().ok(), label + " reset");
        // Cross-domain fork denied (default private domains differ), same-domain fork succeeds!
        int32_t s0 = 0, s1 = -1, s2 = -1;
        check(runner->seq_create(1, s1).ok() && runner->seq_create(2, s2).ok(), label + " create s1/s2");
        check(runner->seq_set_isolation_domain(s0, "shared").ok() &&
              runner->seq_set_isolation_domain(s1, "shared").ok(), label + " set shared isolation domain");
        check(runner->eval_seq_tokens(s0, prompt.data(), prompt.size(), 0, true).ok(), label + " prefill s0");
        uint64_t cs_before_seal = 0;
        check(runner->recurrent_state().compute_seq_checksum(s0, cs_before_seal) == RecurrentStatus::Ok, label + " csum s0");
        check(runner->seq_seal_prefix(s0, static_cast<int32_t>(prompt.size())).ok(), label + " seal s0");

        // Mid-prefill cancel -> atomic rollback of BOTH KV and recurrent state!
        int32_t extra[4] = {1, 2, 3, 4};
        runner->cancel();
        auto cr = runner->eval_seq_tokens(s0, extra, 4, static_cast<int32_t>(prompt.size()), true);
        check(cr.status == ExecStatus::Cancelled, label + " cancel returns Cancelled");
        runner->reset_cancel();
        check(runner->seq_n_used(s0) == static_cast<int32_t>(prompt.size()), label + " cancel preserved KV n_used");
        check(runner->recurrent_state().verify_seq_integrity(s0, cs_before_seal) == RecurrentStatus::Ok, label + " cancel preserved recurrent bytes");

        // Uncheckpointed rollback fails closed without modifying KV (zero split-brain!).
        check(runner->kv_rollback_seq(s0, 3, -1).status == ExecStatus::Unsupported, label + " reject uncheckpointed rollback");
        check(runner->seq_n_used(s0) == static_cast<int32_t>(prompt.size()), label + " rejected rollback preserved KV n_used");

        // Cross-domain fork denied against s2 (private domain), same-domain fork s0->s1 succeeds!
        int32_t reused = 0;
        check(!runner->seq_fork_prefix(s0, s2, static_cast<int32_t>(prompt.size()), reused).ok(), label + " cross-domain fork denied");
        check(runner->seq_fork_prefix(s0, s1, static_cast<int32_t>(prompt.size()), reused).ok() &&
              reused == static_cast<int32_t>(prompt.size()), label + " fork s0->s1");
        check(runner->eval_seq_tokens(s1, extra, 4, static_cast<int32_t>(prompt.size()), true).ok(), label + " advance s1");
        check(runner->recurrent_state().verify_seq_integrity(s0, cs_before_seal) == RecurrentStatus::Ok, label + " s0 isolated from s1");

        // Audit regression: relabeling isolation domain on non-empty sequence must fail closed.
        check(!runner->seq_set_isolation_domain(s0, "other_dom").ok(), label + " reject relabel non-empty seq domain");
        check(runner->seq_set_isolation_domain(s0, "shared").ok(), label + " allow no-op same domain on non-empty seq");

        // Audit regression: mismatched seal_prefix boundary leaves zero orphan checkpoint and rejects.
        check(!runner->seq_seal_prefix(s0, static_cast<int32_t>(prompt.size()) - 1).ok(), label + " reject misaligned seal_prefix");

        // Audit regression: stale generation plan rejected on abort_batch_write & commit_batch_write.
        {
            auto & rs_store = runner->recurrent_state();
            RecurrentBatchPlan stale_plan{};
            const int32_t s_toks[1] = {1};
            const int32_t s_sids[1] = {s0};
            const int32_t s_pos[1]  = {rs_store.seq_n_used(s0)};
            check(rs_store.prepare_batch_write(s_toks, s_sids, s_pos, 1, stale_plan) == RecurrentStatus::Ok,
                  label + " prepare plan before reset");
            check(rs_store.reset_seq(s0) == RecurrentStatus::Ok, label + " reset bumps seq gen");
            check(rs_store.abort_batch_write(stale_plan) == RecurrentStatus::InternalError,
                  label + " stale gen abort rejected");
            // Restore s0 sequence state for subsequent tests (we reset s0 above).
            check(runner->paged_kv_cache().reset_seq(s0) == PagedKvStatus::Ok, label + " align kv reset after stale gen test");
            check(runner->seq_set_isolation_domain(s0, "shared").ok(), label + " re-apply shared domain");
            check(runner->eval_seq_tokens(s0, prompt.data(), prompt.size(), 0, true).ok(), label + " re-prefill s0");
            check(runner->recurrent_state().compute_seq_checksum(s0, cs_before_seal) == RecurrentStatus::Ok, label + " recompute csum s0");
            check(runner->seq_seal_prefix(s0, static_cast<int32_t>(prompt.size())).ok(), label + " re-seal s0");
        }

        // Advance s0, then roll back to sealed checkpoint boundary -> bit-exact match!
        check(runner->eval_seq_tokens(s0, extra, 4, static_cast<int32_t>(prompt.size()), true).ok(), label + " advance s0");
        check(runner->kv_rollback_seq(s0, static_cast<int32_t>(prompt.size()), -1).ok(), label + " rollback s0 to checkpoint");
        check(runner->recurrent_state().verify_seq_integrity(s0, cs_before_seal) == RecurrentStatus::Ok, label + " rollback restored exact recurrent bytes");

        // Ragged continuous batching + batch permutation invariance ({s1,s2} vs {s2,s1})
        check(runner->reset().ok(), label + " reset for batch perm");
        const std::vector<int32_t> pA = {4, 8, 12, 16, 20};
        const std::vector<int32_t> pB = {7, 14, 21};
        auto run_perm = [&](bool a_first, std::vector<float> & outA) {
            runner->reset();
            std::vector<int32_t> toks, pos, sids;
            std::vector<uint8_t> mask;
            auto push = [&](int32_t sid, const std::vector<int32_t> & p) {
                for (size_t i = 0; i < p.size(); ++i) {
                    toks.push_back(p[i]); pos.push_back(static_cast<int32_t>(i)); sids.push_back(sid);
                    mask.push_back(i + 1 == p.size() ? 1u : 0u);
                }
            };
            if (a_first) { push(0, pA); push(1, pB); } else { push(1, pB); push(0, pA); }
            auto er = runner->eval_batch(toks.data(), pos.data(), sids.data(), mask.data(), toks.size());
            check(er.ok(), label + " ragged continuous batch");
            const float * l = runner->logits_data(a_first ? 0 : 1);
            outA.assign(l, l + hs.n_vocab);
        };
        std::vector<float> lA1, lA2;
        run_perm(true, lA1); run_perm(false, lA2);
        check(max_abs_diff(lA1.data(), lA2.data(), lA1.size()) == 0.0f, label + " batch permutation exact 0.0");

        // Seeded sampling determinism (seed=777 vs 777 vs 888) on seq 1 (last run_perm left seq 1 at out idx 0)
        SamplingConfig sc{}; sc.temperature = 0.8f; sc.top_k = 16; sc.top_p = 0.95f; sc.seed = 777;
        int32_t t1 = -1, t2 = -1, t3 = -1;
        check(runner->seq_set_seed(1, 777).ok(), label + " set seed 777a");
        check(runner->sample_next(0, sc, nullptr, 0, t1).ok(), label + " sample 777a");
        check(runner->seq_set_seed(1, 777).ok(), label + " set seed 777b");
        check(runner->sample_next(0, sc, nullptr, 0, t2).ok(), label + " sample 777b");
        sc.seed = 888;
        check(runner->seq_set_seed(1, 888).ok(), label + " set seed 888");
        check(runner->sample_next(0, sc, nullptr, 0, t3).ok(), label + " sample 888");
        check(t1 == t2, label + " seeded sampling deterministic");

        // Lossless GPU<->Host state migration + byte-corruption negative control
        if (use_gpu) {
            uint64_t cs_gpu = 0;
            runner->recurrent_state().compute_seq_checksum(0, cs_gpu);
            check(runner->recurrent_state().migrate_all_tier(KvTier::Host, true) == RecurrentStatus::Ok, label + " migrate GPU->Host");
            check(runner->recurrent_state().verify_seq_integrity(0, cs_gpu) == RecurrentStatus::Ok, label + " GPU->Host checksum exact");
            check(runner->recurrent_state().migrate_all_tier(KvTier::Gpu, true) == RecurrentStatus::Ok, label + " migrate Host->GPU");
            check(runner->recurrent_state().verify_seq_integrity(0, cs_gpu) == RecurrentStatus::Ok, label + " Host->GPU checksum exact");
#ifdef ZWAAN_ENABLE_TEST_HOOKS
            runner->recurrent_state().corrupt_seq_byte_for_test(0, 0);
            check(runner->recurrent_state().verify_seq_integrity(0, cs_gpu) == RecurrentStatus::IntegrityMismatch,
                  label + " byte-flip integrity negative control");
#endif
        }
    }
    std::filesystem::remove(fp);
}

void test_empirical_prefix_boundary_sweep(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    HybridFixtureSpec hs;
    hs.arch = "qwen35"; hs.n_layers = 4; hs.n_embd = 64; hs.n_ff = 128;
    hs.n_head = 2; hs.n_head_kv = 1; hs.head_dim = 32; hs.rope_dim = 32;
    hs.ssm_state_size = 16; hs.ssm_n_group = 1; hs.ssm_dt_rank = 1; hs.n_ctx = 1024;
    const std::string fp = tmp_dir().file("sweep_qwen35.gguf");
    write_hybrid_gguf(hs, fp);

    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{}; wo.gpu_device = use_gpu ? gpu_dev : nullptr; wo.n_gpu_layers = use_gpu ? 99 : 0;
    if (!NativeWeightModel::load(fp, wo, wm).ok) { std::filesystem::remove(fp); return; }

    Qwen2ContextConfig cc{}; cc.n_ctx = 1024; cc.n_ubatch = 256; cc.n_seq_max = 2;
    cc.kv_offload = use_gpu; cc.paged_kv = true; cc.paged_block_size = 16;
    std::unique_ptr<Qwen2Runner> r;
    if (!Qwen2Runner::create(*wm, cc, r).ok()) { std::filesystem::remove(fp); return; }

    // Sweep lengths including 783/784/785 empirically (NEVER hardcoding 784!).
    const std::vector<int32_t> lengths = {1, 15, 16, 17, 64, 128, 255, 256, 257, 512, 783, 784, 785, 800};
    std::vector<int32_t> full_toks(804);
    for (size_t i = 0; i < full_toks.size(); ++i) { full_toks[i] = static_cast<int32_t>((i * 17 + 3) % hs.n_vocab); }

    std::printf("[PREFIX SWEEP %s] n_ctx=1024 block_size=16 lengths=%zu\n", use_gpu ? "GPU" : "CPU", lengths.size());
    float worst = 0.0f;
    for (int32_t L : lengths) {
        r->reset();
        r->seq_set_isolation_domain(0, "shared");
        r->eval_seq_tokens(0, full_toks.data(), static_cast<size_t>(L), 0, true);
        uint64_t cs_sealed = 0;
        r->recurrent_state().compute_seq_checksum(0, cs_sealed);
        r->seq_seal_prefix(0, L);
        const int32_t tail[4] = {full_toks[L], full_toks[L + 1], full_toks[L + 2], full_toks[L + 3]};
        r->eval_seq_tokens(0, tail, 4, L, true);
        std::vector<float> lg_warm(r->logits_data(-1), r->logits_data(-1) + hs.n_vocab);

        int32_t s1 = -1, reused = 0;
        r->seq_create(1, s1);
        r->seq_set_isolation_domain(s1, "shared");
        std::vector<int32_t> q(full_toks.begin(), full_toks.begin() + L + 4);
        auto ar = r->seq_attach_prefix(s1, q, reused);
        check(ar.ok() && reused == L, "prefix sweep L=" + std::to_string(L) + " reused=" + std::to_string(reused));
        if (!ar.ok() || reused != L) {
            r->seq_destroy(s1);
            continue;
        }
        check(r->recurrent_state().verify_seq_integrity(s1, cs_sealed) == RecurrentStatus::Ok,
              "prefix sweep recurrent bytes bit-exact L=" + std::to_string(L));
        auto tr = r->eval_seq_tokens(s1, tail, 4, L, true);
        if (!tr.ok()) {
            check(false, "prefix sweep eval tail L=" + std::to_string(L) + ": " + tr.error);
            r->seq_destroy(s1);
            continue;
        }
        const float d = max_abs_diff(lg_warm.data(), r->logits_data(-1), static_cast<size_t>(hs.n_vocab));
        if (d > worst) { worst = d; }
        // GPU F16 n_kv padding can shift by 1 block (528 vs 544) on s1's new tail block; CPU is exact 0.0.
        const float tol = use_gpu ? 5e-5f : 1e-5f;
        check(d < tol, "prefix sweep L=" + std::to_string(L) + " max_abs=" + std::to_string(d));
        r->seq_destroy(s1);
    }
    std::printf("[PREFIX SWEEP %s] worst_max_abs=%.3e (zero hardcoded 784 boundary)\n", use_gpu ? "GPU" : "CPU", worst);
    std::filesystem::remove(fp);
}

void test_e1_d2d_shadow_fault_injection(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    const std::string tag = use_gpu ? "E1_GPU" : "E1_CPU";
    // 1. Fresh process with exhausted host swap must classify CRITICAL (guards CPU_REPACK).
    {
        ZwaanHostMemorySnapshot hs{};
        hs.mem_total_bytes     = 32ULL << 30;
        hs.mem_available_bytes = 20ULL << 30;
        hs.swap_total_bytes    = 4ULL << 30;
        hs.swap_free_bytes     = 1ULL << 20;
        hs.proc_vmswap_bytes   = 0;
        check(hs.pressure_level() == ZWAAN_PRESSURE_CRITICAL, tag + " exhausted swap with proc_vmswap=0 is CRITICAL");
    }

    HybridFixtureSpec hs;
    hs.arch = "qwen35"; hs.n_layers = 4; hs.n_embd = 64; hs.n_ff = 128;
    hs.n_head = 2; hs.n_head_kv = 1; hs.head_dim = 32; hs.rope_dim = 32;
    hs.ssm_state_size = 16; hs.ssm_n_group = 1; hs.ssm_dt_rank = 1; hs.n_ctx = 128;
    const std::string fp = tmp_dir().file("e1_fault_qwen35.gguf");
    write_hybrid_gguf(hs, fp);

    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{};
    wo.gpu_device = use_gpu ? gpu_dev : nullptr;
    wo.n_gpu_layers = use_gpu ? 99 : 0;
    if (!NativeWeightModel::load(fp, wo, wm).ok) {
        check(false, tag + " load fixture");
        std::filesystem::remove(fp);
        return;
    }

    // 2. Multi-chunk hybrid cancel (n_tokens > n_ubatch) must roll back via pre_snaps WITHOUT invalidating context!
    {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 128; cc.n_ubatch = 8; cc.n_seq_max = 3;
        cc.kv_offload = use_gpu; cc.paged_kv = true; cc.paged_block_size = 16;
        std::unique_ptr<Qwen2Runner> r;
        if (!Qwen2Runner::create(*wm, cc, r).ok()) {
            check(false, tag + " create runner");
            std::filesystem::remove(fp);
            return;
        }
        int32_t s1 = -1, s2 = -1;
        check(r->seq_create(1, s1).ok() && r->seq_create(2, s2).ok(), tag + " create s1/s2");
        const std::vector<int32_t> init_p = {2, 3, 4, 5};
        check(r->eval_seq_tokens(0, init_p.data(), init_p.size(), 0, true).ok(), tag + " prefill s0");
        check(r->eval_seq_tokens(s1, init_p.data(), init_p.size(), 0, true).ok(), tag + " prefill s1");
        check(r->eval_seq_tokens(s2, init_p.data(), init_p.size(), 0, true).ok(), tag + " prefill s2");
        uint64_t cs0 = 0, cs1 = 0, cs2 = 0;
        check(r->recurrent_state().compute_seq_checksum(0, cs0) == RecurrentStatus::Ok &&
              r->recurrent_state().compute_seq_checksum(s1, cs1) == RecurrentStatus::Ok &&
              r->recurrent_state().compute_seq_checksum(s2, cs2) == RecurrentStatus::Ok, tag + " base checksums");

        // Trigger cancel after chunk 0 executes (tests multi-chunk rollback with skip_tx_backups=true).
        struct AbortAfter { int calls = 0; int limit = 0; };
        AbortAfter aa{0, 20};
        r->set_abort_callback([](void * ud) -> bool {
            auto * a = static_cast<AbortAfter *>(ud);
            return (++a->calls) >= a->limit;
        }, &aa);
        std::vector<int32_t> long_tail(24), pos(24), sids(24, 0);
        std::vector<uint8_t> lmask(24, 0);
        for (size_t i = 0; i < long_tail.size(); ++i) {
            long_tail[i] = static_cast<int32_t>((i * 7 + 1) % hs.n_vocab);
            pos[i] = static_cast<int32_t>(init_p.size() + i);
        }
        lmask.back() = 1u;
        auto cr = r->eval_batch(long_tail.data(), pos.data(), sids.data(), lmask.data(), long_tail.size());
        r->set_abort_callback(nullptr, nullptr);
        check(cr.status == ExecStatus::Cancelled, tag + " multi-chunk cancel returned Cancelled");
        check(!r->stats().context_invalid, tag + " multi-chunk cancel did NOT invalidate context");
        check(r->seq_n_used(0) == static_cast<int32_t>(init_p.size()), tag + " multi-chunk cancel rolled back KV");
        check(r->recurrent_state().verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " multi-chunk cancel rolled back s0 recurrent bytes");

        // 3. Multi-sequence isolation under D2D shadow backup: prepare {0, s1}, corrupt both, abort -> s0/s1 restored, s2 untouched.
        auto & rs = r->recurrent_state();
        const int32_t btoks[2] = {11, 13};
        const int32_t bsids[2] = {0, s1};
        const int32_t bpos[2]  = {static_cast<int32_t>(init_p.size()), static_cast<int32_t>(init_p.size())};
        RecurrentBatchPlan bplan{};
        check(rs.prepare_batch_write(btoks, bsids, bpos, 2, bplan) == RecurrentStatus::Ok, tag + " multi-seq shadow prepare");
#ifdef ZWAAN_ENABLE_TEST_HOOKS
        rs.corrupt_seq_byte_for_test(0, 0);
        rs.corrupt_seq_byte_for_test(s1, 0);
        check(rs.abort_batch_write(bplan) == RecurrentStatus::Ok, tag + " multi-seq shadow abort");
        check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " multi-seq s0 exact rollback");
        check(rs.verify_seq_integrity(s1, cs1) == RecurrentStatus::Ok, tag + " multi-seq s1 exact rollback");
        check(rs.verify_seq_integrity(s2, cs2) == RecurrentStatus::Ok, tag + " multi-seq s2 untouched");
#else
        check(rs.abort_batch_write(bplan) == RecurrentStatus::Ok, tag + " multi-seq shadow abort");
        check(rs.verify_seq_integrity(s2, cs2) == RecurrentStatus::Ok, tag + " multi-seq s2 untouched");
#endif

        // 4. Async save immediately followed by migrate GPU->Host->GPU, reset, clear_all (sync ordering check).
        if (use_gpu) {
            RecurrentBatchPlan mp{};
            check(rs.prepare_batch_write(btoks, bsids, bpos, 1, mp) == RecurrentStatus::Ok, tag + " pending shadow before migrate");
            check(rs.migrate_all_tier(KvTier::Host, true) == RecurrentStatus::Ok, tag + " migrate GPU->Host with pending shadow");
            check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " checksum preserved after GPU->Host");
            check(rs.migrate_all_tier(KvTier::Gpu, true) == RecurrentStatus::Ok, tag + " migrate Host->GPU");
            check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " checksum preserved after Host->GPU");
            check(rs.abort_batch_write(mp) == RecurrentStatus::InternalError, tag + " stale cross-migration shadow abort rejected");
            check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " live state intact after rejected stale abort");
            check(rs.clear_all() == RecurrentStatus::Ok, tag + " clear_all synced cleanly");
        }
    }

    // 5. Shadow-buffer OOM fallback: budget fits 1x live GPU state but rejects 2x shadow -> falls back to host tx backup.
    if (use_gpu) {
        ggml_backend_t gbe = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_backend_t cbe = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        RecurrentStoreConfig rcfg{};
        rcfg.n_seq_max = 2;
        rcfg.offload_to_gpu = true;
        rcfg.enable_tx_backups = true;
        rcfg.layers.resize(1);
        rcfg.layers[0].layer_idx = 0;
        rcfg.layers[0].is_recurrent = true;
        rcfg.layers[0].conv_cols = 3;
        rcfg.layers[0].conv_channels = 128;
        rcfg.layers[0].ssm_elems = 16384;
        // Live = (3*128 + 16384) * 4 * 2 = 134,144 B (+ alignment < 256 KiB); 2x shadow > 268 KiB.
        ZwaanBufferPool tight_pool(200ULL << 10);
        RecurrentStateStore store;
        const RecurrentStatus st = store.allocate(tight_pool, gpu_dev, gbe, cbe, rcfg);
        check(st == RecurrentStatus::Ok, tag + " shadow OOM falls back to non-shadow GPU tier");
        if (st == RecurrentStatus::Ok) {
            uint64_t cs_init = 0;
            check(store.compute_seq_checksum(0, cs_init) == RecurrentStatus::Ok, tag + " fallback checksum");
            RecurrentBatchPlan fp_plan{};
            const int32_t ft[1] = {1}, fs[1] = {0}, fp_pos[1] = {0};
            check(store.prepare_batch_write(ft, fs, fp_pos, 1, fp_plan) == RecurrentStatus::Ok, tag + " fallback prepare");
            check(!fp_plan.backups.empty() && !fp_plan.backups[0].on_gpu_shadow, tag + " fallback uses host backup");
#ifdef ZWAAN_ENABLE_TEST_HOOKS
            store.corrupt_seq_byte_for_test(0, 0);
            check(store.abort_batch_write(fp_plan) == RecurrentStatus::Ok, tag + " fallback abort");
            check(store.verify_seq_integrity(0, cs_init) == RecurrentStatus::Ok, tag + " fallback exact rollback");
#else
            check(store.abort_batch_write(fp_plan) == RecurrentStatus::Ok, tag + " fallback abort");
#endif
            store.destroy();
        }
        if (gbe) { ggml_backend_free(gbe); }
        if (cbe) { ggml_backend_free(cbe); }
    }
    std::filesystem::remove(fp);
}

void test_hybrid_multiseq_migration_scope(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    if (!use_gpu || !gpu_dev) { return; }
    HybridFixtureSpec hs;
    hs.arch = "qwen35"; hs.n_layers = 4; hs.n_embd = 64; hs.n_ff = 128;
    hs.n_head = 2; hs.n_head_kv = 1; hs.head_dim = 32; hs.rope_dim = 32;
    hs.ssm_state_size = 16; hs.ssm_n_group = 1; hs.ssm_dt_rank = 1; hs.n_ctx = 128;
    const std::string fp = tmp_dir().file("mig_scope_qwen35.gguf");
    write_hybrid_gguf(hs, fp);
    {
        WeightMaterializeOptions wo; wo.use_mmap = false; wo.gpu_device = gpu_dev; wo.n_gpu_layers = 99;
        std::unique_ptr<NativeWeightModel> m;
        check(NativeWeightModel::load(fp, wo, m).ok, "mig_scope load");
        Qwen2ContextConfig cc; cc.n_ctx = 128; cc.n_ubatch = 32; cc.n_seq_max = 2;
        cc.paged_kv = true; cc.paged_gpu_blocks = 32; cc.paged_host_blocks = 32; cc.paged_block_size = 16;
        cc.kv_offload = true; cc.kv_type_k = GGML_TYPE_F16; cc.kv_type_v = GGML_TYPE_F16;
        std::unique_ptr<Qwen2Runner> r;
        const ExecResult cr = Qwen2Runner::create(*m, cc, r);
        check(cr.ok() && r, "mig_scope create: " + cr.error);
        if (!r) {
            std::filesystem::remove(fp);
            return;
        }
        int32_t s1 = -1;
        check(r->seq_create(1, s1).ok() && s1 == 1, "mig_scope seq_create s1");
        const std::vector<int32_t> p0 = {2, 3, 4, 5, 6}, p1 = {7, 8, 9, 10, 11};
        const std::vector<int32_t> pos01 = {0, 1, 2, 3, 4}, sid0(5, 0), sid1(5, 1);
        check(r->eval_batch(p0.data(), pos01.data(), sid0.data(), nullptr, p0.size()).ok(), "mig_scope eval s0");
        check(r->eval_batch(p1.data(), pos01.data(), sid1.data(), nullptr, p1.size()).ok(), "mig_scope eval s1");
        auto & rs = r->recurrent_state();
        auto & pkv = r->paged_kv_cache();
        uint64_t cs0 = 0, cs1 = 0;
        rs.compute_seq_checksum(0, cs0);
        rs.compute_seq_checksum(1, cs1);
        check(rs.active_tier() == KvTier::Gpu, "mig_scope initial recr GPU");

        // Attempting single-seq migration while s1 holds GPU KV blocks MUST fail closed atomically.
        const auto rej = r->kv_migrate_seq(0, KvTier::Host, false);
        check(rej.status == ExecStatus::Unsupported, "mig_scope rejects split-tier hybrid migration");
        check(rs.active_tier() == KvTier::Gpu, "mig_scope recr stays GPU on reject");
        check(!pkv.has_other_seq_tier_mismatch(1, KvTier::Gpu), "mig_scope s0 blocks stayed GPU");
        check(!pkv.has_other_seq_tier_mismatch(0, KvTier::Gpu), "mig_scope s1 blocks stayed GPU");
        check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, "mig_scope s0 checksum intact");
        check(rs.verify_seq_integrity(1, cs1) == RecurrentStatus::Ok, "mig_scope s1 checksum intact");

        // After resetting s1 (0 KV blocks held), migrating s0 to Host moves both KV and recurrent slab cleanly.
        check(r->seq_reset(1).ok(), "mig_scope reset s1");
        check(r->kv_migrate_seq(0, KvTier::Host, false).ok(), "mig_scope s0->Host succeeds when s1 empty");
        check(rs.active_tier() == KvTier::Host, "mig_scope recr moved Host");
        check(!pkv.has_other_seq_tier_mismatch(1, KvTier::Host), "mig_scope s0 blocks on Host");
        check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, "mig_scope s0 checksum preserved on Host");

        // Evaluating s0 on GPU runner promotes BOTH s0 KV and recurrent slab back to GPU cleanly.
        const int32_t tok = 12, pos = 5, sid = 0;
        check(r->eval_batch(&tok, &pos, &sid, nullptr, 1).ok(), "mig_scope eval s0 promotes back");
        check(rs.active_tier() == KvTier::Gpu, "mig_scope recr auto-promoted back to GPU");
        check(!pkv.has_other_seq_tier_mismatch(1, KvTier::Gpu), "mig_scope s0 blocks back on GPU");
    }
    std::filesystem::remove(fp);
}
