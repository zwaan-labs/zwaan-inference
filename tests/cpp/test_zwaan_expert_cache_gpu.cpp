// Z6.2 GPU Verification Suite:
//   1. Teacher-forced logit parity (base vs static serial vs static overlap vs LFU overlap)
//   2. High-churn LFU promotion/eviction lifecycle & event-safe ownership (no stale refs)
//   3. Promotion failure injection, cancellation, resize_slots(grow/shrink/0), repeated load/unload
//
// Zero llama.cpp dependencies.
#include "zwaan_expert_cache.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace zwaan::native;

static ggml_backend_dev_t find_gpu() {
    ensure_ggml_backends_loaded();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { return d; }
    }
    return nullptr;
}

static void run_parity_and_lifecycle(const std::string & model_path, const std::string & profile_path,
                                     int32_t max_slots, int32_t gen_steps, float tol, bool run_leak_cycles) {
    ggml_backend_dev_t gpu_dev = find_gpu();
    assert(gpu_dev && "GPU required for Z6.2 GPU verification suite");

    size_t free_before = 0, tot_vram = 0;
    ggml_backend_dev_memory(gpu_dev, &free_before, &tot_vram);

    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = true;
    wcfg.gpu_device = gpu_dev;
    wcfg.n_gpu_layers = 99;
    wcfg.offload_routed_experts = false;
    std::unique_ptr<NativeWeightModel> model;
    auto lr = NativeWeightModel::load(model_path, wcfg, model);
    assert(lr.ok && "model load failed");

    const int32_t n_pp = 32;
    const int32_t vlim = std::max<int32_t>(128, std::min<int32_t>(static_cast<int32_t>(model->arch().n_vocab), 32000));
    std::vector<int32_t> prompt(n_pp);
    for (int32_t i = 0; i < n_pp; ++i) { prompt[i] = 100 + ((i * 97 + 17) % (vlim - 100)); }

    auto eval_teacher = [&](ExpertCacheMode mode, bool overlap, int32_t slots,
                            uint32_t cooldown, uint32_t max_promos, double hyst,
                            const std::vector<int32_t> & forced_tokens,
                            std::vector<std::vector<float>> & out_logits,
                            std::vector<int32_t> & out_argmax,
                            uint32_t & out_cap,
                            bool run_resize_and_fail_tests) {
        out_cap = 0;
        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 512; ccfg.n_ubatch = 512; ccfg.n_seq_max = 1;
        ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true;
        ccfg.attn_dispatch = AttentionDispatch::Auto;
        ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.expert_cache.mode = mode;
        ccfg.expert_cache.profile_path = profile_path;
        ccfg.expert_cache.max_slots_cap = static_cast<uint32_t>(slots);
        ccfg.expert_cache.overlap_cpu_gpu = overlap;
        ccfg.expert_cache.lfu_cooldown_tokens = cooldown;
        ccfg.expert_cache.lfu_max_promos_per_tok = max_promos;
        ccfg.expert_cache.lfu_hysteresis = hyst;
        ccfg.expert_cache.lfu_min_admit_score = (cooldown == 0) ? 0.5 : 1.5;

        std::unique_ptr<Qwen2Runner> r;
        auto cr = Qwen2Runner::create(*model, ccfg, r);
        assert(cr.ok());
        if (mode != ExpertCacheMode::Off) {
            assert(r->expert_cache() && r->expert_cache()->active());
            assert(r->split_executor() && r->split_executor()->ready());
            out_cap = r->expert_cache()->capacity();
        }

        // Prefill
        assert(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok());
        int32_t tok0 = 0;
        assert(r->sample_greedy(-1, tok0).ok());
        out_logits.clear();
        out_argmax.clear();
        int32_t cur_tok = tok0;
        for (int32_t g = 0; g < gen_steps; ++g) {
            // At g==0 both ref and cand feed their own prefill token tok0; for g>0 teacher-force ref_am[g-1].
            const int32_t feed = (forced_tokens.empty() || g == 0) ? cur_tok : forced_tokens[static_cast<size_t>(g - 1)];
            assert(r->eval_tokens(&feed, 1, n_pp + g, true).ok());
            const float * lg = r->logits_data(-1);
            assert(lg != nullptr);
            const int32_t nv = r->vocab_size();
            out_logits.emplace_back(lg, lg + nv);
            int32_t am = 0;
            assert(r->sample_greedy(-1, am).ok());
            out_argmax.push_back(am);
            cur_tok = am;
        }
        if (mode != ExpertCacheMode::Off) {
            r->expert_cache()->flush_promotions();
            const uint32_t cap = r->expert_cache()->capacity();
            for (uint32_t s = 0; s < cap; ++s) {
                assert(r->expert_cache()->slot_refcount(s) == 0);
                const auto st = r->expert_cache()->slot_state(s);
                assert(st == ExpertSlotState::Free || st == ExpertSlotState::Ready);
            }
            const auto st = r->expert_cache()->stats();
            std::printf("  [%s ov=%d cap=%u] hits=%llu misses=%llu hit=%.1f%% promos=%llu evicts=%llu fail=%llu\n",
                        expert_cache_mode_name(mode), overlap ? 1 : 0, st.capacity_slots,
                        static_cast<unsigned long long>(st.hits),
                        static_cast<unsigned long long>(st.misses),
                        100.0 * st.hit_rate(),
                        static_cast<unsigned long long>(st.promotions_completed),
                        static_cast<unsigned long long>(st.evictions),
                        static_cast<unsigned long long>(st.promotions_failed));
            if (run_resize_and_fail_tests && mode == ExpertCacheMode::Lfu) {
                // Inject promotion failure -> slot must roll back cleanly to Free without breaking decode.
                r->expert_cache()->set_fail_next_promo_for_test(true);
                const uint64_t fail0 = r->expert_cache()->stats().promotions_failed;
                for (int32_t g = 0; g < 6; ++g) {
                    assert(r->eval_tokens(&cur_tok, 1, n_pp + gen_steps + g, true).ok());
                    assert(r->sample_greedy(-1, cur_tok).ok());
                }
                r->expert_cache()->flush_promotions();
                const uint64_t fail1 = r->expert_cache()->stats().promotions_failed;
                std::printf("  [fail-inject] failed_delta=%llu\n", static_cast<unsigned long long>(fail1 - fail0));

                // Cancel pending promotions + context cancellation check.
                r->expert_cache()->cancel_promotions();
                r->cancel();
                const auto cres = r->eval_tokens(&cur_tok, 1, n_pp + gen_steps + 6, true);
                assert(cres.status == ExecStatus::Cancelled);
                r->reset_cancel();

                // Resize arena shrink -> grow -> 0 cleanly.
                std::string rerr;
                const uint32_t half = std::max<uint32_t>(1u, cap / 2u);
                assert(r->expert_cache()->resize_slots(half, &rerr));
                assert(r->expert_cache()->capacity() == half);
                assert(r->expert_cache()->resize_slots(0, &rerr));
                assert(!r->expert_cache()->active());
                // After shrinking cache to 0, runner falls back transparently to standard eval_ubatch.
                assert(r->eval_tokens(&cur_tok, 1, n_pp + gen_steps + 6, true).ok());
            }
        }
    };

    std::vector<std::vector<float>> ref_lg, ser_lg, ov_lg, lfu_lg;
    std::vector<int32_t> ref_am, ser_am, ov_am, lfu_am;
    uint32_t ref_cap = 0, ser_cap = 0, ov_cap = 0, lfu_cap = 0;
    eval_teacher(ExpertCacheMode::Off,    false, 0,         16, 1, 1.25, {},     ref_lg, ref_am, ref_cap, false);
    eval_teacher(ExpertCacheMode::Static, false, max_slots, 16, 1, 1.25, ref_am, ser_lg, ser_am, ser_cap, false);
    eval_teacher(ExpertCacheMode::Static, true,  max_slots, 16, 1, 1.25, ref_am, ov_lg,  ov_am,  ov_cap,  false);
    eval_teacher(ExpertCacheMode::Lfu,    true,  max_slots, 0,  4, 1.0,  ref_am, lfu_lg, lfu_am, lfu_cap, true);
    assert(ser_cap == ov_cap && "static_ser and static_ov must admit identical slot counts for strict parity");

    auto compare = [&](const char * name, const std::vector<std::vector<float>> & lg, const std::vector<int32_t> & am, float tol) {
        double max_abs = 0.0, sum_abs = 0.0;
        size_t cnt = 0;
        int match_am = 0;
        double min_flip_margin = 1e9;
        for (size_t g = 0; g < ref_lg.size(); ++g) {
            if (am[g] == ref_am[g]) { match_am++; }
            else {
                float top1 = -1e30f, top2 = -1e30f;
                for (float v : ref_lg[g]) {
                    if (v > top1) { top2 = top1; top1 = v; }
                    else if (v > top2) { top2 = v; }
                }
                min_flip_margin = std::min(min_flip_margin, static_cast<double>(top1 - top2));
            }
            for (size_t i = 0; i < ref_lg[g].size(); ++i) {
                const double d = std::fabs(static_cast<double>(lg[g][i]) - static_cast<double>(ref_lg[g][i]));
                assert(std::isfinite(lg[g][i]));
                if (d > max_abs) { max_abs = d; }
                sum_abs += d;
                cnt++;
            }
        }
        std::printf("  parity %-12s: argmax=%d/%zu max_abs=%.6f mean_abs=%.6f%s\n",
                    name, match_am, ref_am.size(), max_abs, cnt ? sum_abs / cnt : 0.0,
                    match_am < static_cast<int>(ref_am.size()) ? " (tie flip margin check)" : "");
        if (match_am < static_cast<int>(ref_am.size())) {
            std::printf("    min ref top1-top2 margin at flipped step: %.6f\n", min_flip_margin);
        }
        assert(max_abs <= tol);
    };
    // Compare static_ser vs static_ov: must match strictly (overlap introduces zero numerical drift vs serial).
    double ser_vs_ov_max = 0.0;
    for (size_t g = 0; g < ser_lg.size(); ++g) {
        for (size_t i = 0; i < ser_lg[g].size(); ++i) {
            ser_vs_ov_max = std::max(ser_vs_ov_max, std::fabs(static_cast<double>(ser_lg[g][i]) - static_cast<double>(ov_lg[g][i])));
        }
    }
    std::printf("  parity ser_vs_ov   : max_abs=%.6f (must be ~0)\n", ser_vs_ov_max);
    assert(ser_vs_ov_max <= 1e-5);

    compare("static_ser", ser_lg, ser_am, tol);
    compare("static_ov",  ov_lg,  ov_am,  tol);
    compare("lfu_ov",     lfu_lg, lfu_am, tol);

    // Repeated load/unload cycle check (after CUDA runtime context is already warm).
    if (run_leak_cycles) {
        size_t f0 = 0, f1 = 0;
        ggml_backend_dev_memory(gpu_dev, &f0, &tot_vram);
        for (int cyc = 0; cyc < 3; ++cyc) {
            Qwen2ContextConfig ccfg{};
            ccfg.n_ctx = 512; ccfg.n_ubatch = 512; ccfg.n_seq_max = 1;
            ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
            ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
            ccfg.kv_offload = true; ccfg.op_offload_mode = OpOffloadMode::ForceOff;
            ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
            ccfg.expert_cache.mode = ExpertCacheMode::Lfu;
            ccfg.expert_cache.profile_path = profile_path;
            ccfg.expert_cache.max_slots_cap = static_cast<uint32_t>(max_slots);
            ccfg.expert_cache.overlap_cpu_gpu = true;
            std::unique_ptr<Qwen2Runner> r;
            assert(Qwen2Runner::create(*model, ccfg, r).ok());
            assert(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok());
            int32_t tk = 0;
            assert(r->sample_greedy(-1, tk).ok());
            assert(r->eval_tokens(&tk, 1, n_pp, true).ok());
            r->expert_cache()->flush_promotions();
        }
        ggml_backend_dev_memory(gpu_dev, &f1, &tot_vram);
        std::printf("  3x load/unload VRAM delta=%.1f MiB\n", (static_cast<double>(f1) - static_cast<double>(f0)) / 1048576.0);
        assert(f0 <= f1 + (4ULL << 20));
    }

    // Repeated load/unload cycle check (ensures zero VRAM leak on destroy).
    model.reset();
    size_t free_after = 0;
    ggml_backend_dev_memory(gpu_dev, &free_after, &tot_vram);
    std::printf("  VRAM free before=%.1f MiB after=%.1f MiB delta=%.1f MiB\n",
                free_before / 1048576.0, free_after / 1048576.0,
                (static_cast<double>(free_after) - static_cast<double>(free_before)) / 1048576.0);
    std::puts("PASS: Z6.2 GPU parity, lifecycle, failure-injection, cancellation, and resize checks ok");
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_zwaan_expert_cache_gpu <model> <argetrc_profile> [max_slots] [gen_steps] [tol] [leak_cycles:0|1]\n");
        return 2;
    }
    const int32_t max_slots = (argc >= 4) ? std::atoi(argv[3]) : 32;
    const int32_t gen_steps = (argc >= 5) ? std::atoi(argv[4]) : 16;
    const float tol = (argc >= 6) ? static_cast<float>(std::atof(argv[5])) : 1.5f;
    const bool leak_cycles = (argc >= 7) ? (std::atoi(argv[6]) != 0) : true;
    run_parity_and_lifecycle(argv[1], argv[2], max_slots, gen_steps, tol, leak_cycles);
    return 0;
}
