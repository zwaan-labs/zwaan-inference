// Z6.2 GPU Verification & Hardening Regression Suite:
//   1. BOS-included real-prompt teacher-forced parity (evidence-based thresholds)
//   2. Synthetic RAW no-BOS stress test (separate label + flip-margin disclosure)
//   3. KV growth boundary safety across Standard Attention AND Flash Attention
//      (256 -> 512 -> 1024 -> 2048 -> 4096) verifying allocator isolation (P0-1)
//   4. Immediate decode after repeated resize_slots cycles (shrink -> grow -> 0 -> grow -> OOM, P0-3)
//   5. Non-vacuous LFU promotion/eviction lifecycle, fail-injection, null-event sync fallback
//   6. Qwen2Runner::cancel() + reset_cancel() + reset() recovery (P1-3)
//   7. Decode routing ring capture + accurate sync_calls telemetry (P2-1, P2-6)
//   8. External VRAM pressure fail-closed admission & repeated load/unload VRAM leak check
//
// Zero llama.cpp dependencies.
#include "zwaan_expert_cache.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace zwaan::native;
#define ZWAAN_CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)


namespace {

ggml_backend_dev_t find_gpu() {
    ensure_ggml_backends_loaded();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { return d; }
    }
    return nullptr;
}

void compute_dist_metrics(
        const std::vector<float> & ref,
        const std::vector<float> & cand,
        double & out_kl,
        double & out_cos,
        bool &   out_top5_overlap) {
    const size_t n = ref.size();
    double rmax = -1e30, cmax = -1e30;
    for (size_t i = 0; i < n; ++i) {
        if (ref[i] > rmax) { rmax = ref[i]; }
        if (cand[i] > cmax) { cmax = cand[i]; }
    }
    double rsum = 0.0, csum = 0.0;
    double dot = 0.0, nr = 0.0, nc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        rsum += std::exp(static_cast<double>(ref[i]) - rmax);
        csum += std::exp(static_cast<double>(cand[i]) - cmax);
        dot  += static_cast<double>(ref[i]) * static_cast<double>(cand[i]);
        nr   += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        nc   += static_cast<double>(cand[i]) * static_cast<double>(cand[i]);
    }
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double p = std::exp(static_cast<double>(ref[i]) - rmax) / rsum;
        const double q = std::max(1e-30, std::exp(static_cast<double>(cand[i]) - cmax) / csum);
        if (p > 1e-30) { kl += p * std::log(p / q); }
    }
    out_kl = kl;
    out_cos = (nr > 0.0 && nc > 0.0) ? (dot / std::sqrt(nr * nc)) : 0.0;

    // Check if cand argmax is inside ref top-5.
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    const size_t k5 = std::min<size_t>(5, n);
    std::partial_sort(idx.begin(), idx.begin() + static_cast<ptrdiff_t>(k5), idx.end(),
                      [&](size_t a, size_t b) { return ref[a] > ref[b]; });
    const size_t cand_am = static_cast<size_t>(
        std::max_element(cand.begin(), cand.end()) - cand.begin());
    out_top5_overlap = false;
    for (size_t j = 0; j < k5; ++j) {
        if (idx[j] == cand_am) { out_top5_overlap = true; break; }
    }
}

void test_kv_growth_boundaries(
        const NativeWeightModel & model,
        const std::string &       profile_path,
        int32_t                   max_slots,
        bool                      standard_attn) {
    // Test crossing 256 -> 512 -> 1024 -> 2048 -> 4096 KV padding boundaries on both
    // Standard attention and Flash Attention (regression test for P0-1 allocator isolation).
    const int32_t max_ctx = std::min<int32_t>(4096, static_cast<int32_t>(model.arch().n_ctx_train));
    if (max_ctx < 512) { return; }

    Qwen2ContextConfig ccfg{};
    ccfg.n_ctx = max_ctx;
    ccfg.n_ubatch = 512;
    ccfg.n_seq_max = 1;
    ccfg.n_threads = 4;
    ccfg.n_threads_batch = 8;
    ccfg.kv_type_k = GGML_TYPE_F16;
    ccfg.kv_type_v = GGML_TYPE_F16;
    ccfg.kv_offload = true;
    ccfg.attn_dispatch = standard_attn ? AttentionDispatch::Standard : AttentionDispatch::FlashAttn;
    ccfg.op_offload_mode = OpOffloadMode::ForceOff;
    ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
    ccfg.expert_cache.mode = ExpertCacheMode::Lfu;
    ccfg.expert_cache.profile_path = profile_path;
    ccfg.expert_cache.max_slots_cap = static_cast<uint32_t>(std::min<int32_t>(max_slots, 32));
    ccfg.expert_cache.overlap_cpu_gpu = true;

    std::unique_ptr<Qwen2Runner> r;
    auto cr = Qwen2Runner::create(model, ccfg, r);
    if (!cr.ok()) {
        std::printf("  [kv-growth std=%d ctx=%d] skipped create: %s\n", standard_attn ? 1 : 0, max_ctx, cr.error.c_str());
        return;
    }
    ZWAAN_CHECK(r->expert_cache() && r->expert_cache()->active());
    ZWAAN_CHECK(r->split_executor() && r->split_executor()->ready());

    const int32_t vlim = std::max<int32_t>(128, std::min<int32_t>(static_cast<int32_t>(model.arch().n_vocab), 32000));
    const int32_t boundaries[] = {256, 512, 1024, 2048, 4096};
    int32_t pos = 0;
    int32_t cur_tok = 150;
    int crossed = 0;

    for (int32_t b : boundaries) {
        if (b > max_ctx) { break; }
        // Advance quickly to b - 2 via chunked prefill, then decode 4 tokens across the boundary (or up to max_ctx-1).
        const int32_t target = std::min<int32_t>(b - 2, max_ctx - 4);
        if (target > pos) {
            std::vector<int32_t> chunk(static_cast<size_t>(target - pos));
            for (size_t i = 0; i < chunk.size(); ++i) {
                chunk[i] = 100 + ((static_cast<int32_t>(pos + i) * 97 + 17) % (vlim - 100));
            }
            ZWAAN_CHECK(r->eval_tokens(chunk.data(), chunk.size(), pos, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
            pos = target;
        }
        const int32_t dec_steps = std::min<int32_t>(4, max_ctx - pos);
        for (int32_t g = 0; g < dec_steps; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&cur_tok, 1, pos, true).ok());
            const float * lg = r->logits_data(-1);
            ZWAAN_CHECK(lg != nullptr && std::isfinite(lg[0]));
            ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
            pos++;
        }
        crossed++;
    }
    r->expert_cache()->flush_promotions();
    std::printf("  [kv-growth std=%d] crossed %d boundaries up to pos=%d (max_ctx=%d) io_vram=%.2fM hits=%llu\n",
                standard_attn ? 1 : 0, crossed, pos, max_ctx,
                r->split_executor()->io_vram_bytes() / 1048576.0,
                static_cast<unsigned long long>(r->expert_cache()->stats().hits));
    ZWAAN_CHECK(crossed >= 2);
}

void test_external_vram_pressure_fail_closed(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        const std::string &       profile_path) {
    size_t free_now = 0, tot = 0;
    ggml_backend_dev_memory(gpu_dev, &free_now, &tot);
    // Reserve external GPU memory leaving ~300 MiB free so ExpertCache cannot admit even 1 slot
    // after 256 MiB safety reserve + workspace allowance.
    const size_t leave_bytes = 300ULL << 20;
    if (free_now <= leave_bytes + (64ULL << 20)) {
        std::puts("  [ext-vram-pressure] skipped (free VRAM already tight)");
        return;
    }
    const size_t hog_bytes = free_now - leave_bytes;
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);
    ggml_backend_buffer_t hog = ggml_backend_buft_alloc_buffer(gpu_buft, hog_bytes);
    if (!hog) {
        std::puts("  [ext-vram-pressure] skipped (hog alloc refused)");
        return;
    }

    Qwen2ContextConfig ccfg{};
    ccfg.n_ctx = 256; ccfg.n_ubatch = 256; ccfg.n_seq_max = 1;
    ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
    ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
    ccfg.kv_offload = true; ccfg.op_offload_mode = OpOffloadMode::ForceOff;
    ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
    ccfg.expert_cache.mode = ExpertCacheMode::Lfu;
    ccfg.expert_cache.profile_path = profile_path;
    ccfg.expert_cache.overlap_cpu_gpu = true;

    std::unique_ptr<Qwen2Runner> r;
    const auto cr = Qwen2Runner::create(model, ccfg, r);
    if (cr.ok()) {
        ZWAAN_CHECK(r->expert_cache() && !r->expert_cache()->active());
        ZWAAN_CHECK(std::strcmp(r->expert_cache()->stats().status_reason, "insufficient_vram") == 0 ||
               std::strcmp(r->expert_cache()->stats().status_reason, "below_one_slot") == 0);
        // Baseline CPU-expert decode must still work cleanly after fail-closed admission.
        int32_t prompt[4] = {101, 202, 303, 404};
        ZWAAN_CHECK(r->eval_tokens(prompt, 4, 0, true).ok());
        int32_t tk = 0;
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        ZWAAN_CHECK(r->eval_tokens(&tk, 1, 4, true).ok());
        std::printf("  [ext-vram-pressure] fail-closed reason=%s fallback_decode=OK\n",
                    r->expert_cache()->stats().status_reason);
    } else {
        std::printf("  [ext-vram-pressure] runner create rejected cleanly under pressure: %s\n", cr.error.c_str());
    }
    r.reset();
    ggml_backend_buffer_free(hog);
}

void test_midrun_external_vram_pressure_shrink(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        const std::string &       profile_path) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(gpu_dev);
    ZWAAN_CHECK(buft != nullptr);
    constexpr uint64_t kReserve = 256ULL << 20;

    // 1. Mid-run partial external VRAM consumer: runner starts cleanly with full dynamic capacity,
    //    decodes several tokens, then an external GPU buffer arrives leaving ~140 MiB free (< 256 MiB).
    //    Within <= 16 decode steps, ExpertCache::enforce_vram_reserve() must shrink the arena,
    //    restore live free VRAM >= 256 MiB, and keep decoding cleanly without crash or NaN.
    {
        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 512; ccfg.n_ubatch = 512; ccfg.n_seq_max = 1;
        ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true; ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.expert_cache.mode = ExpertCacheMode::Lfu;
        ccfg.expert_cache.profile_path = profile_path;
        ccfg.expert_cache.max_slots_cap = 0; // full dynamic admission
        ccfg.expert_cache.overlap_cpu_gpu = true;
        ccfg.expert_cache.vram_reserve_bytes = kReserve;
        std::unique_ptr<Qwen2Runner> r;
        ZWAAN_CHECK(Qwen2Runner::create(model, ccfg, r).ok());
        ZWAAN_CHECK(r->expert_cache() && r->expert_cache()->active());
        const uint32_t cap0 = r->expert_cache()->capacity();
        ZWAAN_CHECK(cap0 > 32);

        int32_t prompt[8] = {101, 202, 303, 404, 105, 206, 307, 408};
        ZWAAN_CHECK(r->eval_tokens(prompt, 8, 0, true).ok());
        int32_t tk = 0;
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        for (int32_t g = 0; g < 4; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        ZWAAN_CHECK(r->expert_cache()->stats().vram_pressure_shrinks == 0);

        size_t free_mid = 0, tot = 0;
        ggml_backend_dev_memory(gpu_dev, &free_mid, &tot);
        const size_t target_free = 140ULL << 20;
        ggml_backend_buffer_t hog = nullptr;
        if (free_mid > target_free + (16ULL << 20)) {
            hog = ggml_backend_buft_alloc_buffer(buft, free_mid - target_free);
            ZWAAN_CHECK(hog != nullptr);
        }
        size_t free_under = 0;
        ggml_backend_dev_memory(gpu_dev, &free_under, &tot);
        ZWAAN_CHECK(free_under < kReserve);

        for (int32_t g = 4; g < 24; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        r->expert_cache()->flush_promotions();
        size_t free_recovered = 0;
        ggml_backend_dev_memory(gpu_dev, &free_recovered, &tot);
        const auto st = r->expert_cache()->stats();
        std::printf("  [midrun-vram-shrink] cap %u -> %u active=%d reason=%s shrinks=%llu free %.1f -> %.1f -> %.1f MiB\n",
                    cap0, st.capacity_slots, st.active ? 1 : 0, st.status_reason,
                    static_cast<unsigned long long>(st.vram_pressure_shrinks),
                    free_mid / 1048576.0, free_under / 1048576.0, free_recovered / 1048576.0);
        ZWAAN_CHECK(st.vram_pressure_shrinks >= 1);
        ZWAAN_CHECK(st.capacity_slots < cap0);
        ZWAAN_CHECK(free_recovered >= kReserve);
        ZWAAN_CHECK(r->reset().ok());
        r.reset();
        if (hog) { ggml_backend_buffer_free(hog); }
    }

    // 2. Mid-run extreme external VRAM pressure exceeding entire small cache arena:
    //    must release arena cleanly to 0 slots (active=false, reason=vram_pressure_released)
    //    and continue decoding seamlessly via CPU-MoE fallback.
    {
        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 512; ccfg.n_ubatch = 512; ccfg.n_seq_max = 1;
        ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true; ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.expert_cache.mode = ExpertCacheMode::Static;
        ccfg.expert_cache.profile_path = profile_path;
        ccfg.expert_cache.max_slots_cap = 16; // small arena (< 128 MiB) so deficit forces full 0-slot release
        ccfg.expert_cache.overlap_cpu_gpu = true;
        ccfg.expert_cache.vram_reserve_bytes = kReserve;
        std::unique_ptr<Qwen2Runner> r;
        ZWAAN_CHECK(Qwen2Runner::create(model, ccfg, r).ok());
        ZWAAN_CHECK(r->expert_cache() && r->expert_cache()->active() && r->expert_cache()->capacity() == 16);

        int32_t prompt[8] = {101, 202, 303, 404, 105, 206, 307, 408};
        ZWAAN_CHECK(r->eval_tokens(prompt, 8, 0, true).ok());
        int32_t tk = 0;
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8, true).ok());
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());

        size_t free_mid = 0, tot = 0;
        ggml_backend_dev_memory(gpu_dev, &free_mid, &tot);
        const size_t target_free = 100ULL << 20;
        ggml_backend_buffer_t hog = nullptr;
        if (free_mid > target_free + (16ULL << 20)) {
            hog = ggml_backend_buft_alloc_buffer(buft, free_mid - target_free);
            ZWAAN_CHECK(hog != nullptr);
        }
        for (int32_t g = 1; g < 20; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        const auto st = r->expert_cache()->stats();
        std::printf("  [midrun-vram-release] cap=16 -> %u active=%d reason=%s shrinks=%llu cpu_fallback=OK\n",
                    st.capacity_slots, st.active ? 1 : 0, st.status_reason,
                    static_cast<unsigned long long>(st.vram_pressure_shrinks));
        ZWAAN_CHECK(!st.active && st.capacity_slots == 0);
        ZWAAN_CHECK(st.vram_pressure_shrinks >= 1);
        ZWAAN_CHECK(std::strcmp(st.status_reason, "vram_pressure_released") == 0);
        ZWAAN_CHECK(r->reset().ok());
        r.reset();
        if (hog) { ggml_backend_buffer_free(hog); }
    }
}

void test_unsupported_configs_fail_closed(
        const std::string & model_path,
        const std::string & profile_path,
        ggml_backend_dev_t  gpu_dev) {
    // 1. Partial GPU offload (n_gpu_layers=1 < n_layers): ExpertCache admits, then
    //    MoESplitDecodeExecutor::init() rejects unsupported layer placement and
    //    Qwen2Runner::create() destroys cache arena cleanly without crashing or leaking.
    {
        WeightMaterializeOptions wcfg{};
        wcfg.use_mmap = true;
        wcfg.gpu_device = gpu_dev;
        wcfg.n_gpu_layers = 1;
        wcfg.offload_routed_experts = false;
        std::unique_ptr<NativeWeightModel> partial_model;
        auto lr = NativeWeightModel::load(model_path, wcfg, partial_model);
        ZWAAN_CHECK(lr.ok);

        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 256; ccfg.n_ubatch = 256; ccfg.n_seq_max = 1;
        ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true; ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.expert_cache.mode = ExpertCacheMode::Lfu;
        ccfg.expert_cache.profile_path = profile_path;
        ccfg.expert_cache.max_slots_cap = 8;

        std::unique_ptr<Qwen2Runner> r;
        ZWAAN_CHECK(Qwen2Runner::create(*partial_model, ccfg, r).ok());
        ZWAAN_CHECK(r->expert_cache() && !r->expert_cache()->active());
        ZWAAN_CHECK(!r->split_executor());
        int32_t prompt[4] = {101, 202, 303, 404};
        ZWAAN_CHECK(r->eval_tokens(prompt, 4, 0, true).ok());
        int32_t tk = 0;
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        ZWAAN_CHECK(r->eval_tokens(&tk, 1, 4, true).ok());
    }
    // 2. Rejected static profile (wrong fingerprint) fails closed consistently to CPU fallback (P2-4).
    {
        WeightMaterializeOptions wcfg{};
        wcfg.use_mmap = true; wcfg.gpu_device = gpu_dev; wcfg.n_gpu_layers = 99; wcfg.offload_routed_experts = false;
        std::unique_ptr<NativeWeightModel> full_model;
        ZWAAN_CHECK(NativeWeightModel::load(model_path, wcfg, full_model).ok);

        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 256; ccfg.n_ubatch = 256; ccfg.n_seq_max = 1;
        ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true; ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.expert_cache.mode = ExpertCacheMode::Static;
        ccfg.expert_cache.profile_path = profile_path;
        ccfg.expert_cache.expected_fingerprint = "00000000deadbeef";

        std::unique_ptr<Qwen2Runner> r;
        ZWAAN_CHECK(Qwen2Runner::create(*full_model, ccfg, r).ok());
        ZWAAN_CHECK(r->expert_cache() && !r->expert_cache()->active());
        ZWAAN_CHECK(std::strcmp(r->expert_cache()->stats().status_reason, "profile_rejected") == 0);
        int32_t prompt[4] = {101, 202, 303, 404};
        ZWAAN_CHECK(r->eval_tokens(prompt, 4, 0, true).ok());
    }
    std::puts("  [unsupported-configs] partial-ngl & bad-static-profile fail-closed + fallback OK");
}

} // namespace

static void run_parity_and_lifecycle(const std::string & model_path, const std::string & profile_path,
                                     int32_t max_slots, int32_t gen_steps, float tol, bool run_leak_cycles) {
    ggml_backend_dev_t gpu_dev = find_gpu();
    ZWAAN_CHECK(gpu_dev && "GPU required for Z6.2 GPU verification suite");

    size_t free_before = 0, tot_vram = 0;
    ggml_backend_dev_memory(gpu_dev, &free_before, &tot_vram);

    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = true;
    wcfg.gpu_device = gpu_dev;
    wcfg.n_gpu_layers = 99;
    wcfg.offload_routed_experts = false;
    std::unique_ptr<NativeWeightModel> model;
    auto lr = NativeWeightModel::load(model_path, wcfg, model);
    ZWAAN_CHECK(lr.ok && "model load failed");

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
                            uint64_t & out_syncs,
                            bool run_lifecycle_tests) {
        out_cap = 0;
        out_syncs = 0;
        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 512; ccfg.n_ubatch = 512; ccfg.n_seq_max = 1;
        ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true;
        ccfg.attn_dispatch = AttentionDispatch::Auto;
        ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.enable_routing_trace = run_lifecycle_tests;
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
        ZWAAN_CHECK(cr.ok());
        if (mode != ExpertCacheMode::Off) {
            ZWAAN_CHECK(r->expert_cache() && r->expert_cache()->active());
            ZWAAN_CHECK(r->split_executor() && r->split_executor()->ready());
            out_cap = r->expert_cache()->capacity();
        }

        // Prefill
        ZWAAN_CHECK(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok());
        int32_t tok0 = 0;
        ZWAAN_CHECK(r->sample_greedy(-1, tok0).ok());
        if (run_lifecycle_tests) {
            std::vector<RoutingRingEntry> pp_ring;
            r->drain_routing_ring(pp_ring);
        }
        const uint64_t syncs0 = r->stats().sync_calls;
        out_logits.clear();
        out_argmax.clear();
        int32_t cur_tok = tok0;
        for (int32_t g = 0; g < gen_steps; ++g) {
            const int32_t feed = (forced_tokens.empty() || g == 0) ? cur_tok : forced_tokens[static_cast<size_t>(g - 1)];
            ZWAAN_CHECK(r->eval_tokens(&feed, 1, n_pp + g, true).ok());
            const float * lg = r->logits_data(-1);
            ZWAAN_CHECK(lg != nullptr);
            const int32_t nv = r->vocab_size();
            out_logits.emplace_back(lg, lg + nv);
            int32_t am = 0;
            ZWAAN_CHECK(r->sample_greedy(-1, am).ok());
            out_argmax.push_back(am);
            cur_tok = am;
        }
        out_syncs = r->stats().sync_calls - syncs0;
        if (mode != ExpertCacheMode::Off) {
            r->expert_cache()->flush_promotions();
            const uint32_t cap = r->expert_cache()->capacity();
            for (uint32_t s = 0; s < cap; ++s) {
                ZWAAN_CHECK(r->expert_cache()->slot_refcount(s) == 0);
                const auto st = r->expert_cache()->slot_state(s);
                ZWAAN_CHECK(st == ExpertSlotState::Free || st == ExpertSlotState::Ready);
            }
            const auto st = r->expert_cache()->stats();
            std::printf("  [%s ov=%d cap=%u] hits=%llu misses=%llu hit=%.1f%% promos=%llu evicts=%llu fail=%llu syncs=%llu\n",
                        expert_cache_mode_name(mode), overlap ? 1 : 0, st.capacity_slots,
                        static_cast<unsigned long long>(st.hits),
                        static_cast<unsigned long long>(st.misses),
                        100.0 * st.hit_rate(),
                        static_cast<unsigned long long>(st.promotions_completed),
                        static_cast<unsigned long long>(st.evictions),
                        static_cast<unsigned long long>(st.promotions_failed),
                        static_cast<unsigned long long>(out_syncs));
            if (run_lifecycle_tests && mode == ExpertCacheMode::Lfu) {
                // Verify routing trace captured EVERY decode layer*step during split decode (P2-1).
                std::vector<RoutingRingEntry> dec_ring;
                r->drain_routing_ring(dec_ring);
                const size_t expected_recs = static_cast<size_t>(gen_steps) * static_cast<size_t>(model->arch().n_layers);
                std::printf("  [routing-trace] captured=%zu expected=%zu\n", dec_ring.size(), expected_recs);
                ZWAAN_CHECK(dec_ring.size() == expected_recs);

                // Inject promotion failure -> slot must roll back cleanly to Free without breaking decode.
                r->expert_cache()->set_fail_next_promo_for_test(true);
                const uint64_t fail0 = r->expert_cache()->stats().promotions_failed;
                int32_t cur_pos = n_pp + gen_steps;
                for (int32_t g = 0; g < 16; ++g) {
                    const int32_t probe_tok = (g % 2 == 0) ? 321 : cur_tok;
                    ZWAAN_CHECK(r->eval_tokens(&probe_tok, 1, cur_pos++, true).ok());
                    ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
                }
                r->expert_cache()->flush_promotions();
                const uint64_t fail1 = r->expert_cache()->stats().promotions_failed;
                std::printf("  [fail-inject] failed_delta=%llu\n", static_cast<unsigned long long>(fail1 - fail0));
                ZWAAN_CHECK(fail1 >= fail0 + 1);

                // Cancel -> verify runner & cache both cancelled -> reset_cancel() -> verify LFU resumes (P1-3).
                r->cancel();
                ZWAAN_CHECK(r->expert_cache()->is_cancelled());
                const auto cres = r->eval_tokens(&cur_tok, 1, cur_pos, true);
                ZWAAN_CHECK(cres.status == ExecStatus::Cancelled);
                r->reset_cancel();
                ZWAAN_CHECK(!r->expert_cache()->is_cancelled());
                const uint64_t enq_before = r->expert_cache()->stats().promotions_enqueued;
                for (int32_t g = 0; g < 12; ++g) {
                    ZWAAN_CHECK(r->eval_tokens(&cur_tok, 1, cur_pos++, true).ok());
                    ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
                }
                r->expert_cache()->flush_promotions();
                const uint64_t enq_after = r->expert_cache()->stats().promotions_enqueued;
                std::printf("  [cancel-recovery] promos_enq_delta=%llu\n",
                            static_cast<unsigned long long>(enq_after - enq_before));
                ZWAAN_CHECK(enq_after > enq_before);

                // Repeated resize_slots + IMMEDIATE decode cycles: shrink -> grow -> 0 -> grow -> OOM (P0-3).
                std::string rerr;
                const uint32_t half = std::max<uint32_t>(1u, cap / 2u);
                ZWAAN_CHECK(r->expert_cache()->resize_slots(half, &rerr));
                ZWAAN_CHECK(r->expert_cache()->capacity() == half);
                for (int32_t g = 0; g < 4; ++g) {
                    ZWAAN_CHECK(r->eval_tokens(&cur_tok, 1, cur_pos++, true).ok());
                    ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
                }
                ZWAAN_CHECK(r->split_executor()->built_arena_generation() == r->expert_cache()->arena_generation());

                ZWAAN_CHECK(r->expert_cache()->resize_slots(cap, &rerr));
                ZWAAN_CHECK(r->expert_cache()->capacity() == cap);
                for (int32_t g = 0; g < 4; ++g) {
                    ZWAAN_CHECK(r->eval_tokens(&cur_tok, 1, cur_pos++, true).ok());
                    ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
                }
                ZWAAN_CHECK(r->split_executor()->built_arena_generation() == r->expert_cache()->arena_generation());

                ZWAAN_CHECK(r->expert_cache()->resize_slots(0, &rerr));
                ZWAAN_CHECK(!r->expert_cache()->active());
                for (int32_t g = 0; g < 3; ++g) {
                    ZWAAN_CHECK(r->eval_tokens(&cur_tok, 1, cur_pos++, true).ok());
                    ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
                }

                // Grow back from 0 -> split executor must rebuild cleanly and resume GPU hits!
                ZWAAN_CHECK(r->expert_cache()->resize_slots(half, &rerr));
                ZWAAN_CHECK(r->expert_cache()->active() && r->expert_cache()->capacity() == half);
                for (int32_t g = 0; g < 4; ++g) {
                    ZWAAN_CHECK(r->eval_tokens(&cur_tok, 1, cur_pos++, true).ok());
                    ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
                }
                ZWAAN_CHECK(r->split_executor()->built_arena_generation() == r->expert_cache()->arena_generation());

                // OOM resize must fail closed cleanly and allow fallback decode.
                ZWAAN_CHECK(!r->expert_cache()->resize_slots(999999u, &rerr));
                ZWAAN_CHECK(!r->expert_cache()->active());
                ZWAAN_CHECK(r->eval_tokens(&cur_tok, 1, cur_pos++, true).ok());
                ZWAAN_CHECK(r->sample_greedy(-1, cur_tok).ok());
                std::puts("  [resize-cycles] shrink->decode->grow->decode->0->decode->grow->decode->OOM->fallback OK");
            }
        }
    };

    std::vector<std::vector<float>> ref_lg, ser_lg, ov_lg, lfu_lg;
    std::vector<int32_t> ref_am, ser_am, ov_am, lfu_am;
    uint32_t ref_cap = 0, ser_cap = 0, ov_cap = 0, lfu_cap = 0;
    uint64_t ref_syncs = 0, ser_syncs = 0, ov_syncs = 0, lfu_syncs = 0;
    eval_teacher(ExpertCacheMode::Off,    false, 0,         16, 1, 1.25, {},     ref_lg, ref_am, ref_cap, ref_syncs, false);
    eval_teacher(ExpertCacheMode::Static, false, max_slots, 16, 1, 1.25, ref_am, ser_lg, ser_am, ser_cap, ser_syncs, false);
    eval_teacher(ExpertCacheMode::Static, true,  max_slots, 16, 1, 1.25, ref_am, ov_lg,  ov_am,  ov_cap,  ov_syncs,  false);
    eval_teacher(ExpertCacheMode::Lfu,    true,  max_slots, 0,  4, 1.0,  ref_am, lfu_lg, lfu_am, lfu_cap, lfu_syncs, true);
    ZWAAN_CHECK(ser_cap == ov_cap && "static_ser and static_ov must admit identical slot counts for strict parity");
    // Serial mode executes additional per-layer GPU-branch syncs vs overlapped mode (P2-6 verification).
    ZWAAN_CHECK(ser_syncs > ov_syncs);

    auto compare = [&](const char * name, const std::vector<std::vector<float>> & lg, const std::vector<int32_t> & am, float max_tol) {
        double max_abs = 0.0, sum_abs = 0.0, sum_kl = 0.0, min_cos = 1.0;
        size_t cnt = 0;
        int match_am = 0, match_top5 = 0;
        double min_flip_margin = 1e9;
        for (size_t g = 0; g < ref_lg.size(); ++g) {
            double kl = 0.0, cos_sim = 0.0;
            bool in_top5 = false;
            compute_dist_metrics(ref_lg[g], lg[g], kl, cos_sim, in_top5);
            sum_kl += kl;
            min_cos = std::min(min_cos, cos_sim);
            if (in_top5) { match_top5++; }
            if (am[g] == ref_am[g]) { match_am++; }
            else {
                float top1 = -1e30f, top2 = -1e30f;
                for (float v : ref_lg[g]) {
                    if (v > top1) { top2 = top1; top1 = v; }
                    else if (v > top2) { top2 = v; }
                }
                const double fm = static_cast<double>(top1 - top2);
                min_flip_margin = std::min(min_flip_margin, fm);
                std::printf("    [synthetic-raw-stress] FLIP %s g=%zu ref=%d cand=%d ref_margin=%.4f kl=%.3e cos=%.6f\n",
                            name, g, ref_am[g], am[g], fm, kl, cos_sim);
            }
            for (size_t i = 0; i < ref_lg[g].size(); ++i) {
                const double d = std::fabs(static_cast<double>(lg[g][i]) - static_cast<double>(ref_lg[g][i]));
                ZWAAN_CHECK(std::isfinite(lg[g][i]));
                if (d > max_abs) { max_abs = d; }
                sum_abs += d;
                cnt++;
            }
        }
        std::printf("  parity %-12s: argmax=%d/%zu top5=%d/%zu max_abs=%.6f mean_abs=%.6f mean_kl=%.3e min_cos=%.6f\n",
                    name, match_am, ref_am.size(), match_top5, ref_am.size(),
                    max_abs, cnt ? sum_abs / cnt : 0.0,
                    ref_lg.empty() ? 0.0 : sum_kl / static_cast<double>(ref_lg.size()), min_cos);
        std::fflush(stdout);
        if (match_am < static_cast<int>(ref_am.size())) {
            std::printf("    min ref top1-top2 margin at flipped step: %.6f\n", min_flip_margin);
        }
        ZWAAN_CHECK(max_abs <= max_tol);
        ZWAAN_CHECK(min_cos >= 0.90);
    };

    // Strict ser vs ov parity: overlap must introduce zero numerical drift vs serial.
    double ser_vs_ov_max = 0.0;
    for (size_t g = 0; g < ser_lg.size(); ++g) {
        for (size_t i = 0; i < ser_lg[g].size(); ++i) {
            ser_vs_ov_max = std::max(ser_vs_ov_max, std::fabs(static_cast<double>(ser_lg[g][i]) - static_cast<double>(ov_lg[g][i])));
        }
    }
    std::printf("  parity ser_vs_ov   : max_abs=%.6f (must be ~0)\n", ser_vs_ov_max);
    std::fflush(stdout);
    ZWAAN_CHECK(ser_vs_ov_max <= 1e-5);

    compare("[synthetic-raw-stress] static_ser", ser_lg, ser_am, tol);
    compare("[synthetic-raw-stress] static_ov",  ov_lg,  ov_am,  tol);
    compare("[synthetic-raw-stress] lfu_ov",     lfu_lg, lfu_am, tol);

    // BOS-included real-prompt numerical regression suite (evidence-based thresholds from
    // OLMoE-1B-7B-Q2_K and Gemma-4-26B-Q4_0 baseline measurements; separate from RAW stress).
    {
        std::unique_ptr<ZwaanTokenizer> tok;
        ZWAAN_CHECK(ZwaanTokenizer::load(model->gguf(), tok).ok && tok != nullptr);
        const char * real_prompts[] = {
            "What is the capital of Norway, and which sea lies to its west?",
            "A shop sells notebooks in packs of 6 for 4 dollars a pack. A school needs 100 notebooks and has 60 dollars. Can it buy enough, and if not, how many notebooks can it buy? Show the working in three short lines.",
            "Summarise in two sentences: The town council voted on Tuesday to repair the harbour wall before winter. The work is expected to take six weeks and will close the lower path. Fishermen will use the upper dock while the repairs last. The council said the cost will be met from the reserve fund, and a second vote will decide whether to repaint the lighthouse in spring."
        };
        const float max_abs_limit = (model->arch().kind == ArchKind::Gemma4Moe) ? 8.0f : 2.5f;
        const int32_t bos_cap = (model->arch().kind == ArchKind::Gemma4Moe) ? std::max(max_slots, 32) : max_slots;
        for (int pi = 0; pi < 3; ++pi) {
            std::vector<int32_t> ids = tok->encode(real_prompts[pi], true, false);
            if (tok->bos_token() >= 0 && (ids.empty() || ids[0] != tok->bos_token())) {
                ids.insert(ids.begin(), tok->bos_token());
            }
            ZWAAN_CHECK(!ids.empty() && (tok->bos_token() < 0 || ids[0] == tok->bos_token()));
            auto run_bos = [&](ExpertCacheMode mode, bool ov, const std::vector<int32_t> & forced,
                               std::vector<std::vector<float>> & out_lg, std::vector<int32_t> & out_am) {
                Qwen2ContextConfig ccfg{};
                ccfg.n_ctx = 512; ccfg.n_ubatch = 512; ccfg.n_seq_max = 1;
                ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
                ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
                ccfg.kv_offload = true; ccfg.op_offload_mode = OpOffloadMode::ForceOff;
                ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
                ccfg.expert_cache.mode = mode;
                ccfg.expert_cache.profile_path = profile_path;
                ccfg.expert_cache.max_slots_cap = static_cast<uint32_t>(bos_cap);
                ccfg.expert_cache.overlap_cpu_gpu = ov;
                std::unique_ptr<Qwen2Runner> r;
                ZWAAN_CHECK(Qwen2Runner::create(*model, ccfg, r).ok());
                ZWAAN_CHECK(r->eval_tokens(ids.data(), ids.size(), 0, true).ok());
                int32_t cur = 0;
                ZWAAN_CHECK(r->sample_greedy(-1, cur).ok());
                out_lg.clear(); out_am.clear();
                for (int32_t g = 0; g < gen_steps; ++g) {
                    const int32_t feed = (forced.empty() || g == 0) ? cur : forced[static_cast<size_t>(g - 1)];
                    ZWAAN_CHECK(r->eval_tokens(&feed, 1, static_cast<int32_t>(ids.size()) + g, true).ok());
                    const float * lg = r->logits_data(-1);
                    ZWAAN_CHECK(lg != nullptr);
                    out_lg.emplace_back(lg, lg + r->vocab_size());
                    int32_t am = 0;
                    ZWAAN_CHECK(r->sample_greedy(-1, am).ok());
                    out_am.push_back(am);
                    cur = am;
                }
                if (r->expert_cache()) { r->expert_cache()->flush_promotions(); }
            };
            std::vector<std::vector<float>> b_ref_lg, b_ser_lg, b_ov_lg, b_lfu_lg;
            std::vector<int32_t> b_ref_am, b_ser_am, b_ov_am, b_lfu_am;
            run_bos(ExpertCacheMode::Off,    false, {},       b_ref_lg, b_ref_am);
            run_bos(ExpertCacheMode::Static, false, b_ref_am, b_ser_lg, b_ser_am);
            run_bos(ExpertCacheMode::Static, true,  b_ref_am, b_ov_lg,  b_ov_am);
            run_bos(ExpertCacheMode::Lfu,    true,  b_ref_am, b_lfu_lg, b_lfu_am);

            double b_sv = 0.0;
            for (size_t g = 0; g < b_ser_lg.size(); ++g)
                for (size_t i = 0; i < b_ser_lg[g].size(); ++i)
                    b_sv = std::max(b_sv, std::fabs(static_cast<double>(b_ser_lg[g][i]) - static_cast<double>(b_ov_lg[g][i])));
            ZWAAN_CHECK(b_sv <= 1e-5);

            auto check_bos = [&](const char * nm, const std::vector<std::vector<float>> & lg, const std::vector<int32_t> & am) {
                double max_abs = 0.0, sum_kl = 0.0, min_cos = 1.0;
                int am_eq = 0, t5_eq = 0;
                for (size_t g = 0; g < b_ref_lg.size(); ++g) {
                    double kl = 0.0, cs = 0.0; bool t5 = false;
                    compute_dist_metrics(b_ref_lg[g], lg[g], kl, cs, t5);
                    sum_kl += kl; min_cos = std::min(min_cos, cs);
                    if (t5) { t5_eq++; }
                    if (am[g] == b_ref_am[g]) { am_eq++; }
                    for (size_t i = 0; i < b_ref_lg[g].size(); ++i) {
                        ZWAAN_CHECK(std::isfinite(lg[g][i]));
                        max_abs = std::max(max_abs, std::fabs(static_cast<double>(lg[g][i]) - static_cast<double>(b_ref_lg[g][i])));
                    }
                }
                const double mean_kl = b_ref_lg.empty() ? 0.0 : sum_kl / static_cast<double>(b_ref_lg.size());
                std::printf("  [bos-real P%d] %-10s: argmax=%d/%zu top5=%d/%zu max_abs=%.4f mean_kl=%.3e min_cos=%.6f\n",
                            pi + 1, nm, am_eq, b_ref_am.size(), t5_eq, b_ref_am.size(), max_abs, mean_kl, min_cos);
                std::fflush(stdout);
                ZWAAN_CHECK(am_eq >= std::max(1, static_cast<int>(b_ref_am.size()) - 1));
                ZWAAN_CHECK(t5_eq == static_cast<int>(b_ref_am.size()));
                ZWAAN_CHECK(max_abs <= max_abs_limit);
                ZWAAN_CHECK(mean_kl <= 0.10);
                ZWAAN_CHECK(min_cos >= 0.94);
            };
            check_bos("static_ov", b_ov_lg, b_ov_am);
            check_bos("lfu_ov",    b_lfu_lg, b_lfu_am);
        }
    }

    // Non-vacuous GPU eviction + null-event sync fallback test (Finding 5).
    {
        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 512; ccfg.n_ubatch = 512; ccfg.n_seq_max = 1;
        ccfg.n_threads = 4; ccfg.n_threads_batch = 4;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true; ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.expert_cache.mode = ExpertCacheMode::Lfu;
        ccfg.expert_cache.profile_path = profile_path;
        ccfg.expert_cache.max_slots_cap = 4;
        ccfg.expert_cache.overlap_cpu_gpu = true;
        ccfg.expert_cache.lfu_decay = 0.70;
        ccfg.expert_cache.lfu_cooldown_tokens = 0;
        ccfg.expert_cache.lfu_hysteresis = 1.0;
        ccfg.expert_cache.lfu_min_admit_score = 0.5;
        ccfg.expert_cache.lfu_max_promos_per_tok = 4;
        ccfg.expert_cache.force_null_events_for_test = true;
        std::unique_ptr<Qwen2Runner> r;
        ZWAAN_CHECK(Qwen2Runner::create(*model, ccfg, r).ok());
        ZWAAN_CHECK(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok());
        // Multi-phase repeating token bursts force promotions, hits on resident slots, AND evictions
        // so null-event compute synchronization fallback MUST execute unconditionally.
        const int32_t phases[] = {120, 250, 380, 510, 640, 770};
        for (int32_t g = 0; g < 48; ++g) {
            const int32_t tok = phases[(g / 8) % 6];
            ZWAAN_CHECK(r->eval_tokens(&tok, 1, n_pp + g, true).ok());
            r->expert_cache()->flush_promotions();
        }
        const auto st = r->expert_cache()->stats();
        std::printf("  [gpu-null-event-fallback] hits=%llu promos=%llu evicts=%llu null_sync_fallbacks=%llu\n",
                    static_cast<unsigned long long>(st.hits),
                    static_cast<unsigned long long>(st.promotions_completed),
                    static_cast<unsigned long long>(st.evictions),
                    static_cast<unsigned long long>(st.null_event_sync_fallbacks));
        ZWAAN_CHECK(st.hits > 0);
        ZWAAN_CHECK(st.promotions_completed > 0);
        ZWAAN_CHECK(st.evictions > 0);
        ZWAAN_CHECK(st.null_event_sync_fallbacks > 0);
    }

    // KV growth boundaries across Standard Attention AND Flash Attention (256->512->1024->2048->4096, P0-1).
    test_kv_growth_boundaries(*model, profile_path, max_slots, /*standard_attn=*/true);
    test_kv_growth_boundaries(*model, profile_path, max_slots, /*standard_attn=*/false);

    // External VRAM pressure fail-closed admission check + mid-run reactive shrink/release check.
    test_external_vram_pressure_fail_closed(*model, gpu_dev, profile_path);
    test_midrun_external_vram_pressure_shrink(*model, gpu_dev, profile_path);

    // Unsupported configurations fail-closed check (partial GPU layers & rejected static profile).
    if (run_leak_cycles) {
        model.reset();
        test_unsupported_configs_fail_closed(model_path, profile_path, gpu_dev);
        ZWAAN_CHECK(NativeWeightModel::load(model_path, wcfg, model).ok);
    }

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
            ZWAAN_CHECK(Qwen2Runner::create(*model, ccfg, r).ok());
            ZWAAN_CHECK(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok());
            int32_t tk = 0;
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, n_pp, true).ok());
            r->expert_cache()->flush_promotions();
        }
        ggml_backend_dev_memory(gpu_dev, &f1, &tot_vram);
        std::printf("  3x load/unload VRAM delta=%.1f MiB\n", (static_cast<double>(f1) - static_cast<double>(f0)) / 1048576.0);
        ZWAAN_CHECK(f0 <= f1 + (4ULL << 20));
    }

    model.reset();
    size_t free_after = 0;
    ggml_backend_dev_memory(gpu_dev, &free_after, &tot_vram);
    std::printf("  VRAM free before=%.1f MiB after=%.1f MiB delta=%.1f MiB\n",
                free_before / 1048576.0, free_after / 1048576.0,
                (static_cast<double>(free_after) - static_cast<double>(free_before)) / 1048576.0);
    std::puts("PASS: Z6.2 GPU parity, KV growth, resize-decode, cancel-recovery, routing-trace, and VRAM pressure checks ok");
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
