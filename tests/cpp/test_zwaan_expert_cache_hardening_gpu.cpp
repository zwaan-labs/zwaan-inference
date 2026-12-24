// Z6.2 GPU Hardening Closure Regression Suite:
//   - rebuild_fail    : deterministic static-subgraph rebuild failure after resize -> safe
//                       monolithic fallback (0 split IO VRAM) -> no thrashing -> recovery on next resize
//   - midstep_fail    : deterministic mid-step failure after layer 0 KV write -> GPU sync,
//                       zero leaked refcounts, append rollback (no unsafe replay), overwrite invalidation
//   - monolithic_vram : decoupled reactive VRAM reserve enforcement during monolithic decode
//                       (both n_kv > 4096 and node_observer_ paths)
//   - shrink          : mid-run partial shrink + permanent severe-pressure release verifying
//                       split_exec io_vram_bytes() == 0 + explicit regrowth via resize_slots()
//   - thread_owner    : sequential thread migration PASS + concurrent overlapping eval/reset fail-closed
//
// Zero llama.cpp dependencies.
#include "zwaan_expert_cache.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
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

void assert_all_slots_clean(const ExpertCache & ec) {
    const uint32_t cap = ec.capacity();
    for (uint32_t s = 0; s < cap; ++s) {
        ZWAAN_CHECK(ec.slot_refcount(s) == 0);
        const auto st = ec.slot_state(s);
        ZWAAN_CHECK(st == ExpertSlotState::Free || st == ExpertSlotState::Ready);
    }
}

Qwen2ContextConfig base_cfg(const std::string & profile_path, int32_t n_ctx, uint32_t cap,
                            ExpertCacheMode mode = ExpertCacheMode::Lfu) {
    Qwen2ContextConfig ccfg{};
    ccfg.n_ctx = n_ctx;
    ccfg.n_ubatch = std::min<int32_t>(512, n_ctx);
    ccfg.n_seq_max = 1;
    ccfg.n_threads = 4;
    ccfg.n_threads_batch = 4;
    ccfg.kv_type_k = GGML_TYPE_F16;
    ccfg.kv_type_v = GGML_TYPE_F16;
    ccfg.kv_offload = true;
    ccfg.attn_dispatch = AttentionDispatch::Auto;
    ccfg.op_offload_mode = OpOffloadMode::ForceOff;
    ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
    ccfg.expert_cache.mode = mode;
    ccfg.expert_cache.profile_path = profile_path;
    ccfg.expert_cache.max_slots_cap = cap;
    ccfg.expert_cache.overlap_cpu_gpu = true;
    ccfg.expert_cache.vram_reserve_bytes = 256ULL << 20;
    return ccfg;
}

void run_rebuild_fail(const NativeWeightModel & model, const std::string & profile_path) {
    std::unique_ptr<Qwen2Runner> r;
    ZWAAN_CHECK(Qwen2Runner::create(model, base_cfg(profile_path, 512, 16), r).ok());
    ZWAAN_CHECK(r->expert_cache() && r->expert_cache()->active());
    ZWAAN_CHECK(r->split_executor() && r->split_executor()->ready());

    const int32_t prompt[8] = {101, 202, 303, 404, 105, 206, 307, 408};
    ZWAAN_CHECK(r->eval_tokens(prompt, 8, 0, true).ok());
    int32_t tk = 0;
    ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
    ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8, true).ok());
    ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());

    std::string rerr;
    ZWAAN_CHECK(r->expert_cache()->resize_slots(8, &rerr));
    const uint64_t failed_gen = r->expert_cache()->arena_generation();
    r->split_executor()->set_fail_next_static_rebuild_for_test(true);

    // Must fall back cleanly to monolithic decode without crashing or leaving split IO VRAM allocated.
    ZWAAN_CHECK(r->eval_tokens(&tk, 1, 9, true).ok());
    const float * lg1 = r->logits_data(-1);
    ZWAAN_CHECK(lg1 && std::isfinite(lg1[0]));
    ZWAAN_CHECK(!r->split_executor()->ready());
    ZWAAN_CHECK(!r->split_executor()->has_buffers());
    ZWAAN_CHECK(r->split_executor()->io_vram_bytes() == 0);
    ZWAAN_CHECK(r->split_executor()->failed_arena_generation() == failed_gen);
    ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());

    // Subsequent tokens at the same arena generation stay cleanly on monolithic without thrashing.
    for (int32_t g = 0; g < 3; ++g) {
        ZWAAN_CHECK(r->eval_tokens(&tk, 1, 10 + g, true).ok());
        ZWAAN_CHECK(!r->split_executor()->ready());
        ZWAAN_CHECK(r->split_executor()->io_vram_bytes() == 0);
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
    }

    // Explicit resize advances arena_generation -> split executor reacquires and resumes seamlessly.
    ZWAAN_CHECK(r->expert_cache()->resize_slots(12, &rerr));
    ZWAAN_CHECK(r->expert_cache()->arena_generation() != failed_gen);
    ZWAAN_CHECK(r->eval_tokens(&tk, 1, 13, true).ok());
    ZWAAN_CHECK(r->split_executor()->ready());
    ZWAAN_CHECK(r->split_executor()->io_vram_bytes() > 0);
    ZWAAN_CHECK(r->split_executor()->built_arena_generation() == r->expert_cache()->arena_generation());
    r->expert_cache()->flush_promotions();
    assert_all_slots_clean(*r->expert_cache());
    std::puts("  [hardening:rebuild_fail] fallback(0B)->stable_mono->resize_recovery OK");
}

void run_midstep_fail(const NativeWeightModel & model, const std::string & profile_path) {
    std::unique_ptr<Qwen2Runner> r;
    ZWAAN_CHECK(Qwen2Runner::create(model, base_cfg(profile_path, 512, 16, ExpertCacheMode::Static), r).ok());
    ZWAAN_CHECK(r->expert_cache() && r->expert_cache()->active());
    ZWAAN_CHECK(r->split_executor() && r->split_executor()->ready());

    const int32_t prompt[8] = {101, 202, 303, 404, 105, 206, 307, 408};
    ZWAAN_CHECK(r->eval_tokens(prompt, 8, 0, true).ok());
    int32_t tk = 0;
    ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());

    // 1. Append mid-step failure at layer 0 (after pre_moe KV write + hit_experts launch).
    const int32_t used0 = r->kv_n_used();
    const int32_t pmax0 = r->kv_pos_max(0);
    const uint64_t syncs0 = r->stats().sync_calls;
    r->split_executor()->set_fail_midstep_layer_for_test(0);
    const auto ares = r->eval_tokens(&tk, 1, 8, true);
    ZWAAN_CHECK(ares.status == ExecStatus::InternalError);
    ZWAAN_CHECK(!r->is_invalid());
    ZWAAN_CHECK(r->kv_n_used() == used0 && r->kv_pos_max(0) == pmax0);
    ZWAAN_CHECK(r->stats().sync_calls > syncs0);
    assert_all_slots_clean(*r->expert_cache());

    // Clean decode at the rolled-back watermark must succeed immediately.
    ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8, true).ok());
    ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
    ZWAAN_CHECK(r->kv_n_used() == used0 + 1);

    // 2. Overwrite mid-step failure at layer 0 -> context invalidated, never replayed on monolithic.
    r->split_executor()->set_fail_midstep_layer_for_test(0);
    const auto ores = r->eval_tokens(&tk, 1, 0, true);
    ZWAAN_CHECK(ores.status == ExecStatus::InternalError);
    ZWAAN_CHECK(r->is_invalid() && r->stats().context_invalid);
    assert_all_slots_clean(*r->expert_cache());
    ZWAAN_CHECK(r->eval_tokens(&tk, 1, 9, true).status == ExecStatus::ContextInvalid);
    std::puts("  [hardening:midstep_fail] append_rollback+sync+0leaks & overwrite_invalidate OK");
}

void run_monolithic_vram(const NativeWeightModel & model, ggml_backend_dev_t gpu_dev,
                         const std::string & profile_path) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(gpu_dev);
    ZWAAN_CHECK(buft != nullptr);
    constexpr uint64_t kReserve = 256ULL << 20;

    // A. Monolithic decode via node_observer_ (split_step_id_ stays frozen while reserve check fires).
    {
        std::unique_ptr<Qwen2Runner> r;
        ZWAAN_CHECK(Qwen2Runner::create(model, base_cfg(profile_path, 512, 16, ExpertCacheMode::Static), r).ok());
        ZWAAN_CHECK(r->expert_cache() && r->expert_cache()->active());
        std::atomic<uint64_t> obs_calls{0};
        r->set_node_observer([&](const std::string &, const ggml_tensor *) {
            obs_calls.fetch_add(1, std::memory_order_relaxed);
        });
        const int32_t prompt[8] = {101, 202, 303, 404, 105, 206, 307, 408};
        ZWAAN_CHECK(r->eval_tokens(prompt, 8, 0, true).ok());
        int32_t tk = 0;
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        for (int32_t g = 0; g < 4; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        ZWAAN_CHECK(obs_calls.load() > 0);

        size_t free_mid = 0, tot = 0;
        ggml_backend_dev_memory(gpu_dev, &free_mid, &tot);
        const size_t leave = 100ULL << 20;
        ZWAAN_CHECK(free_mid > leave + (16ULL << 20));
        ggml_backend_buffer_t hog = ggml_backend_buft_alloc_buffer(buft, free_mid - leave);
        ZWAAN_CHECK(hog != nullptr);

        for (int32_t g = 4; g < 24; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        const auto st = r->expert_cache()->stats();
        ZWAAN_CHECK(st.vram_pressure_shrinks >= 1);
        ZWAAN_CHECK(!st.active && st.capacity_slots == 0);
        ZWAAN_CHECK(!r->split_executor()->ready() && r->split_executor()->io_vram_bytes() == 0);
        r->set_node_observer({});
        r.reset();
        ggml_backend_buffer_free(hog);
        std::puts("  [hardening:monolithic_vram:observer] decoupled reserve release + 0B IO OK");
    }

    // B. Monolithic decode beyond n_kv > 4096 (if model supports n_ctx_train >= 4200).
    if (model.arch().n_ctx_train < 4200) {
        std::puts("  [hardening:monolithic_vram:gt4096] skipped (model n_ctx_train < 4200)");
        return;
    }
    std::unique_ptr<Qwen2Runner> r;
    auto ccfg = base_cfg(profile_path, 4224, 16, ExpertCacheMode::Static);
    ZWAAN_CHECK(Qwen2Runner::create(model, ccfg, r).ok());
    ZWAAN_CHECK(r->expert_cache() && r->expert_cache()->active());

    const int32_t vlim = std::max<int32_t>(128, std::min<int32_t>(static_cast<int32_t>(model.arch().n_vocab), 32000));
    int32_t pos = 0;
    while (pos < 4100) {
        const int32_t chunk_n = std::min<int32_t>(512, 4100 - pos);
        std::vector<int32_t> chunk(static_cast<size_t>(chunk_n));
        for (int32_t i = 0; i < chunk_n; ++i) { chunk[static_cast<size_t>(i)] = 100 + (((pos + i) * 97 + 17) % (vlim - 100)); }
        ZWAAN_CHECK(r->eval_tokens(chunk.data(), chunk.size(), pos, pos + chunk_n == 4100).ok());
        pos += chunk_n;
    }
    int32_t tk = 0;
    ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
    // Decode 4 tokens past 4096 first so monolithic CUDA graph is warm and split_step_id_ is frozen.
    for (int32_t g = 0; g < 4; ++g) {
        ZWAAN_CHECK(r->eval_tokens(&tk, 1, pos++, true).ok());
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
    }
    const uint64_t sh0 = r->expert_cache()->stats().vram_pressure_shrinks;
    size_t free_mid = 0, tot = 0;
    ggml_backend_dev_memory(gpu_dev, &free_mid, &tot);
    const size_t leave = 100ULL << 20;
    ZWAAN_CHECK(free_mid > leave + (16ULL << 20));
    ggml_backend_buffer_t hog = ggml_backend_buft_alloc_buffer(buft, free_mid - leave);
    ZWAAN_CHECK(hog != nullptr);

    for (int32_t g = 0; g < 20; ++g) {
        ZWAAN_CHECK(r->eval_tokens(&tk, 1, pos++, true).ok());
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
    }
    size_t free_after = 0;
    ggml_backend_dev_memory(gpu_dev, &free_after, &tot);
    const auto st = r->expert_cache()->stats();
    std::printf("  [hardening:monolithic_vram:gt4096] pos=%d shrinks=%llu active=%d cap=%u io_bytes=%llu free_after=%.1fM\n",
                pos, static_cast<unsigned long long>(st.vram_pressure_shrinks - sh0),
                st.active ? 1 : 0, st.capacity_slots,
                static_cast<unsigned long long>(r->split_executor()->io_vram_bytes()),
                free_after / 1048576.0);
    ZWAAN_CHECK(st.vram_pressure_shrinks > sh0);
    ZWAAN_CHECK(!st.active && st.capacity_slots == 0 && r->split_executor()->io_vram_bytes() == 0);
    ZWAAN_CHECK(free_after >= leave || free_after >= kReserve);
    r.reset();
    ggml_backend_buffer_free(hog);
}

void run_shrink_and_regrowth(const NativeWeightModel & model, ggml_backend_dev_t gpu_dev,
                             const std::string & profile_path,
                             bool do_partial = true, bool do_release_regrow = true) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(gpu_dev);
    ZWAAN_CHECK(buft != nullptr);
    constexpr uint64_t kReserve = 256ULL << 20;

    // 1. Partial shrink restores reserve while keeping split executor active.
    if (do_partial) {
        std::unique_ptr<Qwen2Runner> r;
        ZWAAN_CHECK(Qwen2Runner::create(model, base_cfg(profile_path, 512, 0), r).ok());
        const uint32_t cap0 = r->expert_cache()->capacity();
        ZWAAN_CHECK(cap0 > 32 && r->split_executor()->io_vram_bytes() > 0);
        const int32_t prompt[8] = {101, 202, 303, 404, 105, 206, 307, 408};
        ZWAAN_CHECK(r->eval_tokens(prompt, 8, 0, true).ok());
        int32_t tk = 0;
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        for (int32_t g = 0; g < 4; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        size_t free_mid = 0, tot = 0;
        ggml_backend_dev_memory(gpu_dev, &free_mid, &tot);
        const size_t leave = 140ULL << 20;
        ZWAAN_CHECK(free_mid > leave + (16ULL << 20));
        ggml_backend_buffer_t hog = ggml_backend_buft_alloc_buffer(buft, free_mid - leave);
        ZWAAN_CHECK(hog != nullptr);
        for (int32_t g = 4; g < 24; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        r->expert_cache()->flush_promotions();
        size_t free_rec = 0;
        ggml_backend_dev_memory(gpu_dev, &free_rec, &tot);
        const auto st = r->expert_cache()->stats();
        ZWAAN_CHECK(st.vram_pressure_shrinks >= 1 && st.capacity_slots < cap0 && free_rec >= kReserve);
        r.reset();
        ggml_backend_buffer_free(hog);
        std::printf("  [hardening:shrink:partial] cap %u->%u free_rec=%.1fM OK\n",
                    cap0, st.capacity_slots, free_rec / 1048576.0);
    }

    // 2. Permanent severe-pressure release frees split-exec IO buffers (0B), then explicit regrowth restores them.
    if (do_release_regrow) {
        std::unique_ptr<Qwen2Runner> r;
        ZWAAN_CHECK(Qwen2Runner::create(model, base_cfg(profile_path, 512, 16, ExpertCacheMode::Static), r).ok());
        const uint64_t io0 = r->split_executor()->io_vram_bytes();
        ZWAAN_CHECK(io0 > 0);
        const int32_t prompt[8] = {101, 202, 303, 404, 105, 206, 307, 408};
        ZWAAN_CHECK(r->eval_tokens(prompt, 8, 0, true).ok());
        int32_t tk = 0;
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8, true).ok());
        ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());

        size_t free_mid = 0, tot = 0;
        ggml_backend_dev_memory(gpu_dev, &free_mid, &tot);
        const size_t leave = 140ULL << 20;
        ZWAAN_CHECK(free_mid > leave + (16ULL << 20));
        ggml_backend_buffer_t hog = ggml_backend_buft_alloc_buffer(buft, free_mid - leave);
        ZWAAN_CHECK(hog != nullptr);
        for (int32_t g = 1; g < 20; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        ZWAAN_CHECK(!r->expert_cache()->active() && r->expert_cache()->capacity() == 0);
        ZWAAN_CHECK(!r->split_executor()->ready() && !r->split_executor()->has_buffers());
        ZWAAN_CHECK(r->split_executor()->io_vram_bytes() == 0);

        ggml_backend_buffer_free(hog);
        std::string rerr;
        ZWAAN_CHECK(r->expert_cache()->resize_slots(8, &rerr));
        ZWAAN_CHECK(r->expert_cache()->active() && r->expert_cache()->capacity() == 8);
        for (int32_t g = 20; g < 24; ++g) {
            ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8 + g, true).ok());
            ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());
        }
        ZWAAN_CHECK(r->split_executor()->ready());
        ZWAAN_CHECK(r->split_executor()->io_vram_bytes() > 0);
        ZWAAN_CHECK(r->split_executor()->built_arena_generation() == r->expert_cache()->arena_generation());
        std::printf("  [hardening:shrink:release+regrow] io %llu->0->%llu OK\n",
                    static_cast<unsigned long long>(io0),
                    static_cast<unsigned long long>(r->split_executor()->io_vram_bytes()));
    }
}

void run_thread_owner(const NativeWeightModel & model, const std::string & profile_path) {
    std::unique_ptr<Qwen2Runner> r;
    ZWAAN_CHECK(Qwen2Runner::create(model, base_cfg(profile_path, 512, 16), r).ok());
    const int32_t prompt[8] = {101, 202, 303, 404, 105, 206, 307, 408};
    ZWAAN_CHECK(r->eval_tokens(prompt, 8, 0, true).ok());
    int32_t tk = 0;
    ZWAAN_CHECK(r->sample_greedy(-1, tk).ok());

    std::thread ta([&]() { ZWAAN_CHECK(r->eval_tokens(&tk, 1, 8, true).ok()); ZWAAN_CHECK(r->sample_greedy(-1, tk).ok()); });
    ta.join();
    std::thread tb([&]() { ZWAAN_CHECK(r->eval_tokens(&tk, 1, 9, true).ok()); ZWAAN_CHECK(r->sample_greedy(-1, tk).ok()); });
    tb.join();
    ZWAAN_CHECK(r->owner_violations() == 0);
    ZWAAN_CHECK(r->expert_cache()->owner_violations() == 0);
    ZWAAN_CHECK(r->split_executor()->owner_violations() == 0);

    std::atomic<bool> in_obs{false};
    std::atomic<bool> obs_done{false};
    r->set_node_observer([&](const std::string &, const ggml_tensor *) {
        bool exp = false;
        if (in_obs.compare_exchange_strong(exp, true, std::memory_order_acq_rel)) {
            while (!obs_done.load(std::memory_order_acquire)) { std::this_thread::yield(); }
        }
    });
    std::thread t_eval([&]() { ZWAAN_CHECK(r->eval_tokens(&tk, 1, 10, true).ok()); });
    while (!in_obs.load(std::memory_order_acquire)) { std::this_thread::yield(); }
    const uint64_t rv0 = r->owner_violations();
    ZWAAN_CHECK(r->eval_tokens(&tk, 1, 11, true).status == ExecStatus::InternalError);
    ZWAAN_CHECK(r->reset().status == ExecStatus::InternalError);
    obs_done.store(true, std::memory_order_release);
    t_eval.join();
    r->set_node_observer({});
    ZWAAN_CHECK(r->owner_violations() >= rv0 + 2);
    r->expert_cache()->flush_promotions();
    assert_all_slots_clean(*r->expert_cache());
    std::puts("  [hardening:thread_owner] sequential_migration+concurrent_reject OK");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_zwaan_expert_cache_hardening_gpu <model> <argetrc_profile> [--mode all|shrink|release_regrow|rebuild_fail|midstep_fail|monolithic_vram|thread_owner]\n");
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string profile_path = argv[2];
    std::string mode = "all";
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) { mode = argv[++i]; }
    }
    ggml_backend_dev_t gpu_dev = find_gpu();
    ZWAAN_CHECK(gpu_dev && "GPU required for hardening suite");

    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = true;
    wcfg.gpu_device = gpu_dev;
    wcfg.n_gpu_layers = 99;
    wcfg.offload_routed_experts = false;
    std::unique_ptr<NativeWeightModel> model;
    ZWAAN_CHECK(NativeWeightModel::load(model_path, wcfg, model).ok);

    if (mode == "all" || mode == "rebuild_fail")    { run_rebuild_fail(*model, profile_path); }
    if (mode == "all" || mode == "midstep_fail")    { run_midstep_fail(*model, profile_path); }
    if (mode == "all" || mode == "monolithic_vram") { run_monolithic_vram(*model, gpu_dev, profile_path); }
    if (mode == "all" || mode == "shrink")          { run_shrink_and_regrowth(*model, gpu_dev, profile_path, true, true); }
    if (mode == "release_regrow")                   { run_shrink_and_regrowth(*model, gpu_dev, profile_path, false, true); }
    if (mode == "all" || mode == "thread_owner")    { run_thread_owner(*model, profile_path); }
    std::printf("PASS: Z6.2 GPU hardening suite (%s)\n", mode.c_str());
    return 0;
}
