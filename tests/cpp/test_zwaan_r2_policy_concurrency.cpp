// R2b concurrency & isolation tests for the canonical Rust-owned thread-local policy ABI.
// Exercises nested push/pop (cap 16), validation rejections, multi-thread isolation, and
// concurrent live C99 `zwaan_engine_create` + `zwaan_model_load` calls with distinct backends.

#include "zwaan_engine.h"
#include "zwaan_internal_policy_abi.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_pass{0};
std::atomic<int> g_fail{0};

void check(bool cond, const char * msg) {
    if (cond) {
        g_pass.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_fail.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[R2-POLICY-FAIL] %s\n", msg);
    }
}

void test_validation_and_nested_stack() {
    zwaan_internal_policy_v1_t def = zwaan_internal_policy_defaults();
    check(def.policy_source == ZWAAN_POLICY_SOURCE_RUST_CANONICAL, "defaults use RUST_CANONICAL");
    check(zwaan_internal_policy_pop_thread() == -1, "empty pop underflows");
    check(zwaan_internal_policy_push_thread(nullptr) == -1, "null push rejected");

    // Transitional policy_source (0) must now be rejected.
    zwaan_internal_policy_v1_t bad = def;
    bad.policy_source = 0u;
    check(zwaan_internal_policy_push_thread(&bad) == -1, "transitional policy_source=0 rejected");

    bad = def;
    bad.struct_size = 64u;
    check(zwaan_internal_policy_push_thread(&bad) == -1, "bad struct_size rejected");

    bad = def;
    bad.abi_version = 99u;
    check(zwaan_internal_policy_push_thread(&bad) == -1, "bad abi_version rejected");

    bad = def;
    bad.cpu_tp_poll = 101;
    check(zwaan_internal_policy_push_thread(&bad) == -1, "cpu_tp_poll=101 rejected");

    bad = def;
    std::memset(bad.device_backend, 'z', sizeof(bad.device_backend));
    check(zwaan_internal_policy_push_thread(&bad) == -1, "unterminated buffer rejected");

    for (int i = 0; i < 16; ++i) {
        zwaan_internal_policy_v1_t frame = def;
        frame.cpu_tp_poll = i;
        check(zwaan_internal_policy_push_thread(&frame) == 0, "nested push succeeds");
        const auto eff = zwaan_effective_policy();
        check(eff.policy_source == ZWAAN_POLICY_SOURCE_RUST_CANONICAL && eff.cpu_tp_poll == i,
              "nested push top visible");
    }
    check(zwaan_internal_policy_push_thread(&def) == -2, "push past cap=16 returns -2");
    for (int i = 15; i >= 0; --i) {
        check(zwaan_effective_policy().cpu_tp_poll == i, "LIFO pop restores prior frame");
        check(zwaan_internal_policy_pop_thread() == 0, "pop succeeds");
    }
    check(zwaan_internal_policy_pop_thread() == -1, "post-drain pop returns -1");
}

void test_canonical_policy_evaluators() {
    zwaan_policy_op_offload_input_c_t oi{};
    oi.n_tokens = 1;
    oi.n_moe_layers = 12;
    oi.n_experts = 8;
    oi.n_experts_used = 2;
    oi.cpu_exp_bytes = 1ULL << 30;
    zwaan_policy_op_offload_decision_c_t dec{};
    check(zwaan_internal_estimate_op_offload(&oi, &dec) == 0, "op_offload call ok");
    check(dec.enable_offload == 0u && dec.reason != nullptr &&
              std::strcmp(dec.reason, "decode_sparse_routing") == 0,
          "decode op_offload routes canonically");

    const uint64_t f = zwaan_internal_dynamic_vram_floor(4ULL << 30, 8ULL << 30, 256u, 2u, 0u, 0u);
    check(f >= (32ULL << 20) && f <= (512ULL << 20), "dynamic_vram_floor bounded");

    const uint64_t ws = zwaan_internal_estimate_glm_sched_ws(
        4096, 32, 32000, 128, 128, 11008, 512, 4096, 1, 1u);
    check(ws > 0u && (ws % 4096u) == 0u, "glm sched ws aligned");
}

void test_concurrent_workers_and_live_c99_contexts() {
    const auto fake_path = std::filesystem::temp_directory_path() / "zwaan_r2_policy_missing.gguf";
    {
        std::ofstream ofs(fake_path, std::ios::binary | std::ios::trunc);
    }

    zwaan_engine_t * eng = nullptr;
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;
    const zwaan_status_t cr = zwaan_engine_create(&ep, &eng);
    check(cr == ZWAAN_STATUS_OK && eng != nullptr, "engine create ok");

    zwaan_internal_policy_v1_t main_pol = zwaan_internal_policy_defaults();
    main_pol.cpu_tp_poll = 5;
    std::snprintf(main_pol.device_backend, sizeof(main_pol.device_backend), "main_be");
    check(zwaan_internal_policy_push_thread(&main_pol) == 0, "main push");

    constexpr int kWorkers = 8;
    constexpr int kIters = 20;
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int t = 0; t < kWorkers; ++t) {
        workers.emplace_back([eng, t, &fake_path]() {
            const auto initial = zwaan_effective_policy();
            check(initial.policy_source == ZWAAN_POLICY_SOURCE_RUST_CANONICAL, "worker sees RUST_CANONICAL");
            check(std::strcmp(initial.device_backend, "main_be") != 0, "worker isolated from main frame");

            for (int it = 0; it < kIters; ++it) {
                const std::string tag = "worker_be_" + std::to_string(t) + "_" + std::to_string(it);
                zwaan_internal_policy_v1_t p = zwaan_internal_policy_defaults();
                p.cpu_tp_poll = 10 + t;
                std::snprintf(p.device_backend, sizeof(p.device_backend), "%s", tag.c_str());
                check(zwaan_internal_policy_push_thread(&p) == 0, "worker outer push");

                // Nested override inside same worker.
                zwaan_internal_policy_v1_t inner = p;
                inner.cpu_tp_poll = 50 + t;
                check(zwaan_internal_policy_push_thread(&inner) == 0, "worker inner push");
                check(zwaan_effective_policy().cpu_tp_poll == 50 + t, "worker sees inner");
                check(zwaan_internal_policy_pop_thread() == 0, "worker inner pop");

                const auto restored = zwaan_effective_policy();
                check(restored.cpu_tp_poll == 10 + t && std::strcmp(restored.device_backend, tag.c_str()) == 0,
                      "worker outer restored");

                if (eng) {
                    zwaan_model_params_t mp = zwaan_model_default_params();
                    mp.n_gpu_layers = 1;
                    zwaan_model_t * mdl = nullptr;
                    const zwaan_status_t st = zwaan_model_load(eng, fake_path.string().c_str(), &mp, &mdl);
                    const char * err = zwaan_last_error_message();
                    check(st == ZWAAN_STATUS_INVALID_ARGUMENT && mdl == nullptr, "invalid backend rejected");
                    check(err != nullptr && std::strstr(err, tag.c_str()) != nullptr,
                          "concurrent zwaan_model_load used calling thread policy frame");
                }
                check(zwaan_internal_policy_pop_thread() == 0, "worker outer pop");
            }
        });
    }
    for (auto & w : workers) { w.join(); }

    const auto main_after = zwaan_effective_policy();
    check(main_after.cpu_tp_poll == 5 && std::strcmp(main_after.device_backend, "main_be") == 0,
          "main frame untouched after workers");
    check(zwaan_internal_policy_pop_thread() == 0, "main pop");
    if (eng) { zwaan_engine_free(eng); }
    std::error_code ec;
    std::filesystem::remove(fake_path, ec);
}

} // namespace

int main() {
    test_validation_and_nested_stack();
    test_canonical_policy_evaluators();
    test_concurrent_workers_and_live_c99_contexts();
    {
        ZwaanPolicySnapshot snap;
        const uint64_t rev0 = zwaan_internal_policy_revision();
        check(zwaan_internal_policy_thread_depth() == 0u, "initial depth 0");
        const auto & p0 = snap.get();
        check(snap.valid && snap.revision == rev0 && p0.policy_source == ZWAAN_POLICY_SOURCE_RUST_CANONICAL,
              "snapshot populates initially");
        zwaan_internal_policy_v1_t ov = zwaan_internal_policy_defaults();
        ov.cpu_tp_poll = 42;
        check(zwaan_internal_policy_push_thread(&ov) == 0, "snapshot test push");
        check(zwaan_internal_policy_thread_depth() == 1u, "depth becomes 1 after push");
        check(snap.get().cpu_tp_poll == 42, "snapshot refreshes on TLS push");
        const uint64_t rev1 = snap.revision;
        check(rev1 != rev0, "snapshot revision changed on push");
        const uint64_t rev_inv = zwaan_internal_policy_invalidate_cache();
        check(rev_inv > rev1, "global invalidation bumps revision");
        (void) snap.get();
        check(snap.revision == rev_inv, "snapshot refreshes on global invalidation");
        check(zwaan_internal_policy_pop_thread() == 0, "snapshot test pop");
        check(zwaan_internal_policy_thread_depth() == 0u, "depth returns to 0 after pop");
        check(snap.get().cpu_tp_poll != 42, "snapshot refreshes on TLS pop");
    }
    std::printf("test_zwaan_r2_policy_concurrency: %d passed, %d failed\n",
                g_pass.load(), g_fail.load());
    return (g_fail.load() == 0) ? 0 : 1;
}
