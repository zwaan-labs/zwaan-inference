// R1b differential parity vectors & internal versioned policy ABI verification.
// Compiles cleanly under `zwaan_add_native_cpp_test` and standalone ASan+UBSan
// (with -DZWAAN_POLICY_STANDALONE_ASAN, skipping only the runtime-linked PLE symbol).

#include "zwaan_adaptive_exec.h"
#include "zwaan_admission.h"
#include "zwaan_internal_policy_abi.h"
#if !defined(ZWAAN_POLICY_STANDALONE_ASAN)
#  include "zwaan_ple_storage.h"
#endif
#include "zwaan_sequence_boundary.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace zwaan::native;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[R1-PARITY FAIL] %s\n", msg);
    }
}

void test_internal_policy_abi_contracts() {
    static_assert(sizeof(zwaan_internal_policy_v1_t) == 864, "size mismatch");
    static_assert(offsetof(zwaan_internal_policy_v1_t, ple_cache_bytes) == 16, "ple_cache_bytes offset");
    static_assert(offsetof(zwaan_internal_policy_v1_t, cpu_tp_poll) == 40, "cpu_tp_poll offset");
    static_assert(offsetof(zwaan_internal_policy_v1_t, glm_has_rust_budget_plan) == 56, "glm flag offset");
    static_assert(offsetof(zwaan_internal_policy_v1_t, backend_dir) == 80, "backend_dir offset");
    static_assert(offsetof(zwaan_internal_policy_v1_t, device_backend) == 592, "device_backend offset");
    static_assert(offsetof(zwaan_internal_policy_v1_t, sched_op_offload) == 848, "sched_op_offload offset");

    // Empty-stack underflow fails cleanly.
    check(zwaan_internal_policy_pop_thread() == -1, "pop on empty stack returns -1");
    check(zwaan_internal_policy_push_thread(nullptr) == -1, "push nullptr rejected");

    // ABI mismatches rejected.
    zwaan_internal_policy_v1_t bad = zwaan_internal_policy_defaults();
    bad.struct_size = 123u;
    check(zwaan_internal_policy_push_thread(&bad) == -1, "bad struct_size rejected");
    bad = zwaan_internal_policy_defaults();
    bad.abi_version = 99u;
    check(zwaan_internal_policy_push_thread(&bad) == -1, "bad abi_version rejected");
    bad = zwaan_internal_policy_defaults();
    bad.cpu_tp_poll = 101;
    check(zwaan_internal_policy_push_thread(&bad) == -1, "out-of-range cpu_tp_poll rejected");
    bad = zwaan_internal_policy_defaults();
    std::memset(bad.ple_cont, 'x', sizeof(bad.ple_cont));
    check(zwaan_internal_policy_push_thread(&bad) == -1, "missing NUL rejected");

    zwaan_internal_policy_v1_t bad_out = zwaan_internal_policy_defaults();
    bad_out.abi_version = 42u;
    check(zwaan_internal_policy_resolve_effective(&bad_out) == -1, "resolve rejects bad abi_version");
    check(zwaan_internal_policy_resolve_effective(nullptr) == -1, "resolve rejects nullptr");

    // Nesting + cap=16 overflow + balanced pop.
    for (int i = 0; i < 16; ++i) {
        zwaan_internal_policy_v1_t frame = zwaan_internal_policy_defaults();
        frame.policy_source = ZWAAN_POLICY_SOURCE_RUST_CANONICAL;
        frame.cpu_tp_poll = i;
        check(zwaan_internal_policy_push_thread(&frame) == 0, "push within cap succeeds");
        const auto eff = zwaan_effective_policy();
        check(eff.policy_source == ZWAAN_POLICY_SOURCE_RUST_CANONICAL && eff.cpu_tp_poll == i,
              "nested push exposes top frame");
    }
    {
        zwaan_internal_policy_v1_t overflow = zwaan_internal_policy_defaults();
        check(zwaan_internal_policy_push_thread(&overflow) == -2, "push past cap=16 returns -2");
    }
    for (int i = 15; i >= 0; --i) {
        const auto eff = zwaan_effective_policy();
        check(eff.cpu_tp_poll == i, "LIFO frame preserved while popping");
        check(zwaan_internal_policy_pop_thread() == 0, "pop succeeds");
    }
    check(zwaan_internal_policy_pop_thread() == -1, "post-drain pop returns -1");

    // Cross-thread isolation.
    zwaan_internal_policy_v1_t main_pol = zwaan_internal_policy_defaults();
    main_pol.policy_source = ZWAAN_POLICY_SOURCE_RUST_CANONICAL;
    main_pol.cpu_tp_poll = 7;
    check(zwaan_internal_policy_push_thread(&main_pol) == 0, "main push");
    bool child_isolated = false;
    std::thread worker([&]() {
        const auto eff = zwaan_effective_policy();
        child_isolated = (eff.policy_source == ZWAAN_POLICY_SOURCE_RUST_CANONICAL && eff.cpu_tp_poll != 7);
        zwaan_internal_policy_v1_t child = zwaan_internal_policy_defaults();
        child.policy_source = ZWAAN_POLICY_SOURCE_RUST_CANONICAL;
        child.cpu_tp_poll = 33;
        if (zwaan_internal_policy_push_thread(&child) == 0) {
            child_isolated = child_isolated && (zwaan_effective_policy().cpu_tp_poll == 33);
            (void) zwaan_internal_policy_pop_thread();
        } else {
            child_isolated = false;
        }
    });
    worker.join();
    check(child_isolated, "thread-local stack isolates worker from caller");
    check(zwaan_effective_policy().cpu_tp_poll == 7, "main frame untouched by worker");
    check(zwaan_internal_policy_pop_thread() == 0, "main pop");

    // Snapshot caching & invalidation regression checks (O2 / OPT-01).
    ZwaanPolicySnapshot snap{};
    check(!snap.valid, "snapshot starts invalid");
    const uint64_t r0 = zwaan_internal_policy_revision();
    const auto & p0 = snap.get();
    check(snap.valid && snap.revision == r0 && p0.policy_source == ZWAAN_POLICY_SOURCE_RUST_CANONICAL,
          "snapshot populates on first access");
    const uint8_t orig_trace = p0.parity_trace_layers;
    // Direct mutation without revision bump proves subsequent get() hits cache without re-resolving.
    snap.policy.parity_trace_layers = static_cast<uint8_t>(orig_trace ^ 1u);
    check(snap.get().parity_trace_layers == static_cast<uint8_t>(orig_trace ^ 1u),
          "snapshot returns cached struct while revision unchanged");
    // Scoped thread push bumps TLS revision -> snapshot invalidates and refreshes immediately.
    zwaan_internal_policy_v1_t ov = zwaan_internal_policy_defaults();
    ov.policy_source = ZWAAN_POLICY_SOURCE_RUST_CANONICAL;
    ov.parity_trace_layers = 1u;
    ov.cpu_tp_poll = 19;
    check(zwaan_internal_policy_push_thread(&ov) == 0, "snapshot test push override");
    const auto & p1 = snap.get();
    check(snap.revision != r0 && p1.parity_trace_layers == 1u && p1.cpu_tp_poll == 19,
          "snapshot refreshes immediately on thread policy push");
    const uint64_t r1 = snap.revision;
    check(zwaan_internal_policy_pop_thread() == 0, "snapshot test pop override");
    const auto & p2 = snap.get();
    check(snap.revision != r1 && p2.parity_trace_layers == orig_trace,
          "snapshot refreshes immediately on thread policy pop");
    // Global cache invalidation bumps global epoch -> snapshot refreshes cleanly.
    const uint64_t r2 = snap.revision;
    snap.policy.quiet_logs = static_cast<uint8_t>(p2.quiet_logs ^ 1u);
    (void) zwaan_internal_policy_invalidate_cache();
    const auto & p3 = snap.get();
    check(snap.revision != r2 && p3.quiet_logs == static_cast<uint8_t>(p2.quiet_logs),
          "snapshot refreshes immediately on global policy invalidation");
}

void emit_json_vectors() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t GiB = 1ULL << 30;

    // 1. Env parsing vector (single-threaded before any worker exists).
#if !defined(_WIN32)
    setenv("ZWAAN_CPU_TP_POLL", "12", 1);
    setenv("ZWAAN_PLE_CACHE_MIB", "256", 1);
    setenv("ZWAAN_ROUTING_RING_CAP", "1024", 1);
    setenv("ZWAAN_GLM_KV_RESERVE_MIN_CHUNKS", "8", 1);
    setenv("ZWAAN_GLM_BORROW_QUANTUM", "6", 1);
    setenv("ZWAAN_GLM_ELASTIC", "1", 1);
    setenv("ZWAAN_HYBRID_SPLIT", "0", 1);
    setenv("ZWAAN_MIXED_KV_DTYPE", "1", 1);
    setenv("ZWAAN_PIN_P_CORES", "0", 1);
    setenv("ZWAAN_DEVICE_BACKEND", "vulkan", 1);
    setenv("ZWAAN_EXPERT_CACHE_MODE", "lfu", 1);
#endif
    const zwaan_internal_policy_v1_t env_p = zwaan_effective_policy();

    // 2. Dynamic VRAM floor & separated budget.
    const size_t vf_exp = zwaan_dynamic_vram_floor(8 * GiB, 16 * GiB, 256, 2, 128 * MiB, true);
    const size_t vf_8g = zwaan_dynamic_vram_floor(4 * GiB, 8 * GiB, 256, 2, 0, false);
    const size_t vf_free = zwaan_dynamic_vram_floor(2 * GiB, 0, 256, 1, 0, false);
    const size_t sep_kv = zwaan_plan_separated_vram_budget(4 * GiB, 8 * GiB, 512 * MiB, 3 * GiB, 256, 2 * GiB, false);
    const size_t sep_exp = zwaan_plan_separated_vram_budget(4 * GiB, 8 * GiB, 512 * MiB, 3 * GiB, 256, 2 * GiB, true);

    // 3. P3 admission cases.
    ZwaanP3AdmissionInput a_dbl{};
    a_dbl.free_vram_bytes = 8 * GiB;
    a_dbl.total_vram_bytes = 12 * GiB;
    a_dbl.p3_slot_bytes = 512 * MiB;
    a_dbl.has_async_dma = true;
    a_dbl.n_moe_layers = 24;
    a_dbl.n_tokens = 2048;
    a_dbl.n_ubatch = 512;
    a_dbl.host_mem.mem_total_bytes = 32 * GiB;
    a_dbl.host_mem.mem_available_bytes = 24 * GiB;
    const auto d_dbl = zwaan_evaluate_p3_admission(a_dbl);

    ZwaanP3AdmissionInput a_sng = a_dbl;
    a_sng.explicit_p3_buffers = 1;
    const auto d_sng = zwaan_evaluate_p3_admission(a_sng);

    ZwaanP3AdmissionInput a_psi = a_dbl;
    a_psi.host_mem.psi_available = true;
    a_psi.host_mem.psi_full_avg10 = 20.0;
    const auto d_psi = zwaan_evaluate_p3_admission(a_psi);

    ZwaanP3AdmissionInput a_rej = a_dbl;
    a_rej.free_vram_bytes = 64 * MiB;
    a_rej.compute_workspace_batch_bytes = 512 * MiB;
    const auto d_rej = zwaan_evaluate_p3_admission(a_rej);

    // 4. Resource budget validation (UMA + discrete).
    ZwaanHostMemorySnapshot h_ok{};
    h_ok.mem_total_bytes = 32 * GiB;
    h_ok.mem_available_bytes = 16 * GiB;
    ZwaanResourceBudget b_uma{};
    b_uma.is_unified_memory = true;
    b_uma.gpu_weights_bytes = 4 * GiB;
    b_uma.kv_cache_bytes = 2 * GiB;
    b_uma.file_backed_tensor_bytes = 4 * GiB;
    const auto r_uma_ok = zwaan_validate_resource_budget(b_uma, 0, 0, h_ok);

    ZwaanResourceBudget b_disc{};
    b_disc.gpu_weights_bytes = 6 * GiB;
    b_disc.kv_cache_bytes = 1 * GiB;
    b_disc.resident_model_weights_bytes = 4 * GiB;
    const auto r_disc_fail = zwaan_validate_resource_budget(b_disc, 4 * GiB, 8 * GiB, h_ok);

    // 5. Adaptive op_offload cost model.
    OpOffloadModelInput oo_dec{};
    oo_dec.cpu_exp_bytes = 10 * GiB;
    oo_dec.n_moe_layers = 24;
    oo_dec.n_experts = 64;
    oo_dec.n_experts_used = 8;
    oo_dec.n_tokens = 1;
    const auto o_dec = estimate_op_offload(oo_dec);

    OpOffloadModelInput oo_gpu = oo_dec;
    oo_gpu.n_tokens = 512;
    oo_gpu.free_vram_bytes = 8 * GiB;
    oo_gpu.max_single_exp_tensor_bytes = 256 * MiB;
    oo_gpu.pcie_h2d_bps = 20e9;
    oo_gpu.ddr_bw_bps = 20e9;
    oo_gpu.cpu_moe_gflops = 100.0;
    oo_gpu.gpu_moe_gflops = 5000.0;
    const auto o_gpu = estimate_op_offload(oo_gpu);

    OpOffloadModelInput oo_nop = oo_gpu;
    oo_nop.pcie_h2d_bps = 0.0;
    const auto o_nop = estimate_op_offload(oo_nop);

    // 6. D-11 SequenceTracker boundary evaluation.
    ZwaanSequenceTracker tr;
    ZwaanBoundaryObservation bobs{};
    bobs.timestamp_ms = 1000;
    bobs.is_unified_memory = false;
    bobs.has_discrete_vram = true;
    bobs.host_available_bytes = 2 * GiB;
    bobs.host_floor_bytes = GiB;
    bobs.vram_free_bytes = 2 * GiB;
    bobs.vram_floor_bytes = 512 * MiB;

    ZwaanSequenceResourceContext ctx_frag{};
    ctx_frag.allocator_fragmentation_ratio = 0.5;
    ctx_frag.next_workload_peak_host_bytes = 1800 * MiB;
    ctx_frag.optional_cache_host_bytes = 1000 * MiB;
    ctx_frag.reclaimable_engine_host_bytes = 512 * MiB;
    const auto d11_frag = tr.evaluate_boundary(
        ZwaanBoundaryEventKind::PreLargeAlloc, bobs, ctx_frag, ZWAAN_PRESSURE_NORMAL);

    ZwaanSequenceLifecycleEvent rec_ev{};
    rec_ev.event = ZwaanBoundaryEventKind::PostReclaim;
    rec_ev.timestamp_ms = 2000;
    rec_ev.latency_ms = 9000;
    tr.record_lifecycle_event(rec_ev);
    ZwaanSequenceResourceContext ctx_to{};
    ctx_to.residual_pressure_band = ZWAAN_PRESSURE_ELEVATED;
    ctx_to.reclaim_timeout_ms = 5000;
    ctx_to.next_workload_peak_host_bytes = 256 * MiB;
    const auto d11_to = tr.evaluate_boundary(
        ZwaanBoundaryEventKind::PreWorkloadAdmit, bobs, ctx_to, ZWAAN_PRESSURE_ELEVATED);

    // 7. PLE memory footprint (runtime-linked).
#if !defined(ZWAAN_POLICY_STANDALONE_ASAN)
    ZwaanHostMemorySnapshot h_rich{};
    h_rich.mem_total_bytes = 64 * GiB;
    h_rich.mem_available_bytes = 56 * GiB;
    const auto ple_rich = compute_ple_memory_footprint(h_rich, GiB, 2 * GiB, 4 * GiB, 0);
    ZwaanHostMemorySnapshot h_crowd{};
    h_crowd.mem_total_bytes = 16 * GiB;
    h_crowd.mem_available_bytes = 12 * GiB;
    const auto ple_crowd = compute_ple_memory_footprint(h_crowd, 8 * GiB, 2 * GiB, 6 * GiB, 0);
#endif

    std::printf(
        "{"
        "\"env\":{\"cpu_tp_poll\":%d,\"ple_cache_bytes\":%llu,\"routing_ring_cap\":%u,"
        "\"glm_kv_reserve_min_chunks\":%u,\"glm_borrow_quantum\":%u,\"glm_elastic\":%u,"
        "\"hybrid_split_disable\":%u,\"mixed_kv_dtype_mode\":%u,\"pin_p_cores_mode\":%u,"
        "\"device_backend\":\"%s\",\"expert_cache_mode\":\"%s\"},"
        "\"vram_floor\":{\"explicit\":%zu,\"eight_gib\":%zu,\"free_only\":%zu},"
        "\"separated_budget\":{\"kv_expand\":%zu,\"explicit\":%zu},"
        "\"p3\":{"
        "\"double\":{\"plan\":%d,\"buffers\":%d,\"reason\":\"%s\"},"
        "\"single\":{\"plan\":%d,\"buffers\":%d,\"reason\":\"%s\"},"
        "\"psi\":{\"plan\":%d,\"buffers\":%d,\"reason\":\"%s\"},"
        "\"reject\":{\"plan\":%d,\"buffers\":%d,\"reason\":\"%s\"}"
        "},"
        "\"budget\":{"
        "\"uma_ok\":{\"admitted\":%s,\"ram_req\":%zu,\"reason\":\"%s\"},"
        "\"disc_fail\":{\"admitted\":%s,\"vram_req\":%zu,\"reason\":\"%s\"}"
        "},"
        "\"op_offload\":{"
        "\"decode\":{\"enable\":%s,\"reason\":\"%s\"},"
        "\"gpu\":{\"enable\":%s,\"reason\":\"%s\"},"
        "\"no_probe\":{\"enable\":%s,\"reason\":\"%s\"}"
        "},"
        "\"d11\":{"
        "\"frag\":{\"action\":%u,\"reason\":%u,\"trim_host\":%llu,\"reclaim_host\":%llu},"
        "\"timeout\":{\"action\":%u,\"reason\":%u}"
        "}",
        env_p.cpu_tp_poll,
        static_cast<unsigned long long>(env_p.ple_cache_bytes),
        env_p.routing_ring_cap,
        env_p.glm_kv_reserve_min_chunks,
        env_p.glm_borrow_quantum,
        env_p.glm_elastic,
        env_p.hybrid_split_disable,
        env_p.mixed_kv_dtype_mode,
        env_p.pin_p_cores_mode,
        env_p.device_backend,
        env_p.expert_cache_mode,
        vf_exp, vf_8g, vf_free,
        sep_kv, sep_exp,
        static_cast<int>(d_dbl.plan), d_dbl.admitted_buffers, d_dbl.reason.c_str(),
        static_cast<int>(d_sng.plan), d_sng.admitted_buffers, d_sng.reason.c_str(),
        static_cast<int>(d_psi.plan), d_psi.admitted_buffers, d_psi.reason.c_str(),
        static_cast<int>(d_rej.plan), d_rej.admitted_buffers, d_rej.reason.c_str(),
        r_uma_ok.admitted ? "true" : "false", r_uma_ok.ram_required_bytes, r_uma_ok.reason.c_str(),
        r_disc_fail.admitted ? "true" : "false", r_disc_fail.vram_required_bytes, r_disc_fail.reason.c_str(),
        o_dec.enable_offload ? "true" : "false", o_dec.reason,
        o_gpu.enable_offload ? "true" : "false", o_gpu.reason,
        o_nop.enable_offload ? "true" : "false", o_nop.reason,
        static_cast<unsigned>(d11_frag.action), static_cast<unsigned>(d11_frag.reason),
        static_cast<unsigned long long>(d11_frag.suggested_trim_cache_host_bytes),
        static_cast<unsigned long long>(d11_frag.suggested_reclaim_host_bytes),
        static_cast<unsigned>(d11_to.action), static_cast<unsigned>(d11_to.reason));
#if !defined(ZWAAN_POLICY_STANDALONE_ASAN)
    std::printf(
        ",\"ple\":{"
        "\"rich\":{\"policy\":%u,\"cache\":%llu,\"eff_req\":%llu,\"reason\":\"%s\"},"
        "\"crowd\":{\"policy\":%u,\"cache\":%llu,\"eff_req\":%llu,\"reason\":\"%s\"}"
        "}",
        static_cast<unsigned>(ple_rich.decision.policy),
        static_cast<unsigned long long>(ple_rich.decision.cache_budget_bytes),
        static_cast<unsigned long long>(ple_rich.effective_ram_required_bytes),
        ple_rich.decision.reason,
        static_cast<unsigned>(ple_crowd.decision.policy),
        static_cast<unsigned long long>(ple_crowd.decision.cache_budget_bytes),
        static_cast<unsigned long long>(ple_crowd.effective_ram_required_bytes),
        ple_crowd.decision.reason);
#endif
    std::puts("}");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--emit-json") == 0) {
        emit_json_vectors();
        return 0;
    }
    test_internal_policy_abi_contracts();
    std::printf("test_zwaan_r1_policy_parity_vectors: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
