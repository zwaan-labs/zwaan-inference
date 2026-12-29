// Comprehensive Unit & Live-Probe Test Suite for Z10-B.3 Kernel Dispatch,
// Autotuning, Threadpool, CUDA DLL Diagnostics, and Unified T0 Probe.
// Covers: Z10B-03 (P3), Z10B-04 (P1), Z10B-12, Z10B-25 (RFC 07), Z10B-26 (RFC 08).

#include "zwaan_adaptive_exec.h"
#include "zwaan_autotune.h"
#include "zwaan_backend_loader.h"
#include "zwaan_cpu_threadpool.h"
#include "zwaan_kernel_dispatch.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "FAIL: %s\n", msg.c_str()); }
}

void test_z10b03_probe_contract() {
    // Working-set sizing: 16x L3, clamped [64 MiB, 256 MiB], <=12.5% avail RAM.
    check(compute_ddr_working_set_bytes(8ULL << 20, 32ULL << 30) == (128ULL << 20), "8MiB L3 -> 128MiB WS");
    check(compute_ddr_working_set_bytes(2ULL << 20, 32ULL << 30) == (64ULL << 20),  "2MiB L3 clamped 64MiB");
    check(compute_ddr_working_set_bytes(64ULL << 20, 64ULL << 30) == (256ULL << 20), "64MiB L3 clamped 256MiB");
    check(compute_ddr_working_set_bytes(8ULL << 20, 512ULL << 20) == (64ULL << 20), "tight RAM caps WS <=12.5%");

    // UMA skip & D3cold guard (must NOT touch GPU or wake suspended dGPU).
    AdaptiveProbeOptions uma{};
    uma.is_unified_memory = true;
    uma.probe_matmul_compute = false;
    uma.avail_ram_bytes = 32ULL << 30;
    uma.l3_bytes_override = 8ULL << 20;
    uma.physical_cores = 2;
    uma.logical_cores = 4;
    const auto p_uma = probe_adaptive_hardware(nullptr, nullptr, nullptr, GGML_TYPE_Q4_0, false, 2, nullptr, 0, uma);
    check(!p_uma.pcie_bw_measured && std::string(p_uma.pcie_probe_skipped_reason) == "uma", "UMA skips PCIe probe");
    check(p_uma.ddr_bw_bps > 0.0 && p_uma.ddr_working_set_bytes == (128ULL << 20), "MT DDR sweep runs cleanly");
    const std::string j_uma = format_adaptive_probe_json(p_uma);
    check(j_uma.find("\"schema_version\":\"zwaan.hw_probe.v1\"") != std::string::npos, "probe JSON schema tag");
    check(j_uma.find("\"skipped_reason\":\"uma\"") != std::string::npos, "probe JSON UMA skipped_reason");

    AdaptiveProbeOptions d3{};
    d3.dgpu_runtime_suspended = true;
    d3.allow_wake = false;
    d3.probe_matmul_compute = false;
    d3.l3_bytes_override = 4ULL << 20;
    d3.avail_ram_bytes = 32ULL << 30;
    d3.physical_cores = 2;
    d3.logical_cores = 4;
    const auto p_d3 = probe_adaptive_hardware(nullptr, nullptr, nullptr, GGML_TYPE_Q4_0, false, 2, nullptr, 0, d3);
    check(!p_d3.pcie_bw_measured && std::string(p_d3.pcie_probe_skipped_reason) == "d3cold_suspended", "D3cold guard skips probe");

    // Live GPU probe if CUDA backend available and opted in via ZWAAN_TEST_LIVE_GPU=1.
    if (const char * live = std::getenv("ZWAAN_TEST_LIVE_GPU"); live && std::string(live) == "1") {
        ensure_ggml_backends_loaded();
        ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gdev) {
            ggml_backend_t gbe = ggml_backend_dev_init(gdev, nullptr);
            if (gbe) {
                AdaptiveProbeOptions lo{};
                lo.probe_matmul_compute = false;
                const auto lp = probe_adaptive_hardware(gdev, gbe, nullptr, GGML_TYPE_Q4_0, false, 4, nullptr, 0, lo);
                std::printf("LIVE_PROBE_JSON: %s\n", format_adaptive_probe_json(lp).c_str());
                check(lp.pcie_bw_measured, "live GPU PCIe probe measured");
                check(lp.pcie_h2d_bps > 0.5e9 && lp.pcie_d2h_bps > 0.5e9, "live pinned H2D/D2H > 0.5 GB/s");
                check(lp.pcie_pageable_h2d_bps > 0.0 && lp.pcie_pageable_d2h_bps > 0.0, "live pageable H2D/D2H measured");
                check(lp.pcie_lat_4k_h2d_us > 0.0 && lp.pcie_lat_4k_d2h_us > 0.0, "live 4KiB latency measured");
                check(lp.ddr_bw_bps > 5e9, "live MT DDR > 5 GB/s");
                ggml_backend_free(gbe);
            }
        }
    }
}

void test_z10b04_threadpool() {
    // 1. Flat / non-SMT CPU must keep poll=5 when eff_n == phys == logical.
    platform::CpuCoreTopology flat{};
    flat.physical_cores = 4;
    flat.logical_cores  = 4;
    flat.p_core_ids     = {0, 1, 2, 3};
    const auto pf = build_threadpool_params(4, 5, flat, false);
    check(pf.poll == 5u, "flat non-SMT keeps poll=5 at full core count");

    // 2. SMT host occupying all logical threads drops to poll=0 unless explicit override.
    platform::CpuCoreTopology smt{};
    smt.physical_cores = 4;
    smt.logical_cores  = 8;
    smt.p_core_ids     = {0, 1, 2, 3};
    const auto ps4 = build_threadpool_params(4, 5, smt, false);
    const auto ps8 = build_threadpool_params(8, 5, smt, false);
    const auto ps8_ov = build_threadpool_params(8, 5, smt, true);
    check(ps4.poll == 5u, "SMT host at phys=4 keeps poll=5");
    check(ps8.poll == 0u, "SMT host at logical=8 drops to poll=0");
    check(ps8_ov.poll == 5u, "explicit poll=5 overrides SMT poll=0");

    // 3. AlignedGatedBarrier cache-line alignment & gated notify_all.
    check(alignof(AlignedGatedBarrier) >= 64, "AlignedGatedBarrier 64B aligned");
    AlignedGatedBarrier bar{};
    check(!bar.notify_all_if_parked(), "gated notify skips broadcast when 0 parked");
    std::atomic<bool> ready{false};
    std::thread waiter([&]() {
        bar.wait_until([&]() { return ready.load(std::memory_order_acquire); });
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ready.store(true, std::memory_order_release);
    const uint64_t gen = bar.advance_and_wake();
    waiter.join();
    check(gen == 1u && bar.parked_waiters.load() == 0, "gated barrier wakes waiter cleanly");

    // 4. Owner P-core affinity persistence tracking.
    CpuThreadpool tp;
    tp.set_pin_owner_p_cores(true);
    check(tp.pin_owner_p_cores(), "pin_owner_p_cores enabled");
    tp.reset_owner_affinity_tracking();
    (void) tp.ensure_owner_p_core_affinity(true);
}

void test_z10b12_cuda_dll_diagnostics() {
    auto d12 = diagnose_cuda_dll_entries({"cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"});
    check(d12.kind == CudaToolkitDllKind::Cuda12Only, "CUDA 12 only detected");
    auto d13 = diagnose_cuda_dll_entries({"cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"});
    check(d13.kind == CudaToolkitDllKind::Cuda13Only && d13.guidance.find("bin\\x64") != std::string::npos,
          "CUDA 13 only emits bin\\x64 guidance");
    auto dboth = diagnose_cuda_dll_entries({
        "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll",
        "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"
    });
    check(dboth.kind == CudaToolkitDllKind::SideBySide12And13, "side-by-side 12+13 detected");
    auto dinc = diagnose_cuda_dll_entries({"cudart64_13.dll"});
    check(dinc.kind == CudaToolkitDllKind::Incomplete, "incomplete DLL set detected");
    auto dnone = diagnose_cuda_dll_entries({"kernel32.dll"});
    check(dnone.kind == CudaToolkitDllKind::None, "no CUDA DLLs detected");
}

void test_z10b25_dispatch() {
    // Shape buckets: only pad when <=5% overhead or masked tail.
    auto b_exact = canonicalize_graph_shape_bucket(16, 100, false, 0.05);
    check(b_exact.bucket_n_tokens == 16 && !b_exact.tokens_padded && b_exact.bucket_n_kv == 256, "exact bucket 16/256");
    auto b_nopad = canonicalize_graph_shape_bucket(17, 300, false, 0.05);
    check(b_nopad.bucket_n_tokens == 17 && !b_nopad.tokens_padded && b_nopad.bucket_n_kv == 512, "skip high-overhead pad");
    auto b_pad = canonicalize_graph_shape_bucket(17, 300, true, 0.05);
    check(b_pad.bucket_n_tokens == 32 && b_pad.tokens_padded, "masked tail allows bucket pad 17->32");
    auto b_small_pad = canonicalize_graph_shape_bucket(245, 512, false, 0.05);
    check(b_small_pad.bucket_n_tokens == 256 && b_small_pad.tokens_padded, "245->256 <=5% overhead");

    // Error-910 circuit breaker trips after >3 events in 64 steps and recovers after cooldown.
    CudaGraphCircuitBreaker cb(3, 4);
    check(!cb.record_step(true), "event 1 no trip");
    check(!cb.record_step(true), "event 2 no trip");
    check(!cb.record_step(true), "event 3 no trip");
    check(cb.record_step(true) && cb.is_tripped() && cb.total_trips() == 1u, "event 4 trips breaker");
    for (int i = 0; i < 64; ++i) { (void) cb.record_step(false); }
    check(!cb.is_tripped(), "breaker recovers after clean window + cooldown");

    // GRAPH_OPT n_SM >= 64 gate + SM86 strict_f32_acc + Z77-FAOFF-01 + Metal UMA skip.
    DispatchHardwareCaps sm86{};
    sm86.backend = DispatchBackendKind::Cuda;
    sm86.sm_count = 20;
    sm86.compute_cap_major = 8;
    sm86.compute_cap_minor = 6;
    DispatchWorkloadDesc wl{};
    wl.n_tokens = 32; wl.n_kv = 512; wl.paged_kv = true; wl.has_paged_holes = true;
    DispatchUserOverrides ov{};
    auto p20 = resolve_kernel_dispatch(sm86, wl, ov, /*autotune_graph_opt=*/true, nullptr);
    check(!p20.enable_graph_opt && p20.use_flash_attn && !p20.skip_pcie_promoter, "20-SM GPU disables GRAPH_OPT");

    DispatchHardwareCaps sm80 = sm86;
    sm80.sm_count = 108;
    auto p108 = resolve_kernel_dispatch(sm80, wl, ov, true, nullptr);
    check(p108.enable_graph_opt, "108-SM GPU enables autotuned GRAPH_OPT");

    DispatchWorkloadDesc wl_strict = wl;
    wl_strict.quality_mode = QualityDispatchMode::StrictF32Acc;
    auto p_strict = resolve_kernel_dispatch(sm86, wl_strict, ov, false, nullptr);
    check(p_strict.use_strict_f32_acc && !p_strict.use_flash_attn && p_strict.fa_off_hole_warning,
          "strict_f32_acc switches off SM86 MMA FA and emits Z77-FAOFF-01 hole warning");

    DispatchHardwareCaps metal{};
    metal.backend = DispatchBackendKind::Metal;
    metal.is_unified_memory = true;
    auto pm = resolve_kernel_dispatch(metal, wl, ov, false, nullptr);
    check(pm.skip_pcie_promoter && !pm.enable_cuda_graphs, "Metal UMA skips PCIe promoter & CUDA graphs");

    // Extended ISA / topology smoke checks (non-crashing on any host).
    const auto ext_isa = probe_extended_cpu_isa();
    const auto ext_topo = probe_extended_cpu_topology();
    check(ext_topo.total_logical_cores >= 1 && ext_topo.total_physical_cores >= 1, "ext topology sane");
    (void) ext_isa;
    (void) set_current_thread_qos(true);
}

void test_z10b26_autotune(const fs::path & tmp) {
    // FIPS 180-4 SHA-256 known vectors.
    check(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "SHA-256 empty");
    check(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 abc");

    // Multi-GPU order invariance & power-profile separation.
    AutotuneHardwareFingerprint hw1{};
    hw1.os = "linux"; hw1.arch = "x86_64"; hw1.physical_cores = 4; hw1.logical_cores = 8;
    hw1.ram_total_bucket_gib = 32; hw1.power_profile = "ac_perf";
    hw1.gpus = {
        {"cuda", "0x10de", "0x25a0", "8.6", 20, 4096, false, 8.0, 4},
        {"vulkan", "0x8086", "0x9a49", "gen12", 0, 0, true, 0.0, 0},
    };
    AutotuneHardwareFingerprint hw2 = hw1;
    std::swap(hw2.gpus[0], hw2.gpus[1]);
    check(compute_hw_fingerprint_sha256(hw1) == compute_hw_fingerprint_sha256(hw2), "sorted multi-GPU fingerprint invariant");
    hw2.power_profile = "battery";
    check(compute_hw_fingerprint_sha256(hw1) != compute_hw_fingerprint_sha256(hw2), "battery != ac_perf fingerprint");

    // Budgets, thermal gates, win margins.
    check(budget_for_tier(AutotuneTier::T0MicroProbe).max_wall_ms == 250.0, "T0 250ms budget");
    check(budget_for_tier(AutotuneTier::T1Quick).max_candidates == 6u, "T1 <=6 candidates");
    check(budget_for_tier(AutotuneTier::T2Deep).max_candidates == 16u, "T2 <=16 candidates");
    check(thermal_can_start_tune({60.0, 55.0, false, 0.0}), "cool sample allows tune");
    check(!thermal_can_start_tune({75.0, 55.0, false, 0.0}), "75C CPU blocks tune start");
    check(!thermal_can_start_tune({60.0, 72.0, false, 0.0}), "72C GPU blocks tune start");
    check(thermal_sample_tainted({92.0, 60.0, false, 0.0}), "92C CPU taints sample");
    check(thermal_sample_tainted({60.0, 60.0, false, 0.15}), ">10% GPU clock drop taints");
    check(autotune_min_win_pct(0.01, true) == 3.0, "verified thermal min win 3%");
    check(autotune_min_win_pct(0.01, false) == 6.0, "unverified thermal min win 6%");
    check(autotune_min_win_pct(0.04, true) == 8.0, "IQR scales min win margin");

    // Class 0 / 1 / 2 parity guardrails.
    std::string reason;
    AutotuneQualityMetrics q0{QualityRiskClass::Class0Scheduling, 0, 0.0, 1.0, 0.0, 1.0, 5.0, 0.0, false, true};
    check(evaluate_quality_guardrail(q0, reason), "Class 0 exact passes");
    q0.max_abs = 1e-6;
    check(!evaluate_quality_guardrail(q0, reason), "Class 0 non-zero max_abs rejected");
    AutotuneQualityMetrics q1{QualityRiskClass::Class1GraphLaunch, 0, 1e-3, 0.99995, 0.0005, 0.995, 4.95, 0.0, false, true};
    check(evaluate_quality_guardrail(q1, reason), "Class 1 passes");
    AutotuneQualityMetrics q2{QualityRiskClass::Class2PrecisionCodec, 0, 0.1, 0.996, 0.01, 0.92, 4.5, 2.0, true, true};
    check(evaluate_quality_guardrail(q2, reason), "Class 2 passes");
    q2.ppl_delta_pct = 74.8; // blocks Q4_0 KV collapse
    check(!evaluate_quality_guardrail(q2, reason), "Class 2 rejects +74.8% PPL");

    // Atomic persistence, cache hit, compat mismatch, expiry, drift, override, quarantine.
    AutotuneRuntimeCompat compat{"0.1.0-beta.5", 1, "abc", "1579b02", "icelake", false, "cuda", "620.85.02", "13.5.79", "gcc-16.2"};
    AutotuneWorkloadKey wl{"sampled_fp_v1", "deadbeef", "gemma4_moe", "decode_single", 2048, "1", "f16", true, false, "exact"};
    AutotuneSelectedKnobs def_k{4, 4, 5, true, 256, false, 0.06};
    AutotuneProfile prof{};
    prof.profile_key_sha256    = compute_profile_key_sha256(hw1, compat, wl);
    prof.hw_fingerprint_sha256 = compute_hw_fingerprint_sha256(hw1);
    prof.created_epoch_s       = 1000;
    prof.expires_epoch_s       = 2000;
    prof.compat                = compat;
    prof.workload              = wl;
    prof.knobs                 = {4, 6, 5, true, 512, false, 0.08};
    prof.thermal_verified      = true;
    prof.baseline_tok_s        = 30.0;
    prof.winner_tok_s          = 33.0;
    prof.delta_pct             = 10.0;
    prof.quality_passed        = true;
    std::string serr;
    check(save_autotune_profile_atomic(tmp.string(), prof, serr), "atomic save ok: " + serr);

    auto hit = load_autotune_profile_decision(tmp.string(), hw1, compat, wl, def_k, {}, 1500);
    check(hit.status == AutotuneStatus::CachedProfile && hit.knobs.batch_threads == 6, "cached profile hit");

    AutotuneKnobOverrides ov{};
    ov.has_batch_threads = true; ov.batch_threads = 2;
    auto ov_hit = load_autotune_profile_decision(tmp.string(), hw1, compat, wl, def_k, ov, 1500);
    check(ov_hit.status == AutotuneStatus::CachedProfile && ov_hit.knobs.batch_threads == 2, "per-knob override wins");

    auto exp_miss = load_autotune_profile_decision(tmp.string(), hw1, compat, wl, def_k, {}, 2500);
    check(exp_miss.status == AutotuneStatus::AnalyticalFallback && exp_miss.fallback_reason == "profile_ttl_expired", "TTL expiry fallback");

    auto drift_miss = load_autotune_profile_decision(tmp.string(), hw1, compat, wl, def_k, {}, 1500, {22.0, 21.5, 20.0});
    check(drift_miss.status == AutotuneStatus::AnalyticalFallback && drift_miss.fallback_reason == "drift_revalidation_needed", "drift >20% x3 invalidates");

    AutotuneRuntimeCompat compat_drv = compat;
    compat_drv.gpu_driver_version = "630.00.00";
    auto drv_miss = load_autotune_profile_decision(tmp.string(), hw1, compat_drv, wl, def_k, {}, 1500);
    check(drv_miss.status == AutotuneStatus::AnalyticalFallback, "driver change invalidates profile key");

    // Corrupt file quarantine.
    const std::string bad_key = compute_profile_key_sha256(hw2, compat, wl);
    const fs::path bad_path = tmp / (bad_key + ".json");
    { std::ofstream bf(bad_path); bf << "{corrupt"; }
    auto q_res = load_autotune_profile_decision(tmp.string(), hw2, compat, wl, def_k, {}, 1500);
    check(q_res.status == AutotuneStatus::AnalyticalFallback &&
          fs::exists(bad_path.string() + ".bad") && !fs::exists(bad_path),
          "corrupt profile quarantined to .bad");
}

} // namespace

int main() {
    test_z10b03_probe_contract();
    test_z10b04_threadpool();
    test_z10b12_cuda_dll_diagnostics();
    test_z10b25_dispatch();
    std::string tmpl = (fs::temp_directory_path() / "zwaan_at_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char * d = mkdtemp(buf.data());
    check(d != nullptr, "mkdtemp autotune");
    if (d) {
        test_z10b26_autotune(d);
        fs::remove_all(d);
    }
    std::printf("test_zwaan_z10b_kernels: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
