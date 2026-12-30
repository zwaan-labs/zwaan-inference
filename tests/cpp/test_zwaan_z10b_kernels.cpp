// Unit & Live-Probe Test Suite for Z10-B.3 Threadpool, CUDA DLL Diagnostics, and Unified T0 Probe.
// Covers: Z10B-03 (P3), Z10B-04 (P1), Z10B-12.
// Kernel dispatch (Z10B-25) and autotuning (Z10B-26) tests moved to Rust `zwaan-core::policy`.

#include "zwaan_adaptive_exec.h"
#include "zwaan_backend_loader.h"
#include "zwaan_cpu_threadpool.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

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

} // namespace

int main() {
    test_z10b03_probe_contract();
    test_z10b04_threadpool();
    test_z10b12_cuda_dll_diagnostics();
    std::printf("test_zwaan_z10b_kernels: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
