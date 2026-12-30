#pragma once
// Zwaan Native Adaptive Execution Cost Model (Z6.1 Phase B.1).
//
// Zero llama.cpp dependencies, zero hardcoded prompt-length crossovers,
// zero hardcoded thread counts. Drives op_offload selection from analytical
// birthday-paradox active-expert math plus live hardware bandwidth/compute probes.

#include "ggml.h"
#include "ggml-backend.h"
#include "zwaan_internal_policy_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/sysinfo.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace zwaan::native {

enum class OpOffloadMode : uint8_t {
    Auto     = 0,
    ForceOff = 1,
    ForceOn  = 2,
};

inline const char * op_offload_mode_name(OpOffloadMode m) {
    switch (m) {
        case OpOffloadMode::Auto:     return "auto";
        case OpOffloadMode::ForceOff: return "0";
        case OpOffloadMode::ForceOn:  return "1";
    }
    return "auto";
}

struct OpOffloadModelInput {
    int32_t  n_tokens                    = 1;
    int32_t  n_moe_layers                = 0;
    int32_t  n_experts                   = 0;
    int32_t  n_experts_used              = 0;
    uint64_t cpu_exp_bytes               = 0;
    uint64_t max_single_exp_tensor_bytes = 0;
    uint64_t measured_ws_delta_bytes     = 0; // live oo=1 - oo=0 workspace delta when measured
    double   exp_bytes_per_param         = 0.5625; // overwritten from tensor ggml_type_size/blck_size
    uint64_t free_vram_bytes             = 0;
    uint64_t vram_reserve_bytes          = 256ULL << 20;
    double   pcie_h2d_bps                = 0.0;
    double   ddr_bw_bps                  = 0.0;
    double   cpu_moe_gflops              = 0.0;
    double   gpu_moe_gflops              = 0.0;
    double   pcie_h2d_rel_iqr            = 0.0;
    double   cpu_moe_gflops_rel_iqr      = 0.0;
    double   gpu_moe_gflops_rel_iqr      = 0.0;
    bool     repack_active               = false;
    bool     currently_enabled           = false;
    double   observed_cpu_ms_per_tok     = 0.0;
    double   observed_gpu_ms_per_tok     = 0.0;
};

struct OpOffloadDecision {
    bool         enable_offload     = false;
    const char * reason             = "unset";
    double       active_expert_frac = 0.0;
    double       est_cpu_ms         = 0.0;
    double       est_gpu_offload_ms = 0.0;
    double       uncertainty_margin = 0.05;
};

struct RobustProbeStats {
    double   p25       = 0.0;
    double   median    = 0.0;
    double   p75       = 0.0;
    double   rel_iqr   = 0.0;
    uint32_t n_samples = 0;
};

inline RobustProbeStats summarize_probe_samples(std::vector<double> samples) {
    RobustProbeStats out{};
    samples.erase(
        std::remove_if(samples.begin(), samples.end(),
                       [](double v) { return !std::isfinite(v) || v <= 0.0; }),
        samples.end());
    if (samples.empty()) { return out; }
    std::sort(samples.begin(), samples.end());
    auto pct = [&](double q) -> double {
        if (samples.size() == 1) { return samples[0]; }
        const double idx = q * static_cast<double>(samples.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(idx));
        const size_t hi = std::min(lo + 1, samples.size() - 1);
        const double f = idx - static_cast<double>(lo);
        return samples[lo] * (1.0 - f) + samples[hi] * f;
    };
    out.n_samples = static_cast<uint32_t>(samples.size());
    out.p25       = pct(0.25);
    out.median    = pct(0.50);
    out.p75       = pct(0.75);
    out.rel_iqr   = (out.median > 0.0) ? std::max(0.0, (out.p75 - out.p25) / out.median) : 0.0;
    return out;
}

struct OpOffloadH2dResolution {
    double       effective_bps     = 0.0;
    double       effective_rel_iqr = 0.0;
    const char * source_kind       = "unavailable";
};

// Mirrors Rust `policy::adaptive_cost::resolve_op_offload_h2d_bandwidth`.
inline OpOffloadH2dResolution resolve_op_offload_h2d_bandwidth(
        uint64_t pinned_bytes,
        uint64_t pageable_bytes,
        double   pinned_bps,
        double   pageable_bps,
        double   pinned_rel_iqr,
        double   pageable_rel_iqr) {
    const bool pin_ok = std::isfinite(pinned_bps) && pinned_bps > 0.0;
    const bool pg_ok  = std::isfinite(pageable_bps) && pageable_bps > 0.0;
    if (pinned_bytes == 0 && pageable_bytes == 0) {
        return pin_ok ? OpOffloadH2dResolution{pinned_bps, pinned_rel_iqr, "pinned"}
                      : OpOffloadH2dResolution{};
    }
    if (pageable_bytes == 0) {
        return pin_ok ? OpOffloadH2dResolution{pinned_bps, pinned_rel_iqr, "pinned"}
                      : OpOffloadH2dResolution{};
    }
    if (!pg_ok) {
        return OpOffloadH2dResolution{0.0, 0.0, "pageable_unavailable"};
    }
    if (pinned_bytes == 0) {
        return OpOffloadH2dResolution{pageable_bps, pageable_rel_iqr, "pageable"};
    }
    if (!pin_ok) {
        return OpOffloadH2dResolution{};
    }
    const double t_s = static_cast<double>(pinned_bytes) / pinned_bps +
                       static_cast<double>(pageable_bytes) / pageable_bps;
    const double total = static_cast<double>(pinned_bytes + pageable_bytes);
    return OpOffloadH2dResolution{total / t_s, std::max(pinned_rel_iqr, pageable_rel_iqr), "mixed"};
}

// Pure analytical birthday-paradox op_offload selector (unit-testable, zero hardcoded crossover).
inline OpOffloadDecision estimate_op_offload(const OpOffloadModelInput & in) {
    OpOffloadDecision out{};
    if (in.cpu_exp_bytes == 0 || in.n_moe_layers <= 0 || in.n_experts <= 0 || in.n_experts_used <= 0) {
        out.enable_offload = true;
        out.reason = "no_cpu_moe_experts";
        return out;
    }
    if (in.n_tokens <= 1) {
        out.enable_offload = false;
        out.active_expert_frac = std::min(1.0, static_cast<double>(in.n_experts_used) / static_cast<double>(in.n_experts));
        out.reason = "decode_sparse_routing";
        return out;
    }
    const uint64_t ws_gate = (in.measured_ws_delta_bytes > 0)
        ? in.measured_ws_delta_bytes
        : in.max_single_exp_tensor_bytes;
    const uint64_t vram_need = in.vram_reserve_bytes + ws_gate;
    if (in.free_vram_bytes > 0 && in.free_vram_bytes < vram_need) {
        out.enable_offload = false;
        out.reason = "vram_insufficient_for_offload";
        return out;
    }
    if (in.pcie_h2d_bps <= 0.0 || in.ddr_bw_bps <= 0.0 ||
        in.cpu_moe_gflops <= 0.0 || in.gpu_moe_gflops <= 0.0) {
        out.enable_offload = false;
        out.reason = "probe_unavailable_fail_safe";
        return out;
    }

    const double k_over_e = std::clamp(
        static_cast<double>(in.n_experts_used) / static_cast<double>(in.n_experts), 0.0, 1.0);
    const double f_uniq = (k_over_e >= 1.0)
        ? 1.0
        : std::clamp(1.0 - std::pow(1.0 - k_over_e, static_cast<double>(in.n_tokens)), k_over_e, 1.0);
    out.active_expert_frac = f_uniq;

    const double bpp = std::max(0.125, in.exp_bytes_per_param);
    const double total_exp_params = static_cast<double>(in.cpu_exp_bytes) / bpp;
    const double active_params_per_tok = total_exp_params * k_over_e;
    const double total_flops = 2.0 * active_params_per_tok * static_cast<double>(in.n_tokens);
    const double active_bytes = static_cast<double>(in.cpu_exp_bytes) * f_uniq;

    double est_cpu_s = active_bytes / in.ddr_bw_bps + total_flops / (in.cpu_moe_gflops * 1e9);
    double est_gpu_s = static_cast<double>(in.cpu_exp_bytes) / in.pcie_h2d_bps +
                       total_flops / (in.gpu_moe_gflops * 1e9);
    if (in.observed_cpu_ms_per_tok > 0.0) {
        est_cpu_s = (in.observed_cpu_ms_per_tok * static_cast<double>(in.n_tokens)) / 1000.0;
    }
    if (in.observed_gpu_ms_per_tok > 0.0) {
        est_gpu_s = (in.observed_gpu_ms_per_tok * static_cast<double>(in.n_tokens)) / 1000.0;
    }

    out.est_cpu_ms         = est_cpu_s * 1000.0;
    out.est_gpu_offload_ms = est_gpu_s * 1000.0;

    // Uncertainty-aware switching margin widens with probe relative IQR (capped [5%, 25%])
    // to prevent noisy one-off readings from triggering needless scheduler recreation.
    const double max_rel = std::max({
        std::clamp(in.cpu_moe_gflops_rel_iqr, 0.0, 1.0),
        std::clamp(in.gpu_moe_gflops_rel_iqr, 0.0, 1.0),
        std::clamp(in.pcie_h2d_rel_iqr, 0.0, 1.0)});
    const double margin = std::clamp(0.05 + 0.5 * max_rel, 0.05, 0.25);
    const double hyst = 1.0 - margin;
    out.uncertainty_margin = margin;
    if (in.currently_enabled) {
        out.enable_offload = !(est_cpu_s < est_gpu_s * hyst);
        out.reason = out.enable_offload ? "cost_model_keep_gpu_offload" : "cost_model_cpu_faster";
    } else {
        out.enable_offload = (est_gpu_s < est_cpu_s * hyst);
        out.reason = out.enable_offload ? "cost_model_gpu_offload_faster" : "cost_model_keep_cpu";
    }
    return out;
}

struct AdaptiveProbeOptions {
    bool     is_unified_memory      = false; // true = UMA zero-copy host/GPU; skip PCIe transfers
    bool     dgpu_runtime_suspended = false; // true = D3cold suspended; skip unless allow_wake
    bool     allow_wake             = false; // explicit opt-in to wake suspended dGPU (#20)
    bool     skip_pcie_probe        = false; // explicit opt-out
    uint64_t l3_bytes_override      = 0;     // 0 = auto-detect host L3 cache size
    uint64_t avail_ram_bytes        = 0;     // 0 = auto-detect host available RAM
    int32_t  physical_cores         = 0;     // 0 = auto-detect (conservative fallback)
    int32_t  logical_cores          = 0;     // 0 = auto-detect (std::thread::hardware_concurrency)
    double   pcie_budget_ms         = 150.0; // T0 PCIe probe budget cap
    double   ddr_budget_ms          = 100.0; // T0 DDR probe budget cap
    double   max_valid_rel_iqr      = 0.35;  // >0.35 flags high variance & falls back
    bool     probe_matmul_compute   = true;  // set false for lightweight T0 link/DDR-only probe
    bool     force_ddr_reprobe      = false; // bypass process-wide canonical Rust DDR curve cache (O3)
};

struct AdaptiveHardwareProfile {
    bool                                    probed                    = false;
    double                                  pcie_h2d_bps              = 0.0;
    double                                  pcie_d2h_bps              = 0.0;
    double                                  pcie_pageable_h2d_bps     = 0.0;
    double                                  pcie_pageable_d2h_bps     = 0.0;
    double                                  pcie_lat_4k_h2d_us        = 0.0;
    double                                  pcie_lat_4k_d2h_us        = 0.0;
    bool                                    pcie_bw_measured          = false;
    const char *                            pcie_probe_skipped_reason = "not_run";
    double                                  ddr_bw_bps                = 0.0;
    uint64_t                                ddr_working_set_bytes     = 0;
    uint64_t                                ddr_l3_bytes_reported     = 0;
    int32_t                                 ddr_probe_threads         = 1;
    std::vector<std::pair<int32_t, double>> ddr_mt_sweep; // (threads, GB/s)
    double                                  cpu_moe_gflops            = 0.0;
    double                                  gpu_moe_gflops            = 0.0;
    double                                  probe_elapsed_ms          = 0.0;
    RobustProbeStats                        pcie_h2d_stats{};
    RobustProbeStats                        pcie_d2h_stats{};
    RobustProbeStats                        pcie_pageable_h2d_stats{};
    RobustProbeStats                        pcie_pageable_d2h_stats{};
    RobustProbeStats                        pcie_lat_4k_h2d_stats{};
    RobustProbeStats                        pcie_lat_4k_d2h_stats{};
    RobustProbeStats                        ddr_bw_stats{};
    RobustProbeStats                        cpu_moe_stats{};
    RobustProbeStats                        gpu_moe_stats{};
};

// Best-effort L3 cache size detection (returns 0 if unavailable).
inline uint64_t detect_host_l3_bytes() {
#if defined(__linux__)
    for (int idx = 0; idx < 6; ++idx) {
        const std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
        std::ifstream fl(base + "/level");
        int level = 0;
        if (!(fl >> level) || level != 3) { continue; }
        std::ifstream fs(base + "/size");
        std::string tok;
        if (!(fs >> tok) || tok.empty()) { continue; }
        uint64_t mul = 1;
        if (tok.back() == 'K' || tok.back() == 'k') { mul = 1024ULL; tok.pop_back(); }
        else if (tok.back() == 'M' || tok.back() == 'm') { mul = 1024ULL * 1024ULL; tok.pop_back(); }
        char * end = nullptr;
        const unsigned long long val = std::strtoull(tok.c_str(), &end, 10);
        if (end && end != tok.c_str() && *end == '\0' && val > 0) {
            return static_cast<uint64_t>(val) * mul;
        }
    }
#elif defined(__APPLE__)
    uint64_t sz = 0;
    size_t len = sizeof(sz);
    if (sysctlbyname("hw.l3cachesize", &sz, &len, nullptr, 0) == 0 && sz > 0) {
        return sz;
    }
#endif
    return 0;
}

inline uint64_t detect_host_avail_ram_bytes() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") { return kb * 1024ULL; }
    }
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        return static_cast<uint64_t>(si.freeram) * static_cast<uint64_t>(si.mem_unit);
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) { return static_cast<uint64_t>(ms.ullAvailPhys); }
#endif
    return 0;
}

inline size_t compute_ddr_working_set_bytes(uint64_t l3_bytes, uint64_t avail_ram_bytes) {
    constexpr uint64_t kMinBytes = 64ULL << 20;
    constexpr uint64_t kMaxBytes = 256ULL << 20;
    uint64_t desired = (l3_bytes > 0)
        ? std::clamp<uint64_t>(l3_bytes * 16ULL, kMinBytes, kMaxBytes)
        : (128ULL << 20);
    if (avail_ram_bytes > 0) {
        const uint64_t cap = std::max<uint64_t>(16ULL << 20, avail_ram_bytes / 8ULL);
        desired = std::min(desired, cap);
    }
    return static_cast<size_t>((desired / 4096ULL) * 4096ULL);
}

// Unified T0 multi-threaded L3-exceeding DDR sweep + bounded 4 MiB pinned/pageable H2D/D2H
// + 4 KiB latency PCIe probe (Z10B-03). Preserves UMA skip & D3cold guard (#20).
inline AdaptiveHardwareProfile probe_adaptive_hardware(
        ggml_backend_dev_t           gpu_dev,
        ggml_backend_t               gpu_backend,
        ggml_backend_t               cpu_backend,
        ggml_type                    expert_type,
        bool                         repack_active,
        int32_t                      probe_cpu_threads,
        ggml_backend_set_n_threads_t set_n_threads_fn,
        int32_t                      restore_cpu_threads = 0,
        const AdaptiveProbeOptions & opts = {}) {
    AdaptiveHardwareProfile prof{};
    prof.probed = true;
    using Clock = std::chrono::steady_clock;
    const auto t_probe_all0 = Clock::now();

    // 1. Live PCIe probe: 4 MiB captures ~99.7% H2D / ~100.2% D2H in <40 ms warm (Z10-A P3).
    //    Includes pinned H2D/D2H, pageable H2D/D2H, and 4 KiB small-packet latency.
    if (opts.is_unified_memory) {
        prof.pcie_probe_skipped_reason = "uma";
    } else if (opts.skip_pcie_probe) {
        prof.pcie_probe_skipped_reason = "disabled";
    } else if (opts.dgpu_runtime_suspended && !opts.allow_wake) {
        prof.pcie_probe_skipped_reason = "d3cold_suspended";
    } else if (!gpu_dev || !gpu_backend) {
        prof.pcie_probe_skipped_reason = "no_gpu";
    } else {
        constexpr size_t kXferBytes = 4ULL << 20;
        constexpr size_t kLatBytes  = 4096ULL;
        const auto t_pcie0 = Clock::now();
        auto pcie_elapsed_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(Clock::now() - t_pcie0).count();
        };
        ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(gpu_dev);
        ggml_backend_buffer_type_t pin_buft = ggml_backend_dev_host_buffer_type(gpu_dev);
        ggml_backend_buffer_t dev_buf = dev_buft ? ggml_backend_buft_alloc_buffer(dev_buft, kXferBytes) : nullptr;
        ggml_backend_buffer_t pin_buf = pin_buft ? ggml_backend_buft_alloc_buffer(pin_buft, kXferBytes) : nullptr;
        std::vector<uint8_t> pageable_buf(kXferBytes, 0xA5);
        if (dev_buf && pin_buf) {
            uint8_t * pin_ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pin_buf));
            std::memset(pin_ptr, 0x5A, kXferBytes);
            ggml_init_params gp{ggml_tensor_overhead() * 8, nullptr, true};
            if (ggml_context * ctx = ggml_init(gp)) {
                ggml_tensor * dt     = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(kXferBytes));
                ggml_tensor * dt_lat = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(kLatBytes));
                void * dev_base = ggml_backend_buffer_get_base(dev_buf);
                if (ggml_backend_tensor_alloc(dev_buf, dt, dev_base) == GGML_STATUS_SUCCESS &&
                    ggml_backend_tensor_alloc(dev_buf, dt_lat, dev_base) == GGML_STATUS_SUCCESS) {
                    auto run_bw_arm = [&](ggml_tensor * t, void * host_ptr, size_t nbytes, bool h2d, int max_n) -> RobustProbeStats {
                        if (h2d) { ggml_backend_tensor_set_async(gpu_backend, t, host_ptr, 0, nbytes); }
                        else     { ggml_backend_tensor_get_async(gpu_backend, t, host_ptr, 0, nbytes); }
                        ggml_backend_synchronize(gpu_backend);
                        std::vector<double> samples;
                        samples.reserve(static_cast<size_t>(max_n));
                        for (int i = 0; i < max_n; ++i) {
                            const auto t0 = Clock::now();
                            if (h2d) { ggml_backend_tensor_set_async(gpu_backend, t, host_ptr, 0, nbytes); }
                            else     { ggml_backend_tensor_get_async(gpu_backend, t, host_ptr, 0, nbytes); }
                            ggml_backend_synchronize(gpu_backend);
                            const double s = std::chrono::duration<double>(Clock::now() - t0).count();
                            if (s > 1e-7) { samples.push_back(static_cast<double>(nbytes) / s); }
                            if (samples.size() >= 3 && pcie_elapsed_ms() > opts.pcie_budget_ms) { break; }
                        }
                        return summarize_probe_samples(std::move(samples));
                    };
                    auto run_lat_arm = [&](bool h2d, int max_n) -> RobustProbeStats {
                        if (h2d) { ggml_backend_tensor_set_async(gpu_backend, dt_lat, pin_ptr, 0, kLatBytes); }
                        else     { ggml_backend_tensor_get_async(gpu_backend, dt_lat, pin_ptr, 0, kLatBytes); }
                        ggml_backend_synchronize(gpu_backend);
                        std::vector<double> us_samples;
                        us_samples.reserve(static_cast<size_t>(max_n));
                        for (int i = 0; i < max_n; ++i) {
                            const auto t0 = Clock::now();
                            if (h2d) { ggml_backend_tensor_set_async(gpu_backend, dt_lat, pin_ptr, 0, kLatBytes); }
                            else     { ggml_backend_tensor_get_async(gpu_backend, dt_lat, pin_ptr, 0, kLatBytes); }
                            ggml_backend_synchronize(gpu_backend);
                            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                            if (us > 0.0) { us_samples.push_back(us); }
                            if (us_samples.size() >= 3 && pcie_elapsed_ms() > opts.pcie_budget_ms) { break; }
                        }
                        return summarize_probe_samples(std::move(us_samples));
                    };

                    prof.pcie_h2d_stats = run_bw_arm(dt, pin_ptr, kXferBytes, true, 5);
                    prof.pcie_h2d_bps   = prof.pcie_h2d_stats.median;
                    prof.pcie_d2h_stats = run_bw_arm(dt, pin_ptr, kXferBytes, false, 5);
                    prof.pcie_d2h_bps   = prof.pcie_d2h_stats.median;
                    if (pcie_elapsed_ms() < opts.pcie_budget_ms) {
                        prof.pcie_pageable_h2d_stats = run_bw_arm(dt, pageable_buf.data(), kXferBytes, true, 5);
                        prof.pcie_pageable_h2d_bps   = prof.pcie_pageable_h2d_stats.median;
                    }
                    if (pcie_elapsed_ms() < opts.pcie_budget_ms) {
                        prof.pcie_pageable_d2h_stats = run_bw_arm(dt, pageable_buf.data(), kXferBytes, false, 5);
                        prof.pcie_pageable_d2h_bps   = prof.pcie_pageable_d2h_stats.median;
                    }
                    if (pcie_elapsed_ms() < opts.pcie_budget_ms) {
                        prof.pcie_lat_4k_h2d_stats = run_lat_arm(true, 5);
                        prof.pcie_lat_4k_h2d_us    = prof.pcie_lat_4k_h2d_stats.median;
                        prof.pcie_lat_4k_d2h_stats = run_lat_arm(false, 5);
                        prof.pcie_lat_4k_d2h_us    = prof.pcie_lat_4k_d2h_stats.median;
                    }

                    const bool have_bw = (prof.pcie_h2d_bps > 0.0 && prof.pcie_d2h_bps > 0.0);
                    const double max_iqr = std::max(prof.pcie_h2d_stats.rel_iqr, prof.pcie_d2h_stats.rel_iqr);
                    if (!have_bw) {
                        prof.pcie_probe_skipped_reason = "probe_failed";
                    } else if (max_iqr > opts.max_valid_rel_iqr) {
                        prof.pcie_bw_measured          = false;
                        prof.pcie_probe_skipped_reason = "high_variance_iqr";
                    } else {
                        prof.pcie_bw_measured          = true;
                        prof.pcie_probe_skipped_reason = "none";
                    }
                } else {
                    prof.pcie_probe_skipped_reason = "alloc_failed";
                }
                ggml_free(ctx);
            } else {
                prof.pcie_probe_skipped_reason = "alloc_failed";
            }
        } else {
            prof.pcie_probe_skipped_reason = "alloc_failed";
        }
        if (pin_buf) { ggml_backend_buffer_free(pin_buf); }
        if (dev_buf) { ggml_backend_buffer_free(dev_buf); }
    }

    // 2. Unified multi-threaded L3-exceeding DDR read sweep (16x L3, clamped 64..256 MiB, <=12.5% avail RAM).
    //    Reuses canonical Rust DDR curve cache (O3) when available to avoid duplicate 64..256 MiB sweeps.
    {
        const auto t_ddr0 = Clock::now();
        const uint64_t l3_bytes = (opts.l3_bytes_override > 0) ? opts.l3_bytes_override : detect_host_l3_bytes();
        const uint64_t avail_ram = (opts.avail_ram_bytes > 0) ? opts.avail_ram_bytes : detect_host_avail_ram_bytes();
        const size_t kMemBytes = compute_ddr_working_set_bytes(l3_bytes, avail_ram);
        const int32_t hw_log = std::max<int32_t>(1, static_cast<int32_t>(std::thread::hardware_concurrency()));
        const int32_t log_t  = (opts.logical_cores > 0) ? opts.logical_cores : hw_log;
        const int32_t phys_t = (opts.physical_cores > 0)
            ? std::clamp(opts.physical_cores, 1, log_t)
            : ((probe_cpu_threads > 0) ? std::clamp(probe_cpu_threads, 1, log_t) : std::max<int32_t>(1, log_t / 2));

        prof.ddr_l3_bytes_reported = l3_bytes;
        prof.ddr_working_set_bytes = static_cast<uint64_t>(kMemBytes);
        prof.ddr_probe_threads     = phys_t;

        bool ddr_cache_hit = false;
        if (!opts.force_ddr_reprobe && opts.l3_bytes_override == 0 && opts.avail_ram_bytes == 0) {
            zwaan_policy_ddr_curve_c_t cached_ddr{};
            cached_ddr.struct_size = static_cast<uint32_t>(sizeof(cached_ddr));
            cached_ddr.abi_version = ZWAAN_DDR_CURVE_ABI_VERSION;
            if (zwaan_internal_ddr_curve_load(&cached_ddr) == 1 &&
                cached_ddr.phys_cores == phys_t &&
                cached_ddr.logical_cores == log_t &&
                cached_ddr.peak_bw_gbs > 0.0 &&
                cached_ddr.n_points > 0 && cached_ddr.n_points <= ZWAAN_DDR_CURVE_MAX_POINTS) {
                prof.ddr_bw_bps            = cached_ddr.peak_bw_gbs * 1e9;
                prof.ddr_l3_bytes_reported = cached_ddr.l3_bytes;
                prof.ddr_working_set_bytes = cached_ddr.working_set_bytes;
                prof.ddr_probe_threads     = (cached_ddr.optimal_threads > 0) ? cached_ddr.optimal_threads : phys_t;
                prof.ddr_bw_stats.median   = prof.ddr_bw_bps;
                prof.ddr_mt_sweep.reserve(cached_ddr.n_points);
                for (uint32_t i = 0; i < cached_ddr.n_points; ++i) {
                    prof.ddr_mt_sweep.emplace_back(cached_ddr.points[i].threads, cached_ddr.points[i].bw_gbs);
                }
                std::sort(prof.ddr_mt_sweep.begin(), prof.ddr_mt_sweep.end());
                ddr_cache_hit = true;
            }
        }

        if (!ddr_cache_hit) {
            const size_t n_u64 = kMemBytes / sizeof(uint64_t);
            std::vector<uint64_t> buf(n_u64, 0x123456789ABCDEF0ULL);
            auto read_mt_bps = [&](int32_t nt) -> double {
                const auto t0 = Clock::now();
                if (nt <= 1) {
                    uint64_t acc = 0;
                    for (size_t i = 0; i + 7 < n_u64; i += 8) {
                        acc += buf[i] + buf[i + 1] + buf[i + 2] + buf[i + 3] +
                               buf[i + 4] + buf[i + 5] + buf[i + 6] + buf[i + 7];
                    }
                    volatile uint64_t sink = acc;
                    (void) sink;
                } else {
                    std::vector<std::thread> ths;
                    std::vector<uint64_t> sinks(static_cast<size_t>(nt), 0);
                    ths.reserve(static_cast<size_t>(nt));
                    const size_t chunk = n_u64 / static_cast<size_t>(nt);
                    for (int32_t tid = 0; tid < nt; ++tid) {
                        ths.emplace_back([&, tid]() {
                            const size_t beg = static_cast<size_t>(tid) * chunk;
                            const size_t end = (tid + 1 == nt) ? n_u64 : (beg + chunk);
                            uint64_t acc = 0;
                            for (size_t i = beg; i + 7 < end; i += 8) {
                                acc += buf[i] + buf[i + 1] + buf[i + 2] + buf[i + 3] +
                                       buf[i + 4] + buf[i + 5] + buf[i + 6] + buf[i + 7];
                            }
                            sinks[static_cast<size_t>(tid)] = acc;
                        });
                    }
                    for (auto & th : ths) { th.join(); }
                    volatile uint64_t keep = 0;
                    for (uint64_t v : sinks) { keep ^= v; }
                    (void) keep;
                }
                const double s = std::chrono::duration<double>(Clock::now() - t0).count();
                return s > 1e-6 ? (static_cast<double>(kMemBytes) / s) : 0.0;
            };

            (void) read_mt_bps(phys_t); // warm pages + TLB
            std::vector<double> peak_samples;
            peak_samples.reserve(5);
            for (int i = 0; i < 5; ++i) {
                peak_samples.push_back(read_mt_bps(phys_t));
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ddr0).count();
                if (peak_samples.size() >= 3 && ms > opts.ddr_budget_ms) { break; }
            }
            prof.ddr_bw_stats = summarize_probe_samples(std::move(peak_samples));
            prof.ddr_bw_bps   = prof.ddr_bw_stats.median;
            prof.ddr_mt_sweep.emplace_back(phys_t, prof.ddr_bw_bps / 1e9);
            if (phys_t > 1 && std::chrono::duration<double, std::milli>(Clock::now() - t_ddr0).count() < opts.ddr_budget_ms) {
                prof.ddr_mt_sweep.emplace_back(1, read_mt_bps(1) / 1e9);
            }
            if (log_t > phys_t && std::chrono::duration<double, std::milli>(Clock::now() - t_ddr0).count() < opts.ddr_budget_ms) {
                const double log_bps = read_mt_bps(log_t);
                prof.ddr_mt_sweep.emplace_back(log_t, log_bps / 1e9);
                if (log_bps > prof.ddr_bw_bps) {
                    prof.ddr_bw_bps = log_bps;
                    prof.ddr_probe_threads = log_t;
                }
            }
            std::sort(prof.ddr_mt_sweep.begin(), prof.ddr_mt_sweep.end());
            if (!opts.force_ddr_reprobe && opts.l3_bytes_override == 0 && opts.avail_ram_bytes == 0 &&
                !prof.ddr_mt_sweep.empty() && std::isfinite(prof.ddr_bw_bps) && prof.ddr_bw_bps > 0.0) {
                zwaan_policy_ddr_curve_c_t pub{};
                pub.struct_size       = static_cast<uint32_t>(sizeof(pub));
                pub.abi_version       = ZWAAN_DDR_CURVE_ABI_VERSION;
                pub.phys_cores        = phys_t;
                pub.logical_cores     = log_t;
                pub.l3_bytes          = l3_bytes;
                pub.working_set_bytes = static_cast<uint64_t>(kMemBytes);
                pub.peak_bw_gbs       = prof.ddr_bw_bps / 1e9;
                pub.optimal_threads   = prof.ddr_probe_threads;
                uint32_t n = 0;
                for (const auto & [nt, bw] : prof.ddr_mt_sweep) {
                    if (n >= ZWAAN_DDR_CURVE_MAX_POINTS || nt <= 0 || !std::isfinite(bw) || bw <= 0.0) { continue; }
                    pub.points[n].threads = nt;
                    pub.points[n].bw_gbs  = bw;
                    ++n;
                }
                if (n > 0) {
                    pub.n_points = n;
                    (void) zwaan_internal_ddr_curve_store(&pub);
                }
            }
        }
    }

    if (!opts.probe_matmul_compute) {
        prof.probe_elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_probe_all0).count();
        return prof;
    }

    // 3. Synthetic quantized matmul throughput probes sized > typical L3 cache (>9 MiB for Q4_0)
    //    with 1 warmup + up to 5 timed samples (time-bounded to 250 ms after >=3 samples) for median/IQR.
    const ggml_type qtype = (ggml_is_quantized(expert_type) &&
                             (expert_type == GGML_TYPE_Q4_0 || expert_type == GGML_TYPE_Q4_K ||
                              expert_type == GGML_TYPE_Q8_0 || expert_type == GGML_TYPE_Q2_K))
        ? expert_type : GGML_TYPE_Q4_0;
    const int64_t K = 2048, M = 8192, N = 32;
    const double flops = 2.0 * static_cast<double>(K) * static_cast<double>(M) * static_cast<double>(N);

    std::vector<float> src_w(static_cast<size_t>(K * M), 0.01f);
    std::vector<float> src_x(static_cast<size_t>(K * N), 0.02f);
    for (size_t i = 0; i < src_w.size(); ++i) { src_w[i] = static_cast<float>((i % 17) - 8) * 0.01f; }
    const size_t qsz = ggml_row_size(qtype, K) * static_cast<size_t>(M);
    std::vector<uint8_t> qw(qsz, 0);
    ggml_quantize_chunk(qtype, src_w.data(), qw.data(), 0, M, K, nullptr);

    auto probe_matmul_stats = [&](ggml_backend_t be, ggml_backend_buffer_type_t w_buft, int max_samples, double budget_ms) -> RobustProbeStats {
        RobustProbeStats st{};
        if (!be) { return st; }
        ggml_init_params gp{ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        if (!ctx) { return st; }
        ggml_tensor * w = ggml_new_tensor_2d(ctx, qtype, K, M);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_type_t def_buft = ggml_backend_get_default_buffer_type(be);
        ggml_backend_buffer_type_t eff_w_buft = w_buft ? w_buft : def_buft;
        ggml_backend_buffer_t wb = ggml_backend_buft_alloc_buffer(
            eff_w_buft, ggml_backend_buft_get_alloc_size(eff_w_buft, w));
        ggml_backend_buffer_t xb = ggml_backend_buft_alloc_buffer(
            def_buft, ggml_backend_buft_get_alloc_size(def_buft, x));
        ggml_backend_buffer_t yb = ggml_backend_buft_alloc_buffer(
            def_buft, ggml_backend_buft_get_alloc_size(def_buft, y));
        if (wb && xb && yb &&
            ggml_backend_tensor_alloc(wb, w, ggml_backend_buffer_get_base(wb)) == GGML_STATUS_SUCCESS &&
            ggml_backend_tensor_alloc(xb, x, ggml_backend_buffer_get_base(xb)) == GGML_STATUS_SUCCESS &&
            ggml_backend_tensor_alloc(yb, y, ggml_backend_buffer_get_base(yb)) == GGML_STATUS_SUCCESS) {
            ggml_backend_tensor_set(w, qw.data(), 0, qw.size());
            ggml_backend_tensor_set(x, src_x.data(), 0, src_x.size() * sizeof(float));
            if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
                ggml_backend_synchronize(be);
                std::vector<double> samples;
                samples.reserve(static_cast<size_t>(max_samples));
                const auto t_lim0 = Clock::now();
                for (int it = 0; it < max_samples; ++it) {
                    const auto t0 = Clock::now();
                    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { break; }
                    ggml_backend_synchronize(be);
                    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
                    if (s > 1e-6) { samples.push_back(flops / s / 1e9); }
                    const double loop_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_lim0).count();
                    if (samples.size() >= 3 && loop_ms > budget_ms) { break; }
                }
                st = summarize_probe_samples(std::move(samples));
            }
        }
        if (yb) { ggml_backend_buffer_free(yb); }
        if (xb) { ggml_backend_buffer_free(xb); }
        if (wb) { ggml_backend_buffer_free(wb); }
        ggml_free(ctx);
        return st;
    };

    if (cpu_backend) {
        if (set_n_threads_fn && probe_cpu_threads > 0) {
            set_n_threads_fn(cpu_backend, probe_cpu_threads);
        }
        ggml_backend_buffer_type_t repack_buft = nullptr;
        if (repack_active && (qtype == GGML_TYPE_Q4_0 || qtype == GGML_TYPE_Q4_K)) {
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
            auto get_extra = cpu_reg
                ? reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
                    ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts"))
                : nullptr;
            if (get_extra) {
                for (ggml_backend_buffer_type_t * it = get_extra(cpu_dev); it && *it; ++it) {
                    const char * bname = ggml_backend_buft_name(*it);
                    if (bname && std::strcmp(bname, "CPU_REPACK") == 0) {
                        repack_buft = *it;
                        break;
                    }
                }
            }
        }
        prof.cpu_moe_stats  = probe_matmul_stats(cpu_backend, repack_buft, 5, 250.0);
        prof.cpu_moe_gflops = prof.cpu_moe_stats.median;
        if (set_n_threads_fn && restore_cpu_threads > 0 && restore_cpu_threads != probe_cpu_threads) {
            set_n_threads_fn(cpu_backend, restore_cpu_threads);
        }
    }
    if (gpu_backend) {
        prof.gpu_moe_stats  = probe_matmul_stats(gpu_backend, nullptr, 5, 100.0);
        prof.gpu_moe_gflops = prof.gpu_moe_stats.median;
    }
    prof.probe_elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_probe_all0).count();
    return prof;
}

// Z6.1 Phase B.2: hardware-aware CPU thread selection (zero hardcoded 4-thread rule).
struct CpuThreadPolicyInput {
    int32_t                                 requested_threads = 0; // <= 0 means auto
    int32_t                                 physical_cores    = 1;
    int32_t                                 logical_cores     = 1;
    bool                                    is_batch          = false;
    double                                  pkg_temp_c        = -1.0; // < 0 means unavailable
    std::vector<std::pair<int32_t, double>> ddr_bw_by_threads; // (threads, GB/s)
};

struct CpuThreadDecision {
    int32_t      threads          = 1;
    int32_t      ddr_opt_threads  = 1;
    const char * reason           = "explicit";
};

inline CpuThreadDecision select_cpu_threads(const CpuThreadPolicyInput & in) {
    CpuThreadDecision out{};
    const int32_t phys = std::max<int32_t>(1, in.physical_cores);
    const int32_t log  = std::max<int32_t>(phys, in.logical_cores);

    int32_t ddr_opt = phys;
    const int32_t ddr_cap = in.is_batch ? log : phys;
    if (!in.ddr_bw_by_threads.empty()) {
        double peak = 0.0;
        for (const auto & [t, bw] : in.ddr_bw_by_threads) {
            if (t >= 1 && t <= ddr_cap && bw > peak) { peak = bw; }
        }
        if (peak > 0.0) {
            int32_t best = ddr_cap;
            for (const auto & [t, bw] : in.ddr_bw_by_threads) {
                if (t >= 1 && t <= ddr_cap && bw >= peak * 0.97 && t < best) {
                    best = t;
                }
            }
            ddr_opt = std::clamp(best, 1, ddr_cap);
        }
    }
    out.ddr_opt_threads = ddr_opt;

    if (in.requested_threads > 0) {
        out.threads = in.requested_threads;
        out.reason  = "explicit";
        return out;
    }

    // Pure uint64_t DDR streaming sweeps can saturate at <physical_cores (e.g. 3/4), which
    // under-provisions compute+DDR quantized MoE decode (measured -10% vs physical_cores).
    // Default auto decode to physical_cores (avoiding SMT contention) and prefill to logical_cores;
    // keep ddr_opt_threads reported for telemetry and apply thermal caps below.
    int32_t chosen = in.is_batch ? log : phys;
    const bool crit_hot = in.pkg_temp_c >= 92.0;
    const bool warn_hot = in.pkg_temp_c >= 85.0;
    if (crit_hot) {
        chosen = std::min(chosen, std::max<int32_t>(1, phys - 1));
        out.reason = in.is_batch ? "auto_batch_thermal_crit" : "auto_decode_thermal_crit";
    } else if (warn_hot) {
        chosen = std::min(chosen, phys);
        out.reason = in.is_batch ? "auto_batch_thermal_warn" : "auto_decode_thermal_warn";
    } else {
        out.reason = in.is_batch ? "auto_batch_logical" : "auto_physical_cores";
    }
    out.threads = std::clamp(chosen, 1, log);
    return out;
}

// Fast (~25 ms) multi-threaded DDR read bandwidth sweep across candidate thread counts up to `max_threads`.
inline std::vector<std::pair<int32_t, double>> probe_ddr_thread_sweep(int32_t phys_cores, int32_t logical_cores) {
    const int32_t log = std::max<int32_t>(1, logical_cores);
    const int32_t phys = std::clamp(phys_cores, 1, log);
    std::vector<int32_t> cands;
    auto add_c = [&](int32_t t) {
        if (t >= 1 && t <= log && std::find(cands.begin(), cands.end(), t) == cands.end()) {
            cands.push_back(t);
        }
    };
    add_c(1);
    if (phys >= 2) { add_c(2); }
    if (phys >= 3) { add_c(phys - 1); }
    add_c(phys);
    if (log > phys) { add_c(log); }
    std::sort(cands.begin(), cands.end());

    constexpr size_t kBytes = 64ULL << 20;
    const size_t n_u64 = kBytes / sizeof(uint64_t);
    std::vector<uint64_t> buf(n_u64, 0xA5A5A5A55A5A5A5AULL);

    auto measure_once = [&](int32_t nt) -> double {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nt));
        std::vector<uint64_t> sinks(static_cast<size_t>(nt), 0);
        const size_t chunk = n_u64 / static_cast<size_t>(nt);
        for (int32_t tid = 0; tid < nt; ++tid) {
            ths.emplace_back([&, tid]() {
                const size_t beg = static_cast<size_t>(tid) * chunk;
                const size_t end = (tid + 1 == nt) ? n_u64 : (beg + chunk);
                uint64_t acc = 0;
                for (size_t i = beg; i + 7 < end; i += 8) {
                    acc += buf[i] + buf[i + 1] + buf[i + 2] + buf[i + 3] +
                           buf[i + 4] + buf[i + 5] + buf[i + 6] + buf[i + 7];
                }
                sinks[static_cast<size_t>(tid)] = acc;
            });
        }
        for (auto & th : ths) { th.join(); }
        volatile uint64_t keep = 0;
        for (uint64_t v : sinks) { keep ^= v; }
        (void) keep;
        const double s = std::chrono::duration<double>(Clock::now() - t0).count();
        return s > 1e-6 ? (static_cast<double>(kBytes) / s / 1e9) : 0.0;
    };

    std::vector<std::pair<int32_t, double>> results;
    results.reserve(cands.size());
    (void) measure_once(1); // warm pages
    for (int32_t nt : cands) {
        const double r1 = measure_once(nt);
        const double r2 = measure_once(nt);
        results.emplace_back(nt, std::max(r1, r2));
    }
    return results;
}

inline std::string format_adaptive_probe_json(const AdaptiveHardwareProfile & prof) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{"
        << "\"schema_version\":\"zwaan.hw_probe.v1\","
        << "\"probed\":" << (prof.probed ? "true" : "false") << ","
        << "\"probe_elapsed_ms\":" << prof.probe_elapsed_ms << ","
        << "\"pcie\":{"
        << "\"measured\":" << (prof.pcie_bw_measured ? "true" : "false") << ","
        << "\"skipped_reason\":\"" << (prof.pcie_probe_skipped_reason ? prof.pcie_probe_skipped_reason : "unknown") << "\","
        << "\"transfer_bytes\":" << (4ULL << 20) << ","
        << "\"pinned_h2d_gbs\":" << (prof.pcie_h2d_bps / 1e9) << ","
        << "\"pinned_d2h_gbs\":" << (prof.pcie_d2h_bps / 1e9) << ","
        << "\"pageable_h2d_gbs\":" << (prof.pcie_pageable_h2d_bps / 1e9) << ","
        << "\"pageable_d2h_gbs\":" << (prof.pcie_pageable_d2h_bps / 1e9) << ","
        << "\"lat_4k_h2d_us\":" << prof.pcie_lat_4k_h2d_us << ","
        << "\"lat_4k_d2h_us\":" << prof.pcie_lat_4k_d2h_us << ","
        << "\"pinned_h2d_rel_iqr\":" << prof.pcie_h2d_stats.rel_iqr << ","
        << "\"pinned_d2h_rel_iqr\":" << prof.pcie_d2h_stats.rel_iqr
        << "},"
        << "\"ddr\":{"
        << "\"l3_bytes_reported\":" << prof.ddr_l3_bytes_reported << ","
        << "\"working_set_bytes\":" << prof.ddr_working_set_bytes << ","
        << "\"probe_threads\":" << prof.ddr_probe_threads << ","
        << "\"peak_bw_gbs\":" << (prof.ddr_bw_bps / 1e9) << ","
        << "\"rel_iqr\":" << prof.ddr_bw_stats.rel_iqr << ","
        << "\"sweep\":[";
    for (size_t i = 0; i < prof.ddr_mt_sweep.size(); ++i) {
        if (i > 0) { oss << ","; }
        oss << "{\"threads\":" << prof.ddr_mt_sweep[i].first
            << ",\"bw_gbs\":" << prof.ddr_mt_sweep[i].second << "}";
    }
    oss << "]},"
        << "\"compute\":{"
        << "\"cpu_moe_gflops\":" << prof.cpu_moe_gflops << ","
        << "\"gpu_moe_gflops\":" << prof.gpu_moe_gflops << ","
        << "\"cpu_moe_rel_iqr\":" << prof.cpu_moe_stats.rel_iqr << ","
        << "\"gpu_moe_rel_iqr\":" << prof.gpu_moe_stats.rel_iqr
        << "}}";
    return oss.str();
}

} // namespace zwaan::native
