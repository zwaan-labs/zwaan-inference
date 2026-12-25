#pragma once
// Zwaan Native Adaptive Execution Cost Model (Z6.1 Phase B.1).
//
// Zero llama.cpp dependencies, zero hardcoded prompt-length crossovers,
// zero hardcoded thread counts. Drives op_offload selection from analytical
// birthday-paradox active-expert math plus live hardware bandwidth/compute probes.

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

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

struct AdaptiveHardwareProfile {
    bool             probed           = false;
    double           pcie_h2d_bps     = 0.0;
    double           ddr_bw_bps       = 0.0;
    double           cpu_moe_gflops   = 0.0;
    double           gpu_moe_gflops   = 0.0;
    double           probe_elapsed_ms = 0.0;
    RobustProbeStats pcie_h2d_stats{};
    RobustProbeStats ddr_bw_stats{};
    RobustProbeStats cpu_moe_stats{};
    RobustProbeStats gpu_moe_stats{};
};

// Bounded repeated hardware probe with median/IQR aggregation (used only when op_offload_mode == Auto
// and CPU MoE experts exist; bypassed completely for explicit ForceOff/ForceOn overrides).
inline AdaptiveHardwareProfile probe_adaptive_hardware(
        ggml_backend_dev_t gpu_dev,
        ggml_backend_t     gpu_backend,
        ggml_backend_t     cpu_backend,
        ggml_type          expert_type,
        bool               repack_active,
        int32_t            probe_cpu_threads,
        ggml_backend_set_n_threads_t set_n_threads_fn,
        int32_t            restore_cpu_threads = 0) {
    AdaptiveHardwareProfile prof{};
    prof.probed = true;
    using Clock = std::chrono::steady_clock;
    const auto t_probe_all0 = Clock::now();

    // 1. Live pinned PCIe H2D probe (16 MiB: 1 warmup + up to 5 timed samples, 150 ms budget after >=3).
    if (gpu_dev && gpu_backend) {
        constexpr size_t kXferBytes = 16ULL << 20;
        ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(gpu_dev);
        ggml_backend_buffer_type_t pin_buft = ggml_backend_dev_host_buffer_type(gpu_dev);
        ggml_backend_buffer_t dev_buf = dev_buft ? ggml_backend_buft_alloc_buffer(dev_buft, kXferBytes) : nullptr;
        ggml_backend_buffer_t pin_buf = pin_buft ? ggml_backend_buft_alloc_buffer(pin_buft, kXferBytes) : nullptr;
        if (dev_buf && pin_buf) {
            uint8_t * pin_ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pin_buf));
            std::memset(pin_ptr, 0x5A, kXferBytes);
            ggml_init_params gp{ggml_tensor_overhead() * 4, nullptr, true};
            if (ggml_context * ctx = ggml_init(gp)) {
                ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(kXferBytes));
                if (ggml_backend_tensor_alloc(dev_buf, dt, ggml_backend_buffer_get_base(dev_buf)) == GGML_STATUS_SUCCESS) {
                    ggml_backend_tensor_set(dt, pin_ptr, 0, kXferBytes);
                    ggml_backend_synchronize(gpu_backend);
                    std::vector<double> samples;
                    samples.reserve(5);
                    const auto t_lim0 = Clock::now();
                    for (int i = 0; i < 5; ++i) {
                        const auto t0 = Clock::now();
                        ggml_backend_tensor_set_async(gpu_backend, dt, pin_ptr, 0, kXferBytes);
                        ggml_backend_synchronize(gpu_backend);
                        const double s = std::chrono::duration<double>(Clock::now() - t0).count();
                        if (s > 1e-6) { samples.push_back(static_cast<double>(kXferBytes) / s); }
                        const double loop_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_lim0).count();
                        if (samples.size() >= 3 && loop_ms > 150.0) { break; }
                    }
                    prof.pcie_h2d_stats = summarize_probe_samples(std::move(samples));
                    prof.pcie_h2d_bps   = prof.pcie_h2d_stats.median;
                }
                ggml_free(ctx);
            }
        }
        if (pin_buf) { ggml_backend_buffer_free(pin_buf); }
        if (dev_buf) { ggml_backend_buffer_free(dev_buf); }
    }

    // 2. Bounded 32 MiB sequential read probe (1 warmup + 5 timed samples) for DDR baseline.
    {
        constexpr size_t kMemBytes = 32ULL << 20;
        std::vector<uint64_t> buf(kMemBytes / sizeof(uint64_t), 0x123456789ABCDEF0ULL);
        auto read_pass = [&]() -> double {
            volatile uint64_t sink = 0;
            const auto t0 = Clock::now();
            uint64_t acc = 0;
            for (size_t i = 0; i < buf.size(); i += 8) {
                acc += buf[i] + buf[i + 1] + buf[i + 2] + buf[i + 3] +
                       buf[i + 4] + buf[i + 5] + buf[i + 6] + buf[i + 7];
            }
            sink = acc;
            (void) sink;
            const double s = std::chrono::duration<double>(Clock::now() - t0).count();
            return s > 1e-6 ? (static_cast<double>(kMemBytes) / s) : 0.0;
        };
        (void) read_pass();
        std::vector<double> samples;
        samples.reserve(5);
        for (int i = 0; i < 5; ++i) { samples.push_back(read_pass()); }
        prof.ddr_bw_stats = summarize_probe_samples(std::move(samples));
        prof.ddr_bw_bps   = prof.ddr_bw_stats.median;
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

} // namespace zwaan::native
