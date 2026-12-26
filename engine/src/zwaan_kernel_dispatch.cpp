// Zwaan Modular Adaptive Kernel Dispatch implementation (Z10B-25 / D-05 / RFC 07).
// Zero GGML patches, zero libllama, zero libgomp.

#include "zwaan_kernel_dispatch.h"

#include <algorithm>
#include <thread>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#    include <intrin.h>
#  endif
#elif defined(__linux__)
#  include <sys/syscall.h>
#  include <unistd.h>
#  if defined(__aarch64__) || defined(__arm64__)
#    include <sys/auxv.h>
#    include <sys/prctl.h>
#  endif
#elif defined(__APPLE__)
#  include <pthread.h>
#  include <sys/sysctl.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#  include <cpuid.h>
#endif

namespace zwaan::native {

namespace {

#if defined(__x86_64__) || defined(_M_X64)
void x86_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t & a, uint32_t & b, uint32_t & c, uint32_t & d) {
    a = b = c = d = 0;
#if defined(_MSC_VER)
    int info[4]{};
    __cpuidex(info, static_cast<int>(leaf), static_cast<int>(subleaf));
    a = static_cast<uint32_t>(info[0]);
    b = static_cast<uint32_t>(info[1]);
    c = static_cast<uint32_t>(info[2]);
    d = static_cast<uint32_t>(info[3]);
#elif defined(__GNUC__) || defined(__clang__)
    __cpuid_count(leaf, subleaf, a, b, c, d);
#endif
}

uint64_t x86_xcr0() {
#if defined(_MSC_VER)
    return static_cast<uint64_t>(_xgetbv(0));
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}
#endif

} // namespace

ExtendedCpuIsaCaps probe_extended_cpu_isa() {
    ExtendedCpuIsaCaps out{};
    const CpuIsaProbeResult & base = probe_cpu_isa_verified();
    out.exec_verified = base.exec_verified;

#if defined(__x86_64__) || defined(_M_X64)
    uint32_t a = 0, b = 0, c = 0, d = 0;
    x86_cpuid(0, 0, a, b, c, d);
    const uint32_t max_leaf = a;
    if (max_leaf >= 7) {
        x86_cpuid(1, 0, a, b, c, d);
        const bool osxsave = (c & (1u << 27)) != 0;
        const bool avx     = (c & (1u << 28)) != 0;
        if (osxsave && avx) {
            const uint64_t xcr0 = x86_xcr0();
            const bool os_avx512 = (xcr0 & 0xE6ULL) == 0xE6ULL;
            // Intel AMX requires XCR0 bits 17 (XTILECFG) and 18 (XTILEDATA).
            const bool os_amx    = (xcr0 & ((1ULL << 17) | (1ULL << 18))) == ((1ULL << 17) | (1ULL << 18));

            x86_cpuid(7, 0, a, b, c, d);
            const uint32_t max_sub7 = a;
            const uint32_t l7_0_d = d;
            if (max_sub7 >= 1 && os_avx512 && base.avx512f) {
                x86_cpuid(7, 1, a, b, c, d);
                out.avx512_bf16 = (a & (1u << 5)) != 0;
            }
            if (os_amx) {
                out.amx_bf16 = (l7_0_d & (1u << 22)) != 0;
                out.amx_tile = (l7_0_d & (1u << 24)) != 0;
                out.amx_int8 = (l7_0_d & (1u << 25)) != 0;
#if defined(__linux__) && defined(SYS_arch_prctl)
                // Read-only query: ARCH_GET_XCOMP_PERM (0x1022) — never mutates process perms.
                unsigned long perm = 0;
                if (syscall(SYS_arch_prctl, 0x1022 /* ARCH_GET_XCOMP_PERM */, &perm) == 0) {
                    out.os_xcomp_perm_amx = (perm & ((1UL << 17) | (1UL << 18))) == ((1UL << 17) | (1UL << 18));
                }
#endif
                out.supports_amx_prefill = out.amx_tile && out.amx_int8 && out.os_xcomp_perm_amx;
            }
        }
    }
#elif defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))
    const unsigned long hwcap = getauxval(AT_HWCAP);
#  ifdef HWCAP_SVE
    if ((hwcap & HWCAP_SVE) != 0) {
        out.arm_sve = true;
#    ifdef PR_SVE_GET_VL
        const int vl = prctl(PR_SVE_GET_VL);
        if (vl > 0) {
            out.arm_sve_vl_bytes = static_cast<uint32_t>(vl & 0xFFFF);
        }
#    endif
    }
#  endif
#endif
    return out;
}

ExtendedTopologyInfo probe_extended_cpu_topology() {
    ExtendedTopologyInfo info{};
    info.total_logical_cores = std::max<int32_t>(1, static_cast<int32_t>(std::thread::hardware_concurrency()));
#if defined(_WIN32)
    DWORD len = 0;
    (void) GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            uint8_t min_eff = 255, max_eff = 0;
            int32_t phys = 0, log = 0;
            uint16_t max_grp = 0;
            size_t off = 0;
            while (off + 8 <= len) {
                auto * rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (rec->Size < 8 || rec->Size > len - off) { break; }
                if (rec->Relationship == RelationProcessorCore && rec->Processor.GroupCount >= 1) {
                    ++phys;
                    const uint8_t eff = rec->Processor.EfficiencyClass;
                    min_eff = std::min(min_eff, eff);
                    max_eff = std::max(max_eff, eff);
                    for (WORD g = 0; g < rec->Processor.GroupCount; ++g) {
                        const GROUP_AFFINITY & ga = rec->Processor.GroupMask[g];
                        uint32_t cnt = 0;
                        uint64_t m = static_cast<uint64_t>(ga.Mask);
                        for (uint64_t tmp = m; tmp != 0; tmp &= (tmp - 1)) { ++cnt; }
                        log += static_cast<int32_t>(cnt);
                        max_grp = std::max<uint16_t>(max_grp, ga.Group);
                        info.groups.push_back(LogicalGroupSpan{ga.Group, m, eff, cnt});
                    }
                }
                off += rec->Size;
            }
            if (phys > 0) {
                info.total_physical_cores = phys;
                info.total_logical_cores  = std::max(phys, log);
                info.processor_groups     = static_cast<uint16_t>(max_grp + 1u);
                info.is_hybrid            = (max_eff > min_eff);
                info.has_gt64_lp          = (info.total_logical_cores > 64 || info.processor_groups > 1);
                return info;
            }
        }
    }
#elif defined(__APPLE__)
    int phys = 0, p0 = 0, p1 = 0;
    size_t sz = sizeof(int);
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 && phys > 0) {
        info.total_physical_cores = phys;
    } else {
        info.total_physical_cores = std::max(1, info.total_logical_cores / 2);
    }
    sz = sizeof(int);
    const bool has_p0 = (sysctlbyname("hw.perflevel0.physicalcpu", &p0, &sz, nullptr, 0) == 0 && p0 > 0);
    sz = sizeof(int);
    const bool has_p1 = (sysctlbyname("hw.perflevel1.physicalcpu", &p1, &sz, nullptr, 0) == 0 && p1 > 0);
    info.is_hybrid = has_p0 && has_p1;
    info.has_gt64_lp = info.total_logical_cores > 64;
    return info;
#endif
    info.total_physical_cores = std::max<int32_t>(1, info.total_logical_cores);
    info.has_gt64_lp = info.total_logical_cores > 64;
    return info;
}

bool set_current_thread_qos(bool interactive) {
#if defined(__APPLE__)
    return pthread_set_qos_class_self_np(
        interactive ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_UTILITY, 0) == 0;
#else
    (void) interactive;
    return false;
#endif
}

ShapeBucketResult canonicalize_graph_shape_bucket(
        int32_t n_tokens,
        int32_t n_kv,
        bool    mask_hides_tail,
        double  max_pad_frac) {
    static constexpr int32_t kTokenBuckets[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
    ShapeBucketResult out{};
    const int32_t eff_tok = std::max<int32_t>(1, n_tokens);
    const int32_t eff_kv  = std::max<int32_t>(1, n_kv);
    // Align n_kv up to 256-row FA tile boundary matching zwaan_qwen2_create.cpp.
    out.bucket_n_kv = ((eff_kv + 255) / 256) * 256;
    out.bucket_n_tokens = eff_tok;

    for (int32_t b : kTokenBuckets) {
        if (b < eff_tok) { continue; }
        const double overhead = static_cast<double>(b - eff_tok) / static_cast<double>(eff_tok);
        if (b == eff_tok || mask_hides_tail || overhead <= max_pad_frac) {
            out.bucket_n_tokens = b;
            out.tokens_padded   = (b > eff_tok);
            out.pad_overhead    = overhead;
        }
        break;
    }
    return out;
}

bool CudaGraphCircuitBreaker::record_step(bool had_error_910, bool had_bucket_wraparound) {
    ring_[pos_] = (had_error_910 || had_bucket_wraparound) ? 1u : 0u;
    pos_ = (pos_ + 1u) % kWindowSteps;

    if (tripped_) {
        if (had_error_910) {
            cooldown_rem_ = cooldown_steps_;
        } else {
            if (cooldown_rem_ > 0) {
                --cooldown_rem_;
            }
            if (cooldown_rem_ == 0 && recent_error_910_count() == 0) {
                tripped_ = false;
            }
        }
        return tripped_;
    }

    if (recent_error_910_count() > trip_after_gt_) {
        tripped_ = true;
        cooldown_rem_ = cooldown_steps_;
        ++total_trips_;
    }
    return tripped_;
}

uint32_t CudaGraphCircuitBreaker::recent_error_910_count() const {
    uint32_t sum = 0;
    for (uint8_t v : ring_) { sum += v; }
    return sum;
}

void CudaGraphCircuitBreaker::reset() {
    ring_.fill(0);
    pos_ = 0;
    cooldown_rem_ = 0;
    tripped_ = false;
}

KernelDispatchPlan resolve_kernel_dispatch(
        const DispatchHardwareCaps &    hw,
        const DispatchWorkloadDesc &    wl,
        const DispatchUserOverrides &   ov,
        bool                            autotune_graph_opt,
        const CudaGraphCircuitBreaker * breaker) {
    KernelDispatchPlan p{};
    const auto sb = canonicalize_graph_shape_bucket(wl.n_tokens, std::max(1, wl.n_kv));
    p.bucket_n_tokens = static_cast<uint32_t>(sb.bucket_n_tokens);
    p.bucket_n_kv     = static_cast<uint32_t>(sb.bucket_n_kv);

    // 1. Cross-platform UMA / promoter predicate (RFC 07 §4).
    p.skip_pcie_promoter = hw.is_unified_memory || hw.backend == DispatchBackendKind::Metal ||
                           (hw.backend == DispatchBackendKind::Rocm && hw.is_rocm_apu) ||
                           hw.backend == DispatchBackendKind::CpuOnly;

    // 2. Rollback invariant: --no-adaptive-dispatch returns deterministic canonical defaults.
    if (ov.disable_adaptive) {
        p.use_flash_attn     = ov.has_flash_attn ? ov.flash_attn_val : hw.supports_fa;
        p.enable_cuda_graphs = (hw.backend == DispatchBackendKind::Cuda);
        p.enable_graph_opt   = ov.has_graph_opt ? ov.graph_opt_val : false;
        p.enable_mixed_batch = ov.has_mixed_batch ? ov.mixed_batch_val : true;
        p.warmup_prefill     = ov.has_warmup_prefill ? ov.warmup_prefill_val : false;
        p.reason             = "adaptive_dispatch_disabled";
        return p;
    }

    // 3. FlashAttention + #35 strict_f32_acc + Z77-FAOFF-01 guardrails.
    bool want_fa = ov.has_flash_attn ? ov.flash_attn_val : hw.supports_fa;
    if (hw.backend == DispatchBackendKind::Vulkan && !hw.supports_fa) {
        want_fa = false;
    }
    if (wl.quality_mode == QualityDispatchMode::StrictF32Acc &&
        hw.backend == DispatchBackendKind::Cuda &&
        (hw.compute_cap_major == 7 || (hw.compute_cap_major == 8 && hw.compute_cap_minor == 6))) {
        p.use_strict_f32_acc  = true;
        p.use_std_fa_fallback = true;
        want_fa = false;
        p.diagnostic = "strict_f32_acc bypasses SM75/SM86 MMA_F16 FA accumulation drift (#35)";
    }
    if (!want_fa && wl.paged_kv && wl.has_paged_holes) {
        p.fa_off_hole_warning = true;
        if (!p.diagnostic.empty()) { p.diagnostic += "; "; }
        p.diagnostic += "Z77-FAOFF-01 warning: non-FA attention on paged KV with holes risks logit drift";
    }
    p.use_flash_attn     = want_fa;
    p.use_indirect_bt_fa = want_fa && hw.supports_block_table_fa;

    // 4. CUDA Graph & GRAPH_OPT n_SM >= 64 gate (measured -3.1%..-3.7% on 20-SM RTX 3050 Ti).
    p.enable_cuda_graphs = (hw.backend == DispatchBackendKind::Cuda) ||
                           (hw.backend == DispatchBackendKind::Rocm && !hw.is_rocm_apu);
    if (ov.has_graph_opt) {
        p.enable_graph_opt = ov.graph_opt_val;
    } else if (hw.backend == DispatchBackendKind::Cuda && hw.sm_count >= 64 && autotune_graph_opt) {
        p.enable_graph_opt = true;
    } else {
        p.enable_graph_opt = false;
    }

    // 5. Error-910 circuit breaker for mixed-batch graph thrash.
    if (ov.has_mixed_batch) {
        p.enable_mixed_batch = ov.mixed_batch_val;
    } else if (breaker && breaker->is_tripped()) {
        p.enable_mixed_batch = false;
        p.reason = "error_910_circuit_breaker_fallback";
    } else {
        p.enable_mixed_batch = true;
    }

    // 6. Extended ISA AMX prefill gate (only n_tokens >= 16 and OS XCOMP perm granted).
    p.enable_amx_prefill = hw.ext_isa.supports_amx_prefill && wl.n_tokens >= 16;

    // 7. Opt-in warmup_prefill (OFF for single-shot CLI, opt-in for latency-critical zwaand).
    p.warmup_prefill = ov.has_warmup_prefill ? ov.warmup_prefill_val : false;
    if (std::string(p.reason) == "analytical_default") {
        p.reason = p.enable_graph_opt ? "autotuned_graph_opt_sm64" : "adaptive_analytical";
    }
    return p;
}

} // namespace zwaan::native
