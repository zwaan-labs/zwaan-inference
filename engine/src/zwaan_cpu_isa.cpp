// Execution-verified CPU ISA capability probe implementation (Z6.4).
// Zero llama.cpp dependencies, zero GGML header coupling.

#include "zwaan_cpu_isa.h"

#include <mutex>
#include <sstream>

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
#else
#  include <csignal>
#  include <csetjmp>
#  include <pthread.h>
#  if defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))
#    include <sys/auxv.h>
#  endif
#  if defined(__APPLE__)
#    include <sys/sysctl.h>
#  endif
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#  if defined(__GNUC__) || defined(__clang__)
#    include <cpuid.h>
#    include <immintrin.h>
#  endif
#endif

#if defined(__SANITIZE_THREAD__)
#  define ZWAAN_TSAN_ACTIVE 1
#elif defined(__has_feature)
#  if __has_feature(thread_sanitizer)
#    define ZWAAN_TSAN_ACTIVE 1
#  endif
#endif

namespace zwaan::native {

namespace {

#if !defined(_WIN32) && !defined(ZWAAN_TSAN_ACTIVE)
std::mutex                  g_sigill_mu;
volatile sig_atomic_t       g_in_sigill_probe = 0;
pthread_t                   g_probe_thread{};
sigjmp_buf                  g_sigill_jmp{};
struct sigaction            g_prev_sigill{};

void zwaan_sigill_handler(int sig, siginfo_t * info, void * uctx) {
    if (g_in_sigill_probe && pthread_equal(pthread_self(), g_probe_thread)) {
        siglongjmp(g_sigill_jmp, 1);
    }
    if ((g_prev_sigill.sa_flags & SA_SIGINFO) != 0 && g_prev_sigill.sa_sigaction != nullptr) {
        g_prev_sigill.sa_sigaction(sig, info, uctx);
        return;
    }
    if (g_prev_sigill.sa_handler != SIG_DFL && g_prev_sigill.sa_handler != SIG_IGN &&
        g_prev_sigill.sa_handler != nullptr) {
        g_prev_sigill.sa_handler(sig);
        return;
    }
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    sigaction(SIGILL, &dfl, nullptr);
    raise(SIGILL);
}
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

struct CpuidRegs {
    uint32_t eax = 0;
    uint32_t ebx = 0;
    uint32_t ecx = 0;
    uint32_t edx = 0;
};

CpuidRegs run_cpuid(uint32_t leaf, uint32_t subleaf = 0) {
    CpuidRegs r{};
#if defined(_MSC_VER)
    int info[4]{};
    __cpuidex(info, static_cast<int>(leaf), static_cast<int>(subleaf));
    r.eax = static_cast<uint32_t>(info[0]);
    r.ebx = static_cast<uint32_t>(info[1]);
    r.ecx = static_cast<uint32_t>(info[2]);
    r.edx = static_cast<uint32_t>(info[3]);
#elif defined(__GNUC__) || defined(__clang__)
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
#endif
    return r;
}

uint64_t read_xcr0() {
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

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32) && !defined(ZWAAN_TSAN_ACTIVE)
__attribute__((target("avx2"), noinline))
bool probe_x86_avx2() {
    volatile int32_t a = 3, b = 4;
    __m256i va = _mm256_set1_epi32(a);
    __m256i vb = _mm256_set1_epi32(b);
    __m256i vc = _mm256_add_epi32(va, vb);
    int32_t out[8]{};
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out), vc);
    return out[0] == 7 && out[7] == 7;
}

__attribute__((target("avx,fma"), noinline))
bool probe_x86_fma() {
    volatile float x = 2.0f, y = 3.0f, z = 5.0f;
    __m256 r = _mm256_fmadd_ps(_mm256_set1_ps(x), _mm256_set1_ps(y), _mm256_set1_ps(z));
    float out[8]{};
    _mm256_storeu_ps(out, r);
    return out[0] == 11.0f && out[7] == 11.0f;
}

__attribute__((target("avx,f16c"), noinline))
bool probe_x86_f16c() {
    volatile uint16_t one_h = 0x3C00u; // 1.0 in IEEE FP16
    __m128i vh = _mm_set1_epi16(static_cast<int16_t>(one_h));
    __m256 vf = _mm256_cvtph_ps(vh);
    float out[8]{};
    _mm256_storeu_ps(out, vf);
    return out[0] == 1.0f && out[7] == 1.0f;
}

__attribute__((target("avx512f"), noinline))
bool probe_x86_avx512f() {
    volatile int32_t a = 5, b = 6;
    __m512i v = _mm512_add_epi32(_mm512_set1_epi32(a), _mm512_set1_epi32(b));
    int32_t out[16]{};
    _mm512_storeu_si512(out, v);
    return out[0] == 11 && out[15] == 11;
}

__attribute__((target("avx512f,avx512bw"), noinline))
bool probe_x86_avx512bw() {
    volatile int8_t a = 1, b = 2;
    __m512i v = _mm512_add_epi8(_mm512_set1_epi8(a), _mm512_set1_epi8(b));
    int8_t out[64]{};
    _mm512_storeu_si512(out, v);
    return out[0] == 3 && out[63] == 3;
}

__attribute__((target("avx512f,avx512vl"), noinline))
bool probe_x86_avx512vl() {
    volatile int32_t a = 9, b = 4;
    __m256i v = _mm256_maskz_add_epi32(0xFFu, _mm256_set1_epi32(a), _mm256_set1_epi32(b));
    int32_t out[8]{};
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out), v);
    return out[0] == 13 && out[7] == 13;
}

__attribute__((target("avx512f,avx512vnni"), noinline))
bool probe_x86_avx512vnni() {
    volatile uint8_t u = 2;
    volatile int8_t  s = 3;
    // 4 lanes per int32: 4 * (2 * 3) + 1 = 25
    __m512i acc = _mm512_set1_epi32(1);
    __m512i vu  = _mm512_set1_epi8(static_cast<int8_t>(u));
    __m512i vs  = _mm512_set1_epi8(s);
    __m512i r   = _mm512_dpbusd_epi32(acc, vu, vs);
    int32_t out[16]{};
    _mm512_storeu_si512(out, r);
    return out[0] == 25 && out[15] == 25;
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"), noinline))
bool probe_x86_avx512vbmi() {
    __m512i idx = _mm512_set1_epi8(1);
    alignas(64) uint8_t data[64]{};
    data[1] = 42;
    __m512i v = _mm512_permutexvar_epi8(idx, _mm512_loadu_si512(data));
    uint8_t out[64]{};
    _mm512_storeu_si512(out, v);
    return out[0] == 42 && out[63] == 42;
}

#  if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 12)
__attribute__((target("avx2,avxvnni"), noinline))
bool probe_x86_avx_vnni() {
    volatile uint8_t u = 2;
    volatile int8_t  s = 4;
    // 4 lanes per int32: 4 * (2 * 4) + 3 = 35
    __m256i acc = _mm256_set1_epi32(3);
    __m256i vu  = _mm256_set1_epi8(static_cast<int8_t>(u));
    __m256i vs  = _mm256_set1_epi8(s);
    __m256i r   = _mm256_dpbusd_avx_epi32(acc, vu, vs);
    int32_t out[8]{};
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out), r);
    return out[0] == 35 && out[7] == 35;
}
#  define ZWAAN_HAVE_AVX_VNNI_PROBE 1
#  endif
#endif // __GNUC__ || __clang__

void run_x86_probe(CpuIsaProbeResult & res) {
    const uint32_t max_leaf = run_cpuid(0, 0).eax;
    if (max_leaf < 1) { return; }

    const CpuidRegs l1 = run_cpuid(1, 0);
    const bool has_osxsave = (l1.ecx & (1u << 27)) != 0;
    const bool has_avx     = (l1.ecx & (1u << 28)) != 0;
    const bool adv_fma     = (l1.ecx & (1u << 12)) != 0;
    const bool adv_f16c    = (l1.ecx & (1u << 29)) != 0;

    if (!has_osxsave || !has_avx) { return; }
    const uint64_t xcr0 = read_xcr0();
    const bool os_avx_ok    = (xcr0 & 0x06ULL) == 0x06ULL; // XMM + YMM
    const bool os_avx512_ok = (xcr0 & 0xE6ULL) == 0xE6ULL; // XMM + YMM + opmask + ZMM_Hi256 + Hi16_ZMM
    if (!os_avx_ok) { return; }

    bool adv_avx2 = false;
    bool adv_512f = false, adv_512bw = false, adv_512vl = false;
    bool adv_512vnni = false, adv_512vbmi = false;
    bool adv_avx_vnni = false;

    if (max_leaf >= 7) {
        const CpuidRegs l7_0 = run_cpuid(7, 0);
        adv_avx2 = (l7_0.ebx & (1u << 5)) != 0;
        if (os_avx512_ok) {
            adv_512f    = (l7_0.ebx & (1u << 16)) != 0;
            adv_512bw   = (l7_0.ebx & (1u << 30)) != 0;
            adv_512vl   = (l7_0.ebx & (1u << 31)) != 0;
            adv_512vbmi = (l7_0.ecx & (1u << 1)) != 0;
            adv_512vnni = (l7_0.ecx & (1u << 11)) != 0;
        }
        if (l7_0.eax >= 1 && adv_avx2) {
            const CpuidRegs l7_1 = run_cpuid(7, 1);
            adv_avx_vnni = (l7_1.eax & (1u << 4)) != 0;
        }
    }

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32) && !defined(ZWAAN_TSAN_ACTIVE)
    res.exec_verified = true;
    auto verify = [&](bool advertised, uint32_t bit, bool (*fn)()) -> bool {
        if (!advertised) { return false; }
        if (exec_isa_probe_guarded(fn)) { return true; }
        res.cpuid_lied = true;
        res.lied_mask |= bit;
        return false;
    };
    res.avx2 = verify(adv_avx2, kIsaBitAvx2, &probe_x86_avx2);
    res.fma  = verify(adv_fma,  kIsaBitFma,  &probe_x86_fma);
    res.f16c = verify(adv_f16c, kIsaBitF16c, &probe_x86_f16c);
    if (res.avx2) {
        res.avx512f = verify(adv_512f, kIsaBitAvx512f, &probe_x86_avx512f);
        if (res.avx512f) {
            res.avx512bw   = verify(adv_512bw,   kIsaBitAvx512bw,   &probe_x86_avx512bw);
            res.avx512vl   = verify(adv_512vl,   kIsaBitAvx512vl,   &probe_x86_avx512vl);
            res.avx512vnni = verify(adv_512vnni, kIsaBitAvx512vnni, &probe_x86_avx512vnni);
            if (res.avx512bw) {
                res.avx512vbmi = verify(adv_512vbmi, kIsaBitAvx512vbmi, &probe_x86_avx512vbmi);
            }
        }
#  if defined(ZWAAN_HAVE_AVX_VNNI_PROBE)
        res.avx_vnni = verify(adv_avx_vnni, kIsaBitAvxVnni, &probe_x86_avx_vnni);
#  else
        // Keep unprobed AVX-VNNI false so exec_verified=true never covers raw CPUID.
        res.avx_vnni = false;
#  endif
    }
#else
    // Windows/MSVC safe fallback: OSXSAVE+XCR0-gated CPUID (SEH guard covers exec_isa_probe_guarded).
    res.exec_verified = false;
    res.avx2       = adv_avx2;
    res.fma        = adv_fma;
    res.f16c       = adv_f16c;
    res.avx512f    = adv_avx2 && adv_512f;
    res.avx512bw   = res.avx512f && adv_512bw;
    res.avx512vl   = res.avx512f && adv_512vl;
    res.avx512vnni = res.avx512f && adv_512vnni;
    res.avx512vbmi = res.avx512bw && adv_512vbmi;
    res.avx_vnni   = adv_avx2 && adv_avx_vnni;
#endif
}

#elif defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32) && !defined(ZWAAN_TSAN_ACTIVE)
__attribute__((noinline))
bool probe_arm_neon() {
    volatile float a = 2.0f;
    float out = 0.0f;
    __asm__ __volatile__(
        "dup v0.4s, %w[in]\n"
        "fadd v1.4s, v0.4s, v0.4s\n"
        "mov %w[out], v1.s[0]\n"
        : [out] "=r"(out)
        : [in] "r"(a)
        : "v0", "v1");
    return out == 4.0f;
}

__attribute__((noinline))
bool probe_arm_dotprod() {
    // sdot v0.4s, v1.16b, v2.16b encoded portably for any ARM64 assembler.
    uint32_t out = 0;
    __asm__ __volatile__(
        "movi v0.4s, #0\n"
        "movi v1.16b, #2\n"
        "movi v2.16b, #3\n"
        ".inst 0x4e829420\n" // sdot v0.4s, v1.16b, v2.16b
        "mov %w[out], v0.s[0]\n"
        : [out] "=r"(out)
        :
        : "v0", "v1", "v2");
    return out == 24u;
}

__attribute__((noinline))
bool probe_arm_i8mm() {
    // smmla v0.4s, v1.16b, v2.16b: 8 * (1 * 2) = 16 per output lane.
    uint32_t out = 0;
    __asm__ __volatile__(
        "movi v0.4s, #0\n"
        "movi v1.16b, #1\n"
        "movi v2.16b, #2\n"
        ".inst 0x4e82a420\n" // smmla v0.4s, v1.16b, v2.16b
        "mov %w[out], v0.s[0]\n"
        : [out] "=r"(out)
        :
        : "v0", "v1", "v2");
    return out == 16u;
}
#endif

void run_arm64_probe(CpuIsaProbeResult & res) {
    bool adv_neon = true;
    bool adv_dp   = false;
    bool adv_i8mm = false;
#if defined(__linux__)
    const unsigned long hwcap  = getauxval(AT_HWCAP);
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
#  ifdef HWCAP_ASIMD
    adv_neon = (hwcap & HWCAP_ASIMD) != 0;
#  endif
#  ifdef HWCAP_ASIMDDP
    adv_dp   = (hwcap & HWCAP_ASIMDDP) != 0;
#  endif
#  ifdef HWCAP2_I8MM
    adv_i8mm = (hwcap2 & HWCAP2_I8MM) != 0;
#  endif
#elif defined(__APPLE__)
    auto sysctl_flag = [](const char * name) -> bool {
        int v = 0;
        size_t len = sizeof(v);
        return sysctlbyname(name, &v, &len, nullptr, 0) == 0 && v != 0;
    };
    adv_neon = true;
    adv_dp   = sysctl_flag("hw.optional.arm.FEAT_DotProd");
    adv_i8mm = sysctl_flag("hw.optional.arm.FEAT_I8MM");
#elif defined(_WIN32)
#  ifdef PF_ARM_NEON_INSTRUCTIONS_AVAILABLE
    adv_neon = IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE) != 0;
#  endif
#  ifdef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
    adv_dp   = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
#  endif
#  ifdef PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE
    adv_i8mm = IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
#  endif
#endif

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32) && !defined(ZWAAN_TSAN_ACTIVE)
    res.exec_verified = true;
    auto verify = [&](bool advertised, uint32_t bit, bool (*fn)()) -> bool {
        if (!advertised) { return false; }
        if (exec_isa_probe_guarded(fn)) { return true; }
        res.cpuid_lied = true;
        res.lied_mask |= bit;
        return false;
    };
    res.neon    = verify(adv_neon, kIsaBitNeon,    &probe_arm_neon);
    res.dotprod = verify(adv_dp,   kIsaBitDotprod, &probe_arm_dotprod);
    res.i8mm    = verify(adv_i8mm, kIsaBitI8mm,    &probe_arm_i8mm);
#else
    res.exec_verified = false;
    res.neon    = adv_neon;
    res.dotprod = adv_dp;
    res.i8mm    = adv_i8mm;
#endif
}

#endif // arch selection

} // namespace

std::string CpuIsaProbeResult::summary_tag() const {
    std::ostringstream oss;
    bool first = true;
    auto add = [&](bool on, const char * name) {
        if (!on) { return; }
        if (!first) { oss << '+'; }
        oss << name;
        first = false;
    };
    add(avx512vnni, "avx512vnni");
    if (!avx512vnni) { add(avx512f, "avx512f"); }
    add(avx512vbmi, "avx512vbmi");
    add(avx_vnni,   "avx_vnni");
    add(avx2,       "avx2");
    add(i8mm,       "i8mm");
    add(dotprod,    "dotprod");
    add(neon,       "neon");
    return first ? std::string("scalar") : oss.str();
}

bool isa_exec_guard_available() {
#if (!defined(_WIN32) && !defined(ZWAAN_TSAN_ACTIVE)) || defined(_MSC_VER)
    return true;
#else
    return false;
#endif
}

bool exec_isa_probe_guarded(bool (*fn)()) {
    if (!fn) { return false; }
#if defined(ZWAAN_TSAN_ACTIVE)
    // TSan's siglongjmp interceptor aborts when jumping out of async SIGILL handlers.
    return false;
#elif defined(_WIN32)
#  if defined(_MSC_VER)
    __try {
        return fn();
    } __except (GetExceptionCode() == EXCEPTION_ILLEGAL_INSTRUCTION
                    ? EXCEPTION_EXECUTE_HANDLER
                    : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
#  else
    // MinGW does not support MSVC __try/__except; callers must not invoke faulting probes.
    return false;
#  endif
#else
    std::lock_guard<std::mutex> lock(g_sigill_mu);
    struct sigaction sa{};
    sa.sa_sigaction = &zwaan_sigill_handler;
    sa.sa_flags     = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGILL, &sa, &g_prev_sigill) != 0) {
        return false;
    }
    g_probe_thread = pthread_self();
    bool ok = false;
    if (sigsetjmp(g_sigill_jmp, 1) == 0) {
        g_in_sigill_probe = 1;
        ok = fn();
    } else {
        ok = false;
    }
    g_in_sigill_probe = 0;
    (void) sigaction(SIGILL, &g_prev_sigill, nullptr);
    return ok;
#endif
}

const CpuIsaProbeResult & probe_cpu_isa_verified() {
    static CpuIsaProbeResult cached{};
    static std::once_flag once;
    std::call_once(once, [&]() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        run_x86_probe(cached);
#elif defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)
        run_arm64_probe(cached);
#endif
    });
    return cached;
}

} // namespace zwaan::native
