#pragma once
// Execution-verified CPU ISA capability probe (Z6.4).
//
// Never blindly trusts hypervisor/VM-advertised CPUID, auxval, or sysctl bits:
// each advertised vector/dot-product feature executes a minimal instruction probe
// guarded by POSIX SIGILL (sigsetjmp/siglongjmp) or MSVC SEH (__try/__except),
// falling back safely with exec_verified=false where fault guards are unavailable.
// Zero llama.cpp dependencies, zero GGML header coupling.

#include <cstdint>
#include <string>

namespace zwaan::native {

enum IsaFeatureBit : uint32_t {
    kIsaBitAvx2       = 1u << 0,
    kIsaBitFma        = 1u << 1,
    kIsaBitF16c       = 1u << 2,
    kIsaBitAvx512f    = 1u << 3,
    kIsaBitAvx512bw   = 1u << 4,
    kIsaBitAvx512vl   = 1u << 5,
    kIsaBitAvx512vnni = 1u << 6,
    kIsaBitAvx512vbmi = 1u << 7,
    kIsaBitAvxVnni    = 1u << 8,
    kIsaBitNeon       = 1u << 9,
    kIsaBitDotprod    = 1u << 10,
    kIsaBitI8mm       = 1u << 11,
};

struct CpuIsaProbeResult {
    // x86_64
    bool avx2       = false;
    bool fma        = false;
    bool f16c       = false;
    bool avx512f    = false;
    bool avx512bw   = false;
    bool avx512vl   = false;
    bool avx512vnni = false;
    bool avx512vbmi = false;
    bool avx_vnni   = false;

    // ARM64
    bool neon       = false;
    bool dotprod    = false;
    bool i8mm       = false;

    // Provenance / fault-guard telemetry
    bool     exec_verified = false; // true when instruction probes ran under SIGILL/SEH guard
    bool     cpuid_lied    = false; // true if OS/CPUID claimed a feature that faulted on execute
    uint32_t lied_mask     = 0;     // IsaFeatureBit mask of features rejected by execution probe

    bool supports_cpu_repack() const {
        return avx2 || avx512f || neon;
    }

    std::string summary_tag() const;
};

// Cached process-wide execution-verified CPU ISA probe (thread-safe via std::call_once).
const CpuIsaProbeResult & probe_cpu_isa_verified();

// Executes `fn()` under the platform's illegal-instruction fault guard (SIGILL on POSIX,
// SEH on MSVC). Returns true only if `fn()` completed without trapping and returned true.
// Exposed for direct unit testing of trap recovery without relying on faulty hypervisors.
bool exec_isa_probe_guarded(bool (*fn)());

// Indicates whether this build/platform executes real fault-guarded instruction probes.
bool isa_exec_guard_available();

} // namespace zwaan::native
