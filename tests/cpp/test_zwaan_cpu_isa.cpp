// Execution-verified CPU ISA probe, topology, and thread-affinity unit tests (Z6.4).

#include "zwaan_cpu_isa.h"
#include "zwaan_platform.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__linux__)
#  include <sched.h>
#endif

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

bool probe_always_true() { return true; }
bool probe_always_false() { return false; }

#if !defined(_WIN32) && (defined(__x86_64__) || defined(__i386__))
__attribute__((noinline))
bool probe_sigill_ud2() {
    __asm__ __volatile__("ud2");
    return true;
}
#elif !defined(_WIN32) && (defined(__aarch64__) || defined(__arm64__))
__attribute__((noinline))
bool probe_sigill_udf() {
    __asm__ __volatile__("udf #0");
    return true;
}
#endif

} // namespace

int main() {
    // 1. Execution-verified ISA probe sanity & summary tag.
    const CpuIsaProbeResult & isa = probe_cpu_isa_verified();
    const std::string tag = isa.summary_tag();
    check(!tag.empty(), "summary_tag must be non-empty");
    check(&isa == &probe_cpu_isa_verified(), "probe_cpu_isa_verified must return cached singleton");
#if !defined(_WIN32)
    if (isa_exec_guard_available()) {
        check(isa.exec_verified, "POSIX probe must report exec_verified=true");
        check(exec_isa_probe_guarded(&probe_always_true), "guarded true probe succeeds");
        check(!exec_isa_probe_guarded(&probe_always_false), "guarded false probe returns false");
        check(!exec_isa_probe_guarded(nullptr), "guarded null probe returns false");
#  if defined(__x86_64__) || defined(__i386__)
        check(!exec_isa_probe_guarded(&probe_sigill_ud2), "SIGILL (ud2) must be caught cleanly without abort");
        // Repeat to verify signal handler restoration and re-entrancy safety.
        check(!exec_isa_probe_guarded(&probe_sigill_ud2), "repeated SIGILL (ud2) must be caught cleanly");
        check(exec_isa_probe_guarded(&probe_always_true), "subsequent normal probe succeeds after SIGILL recovery");
#  elif defined(__aarch64__) || defined(__arm64__)
        check(!exec_isa_probe_guarded(&probe_sigill_udf), "SIGILL (udf #0) must be caught cleanly without abort");
        check(exec_isa_probe_guarded(&probe_always_true), "subsequent normal probe succeeds after SIGILL recovery");
#  endif
    } else {
        // Under TSan, siglongjmp out of SIGILL is unsupported; fallback must report exec_verified=false cleanly.
        check(!isa.exec_verified, "probe reports exec_verified=false when exec guard unavailable");
    }
#endif

    // Print discovered host ISA summary for audit logs.
    std::printf("INFO host ISA: %s (exec_verified=%d cpuid_lied=%d lied_mask=0x%x avx512bw=%d avx512vl=%d avx512vbmi=%d avx_vnni=%d)\n",
                tag.c_str(), isa.exec_verified ? 1 : 0, isa.cpuid_lied ? 1 : 0, isa.lied_mask,
                isa.avx512bw ? 1 : 0, isa.avx512vl ? 1 : 0, isa.avx512vbmi ? 1 : 0, isa.avx_vnni ? 1 : 0);

    // 2. CPU list parser unit tests (Linux sysfs syntax).
    {
        const auto v1 = platform::parse_cpu_list_text("0,2-4, 7\n");
        const std::vector<int32_t> exp1 = {0, 2, 3, 4, 7};
        check(v1 == exp1, "parse_cpu_list_text handles ranges, spaces, and newlines");
        const auto v2 = platform::parse_cpu_list_text("3,1-3,2");
        const std::vector<int32_t> exp2 = {1, 2, 3};
        check(v2 == exp2, "parse_cpu_list_text sorts and deduplicates");
        check(platform::parse_cpu_list_text("").empty(), "parse_cpu_list_text empty string");
        check(platform::parse_cpu_list_text("abc,99999").empty(), "parse_cpu_list_text rejects garbage/OOB");
    }

    // 3. Dynamic physical-core / P-core topology probe.
    const platform::CpuCoreTopology topo = platform::cpu_core_topology();
    check(topo.logical_cores >= 1, "logical_cores >= 1");
    check(topo.physical_cores >= 1 && topo.physical_cores <= topo.logical_cores,
          "1 <= physical_cores <= logical_cores");
    check(!topo.p_core_ids.empty(), "p_core_ids non-empty");
    check(platform::cpu_physical_cores() == topo.physical_cores,
          "cpu_physical_cores matches cpu_core_topology().physical_cores");
    std::printf("INFO host topo: logical=%d physical=%d hybrid=%d p_cores=%zu e_cores=%zu smt_siblings=%zu\n",
                topo.logical_cores, topo.physical_cores, topo.is_hybrid ? 1 : 0,
                topo.p_core_ids.size(), topo.e_core_ids.size(), topo.smt_siblings.size());

    // 4. Thread affinity safety checks (restore original mask after test).
    check(!platform::set_current_thread_affinity({}), "empty affinity mask returns false");
    check(!platform::set_current_thread_affinity({-1, 99999}), "invalid/OOB affinity mask returns false");
#if defined(__linux__)
    cpu_set_t orig{};
    CPU_ZERO(&orig);
    const bool had_orig = (sched_getaffinity(0, sizeof(orig), &orig) == 0);
    if (had_orig) {
        const bool pinned = platform::pin_current_thread_to_p_cores();
        check(pinned, "pin_current_thread_to_p_cores succeeds on Linux");
        cpu_set_t now{};
        CPU_ZERO(&now);
        if (sched_getaffinity(0, sizeof(now), &now) == 0) {
            for (int32_t id : topo.p_core_ids) {
                check(CPU_ISSET(id, &now) != 0, "pinned mask includes P-core id " + std::to_string(id));
            }
        }
        (void) sched_setaffinity(0, sizeof(orig), &orig);
    }
#endif

    std::printf("RESULT test_zwaan_cpu_isa: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
