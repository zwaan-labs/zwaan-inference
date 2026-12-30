// Centralized internal policy ABI & transitional env reader (R0d / R1).
//
// This is the ONLY file in `engine/src/` and `engine/include_internal/` permitted
// to call `std::getenv` for `ZWAAN_*` configuration.
// Symbols are exported strictly from `libzwaan_native_core`.

#include "zwaan_internal_policy_abi.h"

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

constexpr size_t kPolicyStackCap = 16u;

thread_local std::array<zwaan_internal_policy_v1_t, kPolicyStackCap> g_policy_stack{};
thread_local size_t g_policy_depth = 0u;

template <size_t N>
void copy_env_str(char (&dst)[N], const char * name) {
    dst[0] = '\0';
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') {
        return;
    }
    const size_t len = std::strlen(v);
    const size_t n = (len < N - 1u) ? len : (N - 1u);
    std::memcpy(dst, v, n);
    dst[n] = '\0';
}

bool env_eq(const char * name, const char * expected) {
    const char * v = std::getenv(name);
    return v && std::strcmp(v, expected) == 0;
}

uint8_t env_tristate(const char * name) {
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') { return ZWAAN_POLICY_TRISTATE_UNSET; }
    if (std::strcmp(v, "0") == 0) { return ZWAAN_POLICY_TRISTATE_OFF; }
    if (std::strcmp(v, "1") == 0) { return ZWAAN_POLICY_TRISTATE_ON; }
    return ZWAAN_POLICY_TRISTATE_UNSET;
}

uint32_t env_u32_glm(const char * name) {
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') { return 0u; }
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v || parsed > 0x7FFFFFFFu) { return 0u; }
    return static_cast<uint32_t>(parsed);
}

int32_t env_tp_poll() {
    const char * v = std::getenv("ZWAAN_CPU_TP_POLL");
    if (!v || v[0] == '\0') { return -1; }
    char * end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || val < 0 || val > 100) { return -1; }
    return static_cast<int32_t>(val);
}

uint64_t env_ple_cache_bytes() {
    const char * v = std::getenv("ZWAAN_PLE_CACHE_MIB");
    if (!v || v[0] == '\0') { return 0u; }
    char * end = nullptr;
    const unsigned long long mib = std::strtoull(v, &end, 10);
    if (end == v || mib == 0u) { return 0u; }
    constexpr unsigned long long kMaxMib = (UINT64_MAX >> 20);
    return (mib > kMaxMib) ? (kMaxMib << 20) : (static_cast<uint64_t>(mib) << 20);
}

uint32_t env_routing_ring_cap() {
    const char * v = std::getenv("ZWAAN_ROUTING_RING_CAP");
    if (!v || v[0] == '\0') { return 0u; }
    errno = 0;
    const long parsed = std::strtol(v, nullptr, 10);
    if (errno != 0 || parsed <= 0) { return 0u; }
    return static_cast<uint32_t>(parsed);
}

// TRANSITIONAL R1->R2 SHIM: centralized process-env fallback for direct C99 and Python ctypes
// callers that have not pushed a canonical Rust policy frame onto this thread.
zwaan_internal_policy_v1_t read_policy_from_env() {
    zwaan_internal_policy_v1_t p = zwaan_internal_policy_defaults();
    p.policy_source = ZWAAN_POLICY_SOURCE_ENV_TRANSITIONAL;

    p.ple_cache_bytes           = env_ple_cache_bytes();
    p.cpu_tp_poll               = env_tp_poll();
    p.routing_ring_cap          = env_routing_ring_cap();
    p.glm_kv_reserve_min_chunks = env_u32_glm("ZWAAN_GLM_KV_RESERVE_MIN_CHUNKS");
    p.glm_borrow_quantum        = env_u32_glm("ZWAAN_GLM_BORROW_QUANTUM");

    p.disable_metal             = env_eq("ZWAAN_DISABLE_METAL", "1") ? 1u : 0u;
    p.draft_ngl_zero            = env_eq("ZWAAN_DRAFT_NGL", "0") ? 1u : 0u;
    p.glm_elastic               = env_eq("ZWAAN_GLM_ELASTIC", "1") ? 1u : 0u;
    p.hybrid_split_disable      = env_eq("ZWAAN_HYBRID_SPLIT", "0") ? 1u : 0u;
    p.kv_rot_disable            = env_eq("ZWAAN_KV_ROT_DISABLE", "1") ? 1u : 0u;
    p.mixed_kv_dtype_mode       = env_tristate("ZWAAN_MIXED_KV_DTYPE");
    p.native_gpu_argmax_disable = env_eq("ZWAAN_NATIVE_GPU_ARGMAX", "0") ? 1u : 0u;
    p.parity_trace_layers       = env_eq("ZWAAN_PARITY_TRACE_LAYERS", "1") ? 1u : 0u;
    p.phase_timers              = env_eq("ZWAAN_PHASE_TIMERS", "1") ? 1u : 0u;
    p.pin_p_cores_mode          = env_tristate("ZWAAN_PIN_P_CORES");
    p.ple_o_direct              = env_eq("ZWAAN_PLE_O_DIRECT", "1") ? 1u : 0u;
    p.quiet_logs                = env_eq("ZWAAN_QUIET_LOGS", "1") ? 1u : 0u;
    p.recr_d2d_backup_disable   = env_eq("ZWAAN_RECR_D2D_BACKUP", "0") ? 1u : 0u;
    p.repack_trace              = env_eq("ZWAAN_REPACK_TRACE", "1") ? 1u : 0u;
    p.routing_trace             = env_eq("ZWAAN_ROUTING_TRACE", "1") ? 1u : 0u;
    p.split_timers              = env_eq("ZWAAN_SPLIT_TIMERS", "1") ? 1u : 0u;

    copy_env_str(p.backend_dir, "ZWAAN_BACKEND_DIR");
    copy_env_str(p.device_backend, "ZWAAN_DEVICE_BACKEND");
    copy_env_str(p.device_pci_bus_id, "ZWAAN_DEVICE_PCI_BUS_ID");
    copy_env_str(p.expert_cache_mode, "ZWAAN_EXPERT_CACHE_MODE");
    copy_env_str(p.expert_cache_slots_raw, "ZWAAN_EXPERT_CACHE_SLOTS");
    copy_env_str(p.cpu_repack_raw, "ZWAAN_CPU_REPACK");
    copy_env_str(p.ple_cont, "ZWAAN_PLE_CONT");
    copy_env_str(p.ple_storage, "ZWAAN_PLE_STORAGE");
    copy_env_str(p.sched_op_offload, "ZWAAN_SCHED_OP_OFFLOAD");
    return p;
}

template <size_t N>
bool is_nul_terminated(const char (&buf)[N]) {
    return std::memchr(buf, '\0', N) != nullptr;
}

bool validate_policy(const zwaan_internal_policy_v1_t * p) {
    if (!p) { return false; }
    if (p->struct_size != sizeof(zwaan_internal_policy_v1_t)) { return false; }
    if (p->abi_version != ZWAAN_INTERNAL_POLICY_ABI_VERSION) { return false; }
    if (p->policy_source > ZWAAN_POLICY_SOURCE_RUST_CANONICAL) { return false; }
    if (p->cpu_tp_poll < -1 || p->cpu_tp_poll > 100) { return false; }
    if (p->mixed_kv_dtype_mode > ZWAAN_POLICY_TRISTATE_ON) { return false; }
    if (p->pin_p_cores_mode > ZWAAN_POLICY_TRISTATE_ON) { return false; }
    if (p->rust_op_offload_decided > ZWAAN_POLICY_TRISTATE_ON) { return false; }
    if (p->rust_p3_plan_kind < -1 || p->rust_p3_plan_kind > 2) { return false; }
    return is_nul_terminated(p->backend_dir)
        && is_nul_terminated(p->device_backend)
        && is_nul_terminated(p->device_pci_bus_id)
        && is_nul_terminated(p->expert_cache_mode)
        && is_nul_terminated(p->expert_cache_slots_raw)
        && is_nul_terminated(p->cpu_repack_raw)
        && is_nul_terminated(p->ple_cont)
        && is_nul_terminated(p->ple_storage)
        && is_nul_terminated(p->sched_op_offload);
}

} // namespace

extern "C" uint32_t zwaan_ec_abi_version(void);

extern "C" {

zwaan_internal_policy_v1_t zwaan_internal_policy_defaults(void) {
    (void) zwaan_ec_abi_version();
    zwaan_internal_policy_v1_t p{};
    p.struct_size = static_cast<uint32_t>(sizeof(zwaan_internal_policy_v1_t));
    p.abi_version = ZWAAN_INTERNAL_POLICY_ABI_VERSION;
    p.policy_source = ZWAAN_POLICY_SOURCE_ENV_TRANSITIONAL;
    p.cpu_tp_poll = -1;
    p.rust_p3_plan_kind = 0;
    return p;
}

int32_t zwaan_internal_policy_push_thread(const zwaan_internal_policy_v1_t * policy) {
    if (!validate_policy(policy)) {
        return -1; // ABI mismatch or invalid policy frame
    }
    if (g_policy_depth >= kPolicyStackCap) {
        return -2; // Stack overflow
    }
    g_policy_stack[g_policy_depth++] = *policy;
    return 0;
}

int32_t zwaan_internal_policy_pop_thread(void) {
    if (g_policy_depth == 0u) {
        return -1; // Stack underflow
    }
    g_policy_stack[--g_policy_depth] = zwaan_internal_policy_v1_t{};
    return 0;
}

int32_t zwaan_internal_policy_resolve_effective(zwaan_internal_policy_v1_t * out_policy) {
    if (!out_policy) {
        return -1;
    }
    if (out_policy->struct_size != 0u &&
        out_policy->struct_size != sizeof(zwaan_internal_policy_v1_t)) {
        return -1;
    }
    if (out_policy->abi_version != 0u &&
        out_policy->abi_version != ZWAAN_INTERNAL_POLICY_ABI_VERSION) {
        return -1;
    }
    if (g_policy_depth > 0u) {
        *out_policy = g_policy_stack[g_policy_depth - 1u];
        return 0;
    }
    *out_policy = read_policy_from_env();
    return 0;
}

} // extern "C"
