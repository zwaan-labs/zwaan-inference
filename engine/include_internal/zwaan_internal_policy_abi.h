#pragma once
/*
 * STRICTLY INTERNAL versioned policy struct shared between Rust (`zwaan-core`)
 * and `libzwaan_native_core` ONLY.
 *
 * NEVER place this header in `include/` and NEVER export its symbols from
 * `libzwaan_native_engine.so` (frozen 47-symbol public C99 ABI v1) or
 * `libzwaan_native_ext.so` (frozen 57-symbol extension ABI).
 */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(ZWAAN_INTERNAL_POLICY_BUILD)
#    define ZWAAN_INTERNAL_POLICY_API __declspec(dllexport)
#  else
#    define ZWAAN_INTERNAL_POLICY_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define ZWAAN_INTERNAL_POLICY_API __attribute__((visibility("default")))
#else
#  define ZWAAN_INTERNAL_POLICY_API
#endif

#define ZWAAN_INTERNAL_POLICY_ABI_VERSION 1u
#define ZWAAN_POLICY_SOURCE_ENV_TRANSITIONAL 0u
#define ZWAAN_POLICY_SOURCE_RUST_CANONICAL   1u

#define ZWAAN_POLICY_TRISTATE_UNSET 0u
#define ZWAAN_POLICY_TRISTATE_OFF   1u
#define ZWAAN_POLICY_TRISTATE_ON    2u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct zwaan_internal_policy_v1 {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t policy_source;
    uint32_t _pad0;

    uint64_t ple_cache_bytes;
    uint64_t glm_rust_max_slab_bytes;
    uint32_t glm_rust_init_ec_slots;
    uint32_t glm_rust_max_kv_blocks;
    int32_t  cpu_tp_poll;
    uint32_t routing_ring_cap;
    uint32_t glm_kv_reserve_min_chunks;
    uint32_t glm_borrow_quantum;

    uint8_t  glm_has_rust_budget_plan;
    uint8_t  rust_admission_evaluated;
    int8_t   rust_p3_plan_kind;
    uint8_t  rust_op_offload_decided;
    uint8_t  rust_d11_action;
    uint8_t  disable_metal;
    uint8_t  draft_ngl_zero;
    uint8_t  glm_elastic;
    uint8_t  hybrid_split_disable;
    uint8_t  kv_rot_disable;
    uint8_t  mixed_kv_dtype_mode;
    uint8_t  native_gpu_argmax_disable;
    uint8_t  parity_trace_layers;
    uint8_t  phase_timers;
    uint8_t  pin_p_cores_mode;
    uint8_t  ple_o_direct;
    uint8_t  quiet_logs;
    uint8_t  recr_d2d_backup_disable;
    uint8_t  repack_trace;
    uint8_t  routing_trace;
    uint8_t  split_timers;
    uint8_t  _pad1[3];

    char     backend_dir[512];
    char     device_backend[64];
    char     device_pci_bus_id[64];
    char     expert_cache_mode[32];
    char     expert_cache_slots_raw[32];
    char     cpu_repack_raw[32];
    char     ple_cont[16];
    char     ple_storage[16];
    char     sched_op_offload[16];
} zwaan_internal_policy_v1_t;

/* Returns initialized default struct (policy_source = ENV_TRANSITIONAL, cpu_tp_poll = -1). */
ZWAAN_INTERNAL_POLICY_API zwaan_internal_policy_v1_t zwaan_internal_policy_defaults(void);

/* Push a validated policy frame onto the calling thread's stack (cap 16). Returns 0 on OK, <0 on error. */
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_policy_push_thread(const zwaan_internal_policy_v1_t * policy);

/* Pop the top policy frame from the calling thread's stack. Returns 0 on OK, -1 on underflow. */
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_policy_pop_thread(void);

/* Fill out_policy with the thread-top Rust policy if present, else centralized transitional env policy. */
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_policy_resolve_effective(zwaan_internal_policy_v1_t * out_policy);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(zwaan_internal_policy_v1_t) == 864, "zwaan_internal_policy_v1_t size drift");
static_assert(offsetof(zwaan_internal_policy_v1_t, ple_cache_bytes) == 16, "offset drift: ple_cache_bytes");
static_assert(offsetof(zwaan_internal_policy_v1_t, cpu_tp_poll) == 40, "offset drift: cpu_tp_poll");
static_assert(offsetof(zwaan_internal_policy_v1_t, glm_has_rust_budget_plan) == 56, "offset drift: glm_has_rust_budget_plan");
static_assert(offsetof(zwaan_internal_policy_v1_t, backend_dir) == 80, "offset drift: backend_dir");
static_assert(offsetof(zwaan_internal_policy_v1_t, device_backend) == 592, "offset drift: device_backend");
static_assert(offsetof(zwaan_internal_policy_v1_t, sched_op_offload) == 848, "offset drift: sched_op_offload");

inline zwaan_internal_policy_v1_t zwaan_effective_policy() {
    zwaan_internal_policy_v1_t p = zwaan_internal_policy_defaults();
    (void) zwaan_internal_policy_resolve_effective(&p);
    return p;
}
#endif
