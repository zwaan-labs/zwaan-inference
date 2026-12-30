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
#define ZWAAN_POLICY_SOURCE_RUST_CANONICAL 1u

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

typedef struct zwaan_policy_host_mem_c {
    uint64_t mem_total_bytes;
    uint64_t mem_free_bytes;
    uint64_t mem_available_bytes;
    uint64_t file_cached_bytes;
    uint64_t swap_total_bytes;
    uint64_t swap_free_bytes;
    uint8_t  swap_breakdown_available;
    uint64_t zram_swap_total_bytes;
    uint64_t zram_swap_free_bytes;
    uint64_t zram_compr_bytes;
    uint64_t disk_swap_total_bytes;
    uint64_t disk_swap_free_bytes;
    uint64_t proc_vmswap_bytes;
    uint64_t cgroup_limit_bytes;
    uint64_t cgroup_current_bytes;
    uint64_t cgroup_inactive_file_bytes;
    uint64_t win_commit_limit_bytes;
    uint64_t win_commit_avail_bytes;
    int32_t  darwin_pressure_level;
    double   psi_some_avg10;
    double   psi_full_avg10;
    uint8_t  psi_available;
} zwaan_policy_host_mem_c_t;

typedef struct zwaan_policy_op_offload_input_c {
    int32_t  n_tokens;
    int32_t  n_moe_layers;
    int32_t  n_experts;
    int32_t  n_experts_used;
    uint64_t cpu_exp_bytes;
    uint64_t max_single_exp_tensor_bytes;
    uint64_t measured_ws_delta_bytes;
    double   exp_bytes_per_param;
    uint64_t free_vram_bytes;
    uint64_t vram_reserve_bytes;
    double   pcie_h2d_bps;
    double   ddr_bw_bps;
    double   cpu_moe_gflops;
    double   gpu_moe_gflops;
    double   pcie_h2d_rel_iqr;
    double   cpu_moe_gflops_rel_iqr;
    double   gpu_moe_gflops_rel_iqr;
    uint8_t  repack_active;
    uint8_t  currently_enabled;
    double   observed_cpu_ms_per_tok;
    double   observed_gpu_ms_per_tok;
} zwaan_policy_op_offload_input_c_t;

typedef struct zwaan_policy_op_offload_decision_c {
    uint8_t      enable_offload;
    const char * reason;
    double       active_expert_frac;
    double       est_cpu_ms;
    double       est_gpu_offload_ms;
    double       uncertainty_margin;
} zwaan_policy_op_offload_decision_c_t;

typedef struct zwaan_policy_glm_bipolar_input_c {
    uint8_t  requested;
    uint8_t  has_kv;
    uint8_t  paged_kv;
    uint8_t  is_z10f_hybrid;
    uint8_t  is_uma;
    uint8_t  on_gpu;
    uint8_t  kv_offload;
    uint8_t  allow_host_slab_fallback;
    uint8_t  expert_cache_enabled;
    uint8_t  moe_enabled;
    uint64_t ec_group_count;
    uint32_t base_kv_blocks;
    uint32_t kv_reserved_min_chunks;
    uint64_t kv_block_bytes;
    uint32_t ec_total_experts;
    uint32_t ec_max_slots_cap;
    uint64_t ec_slot_bytes;
    uint64_t align_lcm;
    uint64_t rough_tail_bytes;
    uint64_t rough_scale_bytes;
    uint64_t max_slab_bytes;
    uint64_t avail_free_vram_bytes;
    uint64_t reserved_vram_bytes;
    double   alloc_overhead_frac;
} zwaan_policy_glm_bipolar_input_c_t;

typedef struct zwaan_policy_glm_bipolar_plan_c {
    uint8_t      admitted;
    uint64_t     shared_bytes;
    uint32_t     max_kv_blocks;
    uint32_t     max_ec_slots;
    uint32_t     init_ec_slots;
    uint32_t     kv_reserved_min_blocks;
    const char * reason;
} zwaan_policy_glm_bipolar_plan_c_t;

typedef struct zwaan_policy_p3_admission_input_c {
    uint64_t                free_vram_bytes;
    uint64_t                total_vram_bytes;
    uint64_t                buft_alignment;
    uint64_t                configured_vram_margin;
    uint8_t                 vram_margin_explicit;
    uint64_t                persistent_kv_bytes;
    uint64_t                p3_slot_bytes;
    uint8_t                 slot0_already_backed;
    uint8_t                 slot1_already_backed;
    uint64_t                compute_workspace_p3_bytes;
    uint64_t                compute_workspace_batch_bytes;
    uint8_t                 has_async_dma;
    int32_t                 explicit_p3_buffers;
    int32_t                 n_moe_layers;
    uint32_t                n_tokens;
    uint32_t                n_ubatch;
    zwaan_policy_host_mem_c_t host_mem;
    uint64_t                explicit_ram_reserve_bytes;
    uint64_t                moe_host_total_bytes;
    uint8_t                 moe_is_file_mapped;
    double                  moe_residency_frac;
    uint64_t                ple_active_bytes;
    uint64_t                hidden_state_staging_bytes;
    uint64_t                pinned_dma_bytes;
    uint64_t                temp_unrepack_bytes;
    uint64_t                batch_major_ram_delta_bytes;
} zwaan_policy_p3_admission_input_c_t;

typedef struct zwaan_policy_p3_admission_decision_c {
    int32_t      plan;
    int32_t      admitted_buffers;
    uint8_t      fallback_budget_valid;
    uint64_t     vram_required_bytes;
    uint64_t     vram_floor_bytes;
    uint64_t     ram_required_bytes;
    uint64_t     ram_effective_avail;
    uint64_t     ram_os_reserve;
    const char * reason;
} zwaan_policy_p3_admission_decision_c_t;

typedef struct zwaan_policy_resource_budget_c {
    uint8_t  is_unified_memory;
    uint8_t  kv_on_gpu;
    uint8_t  recurrent_on_gpu;
    double   file_residency_frac;
    uint64_t resident_model_weights_bytes;
    uint64_t file_backed_tensor_bytes;
    uint64_t gpu_weights_bytes;
    uint64_t kv_cache_bytes;
    uint64_t recurrent_state_bytes;
    uint64_t compute_workspace_bytes;
    uint64_t transient_p3_arena_bytes;
    uint64_t dma_staging_bytes;
    uint64_t pinned_host_bytes;
    uint64_t allocation_overhead_bytes;
    uint64_t os_user_reserve_bytes;
} zwaan_policy_resource_budget_c_t;

typedef struct zwaan_policy_budget_validation_c {
    uint8_t      admitted;
    uint64_t     vram_required_bytes;
    uint64_t     vram_available_bytes;
    uint64_t     ram_required_bytes;
    uint64_t     ram_available_bytes;
    const char * reason;
} zwaan_policy_budget_validation_c_t;

typedef struct zwaan_policy_ple_footprint_c {
    int32_t      policy;
    uint64_t     os_reserve_bytes;
    uint64_t     spare_ram_bytes;
    uint64_t     cache_budget_bytes;
    const char * reason;
    uint64_t     ple_table_bytes;
    uint64_t     non_ple_ram_bytes;
    uint64_t     moe_expert_ram_bytes;
    uint64_t     ram_required_resident_bytes;
    uint64_t     ram_required_storage_bytes;
    uint64_t     effective_ram_required_bytes;
} zwaan_policy_ple_footprint_c_t;

/* Returns initialized default struct (policy_source = RUST_CANONICAL, cpu_tp_poll = -1). */
ZWAAN_INTERNAL_POLICY_API zwaan_internal_policy_v1_t zwaan_internal_policy_defaults(void);

/* Push a validated policy frame onto the calling thread's Rust stack (cap 16). Returns 0 on OK, <0 on error. */
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_policy_push_thread(const zwaan_internal_policy_v1_t * policy);

/* Pop the top policy frame from the calling thread's Rust stack. Returns 0 on OK, -1 on underflow. */
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_policy_pop_thread(void);

/* Fill out_policy with the thread-top Rust policy if present, else canonical Rust env policy. */
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_policy_resolve_effective(zwaan_internal_policy_v1_t * out_policy);

/* Monotonic policy revision (high 32b global invalidation epoch, low 32b calling-thread stack rev). */
ZWAAN_INTERNAL_POLICY_API uint64_t zwaan_internal_policy_revision(void);

/* Depth of scoped policy frames currently pushed on the calling thread. */
ZWAAN_INTERNAL_POLICY_API uint32_t zwaan_internal_policy_thread_depth(void);

/* Bump process-wide invalidation epoch so context-scoped policy snapshots refresh on next access. */
ZWAAN_INTERNAL_POLICY_API uint64_t zwaan_internal_policy_invalidate_cache(void);

/* Canonical Rust policy evaluators exported strictly from libzwaan_native_core. */
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_estimate_op_offload(
    const zwaan_policy_op_offload_input_c_t * input,
    zwaan_policy_op_offload_decision_c_t * out);
ZWAAN_INTERNAL_POLICY_API uint64_t zwaan_internal_compute_ddr_ws_bytes(
    uint64_t l3_bytes,
    uint64_t avail_ram_bytes);
ZWAAN_INTERNAL_POLICY_API uint64_t zwaan_internal_estimate_glm_sched_ws(
    int64_t n_embd,
    int64_t n_head,
    int64_t n_vocab,
    int64_t head_dim_k,
    int64_t head_dim_v,
    int64_t n_ff,
    int32_t n_ubatch,
    int32_t est_max_kv,
    int32_t n_seq_max,
    uint8_t use_flash_attn);
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_plan_glm_bipolar(
    const zwaan_policy_glm_bipolar_input_c_t * input,
    zwaan_policy_glm_bipolar_plan_c_t * out);
ZWAAN_INTERNAL_POLICY_API uint64_t zwaan_internal_dynamic_vram_floor(
    uint64_t free_vram,
    uint64_t total_vram,
    uint64_t buft_alignment,
    uint64_t n_allocs,
    uint64_t configured_margin,
    uint8_t  margin_explicit);
ZWAAN_INTERNAL_POLICY_API uint64_t zwaan_internal_plan_separated_vram_budget(
    uint64_t free_vram,
    uint64_t total_vram,
    uint64_t shared_expert_bytes,
    uint64_t full_kv_bytes,
    uint64_t buft_alignment,
    uint64_t configured_margin,
    uint8_t  margin_explicit);
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_evaluate_p3_admission(
    const zwaan_policy_p3_admission_input_c_t * input,
    zwaan_policy_p3_admission_decision_c_t * out);
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_validate_resource_budget(
    const zwaan_policy_resource_budget_c_t * budget,
    uint64_t free_vram,
    uint64_t total_vram,
    const zwaan_policy_host_mem_c_t * host,
    zwaan_policy_budget_validation_c_t * out);
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_compute_ple_memory_footprint(
    const zwaan_policy_host_mem_c_t * host,
    uint64_t ple_table_bytes,
    uint64_t non_ple_ram_bytes,
    uint64_t moe_expert_ram_bytes,
    uint64_t explicit_cache_budget_bytes,
    zwaan_policy_ple_footprint_c_t * out);

typedef struct zwaan_internal_argetrc_profile zwaan_internal_argetrc_profile_t;

typedef struct zwaan_internal_argetrc_pair {
    uint16_t layer;
    uint16_t expert;
} zwaan_internal_argetrc_pair_t;

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_argetrc_load_profile(
    const uint8_t * path,
    size_t          path_len,
    uint32_t        expected_layers,
    uint32_t        expected_experts,
    const uint8_t * expected_fp,
    size_t          expected_fp_len,
    zwaan_internal_argetrc_profile_t ** out_handle,
    char *          err_buf,
    size_t          err_cap);
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_argetrc_profile_meta(
    const zwaan_internal_argetrc_profile_t * h,
    uint32_t *        out_n_layers,
    uint32_t *        out_n_experts,
    uint32_t *        out_max_k,
    uint64_t *        out_decode_records,
    const uint8_t **  out_fp,
    size_t *          out_fp_len);
ZWAAN_INTERNAL_POLICY_API const uint64_t * zwaan_internal_argetrc_profile_counts(
    const zwaan_internal_argetrc_profile_t * h,
    size_t * out_len);
ZWAAN_INTERNAL_POLICY_API const zwaan_internal_argetrc_pair_t * zwaan_internal_argetrc_profile_ranked(
    const zwaan_internal_argetrc_profile_t * h,
    size_t * out_len);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_argetrc_profile_free(
    zwaan_internal_argetrc_profile_t * h);

#define ZWAAN_DDR_CURVE_ABI_VERSION 1u
#define ZWAAN_DDR_CURVE_MAX_POINTS  32u

typedef struct zwaan_policy_ddr_point_c {
    int32_t threads;
    double  bw_gbs;
} zwaan_policy_ddr_point_c_t;

typedef struct zwaan_policy_ddr_curve_c {
    uint32_t                   struct_size;
    uint32_t                   abi_version;
    int32_t                    phys_cores;
    int32_t                    logical_cores;
    uint64_t                   l3_bytes;
    uint64_t                   working_set_bytes;
    double                     peak_bw_gbs;
    int32_t                    optimal_threads;
    uint32_t                   n_points;
    zwaan_policy_ddr_point_c_t points[ZWAAN_DDR_CURVE_MAX_POINTS];
} zwaan_policy_ddr_curve_c_t;

/* Process-wide canonical Rust DDR bandwidth curve cache (O3). Strictly internal to libzwaan_native_core. */
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_ddr_curve_store(const zwaan_policy_ddr_curve_c_t * curve);
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_ddr_curve_load(zwaan_policy_ddr_curve_c_t * out);
ZWAAN_INTERNAL_POLICY_API void    zwaan_internal_ddr_curve_clear(void);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(zwaan_internal_policy_v1_t) == 864, "zwaan_internal_policy_v1_t size drift");
static_assert(offsetof(zwaan_internal_policy_v1_t, ple_cache_bytes) == 16, "offset drift: ple_cache_bytes");
static_assert(offsetof(zwaan_internal_policy_v1_t, cpu_tp_poll) == 40, "offset drift: cpu_tp_poll");
static_assert(offsetof(zwaan_internal_policy_v1_t, glm_has_rust_budget_plan) == 56, "offset drift: glm_has_rust_budget_plan");
static_assert(offsetof(zwaan_internal_policy_v1_t, backend_dir) == 80, "offset drift: backend_dir");
static_assert(offsetof(zwaan_internal_policy_v1_t, device_backend) == 592, "offset drift: device_backend");
static_assert(offsetof(zwaan_internal_policy_v1_t, sched_op_offload) == 848, "offset drift: sched_op_offload");
static_assert(sizeof(zwaan_policy_ddr_point_c_t) == 16, "zwaan_policy_ddr_point_c_t size drift");
static_assert(sizeof(zwaan_policy_ddr_curve_c_t) == 560, "zwaan_policy_ddr_curve_c_t size drift");

inline zwaan_internal_policy_v1_t zwaan_effective_policy() {
    zwaan_internal_policy_v1_t p = zwaan_internal_policy_defaults();
    (void) zwaan_internal_policy_resolve_effective(&p);
    return p;
}

struct ZwaanPolicySnapshot {
    uint64_t                   revision = 0;
    bool                       valid    = false;
    zwaan_internal_policy_v1_t policy{};

    void refresh() {
        revision = zwaan_internal_policy_revision();
        policy   = zwaan_effective_policy();
        valid    = true;
    }

    const zwaan_internal_policy_v1_t & get() {
        const uint64_t cur = zwaan_internal_policy_revision();
        if (!valid || cur != revision) {
            revision = cur;
            policy   = zwaan_effective_policy();
            valid    = true;
        }
        return policy;
    }
};
#endif
