// Thin forwarding bridge to the statically linked Rust `zwaan-engine-core` policy ABI (R2b).
//
// Zero process-env reads, zero C++ policy stack, and zero transitional fallback logic remain in C++.
// Symbols are exported strictly from `libzwaan_native_core`.

#include "zwaan_internal_policy_abi.h"

extern "C" {
uint32_t zwaan_ec_abi_version(void);
zwaan_internal_policy_v1_t zwaan_ec_policy_defaults(void);
int32_t zwaan_ec_policy_push_thread(const zwaan_internal_policy_v1_t * policy);
int32_t zwaan_ec_policy_pop_thread(void);
int32_t zwaan_ec_policy_resolve_effective(zwaan_internal_policy_v1_t * out_policy);
int32_t zwaan_ec_policy_estimate_op_offload(
    const zwaan_policy_op_offload_input_c_t * input,
    zwaan_policy_op_offload_decision_c_t * out);
uint64_t zwaan_ec_policy_compute_ddr_ws_bytes(uint64_t l3_bytes, uint64_t avail_ram_bytes);
uint64_t zwaan_ec_policy_estimate_glm_sched_ws(
    int64_t n_embd, int64_t n_head, int64_t n_vocab,
    int64_t head_dim_k, int64_t head_dim_v, int64_t n_ff,
    int32_t n_ubatch, int32_t est_max_kv, int32_t n_seq_max,
    uint8_t use_flash_attn);
int32_t zwaan_ec_policy_plan_glm_bipolar(
    const zwaan_policy_glm_bipolar_input_c_t * input,
    zwaan_policy_glm_bipolar_plan_c_t * out);
uint64_t zwaan_ec_policy_dynamic_vram_floor(
    uint64_t free_vram, uint64_t total_vram, uint64_t buft_alignment,
    uint64_t n_allocs, uint64_t configured_margin, uint8_t margin_explicit);
uint64_t zwaan_ec_policy_plan_separated_vram_budget(
    uint64_t free_vram, uint64_t total_vram, uint64_t shared_expert_bytes,
    uint64_t full_kv_bytes, uint64_t buft_alignment, uint64_t configured_margin,
    uint8_t margin_explicit);
int32_t zwaan_ec_policy_evaluate_p3_admission(
    const zwaan_policy_p3_admission_input_c_t * input,
    zwaan_policy_p3_admission_decision_c_t * out);
int32_t zwaan_ec_policy_validate_resource_budget(
    const zwaan_policy_resource_budget_c_t * budget,
    uint64_t free_vram, uint64_t total_vram,
    const zwaan_policy_host_mem_c_t * host,
    zwaan_policy_budget_validation_c_t * out);
int32_t zwaan_ec_policy_compute_ple_footprint(
    const zwaan_policy_host_mem_c_t * host,
    uint64_t ple_table_bytes, uint64_t non_ple_ram_bytes,
    uint64_t moe_expert_ram_bytes, uint64_t explicit_cache_budget_bytes,
    zwaan_policy_ple_footprint_c_t * out);
}

extern "C" {

zwaan_internal_policy_v1_t zwaan_internal_policy_defaults(void) {
    (void) zwaan_ec_abi_version();
    return zwaan_ec_policy_defaults();
}

int32_t zwaan_internal_policy_push_thread(const zwaan_internal_policy_v1_t * policy) {
    return zwaan_ec_policy_push_thread(policy);
}

int32_t zwaan_internal_policy_pop_thread(void) {
    return zwaan_ec_policy_pop_thread();
}

int32_t zwaan_internal_policy_resolve_effective(zwaan_internal_policy_v1_t * out_policy) {
    return zwaan_ec_policy_resolve_effective(out_policy);
}

int32_t zwaan_internal_estimate_op_offload(
        const zwaan_policy_op_offload_input_c_t * input,
        zwaan_policy_op_offload_decision_c_t * out) {
    return zwaan_ec_policy_estimate_op_offload(input, out);
}

uint64_t zwaan_internal_compute_ddr_ws_bytes(uint64_t l3_bytes, uint64_t avail_ram_bytes) {
    return zwaan_ec_policy_compute_ddr_ws_bytes(l3_bytes, avail_ram_bytes);
}

uint64_t zwaan_internal_estimate_glm_sched_ws(
        int64_t n_embd, int64_t n_head, int64_t n_vocab,
        int64_t head_dim_k, int64_t head_dim_v, int64_t n_ff,
        int32_t n_ubatch, int32_t est_max_kv, int32_t n_seq_max,
        uint8_t use_flash_attn) {
    return zwaan_ec_policy_estimate_glm_sched_ws(
        n_embd, n_head, n_vocab, head_dim_k, head_dim_v, n_ff,
        n_ubatch, est_max_kv, n_seq_max, use_flash_attn);
}

int32_t zwaan_internal_plan_glm_bipolar(
        const zwaan_policy_glm_bipolar_input_c_t * input,
        zwaan_policy_glm_bipolar_plan_c_t * out) {
    return zwaan_ec_policy_plan_glm_bipolar(input, out);
}

uint64_t zwaan_internal_dynamic_vram_floor(
        uint64_t free_vram, uint64_t total_vram, uint64_t buft_alignment,
        uint64_t n_allocs, uint64_t configured_margin, uint8_t margin_explicit) {
    return zwaan_ec_policy_dynamic_vram_floor(
        free_vram, total_vram, buft_alignment, n_allocs, configured_margin, margin_explicit);
}

uint64_t zwaan_internal_plan_separated_vram_budget(
        uint64_t free_vram, uint64_t total_vram, uint64_t shared_expert_bytes,
        uint64_t full_kv_bytes, uint64_t buft_alignment, uint64_t configured_margin,
        uint8_t margin_explicit) {
    return zwaan_ec_policy_plan_separated_vram_budget(
        free_vram, total_vram, shared_expert_bytes, full_kv_bytes,
        buft_alignment, configured_margin, margin_explicit);
}

int32_t zwaan_internal_evaluate_p3_admission(
        const zwaan_policy_p3_admission_input_c_t * input,
        zwaan_policy_p3_admission_decision_c_t * out) {
    return zwaan_ec_policy_evaluate_p3_admission(input, out);
}

int32_t zwaan_internal_validate_resource_budget(
        const zwaan_policy_resource_budget_c_t * budget,
        uint64_t free_vram, uint64_t total_vram,
        const zwaan_policy_host_mem_c_t * host,
        zwaan_policy_budget_validation_c_t * out) {
    return zwaan_ec_policy_validate_resource_budget(budget, free_vram, total_vram, host, out);
}

int32_t zwaan_internal_compute_ple_memory_footprint(
        const zwaan_policy_host_mem_c_t * host,
        uint64_t ple_table_bytes, uint64_t non_ple_ram_bytes,
        uint64_t moe_expert_ram_bytes, uint64_t explicit_cache_budget_bytes,
        zwaan_policy_ple_footprint_c_t * out) {
    return zwaan_ec_policy_compute_ple_footprint(
        host, ple_table_bytes, non_ple_ram_bytes, moe_expert_ram_bytes,
        explicit_cache_budget_bytes, out);
}

} // extern "C"
