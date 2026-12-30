// Thin forwarding bridge to statically linked Rust `zwaan-engine-core::spec_policy` (R4c).
// Compiled strictly into `libzwaan_native_core`.

#include "zwaan_internal_spec_abi.h"

extern "C" {
uint8_t zwaan_ec_spec_check_draft_budget_admission(
    uint8_t device_affinity, uint64_t estimated_weight_bytes, uint64_t estimated_kv_bytes,
    uint64_t estimated_scratch_bytes, uint64_t max_extra_vram_bytes, uint64_t max_extra_ram_bytes,
    const zwaan_policy_host_mem_c_t * host, uint64_t free_vram_bytes, uint64_t total_vram_bytes,
    char * err_buf, size_t err_cap);
zwaan_internal_spec_controller_t * zwaan_ec_spec_ctrl_new(
    const zwaan_internal_spec_ctrl_cfg_t * cfg);
void zwaan_ec_spec_ctrl_free(zwaan_internal_spec_controller_t * c);
void zwaan_ec_spec_ctrl_set_admitted(
    zwaan_internal_spec_controller_t * c, const uint8_t * methods, size_t len);
void zwaan_ec_spec_ctrl_set_enabled(
    zwaan_internal_spec_controller_t * c, uint8_t id, uint8_t enabled);
void zwaan_ec_spec_ctrl_disable_on_error(zwaan_internal_spec_controller_t * c, uint8_t id);
uint8_t zwaan_ec_spec_ctrl_is_allowed(const zwaan_internal_spec_controller_t * c, uint8_t m);
zwaan_internal_spec_decision_t zwaan_ec_spec_ctrl_choose(
    zwaan_internal_spec_controller_t * c, int32_t remaining_tokens, int32_t max_k_cap);
void zwaan_ec_spec_ctrl_on_native_step(
    zwaan_internal_spec_controller_t * c, uint64_t emitted_tokens, uint64_t wall_us);
void zwaan_ec_spec_ctrl_on_spec_step(
    zwaan_internal_spec_controller_t * c, uint8_t method, int32_t k,
    uint64_t accepted_tokens, uint64_t proposed_tokens,
    const zwaan_internal_spec_cost_t * cost, uint8_t from_composition);
double zwaan_ec_spec_ctrl_bucket_ema(
    const zwaan_internal_spec_controller_t * c, uint8_t method, int32_t k);
void zwaan_ec_spec_ctrl_reset_runtime(zwaan_internal_spec_controller_t * c);
void zwaan_ec_spec_ctrl_stats(
    const zwaan_internal_spec_controller_t * c, double * out_native_tps, uint64_t * out_switches,
    uint64_t * out_fallbacks, uint8_t * out_cooldown, uint8_t * out_comp_active,
    uint8_t * out_active_method, int32_t * out_active_k);
uint8_t zwaan_ec_spec_validate_ngram_params(
    int32_t n_gram_min, int32_t n_gram_max, int32_t max_draft_tokens, char * err_buf, size_t err_cap);
size_t zwaan_ec_spec_ngram_draft_tokens(
    const int32_t * history, size_t history_len, uint8_t enabled,
    int32_t n_gram_min, int32_t n_gram_max, int32_t max_draft_tokens,
    size_t max_lookup_window, int32_t * out_draft, size_t out_draft_cap);
size_t zwaan_ec_spec_dflash2_dp_path_walk(
    int32_t block_size, int32_t top_k, const float * cand_ids_f32, const float * pair_scores,
    int32_t * out_path, size_t out_cap);
int32_t zwaan_ec_spec_inspect_dflash2_header(
    const void * kv_store, const zwaan_internal_dflash2_tensor_ref_t * tensors, size_t n_tensors,
    zwaan_internal_dflash2_info_t * out_info, zwaan_internal_dflash2_inspect_t ** out_handle,
    char * err_buf, size_t err_cap);
void zwaan_ec_spec_dflash2_inspect_vectors(
    const zwaan_internal_dflash2_inspect_t * h,
    const int32_t ** out_target_layers, size_t * out_target_layers_len,
    const uint8_t ** out_is_swa_layer, size_t * out_is_swa_len);
void zwaan_ec_spec_dflash2_inspect_free(zwaan_internal_dflash2_inspect_t * h);
}

extern "C" {

uint8_t zwaan_internal_spec_check_draft_budget_admission(
        uint8_t device_affinity, uint64_t estimated_weight_bytes, uint64_t estimated_kv_bytes,
        uint64_t estimated_scratch_bytes, uint64_t max_extra_vram_bytes, uint64_t max_extra_ram_bytes,
        const zwaan_policy_host_mem_c_t * host, uint64_t free_vram_bytes, uint64_t total_vram_bytes,
        char * err_buf, size_t err_cap) {
    return zwaan_ec_spec_check_draft_budget_admission(
        device_affinity, estimated_weight_bytes, estimated_kv_bytes, estimated_scratch_bytes,
        max_extra_vram_bytes, max_extra_ram_bytes, host, free_vram_bytes, total_vram_bytes,
        err_buf, err_cap);
}

zwaan_internal_spec_controller_t * zwaan_internal_spec_ctrl_new(
        const zwaan_internal_spec_ctrl_cfg_t * cfg) {
    return zwaan_ec_spec_ctrl_new(cfg);
}

void zwaan_internal_spec_ctrl_free(zwaan_internal_spec_controller_t * c) {
    zwaan_ec_spec_ctrl_free(c);
}

void zwaan_internal_spec_ctrl_set_admitted(
        zwaan_internal_spec_controller_t * c, const uint8_t * methods, size_t len) {
    zwaan_ec_spec_ctrl_set_admitted(c, methods, len);
}

void zwaan_internal_spec_ctrl_set_enabled(
        zwaan_internal_spec_controller_t * c, uint8_t id, uint8_t enabled) {
    zwaan_ec_spec_ctrl_set_enabled(c, id, enabled);
}

void zwaan_internal_spec_ctrl_disable_on_error(zwaan_internal_spec_controller_t * c, uint8_t id) {
    zwaan_ec_spec_ctrl_disable_on_error(c, id);
}

uint8_t zwaan_internal_spec_ctrl_is_allowed(const zwaan_internal_spec_controller_t * c, uint8_t m) {
    return zwaan_ec_spec_ctrl_is_allowed(c, m);
}

zwaan_internal_spec_decision_t zwaan_internal_spec_ctrl_choose(
        zwaan_internal_spec_controller_t * c, int32_t remaining_tokens, int32_t max_k_cap) {
    return zwaan_ec_spec_ctrl_choose(c, remaining_tokens, max_k_cap);
}

void zwaan_internal_spec_ctrl_on_native_step(
        zwaan_internal_spec_controller_t * c, uint64_t emitted_tokens, uint64_t wall_us) {
    zwaan_ec_spec_ctrl_on_native_step(c, emitted_tokens, wall_us);
}

void zwaan_internal_spec_ctrl_on_spec_step(
        zwaan_internal_spec_controller_t * c, uint8_t method, int32_t k,
        uint64_t accepted_tokens, uint64_t proposed_tokens,
        const zwaan_internal_spec_cost_t * cost, uint8_t from_composition) {
    zwaan_ec_spec_ctrl_on_spec_step(
        c, method, k, accepted_tokens, proposed_tokens, cost, from_composition);
}

double zwaan_internal_spec_ctrl_bucket_ema(
        const zwaan_internal_spec_controller_t * c, uint8_t method, int32_t k) {
    return zwaan_ec_spec_ctrl_bucket_ema(c, method, k);
}

void zwaan_internal_spec_ctrl_reset_runtime(zwaan_internal_spec_controller_t * c) {
    zwaan_ec_spec_ctrl_reset_runtime(c);
}

void zwaan_internal_spec_ctrl_stats(
        const zwaan_internal_spec_controller_t * c, double * out_native_tps, uint64_t * out_switches,
        uint64_t * out_fallbacks, uint8_t * out_cooldown, uint8_t * out_comp_active,
        uint8_t * out_active_method, int32_t * out_active_k) {
    zwaan_ec_spec_ctrl_stats(
        c, out_native_tps, out_switches, out_fallbacks, out_cooldown,
        out_comp_active, out_active_method, out_active_k);
}

uint8_t zwaan_internal_spec_validate_ngram_params(
        int32_t n_gram_min, int32_t n_gram_max, int32_t max_draft_tokens,
        char * err_buf, size_t err_cap) {
    return zwaan_ec_spec_validate_ngram_params(
        n_gram_min, n_gram_max, max_draft_tokens, err_buf, err_cap);
}

size_t zwaan_internal_spec_ngram_draft_tokens(
        const int32_t * history, size_t history_len, uint8_t enabled,
        int32_t n_gram_min, int32_t n_gram_max, int32_t max_draft_tokens,
        size_t max_lookup_window, int32_t * out_draft, size_t out_draft_cap) {
    return zwaan_ec_spec_ngram_draft_tokens(
        history, history_len, enabled, n_gram_min, n_gram_max, max_draft_tokens,
        max_lookup_window, out_draft, out_draft_cap);
}

size_t zwaan_internal_spec_dflash2_dp_path_walk(
        int32_t block_size, int32_t top_k, const float * cand_ids_f32, const float * pair_scores,
        int32_t * out_path, size_t out_cap) {
    return zwaan_ec_spec_dflash2_dp_path_walk(
        block_size, top_k, cand_ids_f32, pair_scores, out_path, out_cap);
}

int32_t zwaan_internal_spec_inspect_dflash2_header(
        const void * kv_store, const zwaan_internal_dflash2_tensor_ref_t * tensors, size_t n_tensors,
        zwaan_internal_dflash2_info_t * out_info, zwaan_internal_dflash2_inspect_t ** out_handle,
        char * err_buf, size_t err_cap) {
    return zwaan_ec_spec_inspect_dflash2_header(
        kv_store, tensors, n_tensors, out_info, out_handle, err_buf, err_cap);
}

void zwaan_internal_spec_dflash2_inspect_vectors(
        const zwaan_internal_dflash2_inspect_t * h,
        const int32_t ** out_target_layers, size_t * out_target_layers_len,
        const uint8_t ** out_is_swa_layer, size_t * out_is_swa_len) {
    zwaan_ec_spec_dflash2_inspect_vectors(
        h, out_target_layers, out_target_layers_len, out_is_swa_layer, out_is_swa_len);
}

void zwaan_internal_spec_dflash2_inspect_free(zwaan_internal_dflash2_inspect_t * h) {
    zwaan_ec_spec_dflash2_inspect_free(h);
}

} // extern "C"
