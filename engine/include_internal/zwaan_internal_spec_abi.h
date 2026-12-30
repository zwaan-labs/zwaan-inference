#pragma once
/*
 * STRICTLY INTERNAL speculative policy, n-gram lookup, and DFlash2 header
 * validation bridge between `libzwaan_native_core` and `libzwaan_native_ext`.
 *
 * NEVER place this header in `include/` and NEVER export its symbols from
 * `libzwaan_native_engine.so` (47 public symbols) or `libzwaan_native_ext.so`
 * (57 public symbols).
 */

#include "zwaan_internal_policy_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct zwaan_internal_spec_controller zwaan_internal_spec_controller_t;
typedef struct zwaan_internal_dflash2_inspect zwaan_internal_dflash2_inspect_t;

typedef struct zwaan_internal_spec_ctrl_cfg {
    uint32_t mode;
    uint32_t forced_method;
    uint32_t disabled_mask;
    int32_t  max_draft_tokens;
    int32_t  hysteresis_pct;
    int32_t  regression_pct;
    int32_t  compose_gain_pct;
    uint32_t window_tokens;
    uint32_t window_confirm;
    uint32_t explore_interval;
    uint32_t fallback_cooldown;
    uint32_t warmup_steps;
    double   ema_alpha;
    uint8_t  allow_composition;
} zwaan_internal_spec_ctrl_cfg_t;

typedef struct zwaan_internal_spec_decision {
    uint8_t method;
    uint8_t compose_ngram_first;
    int32_t k;
} zwaan_internal_spec_decision_t;

typedef struct zwaan_internal_spec_cost {
    uint64_t draft_us;
    uint64_t verify_us;
    uint64_t rollback_us;
    uint64_t xfer_us;
    uint64_t sched_us;
} zwaan_internal_spec_cost_t;

typedef struct zwaan_internal_dflash2_tensor_ref {
    const uint8_t * name;
    size_t          name_len;
    int64_t         ne[4];
    uint64_t        nbytes;
} zwaan_internal_dflash2_tensor_ref_t;

typedef struct zwaan_internal_dflash2_info {
    int32_t  n_embd;
    int32_t  n_vocab;
    int32_t  n_draft_vocab;
    int32_t  n_layers;
    int32_t  n_head;
    int32_t  n_head_kv;
    int32_t  head_dim;
    int32_t  n_ff;
    int32_t  block_size;
    int32_t  conv_kernel_size;
    int32_t  conv_group_size;
    int32_t  selector_rank;
    int32_t  selector_top_k;
    int32_t  mask_token_id;
    uint8_t  causal;
    uint8_t  softcap_post;
    uint8_t  has_own_tok_embd;
    uint8_t  has_own_output;
    uint8_t  has_d2t;
    int32_t  sliding_window;
    int32_t  rope_sections[4];
    float    rms_eps;
    float    rope_freq_base;
    float    embd_scale;
    float    attn_scale;
    float    logit_scale;
    float    logit_softcap;
    int32_t  hidden_act;
    uint64_t weight_bytes;
    uint64_t kv_bytes;
    uint64_t scratch_bytes;
} zwaan_internal_dflash2_info_t;

ZWAAN_INTERNAL_POLICY_API uint8_t zwaan_internal_spec_check_draft_budget_admission(
    uint8_t                           device_affinity,
    uint64_t                          estimated_weight_bytes,
    uint64_t                          estimated_kv_bytes,
    uint64_t                          estimated_scratch_bytes,
    uint64_t                          max_extra_vram_bytes,
    uint64_t                          max_extra_ram_bytes,
    const zwaan_policy_host_mem_c_t * host,
    uint64_t                          free_vram_bytes,
    uint64_t                          total_vram_bytes,
    char *                            err_buf,
    size_t                            err_cap);

ZWAAN_INTERNAL_POLICY_API zwaan_internal_spec_controller_t * zwaan_internal_spec_ctrl_new(
    const zwaan_internal_spec_ctrl_cfg_t * cfg);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_ctrl_free(
    zwaan_internal_spec_controller_t * c);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_ctrl_set_admitted(
    zwaan_internal_spec_controller_t * c, const uint8_t * methods, size_t len);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_ctrl_set_enabled(
    zwaan_internal_spec_controller_t * c, uint8_t id, uint8_t enabled);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_ctrl_disable_on_error(
    zwaan_internal_spec_controller_t * c, uint8_t id);
ZWAAN_INTERNAL_POLICY_API uint8_t zwaan_internal_spec_ctrl_is_allowed(
    const zwaan_internal_spec_controller_t * c, uint8_t m);
ZWAAN_INTERNAL_POLICY_API zwaan_internal_spec_decision_t zwaan_internal_spec_ctrl_choose(
    zwaan_internal_spec_controller_t * c, int32_t remaining_tokens, int32_t max_k_cap);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_ctrl_on_native_step(
    zwaan_internal_spec_controller_t * c, uint64_t emitted_tokens, uint64_t wall_us);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_ctrl_on_spec_step(
    zwaan_internal_spec_controller_t * c,
    uint8_t method, int32_t k, uint64_t accepted_tokens, uint64_t proposed_tokens,
    const zwaan_internal_spec_cost_t * cost, uint8_t from_composition);
ZWAAN_INTERNAL_POLICY_API double zwaan_internal_spec_ctrl_bucket_ema(
    const zwaan_internal_spec_controller_t * c, uint8_t method, int32_t k);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_ctrl_reset_runtime(
    zwaan_internal_spec_controller_t * c);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_ctrl_stats(
    const zwaan_internal_spec_controller_t * c,
    double * out_native_tps, uint64_t * out_switches, uint64_t * out_fallbacks,
    uint8_t * out_cooldown, uint8_t * out_comp_active,
    uint8_t * out_active_method, int32_t * out_active_k);

ZWAAN_INTERNAL_POLICY_API uint8_t zwaan_internal_spec_validate_ngram_params(
    int32_t n_gram_min, int32_t n_gram_max, int32_t max_draft_tokens,
    char * err_buf, size_t err_cap);
ZWAAN_INTERNAL_POLICY_API size_t zwaan_internal_spec_ngram_draft_tokens(
    const int32_t * history, size_t history_len, uint8_t enabled,
    int32_t n_gram_min, int32_t n_gram_max, int32_t max_draft_tokens,
    size_t max_lookup_window, int32_t * out_draft, size_t out_draft_cap);

ZWAAN_INTERNAL_POLICY_API size_t zwaan_internal_spec_dflash2_dp_path_walk(
    int32_t block_size, int32_t top_k,
    const float * cand_ids_f32, const float * pair_scores,
    int32_t * out_path, size_t out_cap);
ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_spec_inspect_dflash2_header(
    const void * kv_store,
    const zwaan_internal_dflash2_tensor_ref_t * tensors, size_t n_tensors,
    zwaan_internal_dflash2_info_t * out_info,
    zwaan_internal_dflash2_inspect_t ** out_handle,
    char * err_buf, size_t err_cap);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_dflash2_inspect_vectors(
    const zwaan_internal_dflash2_inspect_t * h,
    const int32_t ** out_target_layers, size_t * out_target_layers_len,
    const uint8_t ** out_is_swa_layer, size_t * out_is_swa_len);
ZWAAN_INTERNAL_POLICY_API void zwaan_internal_spec_dflash2_inspect_free(
    zwaan_internal_dflash2_inspect_t * h);

#ifdef __cplusplus
} /* extern "C" */
#endif
