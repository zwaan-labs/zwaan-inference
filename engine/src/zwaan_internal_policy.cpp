// Thin forwarding bridge to the statically linked Rust `zwaan-engine-core` policy ABI (R2b).
//
// Zero process-env reads, zero C++ policy stack, and zero transitional fallback logic remain in C++.
// Symbols are exported strictly from `libzwaan_native_core`.

#include "zwaan_internal_policy_abi.h"
#include "zwaan_internal_sampling_abi.h"
#include "zwaan_internal_tokenizer_abi.h"

extern "C" {
uint32_t zwaan_ec_abi_version(void);
zwaan_internal_policy_v1_t zwaan_ec_policy_defaults(void);
int32_t zwaan_ec_policy_push_thread(const zwaan_internal_policy_v1_t * policy);
int32_t zwaan_ec_policy_pop_thread(void);
int32_t zwaan_ec_policy_resolve_effective(zwaan_internal_policy_v1_t * out_policy);
uint64_t zwaan_ec_policy_revision(void);
uint32_t zwaan_ec_policy_thread_depth(void);
uint64_t zwaan_ec_policy_invalidate_cache(void);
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
void zwaan_ec_pcg32_seed(uint64_t * state, uint64_t * inc, uint64_t seed_val, uint64_t stream_seq);
uint32_t zwaan_ec_pcg32_next_u32(uint64_t * state, uint64_t * inc);
int32_t zwaan_ec_sampling_validate(const zwaan_sampling_config_c_t * cfg, char * err_buf, size_t err_cap);
zwaan_sampler_scratch_t * zwaan_ec_sampler_scratch_create(void);
void zwaan_ec_sampler_scratch_destroy(zwaan_sampler_scratch_t * scratch);
int32_t zwaan_ec_sample_logits(
    const float * logits, size_t n_vocab, const zwaan_sampling_config_c_t * cfg,
    const int32_t * recent, size_t n_recent, uint64_t * rng_state, uint64_t * rng_inc,
    zwaan_sampler_scratch_t * scratch, int32_t * out_token, char * err_buf, size_t err_cap);
zwaan_stream_filter_t * zwaan_ec_stream_filter_create(
    const char * const * stops, const size_t * stop_lens, size_t n_stops);
void zwaan_ec_stream_filter_destroy(zwaan_stream_filter_t * h);
void zwaan_ec_stream_filter_reset(zwaan_stream_filter_t * h);
int32_t zwaan_ec_stream_filter_push(
    zwaan_stream_filter_t * h, const uint8_t * bytes, size_t len,
    const uint8_t ** out_ptr, size_t * out_len, uint8_t * out_stopped);
int32_t zwaan_ec_stream_filter_finish(
    zwaan_stream_filter_t * h, const uint8_t ** out_ptr, size_t * out_len, uint8_t * out_stopped);
uint8_t zwaan_ec_stream_filter_matched_stop(
    const zwaan_stream_filter_t * h, const uint8_t ** out_ptr, size_t * out_len);
uint8_t zwaan_ec_stream_filter_has_pending(const zwaan_stream_filter_t * h);
int32_t zwaan_ec_tok_create(
    const zwaan_tok_load_input_c_t * input, zwaan_tokenizer_handle_t ** out_handle,
    char * err_buf, size_t err_cap);
int32_t zwaan_ec_tok_load_from_gguf(
    const void * kv_store, zwaan_tokenizer_handle_t ** out_handle,
    char * err_buf, size_t err_cap);
void zwaan_ec_tok_destroy(zwaan_tokenizer_handle_t * handle);
int32_t zwaan_ec_tok_info(const zwaan_tokenizer_handle_t * handle, zwaan_tok_info_c_t * out);
void zwaan_ec_tok_get_meta_strings(
    const zwaan_tokenizer_handle_t * handle, zwaan_tok_emit_bytes_fn emit_model,
    zwaan_tok_emit_bytes_fn emit_pre, zwaan_tok_emit_bytes_fn emit_tmpl, void * ctx);
int32_t zwaan_ec_tok_find_token(
    const zwaan_tokenizer_handle_t * handle, const uint8_t * text, size_t len);
uint8_t zwaan_ec_tok_token_flags(const zwaan_tokenizer_handle_t * handle, int32_t token_id);
int32_t zwaan_ec_tok_encode(
    const zwaan_tokenizer_handle_t * handle, const uint8_t * text, size_t len,
    uint8_t add_special, uint8_t parse_special, zwaan_tok_emit_i32_fn emit_ids, void * ctx);
int32_t zwaan_ec_tok_token_to_piece(
    const zwaan_tokenizer_handle_t * handle, int32_t token_id, uint8_t special,
    zwaan_tok_emit_bytes_fn emit_bytes, void * ctx);
int32_t zwaan_ec_tok_decode(
    const zwaan_tokenizer_handle_t * handle, const int32_t * tokens, size_t n_tokens,
    uint8_t remove_special, uint8_t unparse_special, zwaan_tok_emit_bytes_fn emit_bytes, void * ctx);
int32_t zwaan_ec_tok_apply_chat_template(
    const zwaan_tokenizer_handle_t * handle,
    const uint8_t * const * roles, const size_t * role_lens,
    const uint8_t * const * contents, const size_t * content_lens, size_t n_msgs,
    uint8_t add_assistant, const uint8_t * tmpl_override, size_t tmpl_override_len,
    zwaan_tok_emit_bytes_fn emit_bytes, void * ctx, char * err_buf, size_t err_cap);
uint8_t zwaan_ec_tok_resolve_bpe_pre(
    const uint8_t * name, size_t len, zwaan_tok_resolved_pre_c_t * out);
int32_t zwaan_ec_tok_pretokenize_family(
    uint8_t pre_kind, const uint8_t * text, size_t len, uint8_t add_space_prefix,
    zwaan_tok_emit_bytes_fn emit_word, void * ctx);
int32_t zwaan_ec_chat_render(
    const uint8_t * model_tmpl, size_t model_tmpl_len,
    const uint8_t * tmpl_override, size_t tmpl_override_len,
    const uint8_t * eos, size_t eos_len,
    const uint8_t * const * roles, const size_t * role_lens,
    const uint8_t * const * contents, const size_t * content_lens, size_t n_msgs,
    uint8_t add_assistant, zwaan_tok_emit_bytes_fn emit_bytes, void * ctx,
    char * err_buf, size_t err_cap);
int32_t zwaan_ec_argetrc_load_profile(
    const uint8_t * path, size_t path_len, uint32_t expected_layers, uint32_t expected_experts,
    const uint8_t * expected_fp, size_t expected_fp_len,
    zwaan_internal_argetrc_profile_t ** out_handle, char * err_buf, size_t err_cap);
int32_t zwaan_ec_argetrc_profile_meta(
    const zwaan_internal_argetrc_profile_t * h, uint32_t * out_n_layers, uint32_t * out_n_experts,
    uint32_t * out_max_k, uint64_t * out_decode_records, const uint8_t ** out_fp, size_t * out_fp_len);
const uint64_t * zwaan_ec_argetrc_profile_counts(
    const zwaan_internal_argetrc_profile_t * h, size_t * out_len);
const zwaan_internal_argetrc_pair_t * zwaan_ec_argetrc_profile_ranked(
    const zwaan_internal_argetrc_profile_t * h, size_t * out_len);
void zwaan_ec_argetrc_profile_free(zwaan_internal_argetrc_profile_t * h);
int32_t zwaan_ec_ddr_curve_store(const zwaan_policy_ddr_curve_c_t * curve);
int32_t zwaan_ec_ddr_curve_load(zwaan_policy_ddr_curve_c_t * out);
void zwaan_ec_ddr_curve_clear(void);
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

uint64_t zwaan_internal_policy_revision(void) {
    return zwaan_ec_policy_revision();
}

uint32_t zwaan_internal_policy_thread_depth(void) {
    return zwaan_ec_policy_thread_depth();
}

uint64_t zwaan_internal_policy_invalidate_cache(void) {
    return zwaan_ec_policy_invalidate_cache();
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

void zwaan_internal_pcg32_seed(
        uint64_t * state, uint64_t * inc, uint64_t seed_val, uint64_t stream_seq) {
    zwaan_ec_pcg32_seed(state, inc, seed_val, stream_seq);
}

uint32_t zwaan_internal_pcg32_next_u32(uint64_t * state, uint64_t * inc) {
    return zwaan_ec_pcg32_next_u32(state, inc);
}

int32_t zwaan_internal_sampling_validate(
        const zwaan_sampling_config_c_t * cfg, char * err_buf, size_t err_cap) {
    return zwaan_ec_sampling_validate(cfg, err_buf, err_cap);
}

zwaan_sampler_scratch_t * zwaan_internal_sampler_scratch_create(void) {
    return zwaan_ec_sampler_scratch_create();
}

void zwaan_internal_sampler_scratch_destroy(zwaan_sampler_scratch_t * scratch) {
    zwaan_ec_sampler_scratch_destroy(scratch);
}

int32_t zwaan_internal_sample_logits(
        const float * logits, size_t n_vocab, const zwaan_sampling_config_c_t * cfg,
        const int32_t * recent_tokens, size_t n_recent_tokens,
        uint64_t * rng_state, uint64_t * rng_inc, zwaan_sampler_scratch_t * scratch,
        int32_t * out_token, char * err_buf, size_t err_cap) {
    return zwaan_ec_sample_logits(
        logits, n_vocab, cfg, recent_tokens, n_recent_tokens,
        rng_state, rng_inc, scratch, out_token, err_buf, err_cap);
}

zwaan_stream_filter_t * zwaan_internal_stream_filter_create(
        const char * const * stops, const size_t * stop_lens, size_t n_stops) {
    return zwaan_ec_stream_filter_create(stops, stop_lens, n_stops);
}

void zwaan_internal_stream_filter_destroy(zwaan_stream_filter_t * handle) {
    zwaan_ec_stream_filter_destroy(handle);
}

void zwaan_internal_stream_filter_reset(zwaan_stream_filter_t * handle) {
    zwaan_ec_stream_filter_reset(handle);
}

int32_t zwaan_internal_stream_filter_push(
        zwaan_stream_filter_t * handle, const uint8_t * bytes, size_t len,
        const uint8_t ** out_ptr, size_t * out_len, uint8_t * out_stopped) {
    return zwaan_ec_stream_filter_push(handle, bytes, len, out_ptr, out_len, out_stopped);
}

int32_t zwaan_internal_stream_filter_finish(
        zwaan_stream_filter_t * handle,
        const uint8_t ** out_ptr, size_t * out_len, uint8_t * out_stopped) {
    return zwaan_ec_stream_filter_finish(handle, out_ptr, out_len, out_stopped);
}

uint8_t zwaan_internal_stream_filter_matched_stop(
        const zwaan_stream_filter_t * handle,
        const uint8_t ** out_ptr, size_t * out_len) {
    return zwaan_ec_stream_filter_matched_stop(handle, out_ptr, out_len);
}

uint8_t zwaan_internal_stream_filter_has_pending(const zwaan_stream_filter_t * handle) {
    return zwaan_ec_stream_filter_has_pending(handle);
}

int32_t zwaan_internal_tok_create(
        const zwaan_tok_load_input_c_t * input, zwaan_tokenizer_handle_t ** out_handle,
        char * err_buf, size_t err_cap) {
    return zwaan_ec_tok_create(input, out_handle, err_buf, err_cap);
}

int32_t zwaan_internal_tok_load_from_gguf(
        const void * kv_store, zwaan_tokenizer_handle_t ** out_handle,
        char * err_buf, size_t err_cap) {
    return zwaan_ec_tok_load_from_gguf(kv_store, out_handle, err_buf, err_cap);
}

void zwaan_internal_tok_destroy(zwaan_tokenizer_handle_t * handle) {
    zwaan_ec_tok_destroy(handle);
}

int32_t zwaan_internal_tok_info(const zwaan_tokenizer_handle_t * handle, zwaan_tok_info_c_t * out) {
    return zwaan_ec_tok_info(handle, out);
}

void zwaan_internal_tok_get_meta_strings(
        const zwaan_tokenizer_handle_t * handle, zwaan_tok_emit_bytes_fn emit_model,
        zwaan_tok_emit_bytes_fn emit_pre, zwaan_tok_emit_bytes_fn emit_tmpl, void * ctx) {
    zwaan_ec_tok_get_meta_strings(handle, emit_model, emit_pre, emit_tmpl, ctx);
}

int32_t zwaan_internal_tok_find_token(
        const zwaan_tokenizer_handle_t * handle, const uint8_t * text, size_t len) {
    return zwaan_ec_tok_find_token(handle, text, len);
}

uint8_t zwaan_internal_tok_token_flags(const zwaan_tokenizer_handle_t * handle, int32_t token_id) {
    return zwaan_ec_tok_token_flags(handle, token_id);
}

int32_t zwaan_internal_tok_encode(
        const zwaan_tokenizer_handle_t * handle, const uint8_t * text, size_t len,
        uint8_t add_special, uint8_t parse_special, zwaan_tok_emit_i32_fn emit_ids, void * ctx) {
    return zwaan_ec_tok_encode(handle, text, len, add_special, parse_special, emit_ids, ctx);
}

int32_t zwaan_internal_tok_token_to_piece(
        const zwaan_tokenizer_handle_t * handle, int32_t token_id, uint8_t special,
        zwaan_tok_emit_bytes_fn emit_bytes, void * ctx) {
    return zwaan_ec_tok_token_to_piece(handle, token_id, special, emit_bytes, ctx);
}

int32_t zwaan_internal_tok_decode(
        const zwaan_tokenizer_handle_t * handle, const int32_t * tokens, size_t n_tokens,
        uint8_t remove_special, uint8_t unparse_special, zwaan_tok_emit_bytes_fn emit_bytes, void * ctx) {
    return zwaan_ec_tok_decode(handle, tokens, n_tokens, remove_special, unparse_special, emit_bytes, ctx);
}

int32_t zwaan_internal_tok_apply_chat_template(
        const zwaan_tokenizer_handle_t * handle,
        const uint8_t * const * roles, const size_t * role_lens,
        const uint8_t * const * contents, const size_t * content_lens, size_t n_msgs,
        uint8_t add_assistant, const uint8_t * tmpl_override, size_t tmpl_override_len,
        zwaan_tok_emit_bytes_fn emit_bytes, void * ctx, char * err_buf, size_t err_cap) {
    return zwaan_ec_tok_apply_chat_template(
        handle, roles, role_lens, contents, content_lens, n_msgs,
        add_assistant, tmpl_override, tmpl_override_len, emit_bytes, ctx, err_buf, err_cap);
}

uint8_t zwaan_internal_tok_resolve_bpe_pre(
        const uint8_t * name, size_t len, zwaan_tok_resolved_pre_c_t * out) {
    return zwaan_ec_tok_resolve_bpe_pre(name, len, out);
}

int32_t zwaan_internal_tok_pretokenize_family(
        uint8_t pre_kind, const uint8_t * text, size_t len, uint8_t add_space_prefix,
        zwaan_tok_emit_bytes_fn emit_word, void * ctx) {
    return zwaan_ec_tok_pretokenize_family(pre_kind, text, len, add_space_prefix, emit_word, ctx);
}

int32_t zwaan_internal_chat_render(
        const uint8_t * model_tmpl, size_t model_tmpl_len,
        const uint8_t * tmpl_override, size_t tmpl_override_len,
        const uint8_t * eos, size_t eos_len,
        const uint8_t * const * roles, const size_t * role_lens,
        const uint8_t * const * contents, const size_t * content_lens, size_t n_msgs,
        uint8_t add_assistant, zwaan_tok_emit_bytes_fn emit_bytes, void * ctx,
        char * err_buf, size_t err_cap) {
    return zwaan_ec_chat_render(
        model_tmpl, model_tmpl_len, tmpl_override, tmpl_override_len, eos, eos_len,
        roles, role_lens, contents, content_lens, n_msgs, add_assistant, emit_bytes, ctx,
        err_buf, err_cap);
}

int32_t zwaan_internal_argetrc_load_profile(
        const uint8_t * path, size_t path_len, uint32_t expected_layers, uint32_t expected_experts,
        const uint8_t * expected_fp, size_t expected_fp_len,
        zwaan_internal_argetrc_profile_t ** out_handle, char * err_buf, size_t err_cap) {
    return zwaan_ec_argetrc_load_profile(
        path, path_len, expected_layers, expected_experts, expected_fp, expected_fp_len,
        out_handle, err_buf, err_cap);
}

int32_t zwaan_internal_argetrc_profile_meta(
        const zwaan_internal_argetrc_profile_t * h, uint32_t * out_n_layers, uint32_t * out_n_experts,
        uint32_t * out_max_k, uint64_t * out_decode_records, const uint8_t ** out_fp, size_t * out_fp_len) {
    return zwaan_ec_argetrc_profile_meta(
        h, out_n_layers, out_n_experts, out_max_k, out_decode_records, out_fp, out_fp_len);
}

const uint64_t * zwaan_internal_argetrc_profile_counts(
        const zwaan_internal_argetrc_profile_t * h, size_t * out_len) {
    return zwaan_ec_argetrc_profile_counts(h, out_len);
}

const zwaan_internal_argetrc_pair_t * zwaan_internal_argetrc_profile_ranked(
        const zwaan_internal_argetrc_profile_t * h, size_t * out_len) {
    return zwaan_ec_argetrc_profile_ranked(h, out_len);
}

void zwaan_internal_argetrc_profile_free(zwaan_internal_argetrc_profile_t * h) {
    zwaan_ec_argetrc_profile_free(h);
}

int32_t zwaan_internal_ddr_curve_store(const zwaan_policy_ddr_curve_c_t * curve) {
    return zwaan_ec_ddr_curve_store(curve);
}

int32_t zwaan_internal_ddr_curve_load(zwaan_policy_ddr_curve_c_t * out) {
    return zwaan_ec_ddr_curve_load(out);
}

void zwaan_internal_ddr_curve_clear(void) {
    zwaan_ec_ddr_curve_clear();
}

} // extern "C"
