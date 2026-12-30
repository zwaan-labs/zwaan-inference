#pragma once
/*
 * STRICTLY INTERNAL tokenizer & chat-template ABI shared between Rust
 * (`zwaan-engine-core`) and `libzwaan_native_core` / `libzwaan_native_runtime`.
 *
 * NEVER place this header in `include/` and NEVER export its symbols from
 * `libzwaan_native_engine` (47 public C99 ABI v1 symbols) or
 * `libzwaan_native_ext` (57 extension ABI symbols).
 */

#include "zwaan_internal_policy_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct zwaan_tokenizer_handle zwaan_tokenizer_handle_t;

typedef void (*zwaan_tok_emit_bytes_fn)(void * ctx, const uint8_t * data, size_t len);
typedef void (*zwaan_tok_emit_i32_fn)(void * ctx, const int32_t * data, size_t len);

#define ZWAAN_TOK_FLAG_EOG          (1u << 0)
#define ZWAAN_TOK_FLAG_CONTROL      (1u << 1)
#define ZWAAN_TOK_FLAG_SPECIAL      (1u << 2)
#define ZWAAN_TOK_FLAG_USER_DEFINED (1u << 3)
#define ZWAAN_TOK_FLAG_BYTE         (1u << 4)
#define ZWAAN_TOK_FLAG_UNUSED       (1u << 5)

typedef struct zwaan_tok_load_input_c {
    const uint8_t *        model;
    size_t                 model_len;
    const uint8_t *        pre_hint;
    size_t                 pre_hint_len;
    const uint8_t *        chat_template;
    size_t                 chat_template_len;
    const uint8_t *        general_name;
    size_t                 general_name_len;

    const uint8_t * const * tokens;
    const size_t *          token_lens;
    size_t                  n_tokens;

    const uint8_t * const * merges;
    const size_t *          merge_lens;
    size_t                  n_merges;
    uint8_t                 has_merges;

    uint8_t                 has_scores;
    uint32_t                scores_elem_type;
    const float *           scores;
    size_t                  n_scores;

    uint8_t                 has_token_types;
    uint32_t                token_types_elem_type;
    const int32_t *         token_types;
    size_t                  n_token_types;

    uint8_t                 has_charsmap;
    uint32_t                charsmap_elem_type;
    const uint8_t *         charsmap;
    size_t                  charsmap_len;

    /* Optional booleans: 0 = unset, 1 = false, 2 = true. */
    uint8_t                 add_space_prefix;
    uint8_t                 remove_extra_whitespaces;
    uint8_t                 clean_spaces;
    uint8_t                 escape_whitespaces;
    uint8_t                 treat_ws_as_suffix;
    uint8_t                 add_bos_token;
    uint8_t                 add_eos_token;
    uint8_t                 normalizer_nfc;

    uint8_t                 has_metaspace_prepend;
    const uint8_t *         metaspace_prepend;
    size_t                  metaspace_prepend_len;

    uint8_t                 has_bos;
    uint8_t                 has_eos;
    uint8_t                 has_eot;
    uint8_t                 has_eom;
    uint8_t                 has_unk;
    uint8_t                 has_pad;
    int64_t                 bos_token_id;
    int64_t                 eos_token_id;
    int64_t                 eot_token_id;
    int64_t                 eom_token_id;
    int64_t                 unk_token_id;
    int64_t                 pad_token_id;
} zwaan_tok_load_input_c_t;

typedef struct zwaan_tok_info_c {
    int32_t vocab_size;
    int32_t bos_token;
    int32_t eos_token;
    int32_t unk_token;
    int32_t eot_token;
    int32_t eom_token;
    int32_t pad_token;
    uint8_t add_bos_default;
    uint8_t add_eos_default;
    uint8_t has_chat_template;
} zwaan_tok_info_c_t;

typedef struct zwaan_tok_resolved_pre_c {
    uint8_t pre_kind;
    uint8_t ignore_merges;
    uint8_t add_bos;
    uint8_t clean_spaces;
    uint8_t escape_ws;
    uint8_t raw_utf8;
    uint8_t bos_null;
    uint8_t metaspace_prepend;
} zwaan_tok_resolved_pre_c_t;

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_create(
    const zwaan_tok_load_input_c_t * input,
    zwaan_tokenizer_handle_t **      out_handle,
    char *                           err_buf,
    size_t                           err_cap);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_load_from_gguf(
    const void *                kv_store,
    zwaan_tokenizer_handle_t ** out_handle,
    char *                      err_buf,
    size_t                      err_cap);

ZWAAN_INTERNAL_POLICY_API void zwaan_internal_tok_destroy(
    zwaan_tokenizer_handle_t * handle);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_info(
    const zwaan_tokenizer_handle_t * handle,
    zwaan_tok_info_c_t *             out);

ZWAAN_INTERNAL_POLICY_API void zwaan_internal_tok_get_meta_strings(
    const zwaan_tokenizer_handle_t * handle,
    zwaan_tok_emit_bytes_fn          emit_model,
    zwaan_tok_emit_bytes_fn          emit_pre,
    zwaan_tok_emit_bytes_fn          emit_tmpl,
    void *                           ctx);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_find_token(
    const zwaan_tokenizer_handle_t * handle,
    const uint8_t *                  text,
    size_t                           len);

ZWAAN_INTERNAL_POLICY_API uint8_t zwaan_internal_tok_token_flags(
    const zwaan_tokenizer_handle_t * handle,
    int32_t                          token_id);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_encode(
    const zwaan_tokenizer_handle_t * handle,
    const uint8_t *                  text,
    size_t                           len,
    uint8_t                          add_special,
    uint8_t                          parse_special,
    zwaan_tok_emit_i32_fn            emit_ids,
    void *                           ctx);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_token_to_piece(
    const zwaan_tokenizer_handle_t * handle,
    int32_t                          token_id,
    uint8_t                          special,
    zwaan_tok_emit_bytes_fn          emit_bytes,
    void *                           ctx);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_decode(
    const zwaan_tokenizer_handle_t * handle,
    const int32_t *                  tokens,
    size_t                           n_tokens,
    uint8_t                          remove_special,
    uint8_t                          unparse_special,
    zwaan_tok_emit_bytes_fn          emit_bytes,
    void *                           ctx);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_apply_chat_template(
    const zwaan_tokenizer_handle_t * handle,
    const uint8_t * const *          roles,
    const size_t *                   role_lens,
    const uint8_t * const *          contents,
    const size_t *                   content_lens,
    size_t                           n_msgs,
    uint8_t                          add_assistant,
    const uint8_t *                  tmpl_override,
    size_t                           tmpl_override_len,
    zwaan_tok_emit_bytes_fn          emit_bytes,
    void *                           ctx,
    char *                           err_buf,
    size_t                           err_cap);

ZWAAN_INTERNAL_POLICY_API uint8_t zwaan_internal_tok_resolve_bpe_pre(
    const uint8_t *            name,
    size_t                     len,
    zwaan_tok_resolved_pre_c_t * out);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_tok_pretokenize_family(
    uint8_t                 pre_kind,
    const uint8_t *         text,
    size_t                  len,
    uint8_t                 add_space_prefix,
    zwaan_tok_emit_bytes_fn emit_word,
    void *                  ctx);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_chat_render(
    const uint8_t *         model_tmpl,
    size_t                  model_tmpl_len,
    const uint8_t *         tmpl_override,
    size_t                  tmpl_override_len,
    const uint8_t *         eos,
    size_t                  eos_len,
    const uint8_t * const * roles,
    const size_t *          role_lens,
    const uint8_t * const * contents,
    const size_t *          content_lens,
    size_t                  n_msgs,
    uint8_t                 add_assistant,
    zwaan_tok_emit_bytes_fn emit_bytes,
    void *                  ctx,
    char *                  err_buf,
    size_t                  err_cap);

#ifdef __cplusplus
}
#endif
