/*
 * Zwaan Native Encoder-Decoder (T5) Public C ABI (v1)
 *
 * Design Contracts:
 * 1. Zero Coupling with Frozen Engine ABI v1 (`include/zwaan_engine.h`, 47/47).
 * 2. Immutable Cross-KV Lifecycle:
 *    `zwaan_encdec_encode()` runs the bidirectional encoder and materializes
 *    per-`seq_id` cross-attention (K_cross, V_cross) slabs accounted in
 *    `zwaan_encdec_info_t.cross_kv_bytes`. `zwaan_encdec_rollback_decoder()`
 *    truncates only decoder self-KV while preserving cross-KV.
 *    `zwaan_encdec_clear_encoder_state()` clears both cross-KV and self-KV.
 * 3. ABI Versioning:
 *    Every POD struct starts with `uint32_t struct_size` and `uint32_t abi_version`.
 */

#ifndef ZWAAN_ENCDEC_H
#define ZWAAN_ENCDEC_H

#include "zwaan_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ZWAAN_EXT_API
#  if defined(_WIN32)
#    if defined(ZWAAN_EXT_BUILD)
#      define ZWAAN_EXT_API __declspec(dllexport)
#    else
#      define ZWAAN_EXT_API __declspec(dllimport)
#    endif
#  else
#    define ZWAAN_EXT_API __attribute__((visibility("default")))
#  endif
#endif

#define ZWAAN_ENCDEC_ABI_VERSION 1u

typedef struct zwaan_encdec_context zwaan_encdec_context_t;

typedef struct zwaan_encdec_params {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  n_gpu_layers;      /* 0 = CPU only */
    int32_t  n_threads;         /* <= 0 defaults to 2 */
    int32_t  n_ctx;             /* decoder self-KV capacity per seq (<=0 => 256) */
    int32_t  n_seq_max;         /* <= 0 defaults to 1 */
    size_t   max_memory_bytes;  /* fail-closed admission cap (0 = unlimited) */
} zwaan_encdec_params_t;

typedef struct zwaan_encdec_info {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  n_enc_layers;
    int32_t  n_dec_layers;
    int32_t  n_embd;
    int32_t  n_vocab;
    int32_t  n_seq_max;
    int32_t  n_ctx;
    int32_t  dec_start_token_id;
    int32_t  n_rel_buckets;
    uint64_t weight_bytes;
    uint64_t cross_kv_bytes;    /* currently allocated cross-KV bytes across seqs */
    uint64_t self_kv_bytes;     /* allocated decoder self-KV bytes across seqs */
} zwaan_encdec_info_t;

typedef struct zwaan_encdec_logits_view {
    uint32_t      struct_size;
    uint32_t      abi_version;
    const float * data;       /* [n_rows * vocab_size] row-major */
    int32_t       n_rows;
    int32_t       vocab_size;
    int32_t       dec_pos_end;
    int32_t       reserved;
} zwaan_encdec_logits_view_t;

ZWAAN_EXT_API uint32_t zwaan_encdec_abi_version(void);
ZWAAN_EXT_API zwaan_encdec_params_t zwaan_encdec_default_params(void);
ZWAAN_EXT_API const char * zwaan_encdec_last_error_message(void);

ZWAAN_EXT_API zwaan_status_t zwaan_encdec_load(
    const char *                  model_path,
    const zwaan_encdec_params_t * params,
    zwaan_encdec_context_t **     out_ctx);

ZWAAN_EXT_API void zwaan_encdec_free(zwaan_encdec_context_t * ctx);

ZWAAN_EXT_API zwaan_status_t zwaan_encdec_get_info(
    const zwaan_encdec_context_t * ctx,
    zwaan_encdec_info_t *          out_info);

ZWAAN_EXT_API zwaan_status_t zwaan_encdec_encode(
    zwaan_encdec_context_t * ctx,
    zwaan_seq_id_t           seq_id,
    const zwaan_token_t *    enc_tokens,
    size_t                   n_enc_tokens);

ZWAAN_EXT_API zwaan_status_t zwaan_encdec_decode(
    zwaan_encdec_context_t *     ctx,
    zwaan_seq_id_t               seq_id,
    const zwaan_token_t *        dec_tokens,
    size_t                       n_dec_tokens,
    zwaan_pos_t                  pos_start,
    int32_t                      all_logits,
    zwaan_encdec_logits_view_t * out_view);

/* Truncates decoder self-KV to new_pos_len while keeping immutable cross-KV intact. */
ZWAAN_EXT_API zwaan_status_t zwaan_encdec_rollback_decoder(
    zwaan_encdec_context_t * ctx,
    zwaan_seq_id_t           seq_id,
    zwaan_pos_t              new_pos_len);

/* Clears both cross-KV and decoder self-KV for seq_id. */
ZWAAN_EXT_API zwaan_status_t zwaan_encdec_clear_encoder_state(
    zwaan_encdec_context_t * ctx,
    zwaan_seq_id_t           seq_id);

#ifdef __cplusplus
}
#endif

#endif /* ZWAAN_ENCDEC_H */
