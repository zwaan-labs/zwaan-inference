/*
 * Zwaan Native Speculative / Draft Sidecar Public C ABI (v1) — D-SUB-4(e)
 *
 * Supports EAGLE-3 (`eagle3`) and Gemma-4 Assistant (`gemma4-assistant`) draft
 * sidecars on pure libggml compute (zero libllama, zero libgomp, zero libpython).
 *
 * Design Contracts:
 * 1. Frozen Core ABI v1 Isolation:
 *    `include/zwaan_engine.h` (`ZWAAN_ENGINE_ABI_VERSION = 1u`, 47/47 symbols)
 *    is completely untouched. This standalone extension header defines additive
 *    draft loading, target-hidden feature fusion, draft stepping, and coordinated
 *    target+draft KV rollback entrypoints.
 * 2. Struct Versioning:
 *    Every POD struct begins with `uint32_t struct_size` and `uint32_t abi_version`.
 *    Undersized `struct_size` or mismatched `abi_version` returns
 *    `ZWAAN_STATUS_ABI_MISMATCH`.
 * 3. Memory Admission & Exception Firewall:
 *    `zwaan_spec_params_t.max_draft_vram_bytes` enforces fail-closed admission
 *    before weight/KV buffers are allocated (`ZWAAN_STATUS_ADMISSION_REJECTED`).
 *    No C++ exception crosses this C99 boundary; diagnostics are stored in a
 *    thread-local buffer accessible via `zwaan_spec_last_error_message()`.
 */

#ifndef ZWAAN_SPEC_H
#define ZWAAN_SPEC_H

#include "zwaan_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ZWAAN_EXT_API
#  if defined(_WIN32)
#    if defined(ZWAAN_EXT_BUILD) || defined(ZWAAN_SPEC_BUILD)
#      define ZWAAN_EXT_API __declspec(dllexport)
#    else
#      define ZWAAN_EXT_API __declspec(dllimport)
#    endif
#  else
#    define ZWAAN_EXT_API __attribute__((visibility("default")))
#  endif
#endif

#define ZWAAN_SPEC_ABI_VERSION 1u

typedef struct zwaan_spec_context zwaan_spec_context_t;

typedef enum zwaan_spec_arch {
    ZWAAN_SPEC_ARCH_UNKNOWN          = 0,
    ZWAAN_SPEC_ARCH_EAGLE3           = 1,
    ZWAAN_SPEC_ARCH_GEMMA4_ASSISTANT = 2
} zwaan_spec_arch_t;

typedef struct zwaan_spec_params {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  n_ctx;                /* <= 0 defaults to 512 */
    int32_t  n_seq_max;            /* <= 0 defaults to 1 */
    int32_t  n_threads;            /* <= 0 defaults to 2 */
    uint32_t _pad;
    size_t   max_draft_vram_bytes; /* fail-closed admission cap (0 = unlimited) */
} zwaan_spec_params_t;

typedef struct zwaan_spec_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t arch;                 /* zwaan_spec_arch_t */
    int32_t  n_embd;
    int32_t  n_embd_target;
    int32_t  n_vocab;
    int32_t  n_draft_vocab;
    int32_t  n_layers;
    int32_t  n_extract_layers;
    int32_t  extract_layers[3];
    bool     norm_before_residual;
    bool     norm_before_fc;
    bool     has_own_tok_embd;
    bool     has_own_output;
    bool     has_d2t;
    uint8_t  _pad[3];
    uint64_t weight_bytes;
    uint64_t kv_bytes;
    char     arch_name[32];
} zwaan_spec_info_t;

typedef struct zwaan_spec_draft_request {
    uint32_t              struct_size;
    uint32_t              abi_version;
    zwaan_seq_id_t        seq_id;
    uint32_t              _pad;
    const zwaan_token_t * tokens;
    const zwaan_pos_t *   positions;
    size_t                n_tokens;
    const float *         g_embd;        /* [n_tokens * n_embd] (EAGLE3) or [n_tokens * n_embd_target] (Gemma4) */
    size_t                g_embd_len;
    float *               out_logits;    /* [n_tokens * out_vocab] or [1 * out_vocab] for last token */
    size_t                out_logits_len;
    float *               out_h_next;    /* optional [n_tokens * out_h_dim] prenorm/post-proj state */
    size_t                out_h_next_len;
} zwaan_spec_draft_request_t;

/* ---------- Public Speculative Sidecar C99 ABI Entrypoints ---------- */

ZWAAN_EXT_API uint32_t zwaan_spec_abi_version(void);

ZWAAN_EXT_API zwaan_spec_params_t zwaan_spec_default_params(void);

ZWAAN_EXT_API const char * zwaan_spec_last_error_message(void);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_load(
    zwaan_engine_t *            eng,
    const char *                draft_gguf_path,
    zwaan_context_t *           target_ctx,
    const zwaan_spec_params_t * params,
    zwaan_spec_context_t **     out_spec);

ZWAAN_EXT_API void zwaan_spec_free(zwaan_spec_context_t * spec);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_get_info(
    const zwaan_spec_context_t * spec,
    zwaan_spec_info_t *          out_info);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_encode_features(
    zwaan_spec_context_t * spec,
    zwaan_seq_id_t         seq_id,
    const float *          target_hidden,
    size_t                 n_tokens,
    size_t                 n_embd_in,
    float *                out_g_embd,
    size_t                 out_g_len);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_draft_step(
    zwaan_spec_context_t *             spec,
    const zwaan_spec_draft_request_t * req);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_draft_from_target(
    zwaan_spec_context_t * spec,
    zwaan_context_t *      target_ctx,
    zwaan_seq_id_t         seq_id,
    const zwaan_token_t *  tokens,
    const zwaan_pos_t *    positions,
    size_t                 n_tokens,
    float *                out_logits,
    size_t                 out_logits_len,
    float *                out_h_next,
    size_t                 out_h_next_len);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_rollback(
    zwaan_spec_context_t * spec,
    zwaan_context_t *      target_ctx,
    zwaan_seq_id_t         seq_id,
    zwaan_pos_t            n_past,
    zwaan_pos_t *          out_draft_pos_max);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_reset_seq(
    zwaan_spec_context_t * spec,
    zwaan_seq_id_t         seq_id);

/* ---------- Opt-In Prompt-Lookup N-gram Speculative Drafter (Default OFF) ---------- */

typedef struct zwaan_spec_ngram_params {
    uint32_t struct_size;
    uint32_t abi_version;
    bool     enabled;              /* default false (opt-in, zero overhead when off) */
    uint8_t  _pad[3];
    int32_t  n_gram_min;           /* default 2 (1 <= min <= max <= 16) */
    int32_t  n_gram_max;           /* default 4 */
    int32_t  max_draft_tokens;     /* default 4 (1 <= max_draft <= 32) */
    size_t   max_lookup_window;    /* 0 => default 4096 trailing tokens */
} zwaan_spec_ngram_params_t;

typedef struct zwaan_spec_ngram_stats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t draft_proposals;      /* total draft candidate tokens proposed */
    uint64_t draft_accepted;       /* total draft candidate tokens accepted */
    uint64_t verify_steps;         /* batched target verify calls executed */
    uint64_t rollback_calls;       /* KV rollbacks executed */
    uint64_t verify_us;            /* cumulative verify batch time (us) */
    uint64_t total_us;             /* cumulative generate wall time (us) */
    uint64_t output_tokens;        /* emitted output tokens (excluding prompt) */
    double   acceptance_rate;      /* draft_accepted / draft_proposals */
    double   effective_tok_s;      /* output_tokens / (total_us / 1e6) */
} zwaan_spec_ngram_stats_t;

ZWAAN_EXT_API zwaan_spec_ngram_params_t zwaan_spec_ngram_default_params(void);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_ngram_draft(
    const zwaan_token_t *             history,
    size_t                            history_len,
    const zwaan_spec_ngram_params_t * params,
    zwaan_token_t *                   out_draft,
    size_t                            out_draft_cap,
    size_t *                          out_draft_len);

ZWAAN_EXT_API zwaan_status_t zwaan_spec_ngram_generate(
    zwaan_context_t *                 ctx,
    zwaan_seq_id_t                    seq_id,
    const zwaan_token_t *             prompt_tokens,
    size_t                            n_prompt,
    size_t                            max_new_tokens,
    const zwaan_token_t *             stop_tokens,
    size_t                            n_stop_tokens,
    const zwaan_spec_ngram_params_t * params,
    zwaan_token_t *                   out_tokens,
    size_t                            out_tokens_cap,
    size_t *                          out_n_generated,
    zwaan_spec_ngram_stats_t *        out_stats);

#ifdef __cplusplus
}
#endif

#endif /* ZWAAN_SPEC_H */
