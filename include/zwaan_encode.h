/*
 * Zwaan Native Bidirectional Encoder / Embedding / Reranking Public C ABI (v1)
 *
 * Design Contracts:
 * 1. Zero Coupling with Frozen Engine ABI v1:
 *    `include/zwaan_engine.h` (47/47 symbols) stays untouched. This standalone
 *    header exposes pure libggml bidirectional encoder, pooling, task-LoRA,
 *    and reranking entrypoints (zero libllama, zero libgomp, zero libpython).
 *
 * 2. ABI Versioning:
 *    Every POD struct starts with `uint32_t struct_size` and `uint32_t abi_version`.
 *    Initialize via `zwaan_encode_default_params()` or set both fields to
 *    `sizeof(T)` and `ZWAAN_ENCODE_ABI_VERSION`. Mismatches return
 *    `ZWAAN_STATUS_ABI_MISMATCH`.
 *
 * 3. Memory & Lifetime:
 *    Zero KV cache is allocated. Borrowed pointers in `zwaan_encode_view_t`
 *    stay valid until the next `zwaan_encode_run()` or `zwaan_encode_free()`.
 */

#ifndef ZWAAN_ENCODE_H
#define ZWAAN_ENCODE_H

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

#define ZWAAN_ENCODE_ABI_VERSION 1u

typedef struct zwaan_encode_context zwaan_encode_context_t;

typedef enum zwaan_encode_arch {
    ZWAAN_ENCODE_ARCH_UNKNOWN          = 0,
    ZWAAN_ENCODE_ARCH_BERT             = 1,
    ZWAAN_ENCODE_ARCH_MODERN_BERT      = 2,
    ZWAAN_ENCODE_ARCH_NOMIC_BERT       = 3,
    ZWAAN_ENCODE_ARCH_JINA_BERT_V2     = 4,
    ZWAAN_ENCODE_ARCH_GRITLM           = 5,
    ZWAAN_ENCODE_ARCH_EUROBERT         = 6,
    ZWAAN_ENCODE_ARCH_NEO_BERT         = 7,
    ZWAAN_ENCODE_ARCH_LLAMA_EMBED      = 8,
    ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING  = 9,
    ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING2 = 10,
    ZWAAN_ENCODE_ARCH_NOMIC_BERT_MOE   = 11,
    ZWAAN_ENCODE_ARCH_JINA_BERT_V3     = 12,
    ZWAAN_ENCODE_ARCH_T5_ENCODER       = 13
} zwaan_encode_arch_t;

typedef enum zwaan_pooling_type {
    ZWAAN_POOLING_NONE = 0,
    ZWAAN_POOLING_MEAN = 1,
    ZWAAN_POOLING_CLS  = 2,
    ZWAAN_POOLING_LAST = 3,
    ZWAAN_POOLING_RANK = 4
} zwaan_pooling_type_t;

typedef struct zwaan_encode_params {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  n_gpu_layers;      /* 0 = CPU only */
    int32_t  n_threads;         /* <= 0 defaults to 2 */
    int32_t  n_ctx_max;         /* <= 0 uses model context_length (capped at 4096) */
    size_t   max_memory_bytes;  /* fail-closed admission cap (0 = unlimited) */
    int32_t  reserved;
} zwaan_encode_params_t;

typedef struct zwaan_encode_info {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  arch;              /* zwaan_encode_arch_t */
    int32_t  default_pooling;   /* zwaan_pooling_type_t */
    int32_t  n_layers;
    int32_t  n_embd;
    int32_t  n_embd_out;
    int32_t  n_vocab;
    int32_t  n_ctx_train;
    int32_t  has_token_types;
    int32_t  has_rank_head;
    int32_t  has_task_lora;
    uint64_t weight_bytes;
} zwaan_encode_info_t;

typedef struct zwaan_encode_input {
    uint32_t              struct_size;
    uint32_t              abi_version;
    const zwaan_token_t * tokens;
    size_t                n_tokens;
    const int32_t *       token_type_ids;    /* optional [n_tokens] */
    const uint8_t *       attn_mask;         /* optional [n_tokens], 1=valid 0=pad */
    int32_t               pooling_override;  /* < 0 uses model default */
    int32_t               l2_normalize;      /* 1 = normalize pooled vectors */
    int32_t               reserved;
} zwaan_encode_input_t;

typedef struct zwaan_encode_view {
    uint32_t      struct_size;
    uint32_t      abi_version;
    const float * data;       /* [n_rows * n_cols] row-major */
    int32_t       n_rows;     /* 1 for pooled/rank, n_tokens for NONE */
    int32_t       n_cols;     /* n_embd_out (or 1 for RANK) */
    int32_t       pooling;    /* zwaan_pooling_type_t applied */
    int32_t       normalized; /* 1 if L2 normalized */
} zwaan_encode_view_t;

ZWAAN_EXT_API uint32_t zwaan_encode_abi_version(void);
ZWAAN_EXT_API zwaan_encode_params_t zwaan_encode_default_params(void);
ZWAAN_EXT_API const char * zwaan_encode_last_error_message(void);

ZWAAN_EXT_API zwaan_status_t zwaan_encode_load(
    const char *                  model_path,
    const zwaan_encode_params_t * params,
    zwaan_encode_context_t **     out_ctx);

ZWAAN_EXT_API void zwaan_encode_free(zwaan_encode_context_t * ctx);

ZWAAN_EXT_API zwaan_status_t zwaan_encode_get_info(
    const zwaan_encode_context_t * ctx,
    zwaan_encode_info_t *          out_info);

/* Optional task-LoRA adapter (primarily for jina-bert-v3). Pass NULL path to clear. */
ZWAAN_EXT_API zwaan_status_t zwaan_encode_set_task_lora(
    zwaan_encode_context_t * ctx,
    const char *             adapter_gguf_path,
    float                    scale);

ZWAAN_EXT_API zwaan_status_t zwaan_encode_run(
    zwaan_encode_context_t *     ctx,
    const zwaan_encode_input_t * input,
    zwaan_encode_view_t *        out_view);

#ifdef __cplusplus
}
#endif

#endif /* ZWAAN_ENCODE_H */
