/*
 * Zwaan Native Masked Diffusion Language Model Public C ABI (v1)
 *
 * Supports non-causal bidirectional diffusion LLMs (`dream`, `llada`, `llada-moe`, `rnd1`)
 * with ZERO KV cache allocation and iterative masked remasking (`zwaan_diffusion_step`).
 * Completely decoupled from frozen `include/zwaan_engine.h` (47/47).
 */

#ifndef ZWAAN_DIFFUSION_H
#define ZWAAN_DIFFUSION_H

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

#define ZWAAN_DIFFUSION_ABI_VERSION 1u

typedef struct zwaan_diffusion_context zwaan_diffusion_context_t;

typedef enum zwaan_diffusion_arch {
    ZWAAN_DIFFUSION_ARCH_UNKNOWN   = 0,
    ZWAAN_DIFFUSION_ARCH_DREAM     = 1,
    ZWAAN_DIFFUSION_ARCH_LLADA     = 2,
    ZWAAN_DIFFUSION_ARCH_LLADA_MOE = 3,
    ZWAAN_DIFFUSION_ARCH_RND1      = 4
} zwaan_diffusion_arch_t;

typedef struct zwaan_diffusion_params {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  n_gpu_layers;      /* 0 = CPU only */
    int32_t  n_threads;         /* <= 0 defaults to 2 */
    size_t   max_memory_bytes;  /* fail-closed admission cap (0 = unlimited) */
    int32_t  reserved;
} zwaan_diffusion_params_t;

typedef struct zwaan_diffusion_info {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  arch;              /* zwaan_diffusion_arch_t */
    int32_t  shift_logits;      /* 1 for dream, 0 for llada/llada-moe/rnd1 */
    int32_t  n_layers;
    int32_t  n_embd;
    int32_t  n_vocab;
    int32_t  n_ctx_train;
    int32_t  kv_cache_bytes;    /* always 0 (diffusion is stateless/non-causal) */
    uint64_t weight_bytes;
} zwaan_diffusion_info_t;

typedef struct zwaan_diffusion_step_params {
    uint32_t        struct_size;
    uint32_t        abi_version;
    zwaan_token_t * canvas_tokens;   /* in/out [n_tokens] */
    float *         out_confidence;  /* optional out [n_tokens] */
    size_t          n_tokens;
    zwaan_token_t   mask_token_id;
    int32_t         unmask_count;    /* number of highest-confidence masks to fill */
    float           temperature;     /* <= 0 => greedy argmax */
    uint64_t        seed;
} zwaan_diffusion_step_params_t;

typedef struct zwaan_diffusion_step_result {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t  unmasked_now;
    int32_t  remaining_masks;
} zwaan_diffusion_step_result_t;

ZWAAN_EXT_API uint32_t zwaan_diffusion_abi_version(void);
ZWAAN_EXT_API zwaan_diffusion_params_t zwaan_diffusion_default_params(void);
ZWAAN_EXT_API const char * zwaan_diffusion_last_error_message(void);

ZWAAN_EXT_API zwaan_status_t zwaan_diffusion_load(
    const char *                     model_path,
    const zwaan_diffusion_params_t * params,
    zwaan_diffusion_context_t **     out_ctx);

ZWAAN_EXT_API void zwaan_diffusion_free(zwaan_diffusion_context_t * ctx);

ZWAAN_EXT_API zwaan_status_t zwaan_diffusion_get_info(
    const zwaan_diffusion_context_t * ctx,
    zwaan_diffusion_info_t *          out_info);

/* Run one non-causal pass over tokens[0..n_tokens-1]; writes [n_tokens * vocab_size] floats. */
ZWAAN_EXT_API zwaan_status_t zwaan_diffusion_logits(
    zwaan_diffusion_context_t * ctx,
    const zwaan_token_t *       tokens,
    size_t                      n_tokens,
    float *                     out_logits,
    size_t                      out_logits_len);

/* One iterative masked-diffusion remasking step on params->canvas_tokens in place. */
ZWAAN_EXT_API zwaan_status_t zwaan_diffusion_step(
    zwaan_diffusion_context_t *           ctx,
    const zwaan_diffusion_step_params_t * params,
    zwaan_diffusion_step_result_t *       out_result);

#ifdef __cplusplus
}
#endif

#endif /* ZWAAN_DIFFUSION_H */
