#pragma once
/*
 * STRICTLY INTERNAL sampling & streaming stop-sequence filter ABI shared
 * between Rust (`zwaan-engine-core`), C++ (`libzwaan_native_core` /
 * `libzwaan_native_runtime`), and Python (`zwaan.native`).
 *
 * NEVER place this header in `include/` and NEVER export its symbols from
 * `libzwaan_native_engine` (47 public C99 ABI v1 symbols) or
 * `libzwaan_native_ext` (57 extension ABI symbols).
 */

#include "zwaan_internal_policy_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct zwaan_sampler_scratch zwaan_sampler_scratch_t;
typedef struct zwaan_stream_filter   zwaan_stream_filter_t;

typedef struct zwaan_sampling_config_c {
    float    temperature;
    int32_t  top_k;
    float    top_p;
    float    min_p;
    float    repeat_penalty;
    float    frequency_penalty;
    float    presence_penalty;
    int32_t  repeat_last_n;
    uint32_t seed;
} zwaan_sampling_config_c_t;

ZWAAN_INTERNAL_POLICY_API void zwaan_internal_pcg32_seed(
    uint64_t * state,
    uint64_t * inc,
    uint64_t   seed_val,
    uint64_t   stream_seq);

ZWAAN_INTERNAL_POLICY_API uint32_t zwaan_internal_pcg32_next_u32(
    uint64_t * state,
    uint64_t * inc);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_sampling_validate(
    const zwaan_sampling_config_c_t * cfg,
    char *                            err_buf,
    size_t                            err_cap);

ZWAAN_INTERNAL_POLICY_API zwaan_sampler_scratch_t * zwaan_internal_sampler_scratch_create(void);

ZWAAN_INTERNAL_POLICY_API void zwaan_internal_sampler_scratch_destroy(
    zwaan_sampler_scratch_t * scratch);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_sample_logits(
    const float *                     logits,
    size_t                            n_vocab,
    const zwaan_sampling_config_c_t * cfg,
    const int32_t *                   recent_tokens,
    size_t                            n_recent_tokens,
    uint64_t *                        rng_state,
    uint64_t *                        rng_inc,
    zwaan_sampler_scratch_t *         scratch,
    int32_t *                         out_token,
    char *                            err_buf,
    size_t                            err_cap);

ZWAAN_INTERNAL_POLICY_API zwaan_stream_filter_t * zwaan_internal_stream_filter_create(
    const char * const * stops,
    const size_t *       stop_lens,
    size_t               n_stops);

ZWAAN_INTERNAL_POLICY_API void zwaan_internal_stream_filter_destroy(
    zwaan_stream_filter_t * handle);

ZWAAN_INTERNAL_POLICY_API void zwaan_internal_stream_filter_reset(
    zwaan_stream_filter_t * handle);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_stream_filter_push(
    zwaan_stream_filter_t * handle,
    const uint8_t *         bytes,
    size_t                  len,
    const uint8_t **        out_ptr,
    size_t *                out_len,
    uint8_t *               out_stopped);

ZWAAN_INTERNAL_POLICY_API int32_t zwaan_internal_stream_filter_finish(
    zwaan_stream_filter_t * handle,
    const uint8_t **        out_ptr,
    size_t *                out_len,
    uint8_t *               out_stopped);

ZWAAN_INTERNAL_POLICY_API uint8_t zwaan_internal_stream_filter_matched_stop(
    const zwaan_stream_filter_t * handle,
    const uint8_t **              out_ptr,
    size_t *                      out_len);

ZWAAN_INTERNAL_POLICY_API uint8_t zwaan_internal_stream_filter_has_pending(
    const zwaan_stream_filter_t * handle);

#ifdef __cplusplus
}
#endif
