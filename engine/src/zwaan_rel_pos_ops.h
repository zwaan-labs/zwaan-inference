// Zwaan Reusable Relative Position Bucket & Bias Ops (Z10-Final D-SUB-4 / #53).
// Zero llama.cpp dependencies (pure libggml compute ops).
#pragma once

#include "ggml.h"

#include <cstdint>

namespace zwaan::native::relpos {

// Standard T5/MT5 logarithmic relative position bucket (bidirectional or causal).
// - causal (bidirectional=false): maps (pos_q - pos_k) >= 0 into [0, num_buckets);
//   future keys (pos_k > pos_q) clamp to bucket 0.
// - bidirectional=true: splits num_buckets into negative/positive halves around 0.
int32_t relative_position_bucket(
    int32_t pos_q,
    int32_t pos_k,
    bool    bidirectional,
    int32_t num_buckets,
    int32_t max_distance);

// Fill host [n_kv, n_tokens] I32 bucket matrix for T5/encoder/decoder attention.
void fill_rel_pos_buckets(
    const int32_t * q_positions,
    int32_t         n_tokens,
    const int32_t * k_positions,
    int32_t         n_kv,
    bool            bidirectional,
    int32_t         num_buckets,
    int32_t         max_distance,
    int32_t *       dst);

// Fill host [n_kv, n_tokens] I32 Inkling relative distance indices:
// - valid causal pair with 0 <= (pos_q - pos_k) < extent -> (pos_q - pos_k)
// - out-of-range or future/invalid slot (k_positions[j] < 0) -> extent (sentinel row).
void fill_causal_rel_distances(
    const int32_t * q_positions,
    int32_t         n_tokens,
    const int32_t * k_positions,
    int32_t         n_kv,
    int32_t         extent,
    int32_t *       dst);

// Gather T5-style learned relative bias:
//   attn_rel_b: [n_head, num_buckets] (or [num_buckets, n_head] if transposed=true)
//   inp_buckets: [n_kv, n_tokens] I32
// Returns [n_kv, n_tokens, n_head, 1] F32 suitable for ggml_add before ggml_soft_max_ext.
ggml_tensor * gather_t5_rel_bias(
    ggml_context * ctx,
    ggml_tensor *  attn_rel_b,
    ggml_tensor *  inp_buckets,
    bool           transposed = false);

// Gather Inkling2 relative-position bias:
//   attn_rel_bias: [n_rel, extent] F32
//   Rcur:          [n_rel, n_head, n_tokens] F32
//   inp_rel_idx:   [n_kv, n_tokens] I32 values in [0, extent]
// Returns [n_kv, n_tokens, n_head, 1] F32 matching kq = mul_mat(k_perm, q_perm).
ggml_tensor * build_inkling_rel_bias(
    ggml_context * ctx,
    ggml_tensor *  attn_rel_bias,
    ggml_tensor *  Rcur,
    ggml_tensor *  inp_rel_idx,
    ggml_tensor *  sink_logits,
    int64_t        extent,
    int64_t        n_head,
    int64_t        n_tokens,
    int64_t        n_kv);

} // namespace zwaan::native::relpos
