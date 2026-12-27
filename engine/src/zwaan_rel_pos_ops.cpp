// Zwaan Reusable Relative Position Bucket & Bias Ops (Z10-Final D-SUB-4 / #53).
// Zero llama.cpp dependencies (pure libggml compute ops).

#include "zwaan_rel_pos_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace zwaan::native::relpos {

int32_t relative_position_bucket(
        int32_t pos_q,
        int32_t pos_k,
        bool    bidirectional,
        int32_t num_buckets,
        int32_t max_distance) {
    if (num_buckets <= 1) { return 0; }
    int32_t rel = pos_k - pos_q;
    int32_t ret = 0;
    int32_t nb  = num_buckets;
    if (bidirectional) {
        nb /= 2;
        if (rel > 0) {
            ret += nb;
        } else {
            rel = -rel;
        }
    } else {
        rel = -std::min<int32_t>(rel, 0);
    }
    const int32_t max_exact = nb / 2;
    if (rel < max_exact) {
        ret += rel;
    } else {
        const float ratio = static_cast<float>(rel) / static_cast<float>(std::max<int32_t>(1, max_exact));
        const float denom = std::log(static_cast<float>(std::max<int32_t>(2, max_distance)) /
                                     static_cast<float>(std::max<int32_t>(1, max_exact)));
        const float frac  = (denom > 0.0f) ? (std::log(std::max(ratio, 1.0f)) / denom) : 0.0f;
        const int32_t off = max_exact + static_cast<int32_t>(frac * static_cast<float>(nb - max_exact));
        ret += std::min<int32_t>(off, nb - 1);
    }
    return std::clamp<int32_t>(ret, 0, num_buckets - 1);
}

void fill_rel_pos_buckets(
        const int32_t * q_positions,
        int32_t         n_tokens,
        const int32_t * k_positions,
        int32_t         n_kv,
        bool            bidirectional,
        int32_t         num_buckets,
        int32_t         max_distance,
        int32_t *       dst) {
    if (!q_positions || !k_positions || !dst || n_tokens <= 0 || n_kv <= 0) { return; }
    for (int32_t t = 0; t < n_tokens; ++t) {
        int32_t * row = dst + static_cast<size_t>(t) * static_cast<size_t>(n_kv);
        for (int32_t j = 0; j < n_kv; ++j) {
            if (k_positions[j] < 0) {
                row[j] = 0;
            } else {
                row[j] = relative_position_bucket(q_positions[t], k_positions[j], bidirectional, num_buckets, max_distance);
            }
        }
    }
}

void fill_causal_rel_distances(
        const int32_t * q_positions,
        int32_t         n_tokens,
        const int32_t * k_positions,
        int32_t         n_kv,
        int32_t         extent,
        int32_t *       dst) {
    if (!q_positions || !k_positions || !dst || n_tokens <= 0 || n_kv <= 0 || extent <= 0) { return; }
    for (int32_t t = 0; t < n_tokens; ++t) {
        int32_t * row = dst + static_cast<size_t>(t) * static_cast<size_t>(n_kv);
        const int32_t pq = q_positions[t];
        for (int32_t j = 0; j < n_kv; ++j) {
            const int32_t pk = k_positions[j];
            if (pk < 0 || pk > pq) {
                row[j] = extent;
            } else {
                const int32_t d = pq - pk;
                row[j] = (d < extent) ? d : extent;
            }
        }
    }
}

ggml_tensor * gather_t5_rel_bias(
        ggml_context * ctx,
        ggml_tensor *  attn_rel_b,
        ggml_tensor *  inp_buckets,
        bool           transposed) {
    if (!ctx || !attn_rel_b || !inp_buckets) { return nullptr; }
    const int64_t n_kv     = inp_buckets->ne[0];
    const int64_t n_tokens = inp_buckets->ne[1];
    ggml_tensor * table = transposed ? ggml_cont(ctx, ggml_transpose(ctx, attn_rel_b)) : attn_rel_b;
    const int64_t n_head = table->ne[0];
    ggml_tensor * flat_idx = ggml_reshape_1d(ctx, inp_buckets, n_kv * n_tokens);
    // [n_head, n_kv * n_tokens] -> [n_head, n_kv, n_tokens] -> permute -> [n_kv, n_tokens, n_head, 1]
    ggml_tensor * rows = ggml_get_rows(ctx, table, flat_idx);
    rows = ggml_reshape_4d(ctx, rows, n_head, n_kv, n_tokens, 1);
    return ggml_cont(ctx, ggml_permute(ctx, rows, 2, 0, 1, 3));
}

ggml_tensor * build_inkling_rel_bias(
        ggml_context * ctx,
        ggml_tensor *  attn_rel_bias,
        ggml_tensor *  Rcur,
        ggml_tensor *  inp_rel_idx,
        ggml_tensor *  sink_logits,
        int64_t        extent,
        int64_t        n_head,
        int64_t        n_tokens,
        int64_t        n_kv) {
    if (!ctx || !attn_rel_bias || !Rcur || !inp_rel_idx || extent <= 0 || n_head <= 0 || n_tokens <= 0 || n_kv <= 0) {
        return nullptr;
    }
    // Pad 1 zero sentinel column at distance=extent (matches inkling2.cpp:376).
    ggml_tensor * padded = ggml_pad(ctx, attn_rel_bias, 0, 1, 0, 0);          // [n_rel, extent + 1]
    ggml_tensor * score  = ggml_mul_mat(ctx, padded, Rcur);                   // [extent + 1, n_head, n_tokens]
    if (sink_logits) {
        score = ggml_sub(ctx, score, ggml_reshape_3d(ctx, sink_logits, 1, n_head, n_tokens));
    }
    // Transpose to [n_head, extent + 1, n_tokens] so ggml_get_rows indexes distance rows per token.
    ggml_tensor * score_ht = ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3));
    ggml_tensor * gathered = ggml_get_rows(ctx, score_ht, inp_rel_idx);       // [n_head, n_kv, n_tokens]
    // Permute to [n_kv, n_tokens, n_head, 1] matching kq = ggml_mul_mat(k_perm, q_perm).
    return ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, gathered, n_head, n_kv, n_tokens, 1), 2, 0, 1, 3));
}

} // namespace zwaan::native::relpos
