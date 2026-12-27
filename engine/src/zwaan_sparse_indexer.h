#pragma once
// Zwaan Reusable Non-Qwen Sparse Indexer Primitives (DSA, k-pool DSA, MSA block-sparse).
// Zero llama.cpp dependencies (pure libggml compute ops).
// Grounded in llama.cpp v240 deepseek32.cpp, deepseek4.cpp, glm-dsa.cpp, glm5-next.cpp,
// mistral-large4.cpp, hy-v4-flash.cpp, and minimax-m3.cpp.

#include "ggml.h"

#include <cstdint>

namespace zwaan::native::idx {

// Fill row-major orthonormal Sylvester Walsh-Hadamard matrix [dim, dim] when dim is a
// power of 2, or identity matrix otherwise.
void fill_hadamard_matrix(int64_t dim, float * dst);

// Pure-GGML Lightning Indexer score -> top-k additive attention mask [n_kv, n_tokens] F32.
// q_3d:      [idx_hd, idx_nh, n_tokens] (already RoPE'd if required)
// w_2d:      [idx_nh, n_tokens]         (already scaled by 1/sqrt(idx_hd * idx_nh) or SSMax)
// k_read_2d: [idx_hd, n_kv]             (after writing current step keys into state cache)
// rot_2d:    optional [idx_hd, idx_hd] Hadamard rotation matrix (applied to q & k)
// base_mask: [n_kv, n_tokens] F32 causal/SWA mask (0 valid, -inf invalid)
// top_k:     number of keys to retain per query token (returns base_mask if top_k <= 0 or >= n_kv)
// kpool:     if > 1, pools consecutive keys into groups of kpool before scoring & repeats mask
ggml_tensor * build_dsa_top_k_mask(
    ggml_context * ctx,
    ggml_tensor *  q_3d,
    ggml_tensor *  w_2d,
    ggml_tensor *  k_read_2d,
    ggml_tensor *  rot_2d,
    ggml_tensor *  base_mask,
    int64_t        top_k,
    int64_t        kpool,
    ggml_tensor *  kpool_val,
    ggml_tensor *  kpool_gate,
    ggml_tensor *  kpool_ape,
    ggml_tensor *  comp_norm,
    float          norm_eps);

// MSA block-sparse attention mask for minimax-m3.
// Pools q [hd, nh, nt] and k_read [hd, n_kv] over blocks of block_size, keeps top_k blocks
// plus local_blocks nearest causal blocks, returning additive mask [n_kv, n_tokens] F32.
ggml_tensor * build_msa_block_sparse_mask(
    ggml_context * ctx,
    ggml_tensor *  q_3d,
    ggml_tensor *  k_read_2d,
    ggml_tensor *  base_mask,
    int64_t        block_size,
    int64_t        top_k_blocks,
    int64_t        local_blocks);

} // namespace zwaan::native::idx
