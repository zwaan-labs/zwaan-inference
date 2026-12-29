// Zwaan Reusable Non-Qwen Sparse Indexer Primitives (DSA, k-pool DSA, MSA block-sparse).
// Zero llama.cpp dependencies (pure libggml compute ops).

#include "zwaan_sparse_indexer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace zwaan::native::idx {

namespace {

inline int parity_u64(uint64_t x) {
    int p = 0;
    while (x) {
        p ^= static_cast<int>(x & 1u);
        x >>= 1u;
    }
    return p;
}

ggml_tensor * apply_rot_if_present(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  rot_2d) {
    if (!rot_2d || rot_2d->ne[0] != x->ne[0] || rot_2d->ne[1] != x->ne[0]) {
        return x;
    }
    return ggml_mul_mat(ctx, rot_2d, x);
}

// Compute Lightning Indexer scores [n_keys, n_tokens] from q [hd, nh, nt], w [nh, nt], k [hd, n_keys].
ggml_tensor * compute_li_scores(
        ggml_context * ctx,
        ggml_tensor *  q_3d,
        ggml_tensor *  w_2d,
        ggml_tensor *  k_2d) {
    const int64_t nh     = q_3d->ne[1];
    const int64_t nt     = q_3d->ne[2];
    const int64_t n_keys = k_2d->ne[1];

    // k_2d: [hd, n_keys], q_3d: [hd, nh, nt] -> dots: [n_keys, nh, nt]
    ggml_tensor * dots = ggml_mul_mat(ctx, k_2d, q_3d);
    ggml_tensor * rel  = ggml_relu(ctx, dots);
    ggml_tensor * w_3d = ggml_reshape_3d(ctx, w_2d, 1, nh, nt);
    ggml_tensor * wrel = ggml_mul(ctx, rel, w_3d);
    ggml_tensor * perm = ggml_cont(ctx, ggml_permute(ctx, wrel, 1, 0, 2, 3)); // [nh, n_keys, nt]
    ggml_tensor * sums = ggml_sum_rows(ctx, perm);                            // [1, n_keys, nt]
    return ggml_reshape_2d(ctx, sums, n_keys, nt);
}

// Scatter 0.0f at selected indices [eff_k, nt] into -inf mask [n_keys, nt], then add base_mask.
ggml_tensor * scatter_top_k_mask(
        ggml_context * ctx,
        ggml_tensor *  scores,
        ggml_tensor *  base_mask,
        int64_t        top_k) {
    const int64_t n_keys = scores->ne[0];
    const int64_t nt     = scores->ne[1];
    if (top_k <= 0 || top_k >= n_keys) {
        return base_mask;
    }
    const int64_t eff_k = std::min<int64_t>(top_k, n_keys);
    ggml_tensor * topk_idx = ggml_cont(ctx, ggml_top_k(ctx, scores, static_cast<int>(eff_k))); // [eff_k, nt] I32

    ggml_tensor * dst_tmpl = ggml_reshape_3d(ctx, base_mask, 1, n_keys, nt);
    ggml_tensor * dst_inf  = ggml_fill(ctx, dst_tmpl, -INFINITY);
    ggml_tensor * z_tmpl   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, eff_k, nt);
    ggml_tensor * zeros    = ggml_fill(ctx, z_tmpl, 0.0f);
    ggml_tensor * out_3d   = ggml_set_rows(ctx, dst_inf, zeros, topk_idx);
    ggml_tensor * out_2d   = ggml_reshape_2d(ctx, out_3d, n_keys, nt);
    return ggml_add(ctx, out_2d, base_mask);
}

// Pool key rows [hd, n_kv] into [hd, n_pool] using optional learned value/gate/ape + comp_norm.
ggml_tensor * pool_indexer_keys(
        ggml_context * ctx,
        ggml_tensor *  k_2d,
        int64_t        n_pool,
        int64_t        kpool,
        ggml_tensor *  kpool_val,
        ggml_tensor *  kpool_gate,
        ggml_tensor *  kpool_ape,
        ggml_tensor *  comp_norm,
        float          norm_eps) {
    const int64_t hd = k_2d->ne[0];
    const int64_t n_full = n_pool * kpool;
    ggml_tensor * k_full = ggml_cont(ctx, ggml_view_2d(ctx, k_2d, hd, n_full, k_2d->nb[1], 0));
    ggml_tensor * pooled = nullptr;
    if (kpool_val && kpool_gate && kpool_ape) {
        ggml_tensor * val  = ggml_mul_mat(ctx, kpool_val, k_full);
        ggml_tensor * gate = ggml_mul_mat(ctx, kpool_gate, k_full);
        ggml_tensor * v3   = ggml_reshape_3d(ctx, val, hd, kpool, n_pool);
        ggml_tensor * g3   = ggml_reshape_3d(ctx, gate, hd, kpool, n_pool);
        if (kpool_ape->ne[0] == hd && kpool_ape->ne[1] == kpool) {
            g3 = ggml_add(ctx, g3, kpool_ape);
        }
        ggml_tensor * vp = ggml_cont(ctx, ggml_permute(ctx, v3, 1, 0, 2, 3)); // [kpool, hd, n_pool]
        ggml_tensor * gp = ggml_cont(ctx, ggml_permute(ctx, g3, 1, 0, 2, 3));
        ggml_tensor * wt = ggml_soft_max(ctx, gp);
        ggml_tensor * ps = ggml_sum_rows(ctx, ggml_mul(ctx, vp, wt));         // [1, hd, n_pool]
        pooled = ggml_cont_2d(ctx, ggml_permute(ctx, ps, 1, 0, 2, 3), hd, n_pool);
    } else {
        ggml_tensor * k3 = ggml_reshape_3d(ctx, k_full, hd, kpool, n_pool);
        ggml_tensor * kp = ggml_cont(ctx, ggml_permute(ctx, k3, 1, 0, 2, 3));
        ggml_tensor * ps = ggml_scale(ctx, ggml_sum_rows(ctx, kp), 1.0f / static_cast<float>(kpool));
        pooled = ggml_cont_2d(ctx, ggml_permute(ctx, ps, 1, 0, 2, 3), hd, n_pool);
    }
    if (comp_norm && comp_norm->ne[0] == hd) {
        pooled = ggml_mul(ctx, ggml_rms_norm(ctx, pooled, norm_eps), comp_norm);
    }
    return pooled;
}

} // namespace

void fill_hadamard_matrix(int64_t dim, float * dst) {
    if (dim <= 0 || !dst) { return; }
    const bool pow2 = (dim & (dim - 1)) == 0;
    if (!pow2) {
        for (int64_t r = 0; r < dim; ++r) {
            for (int64_t c = 0; c < dim; ++c) {
                dst[r * dim + c] = (r == c) ? 1.0f : 0.0f;
            }
        }
        return;
    }
    const float s = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int64_t r = 0; r < dim; ++r) {
        for (int64_t c = 0; c < dim; ++c) {
            const uint64_t bits = static_cast<uint64_t>(r) & static_cast<uint64_t>(c);
            dst[r * dim + c] = parity_u64(bits) ? -s : s;
        }
    }
}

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
        float          norm_eps) {
    if (!q_3d || !w_2d || !k_read_2d || !base_mask) {
        return base_mask;
    }
    const int64_t n_kv = k_read_2d->ne[1];
    const int64_t nt   = q_3d->ne[2];
    if (top_k <= 0 || top_k >= n_kv) {
        return base_mask;
    }

    ggml_tensor * qr = apply_rot_if_present(ctx, q_3d, rot_2d);
    ggml_tensor * kr = apply_rot_if_present(ctx, k_read_2d, rot_2d);

    // Pooled kpool path: score complete blocks of size kpool, expand selection mask back to tokens,
    // and always keep the incomplete trailing tokens visible via base_mask.
    if (kpool > 1 && n_kv >= kpool) {
        const int64_t n_pool = n_kv / kpool;
        const int64_t n_full = n_pool * kpool;
        const int64_t top_p  = std::max<int64_t>(1, top_k / kpool);
        if (top_p >= n_pool) {
            return base_mask;
        }
        ggml_tensor * kp = pool_indexer_keys(
            ctx, kr, n_pool, kpool, kpool_val, kpool_gate, kpool_ape, comp_norm, norm_eps);
        ggml_tensor * pscores = compute_li_scores(ctx, qr, w_2d, kp); // [n_pool, nt]

        // Pool validity mask: pool p is valid for query t iff token (p*kpool) is visible in base_mask.
        ggml_tensor * bm_full = ggml_view_3d(ctx, base_mask, kpool, n_pool, nt,
                                             ggml_row_size(base_mask->type, kpool), base_mask->nb[1], 0);
        ggml_tensor * bm_p0   = ggml_cont_2d(ctx, ggml_view_3d(ctx, bm_full, 1, n_pool, nt,
                                             bm_full->nb[1], bm_full->nb[2], 0), n_pool, nt);
        ggml_tensor * pscores_m = ggml_add(ctx, pscores, bm_p0);
        ggml_tensor * p_sel = scatter_top_k_mask(ctx, pscores_m, bm_p0, top_p); // [n_pool, nt]

        // Expand [n_pool, nt] -> [n_full, nt] by repeating each pool entry kpool times.
        ggml_tensor * p_exp = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, p_sel, 1, n_pool, nt),
                                             kpool, n_pool, nt, 1);
        ggml_tensor * m_full = ggml_reshape_2d(ctx, p_exp, n_full, nt);
        if (n_full < n_kv) {
            const int64_t n_tail = n_kv - n_full;
            ggml_tensor * m_tail = ggml_cont_2d(ctx, ggml_view_2d(ctx, base_mask, n_tail, nt,
                                                base_mask->nb[1], ggml_row_size(base_mask->type, n_full)),
                                                n_tail, nt);
            ggml_tensor * combined = ggml_concat(ctx, m_full, m_tail, 0);
            return ggml_add(ctx, combined, base_mask);
        }
        return ggml_add(ctx, m_full, base_mask);
    }

    ggml_tensor * scores = compute_li_scores(ctx, qr, w_2d, kr);
    scores = ggml_add(ctx, scores, base_mask);
    return scatter_top_k_mask(ctx, scores, base_mask, top_k);
}

ggml_tensor * build_msa_block_sparse_mask(
        ggml_context * ctx,
        ggml_tensor *  q_3d,
        ggml_tensor *  k_read_2d,
        ggml_tensor *  base_mask,
        int64_t        block_size,
        int64_t        top_k_blocks,
        int64_t        local_blocks) {
    if (!q_3d || !k_read_2d || !base_mask || block_size <= 1 || top_k_blocks <= 0) {
        return base_mask;
    }
    const int64_t hd   = q_3d->ne[0];
    const int64_t nh   = q_3d->ne[1];
    const int64_t nt   = q_3d->ne[2];
    const int64_t n_kv = k_read_2d->ne[1];
    const int64_t n_blk = n_kv / block_size;
    if (n_blk <= top_k_blocks + std::max<int64_t>(0, local_blocks)) {
        return base_mask;
    }
    const int64_t n_full = n_blk * block_size;

    // Mean-pool keys per block -> [hd, n_blk].
    ggml_tensor * k_pool = pool_indexer_keys(
        ctx, k_read_2d, n_blk, block_size, nullptr, nullptr, nullptr, nullptr, 1e-6f);
    // Max/mean-pool q across heads -> [hd, 1, nt] and score blocks.
    ggml_tensor * q_mean = ggml_scale(ctx, ggml_sum_rows(ctx,
        ggml_cont(ctx, ggml_permute(ctx, q_3d, 1, 0, 2, 3))), 1.0f / static_cast<float>(nh));
    q_mean = ggml_reshape_2d(ctx, q_mean, hd, nt);
    ggml_tensor * bscores = ggml_mul_mat(ctx, k_pool, q_mean); // [n_blk, nt]

    ggml_tensor * bm_full = ggml_view_3d(ctx, base_mask, block_size, n_blk, nt,
                                         ggml_row_size(base_mask->type, block_size), base_mask->nb[1], 0);
    ggml_tensor * bm_b0   = ggml_cont_2d(ctx, ggml_view_3d(ctx, bm_full, 1, n_blk, nt,
                                         bm_full->nb[1], bm_full->nb[2], 0), n_blk, nt);
    bscores = ggml_add(ctx, bscores, bm_b0);
    ggml_tensor * b_sel = scatter_top_k_mask(ctx, bscores, bm_b0, top_k_blocks);
    ggml_tensor * b_exp = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, b_sel, 1, n_blk, nt),
                                         block_size, n_blk, nt, 1);
    ggml_tensor * m_full = ggml_reshape_2d(ctx, b_exp, n_full, nt);
    if (n_full < n_kv) {
        const int64_t n_tail = n_kv - n_full;
        ggml_tensor * m_tail = ggml_cont_2d(ctx, ggml_view_2d(ctx, base_mask, n_tail, nt,
                                            base_mask->nb[1], ggml_row_size(base_mask->type, n_full)),
                                            n_tail, nt);
        ggml_tensor * combined = ggml_concat(ctx, m_full, m_tail, 0);
        return ggml_add(ctx, combined, base_mask);
    }
    return ggml_add(ctx, m_full, base_mask);
}

} // namespace zwaan::native::idx
