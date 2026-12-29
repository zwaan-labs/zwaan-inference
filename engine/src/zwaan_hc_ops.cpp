// Zwaan Reusable Hyper-Connection Primitives (iHC & mHC / Sinkhorn).
// Zero llama.cpp dependencies (pure libggml compute ops).

#include "zwaan_hc_ops.h"

#include <algorithm>

namespace zwaan::native::hc {

namespace {

inline ggml_tensor * view_1d_off(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, ggml_row_size(t->type, i0));
}

inline ggml_tensor * view_2d_off(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], ggml_row_size(t->type, i0));
}

inline ggml_tensor * hc_affine(ggml_context * ctx, ggml_tensor * x, ggml_tensor * scale, ggml_tensor * base) {
    return ggml_add(ctx, ggml_mul(ctx, x, scale), base);
}

} // namespace

ggml_tensor * build_hc_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t hc = x->ne[1];
    const int64_t nt = x->ne[2];
    ggml_tensor * acc = ggml_view_2d(ctx, x, x->ne[0], nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, x->ne[0], nt, x->nb[2], s * x->nb[1]));
    }
    return ggml_scale(ctx, acc, 1.0f / static_cast<float>(hc));
}

ggml_tensor * build_hc_reduce(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weights) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];
    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh  = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], ih * x->nb[1]);
        ggml_tensor * wh  = ggml_view_2d(ctx, weights, 1, nt, weights->nb[1], ih * weights->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx, xh, wh);
        result = result ? ggml_add(ctx, result, cur) : cur;
    }
    return result;
}

HcPreOut build_ihc_pre(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  hc_fn,
        ggml_tensor *  hc_scale,
        ggml_tensor *  hc_base,
        float          hc_eps,
        float          hc_magnitude,
        float          norm_eps) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * flat      = ggml_reshape_2d(ctx, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx, flat, norm_eps);
    ggml_tensor * mixes     = ggml_mul_mat(ctx, hc_fn, flat_norm);

    ggml_tensor * scale_pre  = view_1d_off(ctx, hc_scale, 1, 0);
    ggml_tensor * scale_post = view_1d_off(ctx, hc_scale, 1, 1);
    ggml_tensor * base_pre   = view_1d_off(ctx, hc_base, hc, 0);
    ggml_tensor * base_post  = view_1d_off(ctx, hc_base, hc, hc);

    ggml_tensor * pre = view_2d_off(ctx, mixes, hc, nt, 0);
    pre = hc_affine(ctx, pre, scale_pre, base_pre);
    pre = ggml_sigmoid(ctx, pre);
    pre = ggml_scale_bias(ctx, pre, 1.0f, hc_eps);

    ggml_tensor * post = view_2d_off(ctx, mixes, hc, nt, hc);
    post = hc_affine(ctx, post, scale_post, base_post);
    post = ggml_sigmoid(ctx, post);
    post = ggml_scale_bias(ctx, post, hc_magnitude, hc_eps);

    return {build_hc_reduce(ctx, x, pre), post, nullptr};
}

ggml_tensor * build_ihc_post(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  residual,
        ggml_tensor *  post) {
    const int64_t n_embd = x->ne[0];
    const int64_t nt     = x->ne[1];
    const int64_t hc     = residual->ne[1];
    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        ggml_tensor * res_i  = ggml_view_2d(ctx, residual, n_embd, nt, residual->nb[2], i * residual->nb[1]);
        ggml_tensor * post_i = ggml_view_2d(ctx, post, 1, nt, post->nb[1], i * post->nb[0]);
        ggml_tensor * cur    = ggml_add(ctx, res_i, ggml_mul(ctx, x, post_i));
        cur = ggml_reshape_3d(ctx, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx, out, cur, 1) : cur;
    }
    return out;
}

ggml_tensor * build_mhc_sinkhorn(
        ggml_context * ctx,
        ggml_tensor *  comb,
        float          hc_eps,
        int64_t        sinkhorn_iters) {
    const int64_t iters = std::max<int64_t>(1, sinkhorn_iters);
    comb = ggml_soft_max(ctx, comb);
    comb = ggml_scale_bias(ctx, comb, 1.0f, hc_eps);

    auto norm_cols = [&]() {
        ggml_tensor * tr = ggml_cont(ctx, ggml_permute(ctx, comb, 1, 0, 2, 3));
        ggml_tensor * cs = ggml_sum_rows(ctx, tr);
        cs = ggml_scale_bias(ctx, cs, 1.0f, hc_eps);
        cs = ggml_permute(ctx, cs, 1, 0, 2, 3);
        comb = ggml_div(ctx, comb, cs);
    };
    auto norm_rows = [&]() {
        ggml_tensor * rs = ggml_sum_rows(ctx, comb);
        rs = ggml_scale_bias(ctx, rs, 1.0f, hc_eps);
        comb = ggml_div(ctx, comb, rs);
    };

    norm_cols();
    for (int64_t i = 1; i < iters; ++i) {
        norm_rows();
        norm_cols();
    }
    return comb;
}

HcPreOut build_mhc_pre(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  hc_fn,
        ggml_tensor *  hc_scale,
        ggml_tensor *  hc_base,
        float          hc_eps,
        int64_t        sinkhorn_iters,
        float          norm_eps) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * flat      = ggml_reshape_2d(ctx, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx, flat, norm_eps);
    ggml_tensor * mixes     = ggml_mul_mat(ctx, hc_fn, flat_norm);

    ggml_tensor * scale_pre  = view_1d_off(ctx, hc_scale, 1, 0);
    ggml_tensor * scale_post = view_1d_off(ctx, hc_scale, 1, 1);
    ggml_tensor * scale_comb = view_1d_off(ctx, hc_scale, 1, 2);
    ggml_tensor * base_pre   = view_1d_off(ctx, hc_base, hc, 0);
    ggml_tensor * base_post  = view_1d_off(ctx, hc_base, hc, hc);
    ggml_tensor * base_comb  = view_1d_off(ctx, hc_base, hc * hc, 2 * hc);

    ggml_tensor * pre = view_2d_off(ctx, mixes, hc, nt, 0);
    pre = hc_affine(ctx, pre, scale_pre, base_pre);
    pre = ggml_sigmoid(ctx, pre);
    pre = ggml_scale_bias(ctx, pre, 1.0f, hc_eps);

    ggml_tensor * post = view_2d_off(ctx, mixes, hc, nt, hc);
    post = hc_affine(ctx, post, scale_post, base_post);
    post = ggml_sigmoid(ctx, post);
    post = ggml_scale(ctx, post, 2.0f);

    ggml_tensor * comb = view_2d_off(ctx, mixes, hc * hc, nt, 2 * hc);
    comb = hc_affine(ctx, comb, scale_comb, base_comb);
    comb = ggml_reshape_3d(ctx, comb, hc, hc, nt);
    comb = build_mhc_sinkhorn(ctx, comb, hc_eps, sinkhorn_iters);

    return {build_hc_reduce(ctx, x, pre), post, comb};
}

ggml_tensor * build_mhc_post(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  residual,
        ggml_tensor *  post,
        ggml_tensor *  comb) {
    const int64_t n_embd = x->ne[0];
    const int64_t nt     = x->ne[1];
    const int64_t hc     = residual->ne[1];
    ggml_tensor * out = nullptr;
    for (int64_t dst = 0; dst < hc; ++dst) {
        ggml_tensor * post_dst = ggml_view_2d(ctx, post, 1, nt, post->nb[1], dst * post->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx, x, post_dst);
        for (int64_t src = 0; src < hc; ++src) {
            ggml_tensor * res_src = ggml_view_2d(ctx, residual, n_embd, nt, residual->nb[2], src * residual->nb[1]);
            ggml_tensor * c_sd = ggml_view_2d(ctx, comb, 1, nt, comb->nb[2],
                                              dst * comb->nb[0] + src * comb->nb[1]);
            cur = ggml_add(ctx, cur, ggml_mul(ctx, res_src, c_sd));
        }
        cur = ggml_reshape_3d(ctx, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx, out, cur, 1) : cur;
    }
    return out;
}

ggml_tensor * build_hc_head(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  hc_fn,
        ggml_tensor *  hc_scale,
        ggml_tensor *  hc_base,
        float          hc_eps,
        float          norm_eps) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];
    ggml_tensor * flat      = ggml_reshape_2d(ctx, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx, flat, norm_eps);
    ggml_tensor * mixes     = ggml_mul_mat(ctx, hc_fn, flat_norm);
    ggml_tensor * pre       = hc_affine(ctx, mixes, hc_scale, hc_base);
    pre = ggml_sigmoid(ctx, pre);
    pre = ggml_scale_bias(ctx, pre, 1.0f, hc_eps);
    return build_hc_reduce(ctx, x, pre);
}

} // namespace zwaan::native::hc
