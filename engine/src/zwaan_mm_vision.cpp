// Zwaan Native Multimodal Sidecar: Pure-libggml Vision, Tiling, Projector & Conformer Encoders (D-ABI-2).
// Zero libmtmd / libllama / libgomp / libpython dependencies.

#include "zwaan_mm_internal.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::mm {

using zwaan::native::ArchKind;

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct GallocrGuard {
    ggml_gallocr_t g = nullptr;
    explicit GallocrGuard(ggml_backend_buffer_type_t buft) : g(ggml_gallocr_new(buft)) {}
    ~GallocrGuard() { if (g) { ggml_gallocr_free(g); } }
    GallocrGuard(const GallocrGuard &) = delete;
    GallocrGuard & operator=(const GallocrGuard &) = delete;
};

struct CtxGuard {
    ggml_context * c = nullptr;
    explicit CtxGuard(size_t bytes) {
        ggml_init_params p{bytes, nullptr, /*no_alloc=*/true};
        c = ggml_init(p);
    }
    ~CtxGuard() { if (c) { ggml_free(c); } }
    CtxGuard(const CtxGuard &) = delete;
    CtxGuard & operator=(const CtxGuard &) = delete;
};

MmResult fail_enc(zwaan_status_t st, const std::string & msg) {
    return MmResult{st, msg};
}

ggml_tensor * mm_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, bool rms, float eps) {
    ggml_tensor * y = rms ? ggml_rms_norm(ctx, x, eps) : ggml_norm(ctx, x, eps);
    if (w) { y = ggml_mul(ctx, y, w); }
    if (b) { y = ggml_add(ctx, y, b); }
    return y;
}

ggml_tensor * mm_linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) { y = ggml_add(ctx, y, b); }
    return y;
}

ggml_tensor * mm_act(ggml_context * ctx, ggml_tensor * x, const MmConfig & c) {
    if (c.use_silu_ffn) { return ggml_silu(ctx, x); }
    if (c.use_gelu_quick) { return ggml_gelu_quick(ctx, x); }
    return ggml_gelu(ctx, x);
}

ggml_tensor * mm_mha(
        ggml_context * ctx,
        ggml_tensor *  q,    // [d_head, n_head, n_q]
        ggml_tensor *  k,    // [d_head, n_head, n_kv]
        ggml_tensor *  v,    // [d_head, n_head, n_kv]
        ggml_tensor *  o_w,
        ggml_tensor *  o_b,
        ggml_tensor *  mask, // optional [n_kv, n_q, 1, 1]
        float          kq_scale) {
    const int64_t dh = q->ne[0];
    const int64_t nh = q->ne[1];
    const int64_t nq = q->ne[2];
    const int64_t nk = k->ne[2];
    ggml_tensor * q4 = ggml_view_4d(ctx, q, dh, nh, nq, 1, q->nb[1], q->nb[2], q->nb[2] * nq, 0);
    ggml_tensor * k4 = ggml_view_4d(ctx, k, dh, nh, nk, 1, k->nb[1], k->nb[2], k->nb[2] * nk, 0);
    ggml_tensor * v4 = ggml_view_4d(ctx, v, dh, nh, nk, 1, v->nb[1], v->nb[2], v->nb[2] * nk, 0);
    ggml_tensor * qp = ggml_permute(ctx, q4, 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx, k4, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, v4, 0, 2, 1, 3);
    ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);
    ggml_prec_set_acc(kq, GGML_PREC_F32);
    kq = ggml_soft_max_ext(ctx, kq, mask, kq_scale, 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq);
    ggml_tensor * flat = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), dh * nh, nq);
    return mm_linear(ctx, o_w, o_b, flat);
}

// Bilinear resize from RGB8 [H, W, 3] to normalized CHW F32 [dst_w, dst_h, 3] (x-fastest for GGML).
void resize_rgb8_to_chw_f32(
        const uint8_t *      src,
        int32_t              src_w,
        int32_t              src_h,
        int32_t              crop_x,
        int32_t              crop_y,
        int32_t              crop_w,
        int32_t              crop_h,
        int32_t              dst_w,
        int32_t              dst_h,
        const MmConfig &     c,
        float *              dst_chw) {
    const float sx = static_cast<float>(crop_w) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(crop_h) / static_cast<float>(dst_h);
    const size_t plane = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
    for (int32_t ch = 0; ch < 3; ++ch) {
        const float mean = c.image_mean[static_cast<size_t>(ch)];
        const float inv_std = 1.0f / std::max(1e-6f, c.image_std[static_cast<size_t>(ch)]);
        float * out = dst_chw + static_cast<size_t>(ch) * plane;
        for (int32_t y = 0; y < dst_h; ++y) {
            const float fy = std::clamp(static_cast<float>(crop_y) + (static_cast<float>(y) + 0.5f) * sy - 0.5f,
                                        0.0f, static_cast<float>(src_h - 1));
            const int32_t y0 = static_cast<int32_t>(std::floor(fy));
            const int32_t y1 = std::min(y0 + 1, src_h - 1);
            const float wy = fy - static_cast<float>(y0);
            for (int32_t x = 0; x < dst_w; ++x) {
                const float fx = std::clamp(static_cast<float>(crop_x) + (static_cast<float>(x) + 0.5f) * sx - 0.5f,
                                            0.0f, static_cast<float>(src_w - 1));
                const int32_t x0 = static_cast<int32_t>(std::floor(fx));
                const int32_t x1 = std::min(x0 + 1, src_w - 1);
                const float wx = fx - static_cast<float>(x0);
                auto px = [&](int32_t py, int32_t px_) -> float {
                    return static_cast<float>(src[(static_cast<size_t>(py) * static_cast<size_t>(src_w) + static_cast<size_t>(px_)) * 3u + static_cast<size_t>(ch)]) / 255.0f;
                };
                const float top = px(y0, x0) * (1.0f - wx) + px(y0, x1) * wx;
                const float bot = px(y1, x0) * (1.0f - wx) + px(y1, x1) * wx;
                const float val = top * (1.0f - wy) + bot * wy;
                out[static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)] = (val - mean) * inv_std;
            }
        }
    }
}

// Bilinearly resample learned positional embedding table [embd, n_src_rows] to [embd, n_dst_rows].
std::vector<float> resample_pos_embd(
        const ggml_tensor * pos_w,
        int64_t             embd,
        int64_t             n_dst_rows,
        bool                has_cls) {
    const int64_t n_src_rows = pos_w->ne[1];
    std::vector<float> src(static_cast<size_t>(embd * n_src_rows));
    ggml_backend_tensor_get(pos_w, src.data(), 0, src.size() * sizeof(float));
    if (n_src_rows == n_dst_rows) { return src; }
    std::vector<float> dst(static_cast<size_t>(embd * n_dst_rows), 0.0f);
    const int64_t cls_off = has_cls ? 1 : 0;
    if (has_cls && n_src_rows > 0 && n_dst_rows > 0) {
        std::memcpy(dst.data(), src.data(), static_cast<size_t>(embd) * sizeof(float));
    }
    const int64_t src_p = std::max<int64_t>(1, n_src_rows - cls_off);
    const int64_t dst_p = std::max<int64_t>(1, n_dst_rows - cls_off);
    for (int64_t i = 0; i < dst_p; ++i) {
        const float f = (dst_p > 1 && src_p > 1)
            ? static_cast<float>(i) * static_cast<float>(src_p - 1) / static_cast<float>(dst_p - 1)
            : 0.0f;
        const int64_t i0 = std::min(static_cast<int64_t>(std::floor(f)), src_p - 1);
        const int64_t i1 = std::min(i0 + 1, src_p - 1);
        const float w = f - static_cast<float>(i0);
        const float * r0 = src.data() + static_cast<size_t>(cls_off + i0) * static_cast<size_t>(embd);
        const float * r1 = src.data() + static_cast<size_t>(cls_off + i1) * static_cast<size_t>(embd);
        float * out = dst.data() + static_cast<size_t>(cls_off + i) * static_cast<size_t>(embd);
        for (int64_t d = 0; d < embd; ++d) {
            out[d] = r0[d] * (1.0f - w) + r1[d] * w;
        }
    }
    return dst;
}

struct TileRect { int32_t x = 0, y = 0, w = 0, h = 0; };

std::vector<TileRect> compute_dynamic_tiles(
        int32_t src_w, int32_t src_h, int32_t tile_sz, uint32_t max_tiles, bool supports_tiling) {
    if (!supports_tiling || (src_w <= tile_sz && src_h <= tile_sz) || max_tiles <= 1) {
        return {TileRect{0, 0, src_w, src_h}};
    }
    const double aspect = static_cast<double>(src_w) / static_cast<double>(std::max(1, src_h));
    int32_t best_gx = 1, best_gy = 1;
    double best_err = 1e9;
    const int32_t cap = static_cast<int32_t>(std::min<uint32_t>(max_tiles, 16u));
    for (int32_t gx = 1; gx <= cap; ++gx) {
        for (int32_t gy = 1; gy <= cap; ++gy) {
            if (gx * gy > cap || gx * gy < 2) { continue; }
            const double err = std::fabs(std::log((static_cast<double>(gx) / static_cast<double>(gy)) / std::max(0.01, aspect)));
            if (err < best_err) { best_err = err; best_gx = gx; best_gy = gy; }
        }
    }
    std::vector<TileRect> tiles;
    const int32_t tw = std::max(1, src_w / best_gx);
    const int32_t th = std::max(1, src_h / best_gy);
    for (int32_t gy = 0; gy < best_gy; ++gy) {
        for (int32_t gx = 0; gx < best_gx; ++gx) {
            const int32_t x0 = gx * tw;
            const int32_t y0 = gy * th;
            const int32_t rw = (gx + 1 == best_gx) ? (src_w - x0) : tw;
            const int32_t rh = (gy + 1 == best_gy) ? (src_h - y0) : th;
            tiles.push_back(TileRect{x0, y0, rw, rh});
        }
    }
    return tiles;
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) { if (!std::isfinite(x)) { return false; } }
    return true;
}

// Helper for 2x2 / merge^2 spatial patch unshuffle/merge: [C, px*py] -> [C*m*m, (px/m)*(py/m)].
ggml_tensor * spatial_merge_grid(
        ggml_context * ctx, ggml_tensor * cur, int64_t embd, int64_t px, int64_t py, int64_t m) {
    if (m <= 1) { return cur; }
    ggml_tensor * g = ggml_reshape_4d(ctx, cur, embd * m, px / m, py, 1);
    g = ggml_reshape_4d(ctx, g, embd * m, px / m, m, py / m);
    g = ggml_permute(ctx, g, 0, 2, 1, 3);
    return ggml_cont_2d(ctx, g, embd * m * m, (px / m) * (py / m));
}

// Encode a single normalized tile (or video clip) through the pure-libggml ViT + projector graph.
MmResult run_single_tile(
        zwaan_mm_context_t *       mm,
        const float *              chw_frames,   // [tile_w * tile_h * 3 * n_frames]
        int32_t                    tile_w,
        int32_t                    tile_h,
        int32_t                    n_frames,
        std::vector<float> &       out_embds,    // appended
        std::vector<float> &       out_ds,       // appended (deepstack)
        std::vector<int32_t> &     out_vq_ids,   // appended (chameleon)
        std::vector<float> &       out_cross_k,  // appended (mllama)
        std::vector<float> &       out_cross_v,  // appended (mllama)
        int32_t &                  out_n_tokens,
        int32_t &                  out_gh,
        int32_t &                  out_gw) {
    const auto & M = *mm->model;
    const auto & c = M.cfg;
    const int64_t ps = c.patch_size;
    const int64_t tps = c.temporal_patch_size;
    const int64_t px = tile_w / ps;
    const int64_t py = tile_h / ps;
    const int64_t merge = c.spatial_merge;
    if (px <= 0 || py <= 0 || (merge > 1 && ((px % merge) != 0 || (py % merge) != 0))) {
        return fail_enc(ZWAAN_STATUS_INVALID_ARGUMENT, "tile patch grid invalid or not divisible by spatial_merge");
    }
    const int64_t n_spatial = px * py;
    const int64_t n_pos = n_spatial + (c.use_cls_token ? 1 : 0);
    const int64_t eff_frames = (tps > 1) ? std::max<int64_t>(tps, n_frames) : 1;
    const bool use_3d_conv = (tps > 1 && ggml_n_dims(M.patch_embd_w) == 4 &&
                              M.patch_embd_w->ne[0] == ps && M.patch_embd_w->ne[1] == ps &&
                              M.patch_embd_w->ne[2] == tps &&
                              M.patch_embd_w->ne[3] == c.n_embd_vis * c.n_channels);

    const size_t max_nodes = std::max<size_t>(4096u, static_cast<size_t>(c.n_layers_vis) * 96u + 512u);
    const size_t ctx_bytes = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + (16ULL << 20);
    CtxGuard cg(ctx_bytes);
    if (!cg.c) { return fail_enc(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to create vision graph context"); }
    ggml_context * ctx = cg.c;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

    // 1. Patch embedding input (2D conv_2d, im2col, or 3D im2col_3d).
    ggml_tensor * inp_img_2d = nullptr;
    ggml_tensor * inp_vid_3d = nullptr;
    ggml_tensor * cur = nullptr;
    if (use_3d_conv) {
        inp_vid_3d = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tile_w, tile_h, eff_frames, c.n_channels);
        ggml_set_name(inp_vid_3d, "inp_vid_3d");
        ggml_set_input(inp_vid_3d);
        ggml_tensor * im = ggml_im2col_3d(ctx, M.patch_embd_w, inp_vid_3d, c.n_channels,
                                          static_cast<int>(ps), static_cast<int>(ps), static_cast<int>(tps),
                                          0, 0, 0, 1, 1, 1, GGML_TYPE_F32);
        const int64_t k_flat = ps * ps * tps * c.n_channels;
        ggml_tensor * w2d = ggml_reshape_2d(ctx, M.patch_embd_w, k_flat, c.n_embd_vis);
        ggml_tensor * im2d = ggml_reshape_2d(ctx, im, k_flat, n_spatial);
        cur = ggml_mul_mat(ctx, w2d, im2d);
    } else if (ggml_n_dims(M.patch_embd_w) == 4 && M.patch_embd_w->ne[2] == c.n_channels &&
               M.patch_embd_w->ne[3] == c.n_embd_vis) {
        inp_img_2d = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tile_w, tile_h, c.n_channels, 1);
        ggml_set_name(inp_img_2d, "inp_img_2d");
        ggml_set_input(inp_img_2d);
        ggml_tensor * conv = ggml_conv_2d(ctx, M.patch_embd_w, inp_img_2d,
                                          static_cast<int>(ps), static_cast<int>(ps), 0, 0, 1, 1);
        // [px, py, C, 1] -> [C, px*py]
        cur = ggml_cont_2d(ctx, ggml_permute(ctx, conv, 1, 2, 0, 3), c.n_embd_vis, n_spatial);
    } else {
        // Fallback 2D patch linear projection from unfolded flattened patches [ps*ps*C, n_spatial].
        const int64_t patch_dim = ps * ps * c.n_channels;
        inp_img_2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, patch_dim, n_spatial);
        ggml_set_name(inp_img_2d, "inp_patches");
        ggml_set_input(inp_img_2d);
        cur = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, M.patch_embd_w, patch_dim, c.n_embd_vis), inp_img_2d);
    }
    if (M.patch_embd_b) { cur = ggml_add(ctx, cur, M.patch_embd_b); }

    // 2. Optional CLS token prepended.
    if (c.use_cls_token && M.cls_embd) {
        ggml_tensor * cls = ggml_reshape_2d(ctx, M.cls_embd, c.n_embd_vis, 1);
        cur = ggml_concat(ctx, cls, cur, 1);
    }

    // 3. Learned absolute position embeddings (resampled if needed) or 2D Vision RoPE inputs.
    ggml_tensor * inp_pos_embd = nullptr;
    ggml_tensor * inp_rope_pos = nullptr;
    ggml_tensor * inp_wa_mask  = nullptr;
    if (!c.use_2d_rope && M.pos_embd) {
        inp_pos_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.n_embd_vis, n_pos);
        ggml_set_name(inp_pos_embd, "inp_pos_embd");
        ggml_set_input(inp_pos_embd);
        cur = ggml_add(ctx, cur, inp_pos_embd);
    }
    if (c.use_2d_rope) {
        inp_rope_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos * 4);
        ggml_set_name(inp_rope_pos, "inp_rope_pos");
        ggml_set_input(inp_rope_pos);
    }
    if (c.window_attn_pattern > 0) {
        inp_wa_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pos, n_pos, 1, 1);
        ggml_set_name(inp_wa_mask, "inp_wa_mask");
        ggml_set_input(inp_wa_mask);
    }

    // 4. Optional pre-LN + non-causal ViT / SigLIP transformer stack.
    if (M.pre_ln_w) {
        cur = mm_norm(ctx, cur, M.pre_ln_w, M.pre_ln_b, c.use_rms_norm_vis, c.norm_eps);
    }
    const int64_t dh = c.head_dim_vis;
    const int64_t nh = c.n_head_vis;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(dh));
    int rope_secs[GGML_MROPE_SECTIONS] = {static_cast<int>(dh / 4), static_cast<int>(dh / 4), 0, 0};

    std::vector<ggml_tensor *> ds_outputs;
    for (int64_t il = 0; il < c.n_layers_vis; ++il) {
        const auto & lw = M.vis_layers[static_cast<size_t>(il)];
        ggml_tensor * res = cur;
        ggml_tensor * h = mm_norm(ctx, cur, lw.ln1_w, lw.ln1_b, c.use_rms_norm_vis, c.norm_eps);
        ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr;
        if (lw.qkv_w) {
            ggml_tensor * qkv = mm_linear(ctx, lw.qkv_w, lw.qkv_b, h);
            const size_t es = ggml_element_size(qkv);
            q = ggml_view_3d(ctx, qkv, dh, nh, n_pos, es * dh, qkv->nb[1], 0);
            k = ggml_view_3d(ctx, qkv, dh, nh, n_pos, es * dh, qkv->nb[1], static_cast<size_t>(c.n_embd_vis) * es);
            v = ggml_view_3d(ctx, qkv, dh, nh, n_pos, es * dh, qkv->nb[1], static_cast<size_t>(2 * c.n_embd_vis) * es);
        } else {
            q = ggml_reshape_3d(ctx, mm_linear(ctx, lw.q_w, lw.q_b, h), dh, nh, n_pos);
            k = ggml_reshape_3d(ctx, mm_linear(ctx, lw.k_w, lw.k_b, h), dh, nh, n_pos);
            v = ggml_reshape_3d(ctx, mm_linear(ctx, lw.v_w, lw.v_b, h), dh, nh, n_pos);
        }
        if (c.use_2d_rope) {
            q = ggml_rope_multi(ctx, q, inp_rope_pos, nullptr, static_cast<int>(dh / 2), rope_secs,
                                GGML_ROPE_TYPE_VISION, 32768, c.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_rope_multi(ctx, k, inp_rope_pos, nullptr, static_cast<int>(dh / 2), rope_secs,
                                GGML_ROPE_TYPE_VISION, 32768, c.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        }
        const bool is_full = (c.window_attn_pattern <= 0) || (((il + 1) % c.window_attn_pattern) == 0);
        cur = ggml_add(ctx, res, mm_mha(ctx, q, k, v, lw.o_w, lw.o_b, is_full ? nullptr : inp_wa_mask, kq_scale));

        ggml_tensor * res2 = cur;
        h = mm_norm(ctx, cur, lw.ln2_w, lw.ln2_b, c.use_rms_norm_vis, c.norm_eps);
        ggml_tensor * ffn = nullptr;
        if (lw.ff_gate_w) {
            ggml_tensor * g = mm_act(ctx, mm_linear(ctx, lw.ff_gate_w, lw.ff_gate_b, h), c);
            ggml_tensor * u = mm_linear(ctx, lw.ff_up_w, lw.ff_up_b, h);
            ffn = mm_linear(ctx, lw.ff_down_w, lw.ff_down_b, ggml_mul(ctx, g, u));
        } else {
            ggml_tensor * u = mm_act(ctx, mm_linear(ctx, lw.ff_up_w, lw.ff_up_b, h), c);
            ffn = mm_linear(ctx, lw.ff_down_w, lw.ff_down_b, u);
        }
        cur = ggml_add(ctx, res2, ffn);

        // DeepStack intermediate layer extraction (qwen3vl, qwen3vlmoe).
        if (lw.ds_fc1_w && lw.ds_fc2_w) {
            ggml_tensor * ds_src = c.use_cls_token
                ? ggml_cont(ctx, ggml_view_2d(ctx, cur, c.n_embd_vis, n_spatial, cur->nb[1], cur->nb[1]))
                : cur;
            ggml_tensor * feat = spatial_merge_grid(ctx, ds_src, c.n_embd_vis, px, py, merge);
            feat = mm_norm(ctx, feat, lw.ds_norm_w, lw.ds_norm_b, false, c.norm_eps);
            feat = mm_linear(ctx, lw.ds_fc2_w, lw.ds_fc2_b, ggml_gelu(ctx, mm_linear(ctx, lw.ds_fc1_w, lw.ds_fc1_b, feat)));
            ggml_set_output(feat);
            ggml_build_forward_expand(gf, feat);
            ds_outputs.push_back(feat);
        }
    }

    if (M.post_ln_w) {
        cur = mm_norm(ctx, cur, M.post_ln_w, M.post_ln_b, c.use_rms_norm_vis, c.norm_eps);
    }
    if (c.drop_cls_after_vit && c.use_cls_token) {
        cur = ggml_cont(ctx, ggml_view_2d(ctx, cur, c.n_embd_vis, n_spatial, cur->nb[1], cur->nb[1]));
    }

    // 5. Architecture-specific projector / spatial compression / cross-KV / VQ codebook.
    ggml_tensor * inp_resamp_omega = nullptr;
    ggml_tensor * inp_resamp_ph = nullptr;
    ggml_tensor * inp_resamp_pw = nullptr;
    ggml_tensor * out_proj = nullptr;
    ggml_tensor * out_vq_idx = nullptr;
    std::vector<ggml_tensor *> out_ck, out_cv;

    int32_t out_gh_local = static_cast<int32_t>(py / merge);
    int32_t out_gw_local = static_cast<int32_t>(px / merge);

    if (c.projector == ZWAAN_MM_PROJ_MLP || c.projector == ZWAAN_MM_PROJ_MLP_NORM) {
        if (M.mm_pre_norm_w) { cur = mm_norm(ctx, cur, M.mm_pre_norm_w, M.mm_pre_norm_b, false, c.norm_eps); }
        cur = mm_linear(ctx, M.mm_0_w, M.mm_0_b, cur);
        if (c.projector == ZWAAN_MM_PROJ_MLP_NORM && M.mm_1_w) {
            cur = mm_norm(ctx, cur, M.mm_1_w, M.mm_1_b, false, c.norm_eps);
        }
        cur = ggml_gelu(ctx, cur);
        if (M.mm_2_w) { cur = mm_linear(ctx, M.mm_2_w, M.mm_2_b, cur); }
        else if (M.mm_1_w && c.projector == ZWAAN_MM_PROJ_MLP) { cur = mm_linear(ctx, M.mm_1_w, M.mm_1_b, cur); }
        if (M.mm_post_norm_w) { cur = mm_norm(ctx, cur, M.mm_post_norm_w, M.mm_post_norm_b, false, c.norm_eps); }
        out_proj = cur;
        out_gh_local = static_cast<int32_t>(py);
        out_gw_local = static_cast<int32_t>(px);
    } else if (c.projector == ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP || c.projector == ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP) {
        if (M.mm_pre_norm_w) {
            cur = mm_norm(ctx, cur, M.mm_pre_norm_w, M.mm_pre_norm_b, c.arch_kind == ArchKind::MmPixtral, c.norm_eps);
        }
        if (c.arch_kind == ArchKind::MmPixtral && M.mm_patch_merger_w && merge > 1) {
            ggml_tensor * g = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, cur, c.n_embd_vis, px, py), 2, 0, 1, 3));
            ggml_tensor * kern = ggml_view_3d(ctx, g, merge, merge, g->ne[2], 0, 0, 0);
            ggml_tensor * im = ggml_im2col(ctx, kern, g, static_cast<int>(merge), static_cast<int>(merge), 0, 0, 1, 1, true, GGML_TYPE_F32);
            cur = mm_linear(ctx, M.mm_patch_merger_w, nullptr, ggml_reshape_2d(ctx, im, im->ne[0], im->ne[1] * im->ne[2]));
        } else {
            cur = spatial_merge_grid(ctx, cur, c.n_embd_vis, px, py, merge);
        }
        cur = mm_linear(ctx, M.mm_0_w, M.mm_0_b, cur);
        if (M.mm_1_w) {
            cur = ggml_gelu(ctx, cur);
            cur = mm_linear(ctx, M.mm_1_w, M.mm_1_b, cur);
        }
        if (M.mm_2_w) {
            cur = ggml_gelu(ctx, cur);
            cur = mm_linear(ctx, M.mm_2_w, M.mm_2_b, cur);
        }
        if (c.arch_kind == ArchKind::MmPixtral && M.mm_img_break && out_gh_local > 1) {
            ggml_tensor * g3 = ggml_reshape_3d(ctx, cur, c.n_embd_out, out_gw_local, out_gh_local);
            ggml_tensor * brk = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, M.mm_img_break, c.n_embd_out, 1, 1),
                                               c.n_embd_out, 1, out_gh_local, 1);
            ggml_tensor * cat = ggml_concat(ctx, g3, brk, 1);
            const int64_t n_tot = static_cast<int64_t>(out_gw_local) * out_gh_local + (out_gh_local - 1);
            cur = ggml_cont_2d(ctx, ggml_view_2d(ctx, cat, c.n_embd_out, n_tot, ggml_row_size(cat->type, c.n_embd_out), 0),
                               c.n_embd_out, n_tot);
        }
        out_proj = cur;
    } else if (c.projector == ZWAAN_MM_PROJ_RESAMPLER) {
        const int64_t qdim = M.resampler_query->ne[0];
        const int64_t nq = M.resampler_query->ne[1];
        const int64_t rdh = (qdim % 4 == 0 && qdim >= 16) ? (qdim / 4) : qdim;
        const int64_t rnh = qdim / rdh;
        inp_resamp_omega = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, std::max<int64_t>(1, qdim / 4));
        inp_resamp_ph = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_spatial);
        inp_resamp_pw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_spatial);
        ggml_set_name(inp_resamp_omega, "resamp_omega"); ggml_set_input(inp_resamp_omega);
        ggml_set_name(inp_resamp_ph, "resamp_ph"); ggml_set_input(inp_resamp_ph);
        ggml_set_name(inp_resamp_pw, "resamp_pw"); ggml_set_input(inp_resamp_pw);

        ggml_tensor * ob = ggml_repeat_4d(ctx, inp_resamp_omega, inp_resamp_omega->ne[0], n_spatial, 1, 1);
        ggml_tensor * tx = ggml_mul(ctx, ob, inp_resamp_pw);
        ggml_tensor * ty = ggml_mul(ctx, ob, inp_resamp_ph);
        ggml_tensor * pe = ggml_concat(ctx,
            ggml_concat(ctx, ggml_sin(ctx, tx), ggml_cos(ctx, tx), 0),
            ggml_concat(ctx, ggml_sin(ctx, ty), ggml_cos(ctx, ty), 0), 0);

        ggml_tensor * qn = mm_norm(ctx, M.resampler_query, M.resampler_ln_q_w, M.resampler_ln_q_b, false, c.norm_eps);
        ggml_tensor * vn = mm_norm(ctx, mm_linear(ctx, M.resampler_kv_proj, nullptr, cur),
                                   M.resampler_ln_kv_w, M.resampler_ln_kv_b, false, c.norm_eps);
        ggml_tensor * kn = (pe->ne[0] == vn->ne[0]) ? ggml_add(ctx, vn, pe) : vn;
        ggml_tensor * rq = ggml_reshape_3d(ctx, mm_linear(ctx, M.resampler_q_w, M.resampler_q_b, qn), rdh, rnh, nq);
        ggml_tensor * rk = ggml_reshape_3d(ctx, mm_linear(ctx, M.resampler_k_w, M.resampler_k_b, kn), rdh, rnh, n_spatial);
        ggml_tensor * rv = ggml_reshape_3d(ctx, mm_linear(ctx, M.resampler_v_w, M.resampler_v_b, vn), rdh, rnh, n_spatial);
        ggml_tensor * attn = mm_mha(ctx, rq, rk, rv, M.resampler_o_w, M.resampler_o_b, nullptr,
                                    1.0f / std::sqrt(static_cast<float>(rdh)));
        attn = mm_norm(ctx, attn, M.resampler_ln_post_w, M.resampler_ln_post_b, false, c.norm_eps);
        out_proj = mm_linear(ctx, M.resampler_proj, nullptr, attn);
        out_gh_local = 1;
        out_gw_local = static_cast<int32_t>(nq);
    } else if (c.projector == ZWAAN_MM_PROJ_CONV2D_PERCEIVER) {
        if (M.mm_pre_norm_w) { cur = mm_norm(ctx, cur, M.mm_pre_norm_w, nullptr, true, c.norm_eps); }
        ggml_tensor * g = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, cur, c.n_embd_vis, px, py), 2, 0, 1, 3));
        g = ggml_conv_2d(ctx, M.mm_0_w, g, static_cast<int>(merge), static_cast<int>(merge), 0, 0, 1, 1);
        if (M.mm_0_b) { g = ggml_add(ctx, g, ggml_reshape_3d(ctx, M.mm_0_b, 1, 1, M.mm_0_b->ne[0])); }
        g = ggml_gelu(ctx, g);
        g = ggml_conv_2d(ctx, M.mm_1_w, g, 1, 1, 0, 0, 1, 1);
        if (M.mm_1_b) { g = ggml_add(ctx, g, ggml_reshape_3d(ctx, M.mm_1_b, 1, 1, M.mm_1_b->ne[0])); }
        const int64_t ow = g->ne[0], oh = g->ne[1], oc = g->ne[2];
        if (M.mm_img_newline) {
            ggml_tensor * nl = ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, M.mm_img_newline, 1, 1, oc, 1), 1, oh, oc, 1);
            g = ggml_concat(ctx, g, nl, 0);
        }
        cur = ggml_cont_2d(ctx, ggml_permute(ctx, g, 1, 2, 0, 3), oc, g->ne[0] * oh);
        cur = mm_linear(ctx, M.mm_2_w, M.mm_2_b, cur);
        if (M.mm_img_begin) { cur = ggml_concat(ctx, ggml_reshape_2d(ctx, M.mm_img_begin, c.n_embd_out, 1), cur, 1); }
        if (M.mm_img_end)   { cur = ggml_concat(ctx, cur, ggml_reshape_2d(ctx, M.mm_img_end, c.n_embd_out, 1), 1); }
        if (M.mm_post_norm_w) { cur = mm_norm(ctx, cur, M.mm_post_norm_w, nullptr, true, c.norm_eps); }
        out_proj = cur;
        out_gh_local = static_cast<int32_t>(oh);
        out_gw_local = static_cast<int32_t>(ow);
    } else if (c.projector == ZWAAN_MM_PROJ_AVG_POOL_PROJ) {
        ggml_tensor * g = ggml_cont_4d(ctx, ggml_transpose(ctx, cur), px, py, c.n_embd_vis, 1);
        if (merge > 1) {
            g = ggml_pool_2d(ctx, g, GGML_OP_POOL_AVG, static_cast<int>(merge), static_cast<int>(merge),
                             static_cast<int>(merge), static_cast<int>(merge), 0, 0);
        }
        const int64_t ow = g->ne[0], oh = g->ne[1];
        cur = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, g, ow * oh, c.n_embd_vis)));
        if (M.mm_pre_norm_w) { cur = mm_norm(ctx, cur, M.mm_pre_norm_w, nullptr, true, c.norm_eps); }
        out_proj = mm_linear(ctx, M.mm_0_w, M.mm_0_b, cur);
        out_gh_local = static_cast<int32_t>(oh);
        out_gw_local = static_cast<int32_t>(ow);
    } else if (c.projector == ZWAAN_MM_PROJ_CROSS_KV_PROJ) {
        const int64_t kv_dim = c.n_cross_head_kv * c.cross_head_dim;
        for (int64_t il = 0; il < c.n_cross_kv_layers; ++il) {
            ggml_tensor * kt = ggml_mul_mat(ctx, M.cross_k_proj[static_cast<size_t>(il)], cur);
            ggml_tensor * vt = ggml_mul_mat(ctx, M.cross_v_proj[static_cast<size_t>(il)], cur);
            ggml_set_output(kt); ggml_set_output(vt);
            ggml_build_forward_expand(gf, kt); ggml_build_forward_expand(gf, vt);
            out_ck.push_back(kt); out_cv.push_back(vt);
        }
        // Also emit mean-projected K summary [n_embd_out, n_tokens] or identity slice for view inspection.
        out_proj = (kv_dim == c.n_embd_out) ? out_ck[0] : ggml_view_2d(ctx, cur, std::min(c.n_embd_vis, c.n_embd_out), cur->ne[1], cur->nb[1], 0);
        out_gh_local = static_cast<int32_t>(py);
        out_gw_local = static_cast<int32_t>(px);
    } else if (c.projector == ZWAAN_MM_PROJ_VQ_CODEBOOK) {
        // Pure-libggml nearest-codeword quantization: argmax_k (2 * z.e_k - ||e_k||^2).
        ggml_tensor * z = ggml_mul_mat(ctx, M.vq_enc_proj, cur); // [d_vq, n_tokens]
        ggml_tensor * cb = M.vq_codebook;                        // [d_vq, K]
        ggml_tensor * dot = ggml_mul_mat(ctx, cb, z);            // [K, n_tokens]
        ggml_tensor * cb_norm = ggml_sum_rows(ctx, ggml_sqr(ctx, cb)); // [1, K]
        ggml_tensor * score = ggml_sub(ctx, ggml_scale(ctx, dot, 2.0f),
                                       ggml_reshape_2d(ctx, cb_norm, cb->ne[1], 1));
        out_vq_idx = ggml_argmax(ctx, score); // [n_tokens] I32
        out_proj = ggml_get_rows(ctx, cb, out_vq_idx); // [d_vq, n_tokens]
        ggml_set_output(out_vq_idx);
        ggml_build_forward_expand(gf, out_vq_idx);
        out_gh_local = static_cast<int32_t>(py);
        out_gw_local = static_cast<int32_t>(px);
    } else {
        return fail_enc(ZWAAN_STATUS_UNSUPPORTED, "unsupported multimodal projector type");
    }

    ggml_set_output(out_proj);
    ggml_build_forward_expand(gf, out_proj);

    GallocrGuard gag(ggml_backend_get_default_buffer_type(mm->cpu_backend));
    if (!gag.g || !ggml_gallocr_alloc_graph(gag.g, gf)) {
        return fail_enc(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to allocate vision compute graph");
    }

    // Upload inputs
    if (use_3d_conv) {
        std::vector<float> vid(static_cast<size_t>(tile_w) * static_cast<size_t>(tile_h) *
                               static_cast<size_t>(eff_frames) * static_cast<size_t>(c.n_channels), 0.0f);
        const size_t plane = static_cast<size_t>(tile_w) * static_cast<size_t>(tile_h);
        for (int64_t ch = 0; ch < c.n_channels; ++ch) {
            for (int64_t f = 0; f < eff_frames; ++f) {
                const int64_t sf = std::min<int64_t>(f, std::max<int64_t>(0, n_frames - 1));
                const float * src_p = chw_frames + (static_cast<size_t>(sf) * 3u + static_cast<size_t>(ch)) * plane;
                float * dst_p = vid.data() + (static_cast<size_t>(ch) * static_cast<size_t>(eff_frames) + static_cast<size_t>(f)) * plane;
                std::memcpy(dst_p, src_p, plane * sizeof(float));
            }
        }
        ggml_backend_tensor_set(inp_vid_3d, vid.data(), 0, vid.size() * sizeof(float));
    } else if (ggml_n_dims(M.patch_embd_w) == 4 && M.patch_embd_w->ne[2] == c.n_channels &&
               M.patch_embd_w->ne[3] == c.n_embd_vis) {
        ggml_backend_tensor_set(inp_img_2d, chw_frames, 0,
                                static_cast<size_t>(tile_w) * static_cast<size_t>(tile_h) *
                                static_cast<size_t>(c.n_channels) * sizeof(float));
    } else {
        std::vector<float> patches(static_cast<size_t>(ps * ps * c.n_channels * n_spatial));
        for (int64_t gy = 0; gy < py; ++gy) {
            for (int64_t gx = 0; gx < px; ++gx) {
                float * dst = patches.data() + static_cast<size_t>(gy * px + gx) * static_cast<size_t>(ps * ps * c.n_channels);
                size_t k = 0;
                for (int64_t ch = 0; ch < c.n_channels; ++ch) {
                    const float * plane = chw_frames + static_cast<size_t>(ch) * static_cast<size_t>(tile_w * tile_h);
                    for (int64_t ky = 0; ky < ps; ++ky) {
                        for (int64_t kx = 0; kx < ps; ++kx) {
                            dst[k++] = plane[static_cast<size_t>(gy * ps + ky) * static_cast<size_t>(tile_w) + static_cast<size_t>(gx * ps + kx)];
                        }
                    }
                }
            }
        }
        ggml_backend_tensor_set(inp_img_2d, patches.data(), 0, patches.size() * sizeof(float));
    }

    if (inp_pos_embd) {
        auto pe = resample_pos_embd(M.pos_embd, c.n_embd_vis, n_pos, c.use_cls_token);
        ggml_backend_tensor_set(inp_pos_embd, pe.data(), 0, pe.size() * sizeof(float));
    }
    if (inp_rope_pos) {
        std::vector<int32_t> rp(static_cast<size_t>(n_pos) * 4u, 0);
        for (int64_t i = 0; i < n_spatial; ++i) {
            const int64_t off = c.use_cls_token ? (i + 1) : i;
            rp[static_cast<size_t>(off)] = static_cast<int32_t>(i / px);             // y (h)
            rp[static_cast<size_t>(n_pos + off)] = static_cast<int32_t>(i % px);     // x (w)
        }
        ggml_backend_tensor_set(inp_rope_pos, rp.data(), 0, rp.size() * sizeof(int32_t));
    }
    if (inp_wa_mask) {
        std::vector<float> wm(static_cast<size_t>(n_pos * n_pos), -INFINITY);
        const int64_t win = std::max<int64_t>(1, merge * merge);
        for (int64_t q = 0; q < n_pos; ++q) {
            for (int64_t k = 0; k < n_pos; ++k) {
                if ((q / win) == (k / win)) { wm[static_cast<size_t>(q * n_pos + k)] = 0.0f; }
            }
        }
        ggml_backend_tensor_set(inp_wa_mask, wm.data(), 0, wm.size() * sizeof(float));
    }
    if (inp_resamp_omega) {
        const int64_t od = inp_resamp_omega->ne[0];
        std::vector<float> om(static_cast<size_t>(od)), ph(static_cast<size_t>(n_spatial)), pw(static_cast<size_t>(n_spatial));
        for (int64_t i = 0; i < od; ++i) {
            om[static_cast<size_t>(i)] = 1.0f / std::pow(10000.0f, static_cast<float>(i) / static_cast<float>(std::max<int64_t>(1, od)));
        }
        for (int64_t i = 0; i < n_spatial; ++i) {
            ph[static_cast<size_t>(i)] = static_cast<float>(i / px);
            pw[static_cast<size_t>(i)] = static_cast<float>(i % px);
        }
        ggml_backend_tensor_set(inp_resamp_omega, om.data(), 0, om.size() * sizeof(float));
        ggml_backend_tensor_set(inp_resamp_ph, ph.data(), 0, ph.size() * sizeof(float));
        ggml_backend_tensor_set(inp_resamp_pw, pw.data(), 0, pw.size() * sizeof(float));
    }

    mm_set_cpu_threads(mm->cpu_backend, mm->n_threads);
    const enum ggml_status cst = ggml_backend_graph_compute(mm->cpu_backend, gf);
    if (cst != GGML_STATUS_SUCCESS) {
        return fail_enc(ZWAAN_STATUS_INTERNAL_ERROR, "ggml_backend_graph_compute failed on vision graph");
    }

    const size_t n_out_el = static_cast<size_t>(ggml_nelements(out_proj));
    std::vector<float> proj_vals(n_out_el);
    ggml_backend_tensor_get(out_proj, proj_vals.data(), 0, n_out_el * sizeof(float));
    if (!all_finite(proj_vals)) {
        return fail_enc(ZWAAN_STATUS_INTERNAL_ERROR, "non-finite embeddings produced by vision encoder");
    }
    out_embds.insert(out_embds.end(), proj_vals.begin(), proj_vals.end());
    out_n_tokens = static_cast<int32_t>(out_proj->ne[1]);
    out_gh = out_gh_local;
    out_gw = out_gw_local;

    for (ggml_tensor * ds : ds_outputs) {
        const size_t nb = static_cast<size_t>(ggml_nelements(ds));
        std::vector<float> tmp(nb);
        ggml_backend_tensor_get(ds, tmp.data(), 0, nb * sizeof(float));
        if (!all_finite(tmp)) {
            return fail_enc(ZWAAN_STATUS_INTERNAL_ERROR, "non-finite DeepStack embeddings");
        }
        out_ds.insert(out_ds.end(), tmp.begin(), tmp.end());
    }
    if (out_vq_idx) {
        const size_t nvq = static_cast<size_t>(ggml_nelements(out_vq_idx));
        std::vector<int32_t> ids(nvq);
        ggml_backend_tensor_get(out_vq_idx, ids.data(), 0, nvq * sizeof(int32_t));
        for (int32_t & id : ids) {
            id = std::clamp(id, 0, static_cast<int32_t>(c.vq_codebook_size - 1)) + static_cast<int32_t>(c.vq_token_offset);
        }
        out_vq_ids.insert(out_vq_ids.end(), ids.begin(), ids.end());
    }
    for (size_t il = 0; il < out_ck.size(); ++il) {
        const size_t nb = static_cast<size_t>(ggml_nelements(out_ck[il]));
        std::vector<float> tk(nb), tv(nb);
        ggml_backend_tensor_get(out_ck[il], tk.data(), 0, nb * sizeof(float));
        ggml_backend_tensor_get(out_cv[il], tv.data(), 0, nb * sizeof(float));
        if (!all_finite(tk) || !all_finite(tv)) {
            return fail_enc(ZWAAN_STATUS_INTERNAL_ERROR, "non-finite mllama cross-KV tensors");
        }
        out_cross_k.insert(out_cross_k.end(), tk.begin(), tk.end());
        out_cross_v.insert(out_cross_v.end(), tv.begin(), tv.end());
    }
    return {};
}

// Compute deterministic Hann-windowed log-mel energy spectrogram [n_frames, n_mel] from mono PCM F32.
std::vector<float> compute_log_mel_f32(
        const float * pcm, int32_t n_samples, int32_t n_mel, int32_t & out_frames) {
    const int32_t win = std::max<int32_t>(16, std::min<int32_t>(64, n_samples));
    const int32_t hop = std::max<int32_t>(8, win / 2);
    out_frames = std::max<int32_t>(2, (n_samples >= win) ? (1 + (n_samples - win) / hop) : 2);
    std::vector<float> mel(static_cast<size_t>(out_frames) * static_cast<size_t>(n_mel), 0.0f);
    for (int32_t f = 0; f < out_frames; ++f) {
        const int32_t off = f * hop;
        for (int32_t m = 0; m < n_mel; ++m) {
            const float freq = static_cast<float>(m + 1) * kPi / static_cast<float>(std::max<int32_t>(1, n_mel + 1));
            float re = 0.0f, im = 0.0f;
            for (int32_t t = 0; t < win; ++t) {
                const int32_t idx = off + t;
                const float s = (idx < n_samples) ? pcm[idx] : 0.0f;
                const float w = 0.5f - 0.5f * std::cos(2.0f * kPi * static_cast<float>(t) / static_cast<float>(std::max(1, win - 1)));
                re += s * w * std::cos(freq * static_cast<float>(t));
                im -= s * w * std::sin(freq * static_cast<float>(t));
            }
            mel[static_cast<size_t>(f) * static_cast<size_t>(n_mel) + static_cast<size_t>(m)] =
                std::log1p(std::sqrt(re * re + im * im));
        }
    }
    return mel;
}

} // namespace

MmResult encode_vision_or_video(
        zwaan_mm_context_t *       mm,
        const zwaan_media_desc_t & desc,
        zwaan_media_embd_handle &  out) {
    const auto & c = mm->model->cfg;
    if (desc.n_channels != 3 || desc.width == 0 || desc.height == 0 || !desc.data) {
        return fail_enc(ZWAAN_STATUS_INVALID_ARGUMENT, "image/video requires n_channels=3, width>0, height>0, non-null data");
    }
    const int32_t depth = (desc.kind == ZWAAN_MEDIA_VIDEO_RGB8) ? static_cast<int32_t>(std::max<uint32_t>(1, desc.depth)) : 1;
    const uint64_t expected_bytes = mm_sat_mul(mm_sat_mul(desc.width, desc.height), mm_sat_mul(3u, static_cast<uint64_t>(depth)));
    if (desc.data_bytes < expected_bytes || expected_bytes == 0) {
        return fail_enc(ZWAAN_STATUS_INVALID_ARGUMENT, "image/video data_bytes smaller than width*height*3*depth");
    }
    if (desc.width > 16384u || desc.height > 16384u || depth > 64) {
        return fail_enc(ZWAAN_STATUS_ADMISSION_REJECTED, "media dimensions exceed safety cap");
    }

    const int32_t tile_sz = static_cast<int32_t>(c.tile_size > 0 ? c.tile_size : c.image_size);
    const auto tiles = (desc.kind == ZWAAN_MEDIA_VIDEO_RGB8)
        ? std::vector<TileRect>{TileRect{0, 0, static_cast<int32_t>(desc.width), static_cast<int32_t>(desc.height)}}
        : compute_dynamic_tiles(static_cast<int32_t>(desc.width), static_cast<int32_t>(desc.height),
                                tile_sz, mm->max_tiles, c.supports_tiling);

    // Pre-flight VRAM/activation budget check BEFORE allocating GGML graph!
    const int64_t px = tile_sz / c.patch_size;
    const int64_t py = tile_sz / c.patch_size;
    const auto est = estimate_mm_memory(c, mm->model->weight_bytes, px, py,
                                        static_cast<int64_t>(tiles.size()) * depth, 0, 0);
    if (mm->max_media_vram_bytes > 0 && est.total_bytes > mm->max_media_vram_bytes) {
        return fail_enc(
            ZWAAN_STATUS_ADMISSION_REJECTED,
            "encode admission rejected: estimated " + std::to_string(est.total_bytes) +
            " bytes exceeds cap " + std::to_string(mm->max_media_vram_bytes));
    }

    const auto * rgb = static_cast<const uint8_t *>(desc.data);
    std::vector<float> chw(static_cast<size_t>(tile_sz) * static_cast<size_t>(tile_sz) * 3u * static_cast<size_t>(depth));
    std::vector<float> all_embds, all_ds, all_ck, all_cv;
    std::vector<int32_t> all_vq;
    int32_t total_tokens = 0, last_gh = 1, last_gw = 1;

    for (const auto & tr : tiles) {
        for (int32_t f = 0; f < depth; ++f) {
            const uint8_t * frame = rgb + static_cast<size_t>(f) * static_cast<size_t>(desc.width) * static_cast<size_t>(desc.height) * 3u;
            resize_rgb8_to_chw_f32(frame, static_cast<int32_t>(desc.width), static_cast<int32_t>(desc.height),
                                   tr.x, tr.y, tr.w, tr.h, tile_sz, tile_sz, c,
                                   chw.data() + static_cast<size_t>(f) * static_cast<size_t>(tile_sz) * static_cast<size_t>(tile_sz) * 3u);
        }
        int32_t nt = 0, gh = 1, gw = 1;
        auto er = run_single_tile(mm, chw.data(), tile_sz, tile_sz, depth,
                                  all_embds, all_ds, all_vq, all_ck, all_cv, nt, gh, gw);
        if (!er) { return er; }
        total_tokens += nt;
        last_gh = gh;
        last_gw = gw;
    }

    out = zwaan_media_embd_handle{};
    out.n_tokens = total_tokens;
    out.n_embd = static_cast<int32_t>(c.n_embd_out);
    out.n_deepstack_layers = static_cast<int32_t>(c.n_deepstack_layers);
    out.grid_t = static_cast<int32_t>(tiles.size()) * std::max<int32_t>(1, depth / static_cast<int32_t>(c.temporal_patch_size));
    out.grid_h = last_gh;
    out.grid_w = last_gw;
    out.data = std::move(all_embds);
    if (!all_ds.empty()) {
        out.data.insert(out.data.end(), all_ds.begin(), all_ds.end());
    }
    if (!all_vq.empty()) {
        out.is_vq_discrete = true;
        out.vq_token_ids = std::move(all_vq);
    }
    if (!all_ck.empty()) {
        out.has_cross_kv = true;
        out.n_cross_layers = static_cast<int32_t>(c.n_cross_kv_layers);
        out.n_cross_head_kv = static_cast<int32_t>(c.n_cross_head_kv);
        out.cross_head_dim = static_cast<int32_t>(c.cross_head_dim);
        out.cross_k = std::move(all_ck);
        out.cross_v = std::move(all_cv);
    }
    if (c.fusion == ZWAAN_MM_FUSION_MROPE_3D || c.fusion == ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK) {
        out.mrope_pos_thw.resize(static_cast<size_t>(total_tokens) * 3u, 0);
        const int32_t gw = std::max(1, last_gw);
        const int32_t gh = std::max(1, last_gh);
        for (int32_t i = 0; i < total_tokens; ++i) {
            const int32_t tile_idx = i / (gw * gh);
            const int32_t rem = i % (gw * gh);
            out.mrope_pos_thw[static_cast<size_t>(i) * 3u + 0u] = tile_idx;
            out.mrope_pos_thw[static_cast<size_t>(i) * 3u + 1u] = rem / gw;
            out.mrope_pos_thw[static_cast<size_t>(i) * 3u + 2u] = rem % gw;
        }
    }
    return {};
}

MmResult encode_audio_conformer(
        zwaan_mm_context_t *       mm,
        const zwaan_media_desc_t & desc,
        zwaan_media_embd_handle &  out) {
    const auto & M = *mm->model;
    const auto & c = M.cfg;
    if (!c.has_audio || !mm->enable_audio) {
        return fail_enc(ZWAAN_STATUS_UNSUPPORTED, "audio Conformer encoder unavailable or disabled on this mmproj");
    }
    if (desc.n_channels != 1 || desc.width == 0 || !desc.data || desc.data_bytes < static_cast<size_t>(desc.width) * sizeof(float)) {
        return fail_enc(ZWAAN_STATUS_INVALID_ARGUMENT, "audio PCM requires n_channels=1, width>0 samples, valid float buffer");
    }

    int32_t n_frames = 0;
    auto mel = compute_log_mel_f32(static_cast<const float *>(desc.data), static_cast<int32_t>(desc.width),
                                   static_cast<int32_t>(c.n_mel_bins), n_frames);
    if (!all_finite(mel)) {
        return fail_enc(ZWAAN_STATUS_INVALID_ARGUMENT, "input PCM audio contains non-finite values");
    }

    const auto est = estimate_mm_memory(c, M.weight_bytes, 0, 0, 1, n_frames, 0);
    if (mm->max_media_vram_bytes > 0 && est.total_bytes > mm->max_media_vram_bytes) {
        return fail_enc(ZWAAN_STATUS_ADMISSION_REJECTED, "audio Conformer admission rejected: exceeds max_media_vram_bytes");
    }

    CtxGuard cg(16ULL << 20);
    if (!cg.c) { return fail_enc(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to create audio graph context"); }
    ggml_context * ctx = cg.c;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);

    // Input mel spectrogram [n_mel, n_frames] -> Conv2d subsampling (stride 2 on time).
    ggml_tensor * inp_mel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.n_mel_bins, n_frames, 1, 1);
    ggml_set_name(inp_mel, "inp_mel");
    ggml_set_input(inp_mel);

    ggml_tensor * cur = ggml_conv_2d(ctx, M.aud_sub_w, inp_mel, 1, 2, 1, 1, 1, 1);
    if (M.aud_sub_b) { cur = ggml_add(ctx, cur, ggml_reshape_3d(ctx, M.aud_sub_b, 1, 1, M.aud_sub_b->ne[0])); }
    cur = ggml_relu(ctx, cur);
    const int64_t sub_f = cur->ne[0] * cur->ne[2];
    const int64_t t_steps = cur->ne[1];
    cur = ggml_cont_2d(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3), sub_f, t_steps);
    cur = mm_linear(ctx, M.aud_proj_w, M.aud_proj_b, cur); // [n_embd_aud, t_steps]

    const int64_t dh = c.head_dim_aud;
    const int64_t nh = c.n_head_aud;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(dh));

    for (int64_t il = 0; il < c.n_layers_aud; ++il) {
        const auto & l = M.aud_layers[static_cast<size_t>(il)];
        // 0.5x FFN1 (Macaron half-step)
        ggml_tensor * h = mm_norm(ctx, cur, l.ff1_norm_w, l.ff1_norm_b, false, 1e-5f);
        h = mm_linear(ctx, l.ff1_down_w, l.ff1_down_b, ggml_silu(ctx, mm_linear(ctx, l.ff1_up_w, l.ff1_up_b, h)));
        cur = ggml_add(ctx, cur, ggml_scale(ctx, h, 0.5f));

        // Self-attention
        h = mm_norm(ctx, cur, l.attn_norm_w, l.attn_norm_b, false, 1e-5f);
        ggml_tensor * q = ggml_reshape_3d(ctx, mm_linear(ctx, l.q_w, l.q_b, h), dh, nh, t_steps);
        ggml_tensor * k = ggml_reshape_3d(ctx, mm_linear(ctx, l.k_w, l.k_b, h), dh, nh, t_steps);
        ggml_tensor * v = ggml_reshape_3d(ctx, mm_linear(ctx, l.v_w, l.v_b, h), dh, nh, t_steps);
        cur = ggml_add(ctx, cur, mm_mha(ctx, q, k, v, l.o_w, l.o_b, nullptr, kq_scale));

        // Depthwise Conformer conv module (PW1 + GLU sigmoid + im2col DW conv + SiLU + PW2)
        h = mm_norm(ctx, cur, l.conv_norm_w, l.conv_norm_b, false, 1e-5f);
        ggml_tensor * pw1 = mm_linear(ctx, l.conv_pw1_w, l.conv_pw1_b, h);
        const int64_t ae = c.n_embd_aud;
        ggml_tensor * val = ggml_cont(ctx, ggml_view_2d(ctx, pw1, ae, t_steps, pw1->nb[1], 0));
        ggml_tensor * gate = ggml_sigmoid(ctx, ggml_cont(ctx, ggml_view_2d(ctx, pw1, ae, t_steps, pw1->nb[1], static_cast<size_t>(ae) * sizeof(float))));
        ggml_tensor * xg = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul(ctx, val, gate))); // [t_steps, ae]
        const int64_t ck = l.conv_dw_w->ne[0];
        const int64_t pad = ck / 2;
        ggml_tensor * xpad = ggml_reshape_3d(ctx, xg, t_steps, 1, ae);
        ggml_tensor * ksh = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ck, 1);
        ggml_tensor * im = ggml_im2col(ctx, ksh, xpad, 1, 0, static_cast<int>(pad), 0, 1, 0, false, GGML_TYPE_F32);
        ggml_tensor * xim = ggml_reshape_3d(ctx, im, ck, t_steps, ae);
        ggml_tensor * wdw = ggml_reshape_3d(ctx, l.conv_dw_w, ck, 1, ae);
        ggml_tensor * ydw = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, wdw, xim), 2, 1, 0, 3)), ae, t_steps);
        if (l.conv_dw_b) { ydw = ggml_add(ctx, ydw, l.conv_dw_b); }
        ydw = ggml_silu(ctx, ydw);
        cur = ggml_add(ctx, cur, mm_linear(ctx, l.conv_pw2_w, l.conv_pw2_b, ydw));

        // 0.5x FFN2 + output LN
        h = mm_norm(ctx, cur, l.ff2_norm_w, l.ff2_norm_b, false, 1e-5f);
        h = mm_linear(ctx, l.ff2_down_w, l.ff2_down_b, ggml_silu(ctx, mm_linear(ctx, l.ff2_up_w, l.ff2_up_b, h)));
        cur = mm_norm(ctx, ggml_add(ctx, cur, ggml_scale(ctx, h, 0.5f)), l.out_norm_w, l.out_norm_b, false, 1e-5f);
    }

    // Audio adapter MLP -> LLM embedding dim.
    cur = mm_linear(ctx, M.aud_mm_0_w, M.aud_mm_0_b, cur);
    if (M.aud_mm_1_w) {
        cur = ggml_gelu_erf(ctx, cur);
        cur = mm_linear(ctx, M.aud_mm_1_w, M.aud_mm_1_b, cur);
    }
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    GallocrGuard gag(ggml_backend_get_default_buffer_type(mm->cpu_backend));
    if (!gag.g || !ggml_gallocr_alloc_graph(gag.g, gf)) {
        return fail_enc(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to allocate audio Conformer graph");
    }
    ggml_backend_tensor_set(inp_mel, mel.data(), 0, mel.size() * sizeof(float));
    mm_set_cpu_threads(mm->cpu_backend, mm->n_threads);
    if (ggml_backend_graph_compute(mm->cpu_backend, gf) != GGML_STATUS_SUCCESS) {
        return fail_enc(ZWAAN_STATUS_INTERNAL_ERROR, "ggml_backend_graph_compute failed on Conformer audio graph");
    }

    const size_t n_el = static_cast<size_t>(ggml_nelements(cur));
    std::vector<float> vals(n_el);
    ggml_backend_tensor_get(cur, vals.data(), 0, n_el * sizeof(float));
    if (!all_finite(vals)) {
        return fail_enc(ZWAAN_STATUS_INTERNAL_ERROR, "non-finite embeddings produced by Conformer audio encoder");
    }
    out = zwaan_media_embd_handle{};
    out.n_tokens = static_cast<int32_t>(cur->ne[1]);
    out.n_embd = static_cast<int32_t>(cur->ne[0]);
    out.grid_t = out.n_tokens;
    out.is_audio = true;
    out.data = std::move(vals);
    return {};
}

} // namespace zwaan::mm
