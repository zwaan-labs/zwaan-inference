// Zwaan Native Speculative Draft Sidecar — EAGLE-3 & Gemma-4 Assistant Step Graphs.
// Extracted from zwaan_spec_runner.cpp to keep every TU well below 750 lines.

#include "zwaan_spec_runner.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace zwaan::native::spec {

SpecStatus SpecDraftRunner::run_eagle3_step(
        SeqKv &         skv,
        const int32_t * tokens,
        const int32_t * positions,
        size_t          n_tokens,
        const float *   g_embd,
        float *         out_logits,
        size_t          out_logits_len,
        float *         out_h_next,
        size_t          out_h_next_len,
        std::string &   err_out) {
    const ggml_tensor * embd_src = tok_embd_ ? tok_embd_ : ext_tok_embd_;
    const ggml_tensor * out_src = output_ ? output_ : ext_output_;
    if (!embd_src || !out_src) {
        err_out = "EAGLE3 requires own or target-borrowed token_embd and output tensors";
        return SpecStatus::InvalidArgument;
    }
    const int32_t hd = info_.head_dim;
    const int32_t nh = info_.n_head;
    const int32_t nhkv = info_.n_head_kv;
    const int32_t ne = info_.n_embd;
    const int32_t kv_stride = nhkv * hd;
    int32_t max_pos = skv.n_used - 1;
    for (size_t i = 0; i < n_tokens; ++i) {
        if (positions[i] < 0 || positions[i] >= cfg_.n_ctx) {
            err_out = "EAGLE3 position out of draft n_ctx bounds";
            return SpecStatus::InvalidArgument;
        }
        max_pos = std::max(max_pos, positions[i]);
    }
    const int32_t n_kv_total = max_pos + 1;
    std::vector<float> embd_host;
    if (!detail::read_tok_embd_rows(embd_src, tokens, n_tokens, ne, embd_host, err_out)) {
        return SpecStatus::InvalidArgument;
    }
    std::vector<float> g_host(g_embd, g_embd + n_tokens * static_cast<size_t>(ne));
    std::vector<float> mask_host;
    detail::build_causal_mask_f32(n_tokens, positions, n_kv_total, 0, mask_host);
    const auto & lw = layers_[0];

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 128u + 8192u, nullptr, true});
    if (!ctx) { err_out = "ggml_init failed"; return SpecStatus::OutOfMemory; }
    ggml_tensor * inp_e = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, static_cast<int64_t>(n_tokens));
    ggml_tensor * inp_g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, static_cast<int64_t>(n_tokens));
    ggml_tensor * inp_p = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(n_tokens));
    ggml_tensor * e_n = detail::rms_norm_op(ctx, inp_e, lw.attn_norm, info_.rms_eps);
    ggml_tensor * g_n = detail::rms_norm_op(ctx, inp_g, lw.attn_norm_2, info_.rms_eps);
    ggml_tensor * cat = ggml_concat(ctx, e_n, g_n, 0);
    ggml_tensor * q_cur = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wq, cat), hd, nh, static_cast<int64_t>(n_tokens));
    ggml_tensor * k_cur = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wk, cat), hd, nhkv, static_cast<int64_t>(n_tokens));
    ggml_tensor * v_cur = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wv, cat), hd, nhkv, static_cast<int64_t>(n_tokens));
    // EAGLE-3 uses LLAMA_ROPE_TYPE_NORM (llama-model.cpp:3855) + optional YaRN scaling.
    const int32_t rdim = (info_.rope_dim > 0) ? info_.rope_dim : hd;
    q_cur = ggml_rope_ext(ctx, q_cur, inp_p, lw.rope_freqs, rdim, GGML_ROPE_TYPE_NORMAL,
                          info_.rope_n_ctx_orig, info_.rope_freq_base, info_.rope_freq_scale,
                          info_.rope_ext_factor, info_.rope_attn_factor, info_.rope_beta_fast, info_.rope_beta_slow);
    k_cur = ggml_rope_ext(ctx, k_cur, inp_p, lw.rope_freqs, rdim, GGML_ROPE_TYPE_NORMAL,
                          info_.rope_n_ctx_orig, info_.rope_freq_base, info_.rope_freq_scale,
                          info_.rope_ext_factor, info_.rope_attn_factor, info_.rope_beta_fast, info_.rope_beta_slow);
    ggml_tensor * inp_sa_c = ggml_cont(ctx, info_.norm_before_residual ? g_n : inp_g);
    std::vector<float> q_out(static_cast<size_t>(nh * hd) * n_tokens);
    std::vector<float> k_new(static_cast<size_t>(kv_stride) * n_tokens);
    std::vector<float> v_new(static_cast<size_t>(kv_stride) * n_tokens);
    std::vector<float> sa_out(static_cast<size_t>(ne) * n_tokens);
    ggml_backend_buffer_t b1 = ggml_backend_alloc_ctx_tensors(ctx, exec_be_);
    if (!b1) { ggml_free(ctx); err_out = "alloc failed for EAGLE3 stage 1"; return SpecStatus::OutOfMemory; }
    ggml_backend_tensor_set(inp_e, embd_host.data(), 0, embd_host.size() * sizeof(float));
    ggml_backend_tensor_set(inp_g, g_host.data(), 0, g_host.size() * sizeof(float));
    ggml_backend_tensor_set(inp_p, positions, 0, n_tokens * sizeof(int32_t));
    ggml_context * g1 = ggml_init({ggml_tensor_overhead() * 64u + ggml_graph_overhead() + 4096u, nullptr, true});
    ggml_cgraph * gf1 = ggml_new_graph(g1);
    ggml_build_forward_expand(gf1, q_cur);
    ggml_build_forward_expand(gf1, k_cur);
    ggml_build_forward_expand(gf1, v_cur);
    ggml_build_forward_expand(gf1, inp_sa_c);
    const ggml_status s1 = ggml_backend_graph_compute(exec_be_, gf1);
    if (s1 == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(q_cur, q_out.data(), 0, q_out.size() * sizeof(float));
        ggml_backend_tensor_get(k_cur, k_new.data(), 0, k_new.size() * sizeof(float));
        ggml_backend_tensor_get(v_cur, v_new.data(), 0, v_new.size() * sizeof(float));
        ggml_backend_tensor_get(inp_sa_c, sa_out.data(), 0, sa_out.size() * sizeof(float));
    }
    ggml_free(g1);
    ggml_backend_buffer_free(b1);
    ggml_free(ctx);
    if (s1 != GGML_STATUS_SUCCESS) { err_out = "EAGLE3 stage 1 compute failed"; return SpecStatus::InternalError; }

    for (size_t i = 0; i < n_tokens; ++i) {
        const size_t dst = static_cast<size_t>(positions[i]) * static_cast<size_t>(kv_stride);
        std::memcpy(skv.k[0].data() + dst, k_new.data() + i * static_cast<size_t>(kv_stride), static_cast<size_t>(kv_stride) * sizeof(float));
        std::memcpy(skv.v[0].data() + dst, v_new.data() + i * static_cast<size_t>(kv_stride), static_cast<size_t>(kv_stride) * sizeof(float));
    }
    skv.n_used = std::max(skv.n_used, n_kv_total);

    const size_t kv_elems = static_cast<size_t>(n_kv_total) * static_cast<size_t>(kv_stride);
    std::vector<float> k_all(skv.k[0].begin(), skv.k[0].begin() + static_cast<std::ptrdiff_t>(kv_elems));
    std::vector<float> v_all(skv.v[0].begin(), skv.v[0].begin() + static_cast<std::ptrdiff_t>(kv_elems));
    ggml_context * c2 = ggml_init({ggml_tensor_overhead() * 128u + 8192u, nullptr, true});
    ggml_tensor * qt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nh, static_cast<int64_t>(n_tokens));
    ggml_tensor * kt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nhkv, n_kv_total);
    ggml_tensor * vt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nhkv, n_kv_total);
    ggml_tensor * mt = ggml_new_tensor_2d(c2, GGML_TYPE_F32, n_kv_total, static_cast<int64_t>(n_tokens));
    ggml_tensor * st = ggml_new_tensor_2d(c2, GGML_TYPE_F32, ne, static_cast<int64_t>(n_tokens));
    ggml_tensor * qp = ggml_permute(c2, qt, 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(c2, kt, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_cont(c2, ggml_permute(c2, vt, 1, 2, 0, 3));
    ggml_tensor * kq = ggml_soft_max_ext(c2, ggml_mul_mat(c2, kp, qp), mt, 1.0f / std::sqrt(static_cast<float>(hd)), 0.0f);
    ggml_tensor * attn = ggml_cont_2d(c2, ggml_permute(c2, ggml_mul_mat(c2, vp, kq), 0, 2, 1, 3), hd * nh, static_cast<int64_t>(n_tokens));
    ggml_tensor * ffn_inp = ggml_add(c2, ggml_mul_mat(c2, lw.wo, attn), st);
    ggml_tensor * fn = detail::rms_norm_op(c2, ffn_inp, lw.ffn_norm, info_.rms_eps);
    ggml_tensor * ffn = ggml_mul_mat(c2, lw.ffn_down, ggml_mul(c2, ggml_silu(c2, ggml_mul_mat(c2, lw.ffn_gate, fn)), ggml_mul_mat(c2, lw.ffn_up, fn)));
    ggml_tensor * h_next = ggml_add(c2, ffn, ffn_inp);
    ggml_tensor * rn = detail::rms_norm_op(c2, h_next, output_norm_, info_.rms_eps);
    const bool direct_out = detail::tensor_matches_backend(out_src, exec_be_);
    std::vector<float> draft_lg(static_cast<size_t>(info_.n_draft_vocab) * n_tokens);
    std::vector<float> h_buf(static_cast<size_t>(ne) * n_tokens);
    std::vector<float> rn_buf;
    bool ok = false;
    if (direct_out) {
        ggml_tensor * lg = ggml_mul_mat(c2, const_cast<ggml_tensor *>(out_src), rn);
        ok = detail::compute_and_extract(
            exec_be_, c2, lg,
            {{qt, std::move(q_out)}, {kt, std::move(k_all)}, {vt, std::move(v_all)}, {mt, std::move(mask_host)}, {st, std::move(sa_out)}},
            {{lg, draft_lg.data()}, {h_next, h_buf.data()}},
            err_out, &pool_);
    } else {
        rn_buf.resize(static_cast<size_t>(ne) * n_tokens);
        ok = detail::compute_and_extract(
            exec_be_, c2, rn,
            {{qt, std::move(q_out)}, {kt, std::move(k_all)}, {vt, std::move(v_all)}, {mt, std::move(mask_host)}, {st, std::move(sa_out)}},
            {{rn, rn_buf.data()}, {h_next, h_buf.data()}},
            err_out, &pool_);
    }
    ggml_free(c2);
    if (!ok) { return SpecStatus::InternalError; }
    if (!direct_out &&
        !detail::project_external_output(out_src, rn_buf.data(), ne, n_tokens, draft_lg.data(), cpu_be_, ext_out_be_, &pool_, err_out)) {
        return SpecStatus::InternalError;
    }
    if (!detail::check_finite(draft_lg.data(), draft_lg.size()) || !detail::check_finite(h_buf.data(), h_buf.size())) {
        err_out = "non-finite EAGLE3 draft output";
        return SpecStatus::InternalError;
    }
    if (out_h_next) {
        if (out_h_next_len < h_buf.size()) { err_out = "out_h_next buffer too small"; return SpecStatus::InvalidArgument; }
        std::memcpy(out_h_next, h_buf.data(), h_buf.size() * sizeof(float));
    }
    if (out_logits) {
        const size_t out_v = info_.has_d2t ? static_cast<size_t>(info_.n_vocab) : static_cast<size_t>(info_.n_draft_vocab);
        if (out_logits_len < out_v * n_tokens) { err_out = "out_logits buffer too small"; return SpecStatus::InvalidArgument; }
        if (info_.has_d2t) {
            std::fill_n(out_logits, out_v * n_tokens, -INFINITY);
            for (size_t t = 0; t < n_tokens; ++t) {
                for (int32_t j = 0; j < info_.n_draft_vocab; ++j) {
                    const int64_t dst_id = d2t_host_[static_cast<size_t>(j)];
                    out_logits[t * out_v + static_cast<size_t>(dst_id)] =
                        draft_lg[t * static_cast<size_t>(info_.n_draft_vocab) + static_cast<size_t>(j)];
                }
            }
        } else {
            std::memcpy(out_logits, draft_lg.data(), draft_lg.size() * sizeof(float));
        }
    }
    return SpecStatus::Ok;
}

SpecStatus SpecDraftRunner::run_gemma4_step(
        SeqKv &                  skv,
        const int32_t *          tokens,
        const int32_t *          positions,
        size_t                   n_tokens,
        const float *            inp_h,
        float *                  out_logits,
        size_t                   out_logits_len,
        float *                  out_h_next,
        size_t                   out_h_next_len,
        std::string &            err_out,
        const SharedKvProvider * shared_kv) {
    const ggml_tensor * embd_src = ext_tok_embd_ ? ext_tok_embd_ : tok_embd_;
    const int32_t ne = info_.n_embd;
    const int32_t nb = info_.n_embd_target;
    const int32_t nh = info_.n_head;
    const int32_t nhkv = info_.n_head_kv;
    int32_t max_pos = skv.n_used - 1;
    for (size_t i = 0; i < n_tokens; ++i) {
        if (positions[i] < 0 || positions[i] >= cfg_.n_ctx) {
            err_out = "gemma4-assistant position out of draft n_ctx bounds";
            return SpecStatus::InvalidArgument;
        }
        max_pos = std::max(max_pos, positions[i]);
    }
    const int32_t n_kv_total = max_pos + 1;
    std::vector<float> embd_host;
    if (!detail::read_tok_embd_rows(embd_src, tokens, n_tokens, nb, embd_host, err_out)) {
        return SpecStatus::InvalidArgument;
    }
    const float esc = std::sqrt(static_cast<float>(nb));
    for (float & v : embd_host) { v *= esc; }

    std::vector<float> cur_h(static_cast<size_t>(ne) * n_tokens);
    {
        ggml_context * c0 = ggml_init({ggml_tensor_overhead() * 16u + 4096u, nullptr, true});
        ggml_tensor * xe = ggml_new_tensor_2d(c0, GGML_TYPE_F32, nb, static_cast<int64_t>(n_tokens));
        ggml_tensor * hh = ggml_new_tensor_2d(c0, GGML_TYPE_F32, nb, static_cast<int64_t>(n_tokens));
        ggml_tensor * pr = ggml_mul_mat(c0, nextn_proj_pre_, ggml_concat(c0, xe, hh, 0));
        std::vector<float> hv(inp_h, inp_h + n_tokens * static_cast<size_t>(nb));
        const bool ok = detail::compute_and_extract(exec_be_, c0, pr, {{xe, std::move(embd_host)}, {hh, std::move(hv)}}, {{pr, cur_h.data()}}, err_out, &pool_);
        ggml_free(c0);
        if (!ok) { return SpecStatus::InternalError; }
    }

    for (int il = 0; il < info_.n_layers; ++il) {
        const auto & lw = layers_[static_cast<size_t>(il)];
        const bool is_swa = (info_.is_swa_layer[static_cast<size_t>(il)] != 0);
        const int32_t hd = info_.layer_head_dims[static_cast<size_t>(il)];
        const int32_t kv_stride = nhkv * hd;
        const bool has_own_kv = (lw.wk != nullptr && lw.wv != nullptr);
        SharedKvLayerView skv_ext{};
        if (!has_own_kv) {
            if (!shared_kv || !shared_kv->fn || !shared_kv->fn(shared_kv->user, il, skv_ext) ||
                !skv_ext.k || !skv_ext.v || skv_ext.n_kv_total < n_kv_total ||
                skv_ext.n_head_kv != nhkv || skv_ext.head_dim != hd) {
                err_out = "gemma4-assistant layer " + std::to_string(il) +
                          " requires shared target KV (wk/wv absent)";
                return SpecStatus::Unsupported;
            }
        }
        const float rbase = is_swa ? info_.rope_freq_base_swa : info_.rope_freq_base;
        std::vector<float> mask_host;
        detail::build_causal_mask_f32(n_tokens, positions, n_kv_total, is_swa ? info_.sliding_window : 0, mask_host);
        std::vector<float> q_out(static_cast<size_t>(nh * hd) * n_tokens);
        std::vector<float> k_new(has_own_kv ? (static_cast<size_t>(kv_stride) * n_tokens) : 0u);
        std::vector<float> v_new(has_own_kv ? (static_cast<size_t>(kv_stride) * n_tokens) : 0u);
        {
            ggml_context * c1 = ggml_init({ggml_tensor_overhead() * 64u + 4096u, nullptr, true});
            ggml_tensor * xl = ggml_new_tensor_2d(c1, GGML_TYPE_F32, ne, static_cast<int64_t>(n_tokens));
            ggml_tensor * pp = ggml_new_tensor_1d(c1, GGML_TYPE_I32, static_cast<int64_t>(n_tokens));
            ggml_tensor * xn = detail::rms_norm_op(c1, xl, lw.attn_norm, info_.rms_eps);
            ggml_tensor * q = ggml_reshape_3d(c1, ggml_mul_mat(c1, lw.wq, xn), hd, nh, static_cast<int64_t>(n_tokens));
            q = detail::rms_norm_op(c1, q, lw.attn_q_norm, info_.rms_eps);
            ggml_tensor * rf = is_swa ? nullptr : lw.rope_freqs;
            q = ggml_rope_ext(c1, q, pp, rf, hd, GGML_ROPE_TYPE_NEOX, 0, rbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor * k = nullptr;
            ggml_tensor * v = nullptr;
            if (has_own_kv) {
                k = ggml_rope_ext(c1, ggml_reshape_3d(c1, ggml_mul_mat(c1, lw.wk, xn), hd, nhkv, static_cast<int64_t>(n_tokens)),
                                  pp, rf, hd, GGML_ROPE_TYPE_NEOX, 0, rbase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                v = ggml_reshape_3d(c1, ggml_mul_mat(c1, lw.wv, xn), hd, nhkv, static_cast<int64_t>(n_tokens));
            }
            ggml_backend_buffer_t b1 = ggml_backend_alloc_ctx_tensors(c1, exec_be_);
            if (!b1) { ggml_free(c1); err_out = "alloc failed for gemma4-assistant stage 1"; return SpecStatus::OutOfMemory; }
            ggml_backend_tensor_set(xl, cur_h.data(), 0, cur_h.size() * sizeof(float));
            ggml_backend_tensor_set(pp, positions, 0, n_tokens * sizeof(int32_t));
            ggml_context * g1 = ggml_init({ggml_tensor_overhead() * 48u + ggml_graph_overhead() + 4096u, nullptr, true});
            ggml_cgraph * gf1 = ggml_new_graph(g1);
            ggml_build_forward_expand(gf1, q);
            if (has_own_kv) {
                ggml_build_forward_expand(gf1, k);
                ggml_build_forward_expand(gf1, v);
            }
            const ggml_status s1 = ggml_backend_graph_compute(exec_be_, gf1);
            if (s1 == GGML_STATUS_SUCCESS) {
                ggml_backend_tensor_get(q, q_out.data(), 0, q_out.size() * sizeof(float));
                if (has_own_kv) {
                    ggml_backend_tensor_get(k, k_new.data(), 0, k_new.size() * sizeof(float));
                    ggml_backend_tensor_get(v, v_new.data(), 0, v_new.size() * sizeof(float));
                }
            }
            ggml_free(g1);
            ggml_backend_buffer_free(b1);
            ggml_free(c1);
            if (s1 != GGML_STATUS_SUCCESS) { err_out = "gemma4-assistant stage 1 compute failed"; return SpecStatus::InternalError; }
        }
        const size_t kv_elems = static_cast<size_t>(n_kv_total) * static_cast<size_t>(kv_stride);
        std::vector<float> k_all, v_all;
        if (has_own_kv) {
            for (size_t i = 0; i < n_tokens; ++i) {
                const size_t dst = static_cast<size_t>(positions[i]) * static_cast<size_t>(kv_stride);
                std::memcpy(skv.k[static_cast<size_t>(il)].data() + dst, k_new.data() + i * static_cast<size_t>(kv_stride), static_cast<size_t>(kv_stride) * sizeof(float));
                std::memcpy(skv.v[static_cast<size_t>(il)].data() + dst, v_new.data() + i * static_cast<size_t>(kv_stride), static_cast<size_t>(kv_stride) * sizeof(float));
            }
            k_all.assign(skv.k[static_cast<size_t>(il)].begin(), skv.k[static_cast<size_t>(il)].begin() + static_cast<std::ptrdiff_t>(kv_elems));
            v_all.assign(skv.v[static_cast<size_t>(il)].begin(), skv.v[static_cast<size_t>(il)].begin() + static_cast<std::ptrdiff_t>(kv_elems));
        } else {
            k_all.assign(skv_ext.k, skv_ext.k + kv_elems);
            v_all.assign(skv_ext.v, skv_ext.v + kv_elems);
        }
        std::vector<float> next_h(cur_h.size());
        ggml_context * c2 = ggml_init({ggml_tensor_overhead() * 96u + 8192u, nullptr, true});
        ggml_tensor * xl = ggml_new_tensor_2d(c2, GGML_TYPE_F32, ne, static_cast<int64_t>(n_tokens));
        ggml_tensor * qt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nh, static_cast<int64_t>(n_tokens));
        ggml_tensor * kt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nhkv, n_kv_total);
        ggml_tensor * vt = ggml_new_tensor_3d(c2, GGML_TYPE_F32, hd, nhkv, n_kv_total);
        ggml_tensor * mt = ggml_new_tensor_2d(c2, GGML_TYPE_F32, n_kv_total, static_cast<int64_t>(n_tokens));
        ggml_tensor * qp = ggml_permute(c2, qt, 0, 2, 1, 3);
        ggml_tensor * kp = ggml_permute(c2, kt, 0, 2, 1, 3);
        ggml_tensor * vp = ggml_cont(c2, ggml_permute(c2, vt, 1, 2, 0, 3));
        ggml_tensor * kq = ggml_soft_max_ext(c2, ggml_mul_mat(c2, kp, qp), mt, 1.0f, 0.0f);
        ggml_tensor * attn = ggml_cont_2d(c2, ggml_permute(c2, ggml_mul_mat(c2, vp, kq), 0, 2, 1, 3), hd * nh, static_cast<int64_t>(n_tokens));
        ggml_tensor * ao = ggml_add(c2, detail::rms_norm_op(c2, ggml_mul_mat(c2, lw.wo, attn), lw.attn_post_norm, info_.rms_eps), xl);
        ggml_tensor * fn = detail::rms_norm_op(c2, ao, lw.ffn_norm, info_.rms_eps);
        ggml_tensor * ffn = ggml_mul_mat(c2, lw.ffn_down, ggml_mul(c2, ggml_gelu(c2, ggml_mul_mat(c2, lw.ffn_gate, fn)), ggml_mul_mat(c2, lw.ffn_up, fn)));
        ggml_tensor * out_l = ggml_mul(c2, ggml_add(c2, detail::rms_norm_op(c2, ffn, lw.ffn_post_norm, info_.rms_eps), ao), lw.out_scale);
        const bool ok = detail::compute_and_extract(
            exec_be_, c2, out_l,
            {{xl, cur_h}, {qt, std::move(q_out)}, {kt, std::move(k_all)}, {vt, std::move(v_all)}, {mt, std::move(mask_host)}},
            {{out_l, next_h.data()}},
            err_out, &pool_);
        ggml_free(c2);
        if (!ok) { return SpecStatus::InternalError; }
        cur_h.swap(next_h);
    }
    skv.n_used = std::max(skv.n_used, n_kv_total);

    ggml_context * cf = ggml_init({ggml_tensor_overhead() * 32u + 4096u, nullptr, true});
    ggml_tensor * xl = ggml_new_tensor_2d(cf, GGML_TYPE_F32, ne, static_cast<int64_t>(n_tokens));
    ggml_tensor * rn = detail::rms_norm_op(cf, xl, output_norm_, info_.rms_eps);
    ggml_tensor * lg = ggml_mul_mat(cf, output_, rn);
    ggml_tensor * hn = ggml_mul_mat(cf, nextn_proj_post_, rn);
    std::vector<float> lg_buf(static_cast<size_t>(info_.n_draft_vocab) * n_tokens);
    std::vector<float> hn_buf(static_cast<size_t>(nb) * n_tokens);
    const bool ok = detail::compute_and_extract(exec_be_, cf, lg, {{xl, std::move(cur_h)}}, {{lg, lg_buf.data()}, {hn, hn_buf.data()}}, err_out, &pool_);
    ggml_free(cf);
    if (!ok) { return SpecStatus::InternalError; }
    if (!detail::check_finite(lg_buf.data(), lg_buf.size()) || !detail::check_finite(hn_buf.data(), hn_buf.size())) {
        err_out = "non-finite gemma4-assistant output";
        return SpecStatus::InternalError;
    }
    if (out_logits) {
        if (out_logits_len < lg_buf.size()) { err_out = "out_logits buffer too small"; return SpecStatus::InvalidArgument; }
        std::memcpy(out_logits, lg_buf.data(), lg_buf.size() * sizeof(float));
    }
    if (out_h_next) {
        if (out_h_next_len < hn_buf.size()) { err_out = "out_h_next buffer too small"; return SpecStatus::InvalidArgument; }
        std::memcpy(out_h_next, hn_buf.data(), hn_buf.size() * sizeof(float));
    }
    return SpecStatus::Ok;
}

} // namespace zwaan::native::spec
