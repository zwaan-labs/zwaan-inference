// Zwaan Z10-Final Wave 1.5 Composable MLA-Next / KDA / iHC / mHC / Engram Graph Builder.
// Covers: deepseek32, deepseek4, deepseek41, glm-dsa, glm5-next, bailingmoe3, minimax-m3,
//         mistral-large4, hy_v4, hy_v4_flash (+ delegates graniteswitch).
// Zero llama.cpp dependencies (pure libggml compute ops).

#include "zwaan_arch_granite_switch.h"
#include "zwaan_arch_ops.h"
#include "zwaan_hc_ops.h"
#include "zwaan_sparse_indexer.h"
#include "zwaan_w4_dense.h"

#include <algorithm>
#include <cmath>

namespace zwaan::native {

namespace {

ggml_tensor * build_clamped_swiglu(
        ggml_context * ctx,
        ggml_tensor *  gate,
        ggml_tensor *  up,
        float          clamp_val) {
    if (clamp_val > 0.0f) {
        gate = ggml_clamp(ctx, gate, -INFINITY, clamp_val);
        up   = ggml_clamp(ctx, up, -clamp_val, clamp_val);
    }
    return ggml_swiglu_split(ctx, gate, up);
}

ggml_tensor * build_engram_delta(
        ggml_context *           ctx,
        ggml_tensor *            x_hc,
        ggml_tensor *            ple_table,
        const Z10fW4LayerWeights & wl,
        const Z10fW4Weights &    w4,
        ggml_tensor *            engram_ids,
        ggml_tensor *            engram_valid,
        float                    norm_eps) {
    const int64_t n_embd   = x_hc->ne[0];
    const int64_t hc       = x_hc->ne[1];
    const int64_t nt       = x_hc->ne[2];
    const int64_t n_cols   = w4.ple_n_heads;
    const int64_t head_dim = w4.ple_head_dim;

    ggml_tensor * rows = ggml_get_rows(ctx, ple_table, engram_ids);
    rows = ggml_reshape_3d(ctx, rows, head_dim, n_cols, nt);
    rows = ggml_rms_norm(ctx, rows, norm_eps);
    if (wl.engram_lookup_norm) {
        rows = ggml_mul(ctx, rows, wl.engram_lookup_norm);
    }
    rows = ggml_mul(ctx, rows, ggml_reshape_3d(ctx, engram_valid, 1, n_cols, nt));
    rows = ggml_reshape_2d(ctx, rows, head_dim * n_cols, nt);

    ggml_tensor * kv = ggml_mul_mat(ctx, wl.engram_kv, rows);
    kv = ggml_reshape_3d(ctx, kv, n_embd, hc + 1, nt);
    if (wl.engram_kv_b) {
        kv = ggml_add(ctx, kv, wl.engram_kv_b);
    }
    ggml_tensor * key = ggml_cont(ctx, ggml_view_3d(ctx, kv, n_embd, hc, nt, kv->nb[1], kv->nb[2], 0));
    ggml_tensor * val = ggml_cont(ctx, ggml_view_3d(ctx, kv, n_embd, 1,  nt, kv->nb[1], kv->nb[2], hc * kv->nb[1]));

    ggml_tensor * dot = ggml_mul(ctx, ggml_rms_norm(ctx, x_hc, norm_eps), ggml_rms_norm(ctx, key, norm_eps));
    if (wl.engram_gate) {
        ggml_tensor * eg = ggml_is_quantized(wl.engram_gate->type)
            ? ggml_cast(ctx, wl.engram_gate, GGML_TYPE_F32) : wl.engram_gate;
        dot = ggml_mul(ctx, dot, eg);
    }
    dot = ggml_scale(ctx, ggml_sum_rows(ctx, dot), 1.0f / std::sqrt(static_cast<float>(n_embd)));
    ggml_tensor * mag  = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx, ggml_step(ctx, ggml_neg(ctx, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul(ctx, mag, sign));

    ggml_tensor * sig = ggml_rms_norm(ctx, val, norm_eps);
    if (wl.engram_pre_gamma) {
        sig = ggml_mul(ctx, sig, wl.engram_pre_gamma);
    }
    ggml_tensor * scale = ggml_repeat_4d(ctx, gate, n_embd, hc, nt, 1);
    if (wl.engram_hc_scale) {
        scale = ggml_add(ctx, scale, wl.engram_hc_scale);
    }
    ggml_tensor * delta = ggml_mul(ctx, ggml_repeat_4d(ctx, sig, n_embd, hc, nt, 1), scale);
    ggml_tensor * any   = ggml_step(ctx, ggml_sum_rows(ctx, ggml_reshape_2d(ctx, engram_valid, n_cols, nt)));
    delta = ggml_mul(ctx, delta, ggml_reshape_3d(ctx, any, 1, 1, nt));
    return ggml_add(ctx, x_hc, delta);
}

ggml_tensor * build_kda_conv_step(
        ggml_context * ctx,
        ggml_tensor *  x_seq,   // [dim, n_st]
        ggml_tensor *  conv_w,  // [ck, dim] or [dim, ck]
        ggml_tensor *  hist_in, // [dim * (ck - 1), 1]
        ggml_tensor *& hist_out) {
    const int64_t dim = x_seq->ne[0];
    const int64_t n_st = x_seq->ne[1];
    const int64_t ck = std::min<int64_t>(conv_w->ne[0], conv_w->ne[1]);
    const int64_t h  = std::max<int64_t>(1, ck - 1);

    // Transpose/align weight to [ck, dim] view for simple dot product per channel.
    ggml_tensor * w_cd = (conv_w->ne[0] == ck)
        ? ggml_reshape_2d(ctx, conv_w, ck, dim)
        : ggml_cont(ctx, ggml_transpose(ctx, conv_w));
    ggml_tensor * hist_2d = ggml_reshape_2d(ctx, hist_in, dim, h); // oldest..newest
    ggml_tensor * win = ggml_concat(ctx, hist_2d, x_seq, 1);       // [dim, h + n_st]

    ggml_tensor * out = nullptr;
    for (int64_t t = 0; t < n_st; ++t) {
        ggml_tensor * slice = ggml_cont(ctx, ggml_view_2d(ctx, win, dim, ck, win->nb[1], static_cast<size_t>(t) * win->nb[1]));
        ggml_tensor * s_t   = ggml_cont(ctx, ggml_transpose(ctx, slice)); // [ck, dim]
        ggml_tensor * y_t   = ggml_sum_rows(ctx, ggml_mul(ctx, s_t, w_cd)); // [1, dim]
        y_t = ggml_silu(ctx, ggml_reshape_2d(ctx, y_t, dim, 1));
        out = out ? ggml_concat(ctx, out, y_t, 1) : y_t;
    }
    ggml_tensor * nh = ggml_cont(ctx, ggml_view_2d(ctx, win, dim, h, win->nb[1], static_cast<size_t>(n_st) * win->nb[1]));
    hist_out = ggml_reshape_2d(ctx, nh, dim * h, 1);
    return out;
}

ggml_tensor * build_kda_layer(
        ggml_context *             ctx,
        ggml_cgraph *              gf,
        ggml_tensor *              cur,
        const Z10fW4LayerWeights & wl,
        const Z10fW4LayerState &   ls,
        const Z10fW4Weights &      w4,
        const ModelArchDesc &      arch,
        int64_t                    il,
        int32_t                    n_tokens,
        int32_t                    n_seqs,
        ggml_tensor *              inp_rs_read,
        ggml_tensor *              inp_rs_write) {
    const int64_t nh   = arch.head_at(il);
    const int64_t dq   = wl.wq->ne[1];
    const int64_t hd   = dq / nh;
    const int32_t n_st = n_tokens / std::max<int32_t>(1, n_seqs);
    const float kq_sc  = 1.0f / std::sqrt(static_cast<float>(hd));

    ggml_tensor * q_all = ggml_mul_mat(ctx, wl.wq, cur);
    ggml_tensor * k_all = ggml_mul_mat(ctx, wl.wk, cur);
    ggml_tensor * v_all = ggml_mul_mat(ctx, wl.wv, cur);
    ggml_tensor * f_all = ggml_mul_mat(ctx, wl.kda_f_a, cur);
    if (wl.kda_f_b) { f_all = ggml_mul_mat(ctx, wl.kda_f_b, f_all); }
    if (wl.kda_dt_bias) { f_all = ggml_add(ctx, f_all, wl.kda_dt_bias); }
    ggml_tensor * b_all = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wl.kda_beta, cur));
    ggml_tensor * g_out = nullptr;
    if (wl.kda_g_a) {
        g_out = ggml_mul_mat(ctx, wl.kda_g_a, cur);
        if (wl.kda_g_b) { g_out = ggml_mul_mat(ctx, wl.kda_g_b, g_out); }
        g_out = ggml_sigmoid(ctx, g_out);
    }

    // Decay gate per head/dim (bailingmoe3 safe_gate vs glm5-next softplus decay).
    ggml_tensor * decay = nullptr;
    if (w4.kda_safe_gate && w4.kda_gate_lower_bound < 0.0f) {
        ggml_tensor * a_t = ggml_reshape_2d(ctx, wl.kda_a, 1, nh);
        ggml_tensor * f3  = ggml_reshape_3d(ctx, f_all, hd, nh, n_tokens);
        decay = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_mul(ctx, f3, a_t)), w4.kda_gate_lower_bound);
    } else {
        ggml_tensor * sp = ggml_softplus(ctx, ggml_reshape_3d(ctx, f_all, hd, nh, n_tokens));
        ggml_tensor * na = ggml_neg(ctx, ggml_exp(ctx, ggml_reshape_2d(ctx, wl.kda_a, 1, nh)));
        decay = ggml_mul(ctx, sp, na);
    }
    decay = ggml_exp(ctx, decay);

    ggml_tensor * out_all = nullptr;
    ggml_tensor * new_cq_all = nullptr, * new_ck_all = nullptr, * new_cv_all = nullptr, * new_s_all = nullptr;
    for (int32_t s = 0; s < n_seqs; ++s) {
        ggml_tensor * r_idx = ggml_view_1d(ctx, inp_rs_read, 1, static_cast<size_t>(s) * sizeof(int32_t));
        ggml_tensor * cq_0  = ggml_get_rows(ctx, ls.conv_q, r_idx);
        ggml_tensor * ck_0  = ggml_get_rows(ctx, ls.conv_k, r_idx);
        ggml_tensor * cv_0  = ggml_get_rows(ctx, ls.conv_v, r_idx);
        ggml_tensor * s_0   = ggml_get_rows(ctx, ls.ssm_s,  r_idx);

        const size_t t_off = static_cast<size_t>(s * n_st);
        ggml_tensor * qs = ggml_cont(ctx, ggml_view_2d(ctx, q_all, dq, n_st, q_all->nb[1], t_off * q_all->nb[1]));
        ggml_tensor * ks = ggml_cont(ctx, ggml_view_2d(ctx, k_all, dq, n_st, k_all->nb[1], t_off * k_all->nb[1]));
        ggml_tensor * vs = ggml_cont(ctx, ggml_view_2d(ctx, v_all, dq, n_st, v_all->nb[1], t_off * v_all->nb[1]));

        ggml_tensor * cq_n = nullptr, * ck_n = nullptr, * cv_n = nullptr;
        qs = build_kda_conv_step(ctx, qs, wl.kda_conv_q, cq_0, cq_n);
        ks = build_kda_conv_step(ctx, ks, wl.kda_conv_k, ck_0, ck_n);
        vs = build_kda_conv_step(ctx, vs, wl.kda_conv_v, cv_0, cv_n);

        ggml_tensor * S = ggml_reshape_3d(ctx, s_0, hd, hd, nh);
        ggml_tensor * seq_out = nullptr;
        for (int32_t t = 0; t < n_st; ++t) {
            const size_t gt = t_off + static_cast<size_t>(t);
            ggml_tensor * qt = ggml_l2_norm(ctx, ggml_reshape_3d(ctx, ggml_view_2d(ctx, qs, dq, 1, qs->nb[1], static_cast<size_t>(t) * qs->nb[1]), hd, 1, nh), arch.norm_eps);
            qt = ggml_scale(ctx, qt, kq_sc);
            ggml_tensor * kt = ggml_l2_norm(ctx, ggml_reshape_3d(ctx, ggml_view_2d(ctx, ks, dq, 1, ks->nb[1], static_cast<size_t>(t) * ks->nb[1]), hd, 1, nh), arch.norm_eps);
            ggml_tensor * vt = ggml_reshape_3d(ctx, ggml_view_2d(ctx, vs, dq, 1, vs->nb[1], static_cast<size_t>(t) * vs->nb[1]), hd, 1, nh);
            ggml_tensor * dt = ggml_reshape_3d(ctx, ggml_view_3d(ctx, decay, hd, nh, 1, decay->nb[1], decay->nb[2], gt * decay->nb[2]), hd, 1, nh);
            ggml_tensor * bt = ggml_reshape_3d(ctx, ggml_view_2d(ctx, b_all, nh, 1, b_all->nb[1], gt * b_all->nb[1]), 1, 1, nh);

            // Delta rule with S layout [hd_k, hd_v, nh]: kv = S^T k; delta = beta*(v-kv); S += k*delta^T; y = S^T q
            S = ggml_mul(ctx, S, dt);
            ggml_tensor * kv_t  = ggml_mul_mat(ctx, S, kt);
            ggml_tensor * delta = ggml_mul(ctx, ggml_sub(ctx, vt, kv_t), bt);
            ggml_tensor * outer = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, kt)),
                                               ggml_cont(ctx, ggml_transpose(ctx, delta)));
            S = ggml_add(ctx, S, outer);
            ggml_tensor * yt = ggml_mul_mat(ctx, S, qt);
            yt = ggml_reshape_2d(ctx, yt, dq, 1);
            seq_out = seq_out ? ggml_concat(ctx, seq_out, yt, 1) : yt;
        }
        ggml_tensor * s_n = ggml_reshape_2d(ctx, S, hd * hd * nh, 1);
        out_all    = out_all    ? ggml_concat(ctx, out_all, seq_out, 1) : seq_out;
        new_cq_all = new_cq_all ? ggml_concat(ctx, new_cq_all, cq_n, 1) : cq_n;
        new_ck_all = new_ck_all ? ggml_concat(ctx, new_ck_all, ck_n, 1) : ck_n;
        new_cv_all = new_cv_all ? ggml_concat(ctx, new_cv_all, cv_n, 1) : cv_n;
        new_s_all  = new_s_all  ? ggml_concat(ctx, new_s_all,  s_n,  1) : s_n;
    }

    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ls.conv_q, new_cq_all, inp_rs_write));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ls.conv_k, new_ck_all, inp_rs_write));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ls.conv_v, new_cv_all, inp_rs_write));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ls.ssm_s,  new_s_all,  inp_rs_write));

    if (wl.kda_norm->ne[0] == hd) {
        out_all = ggml_reshape_3d(ctx, out_all, hd, nh, n_tokens);
        out_all = ggml_mul(ctx, ggml_rms_norm(ctx, out_all, arch.norm_eps), wl.kda_norm);
        out_all = ggml_reshape_2d(ctx, out_all, dq, n_tokens);
    } else {
        out_all = ggml_mul(ctx, ggml_rms_norm(ctx, out_all, arch.norm_eps), wl.kda_norm);
    }
    if (g_out) { out_all = ggml_mul(ctx, out_all, g_out); }
    return ggml_mul_mat(ctx, wl.wo, out_all);
}

ggml_tensor * build_w4_ffn(
        ggml_context *             ctx,
        ggml_cgraph *              gf,
        ggml_tensor *              cur,
        const Qwen2LayerWeights &  bl,
        const Z10fW4LayerWeights & wl,
        const Z10fW4Weights &      w4,
        const ModelArchDesc &      arch,
        ggml_tensor *              inp_tokens,
        int64_t                    il) {
    if (il < w4.leading_dense || !arch.moe.enabled) {
        return ops::build_dense_ffn(
            ctx, cur, bl.ffn_gate, nullptr, bl.ffn_up, nullptr, bl.ffn_down, nullptr,
            FfnActivation::SwiGlu, static_cast<int32_t>(il));
    }

    const int64_t n_tokens = cur->ne[1];
    const int64_t n_exp    = arch.moe.n_expert;
    const int64_t n_used   = arch.moe.n_expert_used;
    const bool is_hash = (il < w4.hash_layer_count) && (wl.ffn_gate_tid2eid != nullptr);

    ggml_tensor * sel_ids = nullptr;
    ggml_tensor * weights = nullptr;
    if (is_hash) {
        sel_ids = ggml_get_rows(ctx, wl.ffn_gate_tid2eid, inp_tokens); // [n_used, nt]
        if (sel_ids->type != GGML_TYPE_I32) {
            sel_ids = ggml_cast(ctx, sel_ids, GGML_TYPE_I32);
        }
        // Uniform unit weights scaled by 1/n_used.
        ggml_tensor * z = ggml_scale_bias(ctx, ggml_cast(ctx, sel_ids, GGML_TYPE_F32), 0.0f,
                                          arch.moe.weights_scale / static_cast<float>(n_used));
        weights = ggml_reshape_3d(ctx, z, 1, n_used, n_tokens);
    } else {
        ggml_tensor * logits = ggml_mul_mat(ctx, bl.ffn_gate_inp, cur); // [n_exp, nt]
        ggml_tensor * probs = nullptr;
        if (arch.moe.gating == MoeGatingFunc::Sigmoid) {
            probs = ggml_sigmoid(ctx, logits);
        } else if (arch.moe.gating == MoeGatingFunc::SqrtSoftplus) {
            probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits));
        } else {
            probs = ggml_soft_max(ctx, logits);
        }
        ggml_tensor * scores_for_sel = bl.ffn_exp_probs_b
            ? ggml_add(ctx, probs, bl.ffn_exp_probs_b) : probs;
        sel_ids = ggml_top_k(ctx, scores_for_sel, static_cast<int>(n_used)); // [n_used, nt]
        ggml_tensor * p3 = ggml_reshape_3d(ctx, probs, 1, n_exp, n_tokens);
        weights = ggml_get_rows(ctx, p3, sel_ids); // [1, n_used, nt]
        if (arch.moe.norm_weights) {
            ggml_tensor * wt = ggml_reshape_2d(ctx, weights, n_used, n_tokens);
            ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, wt), 1e-6f, INFINITY);
            weights = ggml_reshape_3d(ctx, ggml_div(ctx, wt, ws), 1, n_used, n_tokens);
        }
        if (arch.moe.weights_scale != 1.0f) {
            weights = ggml_scale(ctx, weights, arch.moe.weights_scale);
        }
    }

    ggml_tensor * exp_in = wl.ffn_routed_down ? ggml_mul_mat(ctx, wl.ffn_routed_down, cur) : cur;
    ggml_tensor * x_id = ggml_reshape_3d(ctx, exp_in, exp_in->ne[0], 1, n_tokens);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, bl.ffn_gate_exps, x_id, sel_ids);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, bl.ffn_up_exps,   x_id, sel_ids);
    ggml_tensor * act  = build_clamped_swiglu(ctx, gate, up, w4.swiglu_clamp_exp);
    ggml_tensor * down = ggml_mul_mat_id(ctx, bl.ffn_down_exps, act, sel_ids); // [exp_d, n_used, nt]
    ggml_tensor * wdown = ggml_mul(ctx, down, weights);

    ggml_tensor * moe = ggml_view_2d(ctx, wdown, down->ne[0], n_tokens, wdown->nb[2], 0);
    for (int64_t j = 1; j < n_used; ++j) {
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, wdown, down->ne[0], n_tokens, wdown->nb[2], static_cast<size_t>(j) * wdown->nb[1]));
    }
    if (wl.ffn_routed_up) {
        moe = ggml_mul_mat(ctx, wl.ffn_routed_up, moe);
    }
    (void) gf;

    if (bl.ffn_gate_shexp && bl.ffn_up_shexp && bl.ffn_down_shexp) {
        ggml_tensor * sg = ggml_mul_mat(ctx, bl.ffn_gate_shexp, cur);
        ggml_tensor * su = ggml_mul_mat(ctx, bl.ffn_up_shexp,   cur);
        ggml_tensor * sa = build_clamped_swiglu(ctx, sg, su, w4.swiglu_clamp_shexp);
        ggml_tensor * sh = ggml_mul_mat(ctx, bl.ffn_down_shexp, sa);
        moe = ggml_add(ctx, moe, sh);
    }
    return moe;
}

ggml_tensor * apply_attn_sinks(
        ggml_context * ctx,
        ggml_tensor *  kq_raw,
        ggml_tensor *  mask,
        ggml_tensor *  sinks,
        float          kq_scale) {
    // Use ggml_soft_max_ext_add_sinks when available via manual sink column on KQ:
    // softmax([kq_scale * kq_raw + mask, sink]) dropping the last probability mass.
    const int64_t n_kv = kq_raw->ne[0];
    const int64_t nt   = kq_raw->ne[1];
    const int64_t nh   = kq_raw->ne[2];
    ggml_tensor * scaled = ggml_add(ctx, ggml_scale(ctx, kq_raw, kq_scale), mask);
    ggml_tensor * sink_col = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, sinks, 1, 1, nh), 1, nt, nh, 1);
    ggml_tensor * ext = ggml_concat(ctx, scaled, sink_col, 0);
    ggml_tensor * p = ggml_soft_max(ctx, ext);
    return ggml_cont(ctx, ggml_view_3d(ctx, p, n_kv, nt, nh, p->nb[1], p->nb[2], 0));
}

ggml_tensor * apply_grouped_wo(
        ggml_context *             ctx,
        ggml_tensor *              ao,
        const Z10fW4LayerWeights & wl,
        const Z10fW4Weights &      w4,
        int32_t                    n_tokens) {
    if (!wl.wo_a || !wl.wo_b) {
        return ggml_mul_mat(ctx, wl.wo, ao);
    }
    const int64_t og   = w4.o_group_count;
    const int64_t in_g = ao->ne[0] / og;
    ggml_tensor * g_ao = ggml_reshape_3d(ctx, ao, in_g, og, n_tokens);
    g_ao = ggml_cont(ctx, ggml_permute(ctx, g_ao, 0, 2, 1, 3)); // [in_g, nt, og]
    ggml_tensor * mid  = ggml_mul_mat(ctx, wl.wo_a, g_ao);      // [o_lr, nt, og]
    mid = ggml_cont(ctx, ggml_permute(ctx, mid, 0, 2, 1, 3));   // [o_lr, og, nt]
    mid = ggml_reshape_2d(ctx, mid, og * wl.wo_a->ne[1], n_tokens);
    return ggml_mul_mat(ctx, wl.wo_b, mid);
}

} // namespace

bool build_w4_dense_graph(
        ggml_context *               ctx,
        ggml_cgraph *                gf,
        const NativeWeightModel &    model,
        const Z10fW4RunnerState &    state,
        int32_t                      n_tokens,
        int32_t                      n_seqs,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        Z10fW4GraphHandles &         out_h) {
    const auto & arch = model.arch();
    const auto * w4 = model.w4_weights();
    if (!w4 || n_tokens <= 0) { return false; }

    if (arch.kind == ArchKind::GraniteSwitch) {
        return granite_switch::build_graph(ctx, gf, model, state, n_tokens, n_kv, out_ids, out_h);
    }

    const bool is_raw_mla = (arch.kind == ArchKind::DeepSeek4 || arch.kind == ArchKind::DeepSeek41);
    const bool is_gqa_msa = (arch.kind == ArchKind::MiniMaxM3);
    const bool has_hc     = (w4->use_ihc || w4->use_mhc);
    const int64_t hc      = has_hc ? w4->hc_mult : 1;
    const int64_t n_rot   = arch.rope_dim;
    const int64_t hd_k    = is_gqa_msa ? arch.head_dim_k : w4->hd_k_mla;
    const int64_t hd_v    = is_gqa_msa ? arch.head_dim_v : w4->hd_v_mla;

    out_h = Z10fW4GraphHandles{};
    out_h.inp_tokens  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out_h.inp_pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out_h.inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    out_h.inp_mask    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, std::max<int32_t>(1, n_kv), n_tokens);
    ggml_set_name(out_h.inp_tokens, "inp_tokens");   ggml_set_input(out_h.inp_tokens);
    ggml_set_name(out_h.inp_pos, "inp_pos");         ggml_set_input(out_h.inp_pos);
    ggml_set_name(out_h.inp_kv_idxs, "inp_kv_idxs"); ggml_set_input(out_h.inp_kv_idxs);
    ggml_set_name(out_h.inp_mask, "KQ_mask");        ggml_set_input(out_h.inp_mask);

    if (arch.any_swa_layer && arch.sliding_window > 0) {
        out_h.inp_mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, std::max<int32_t>(1, n_kv), n_tokens);
        ggml_set_name(out_h.inp_mask_swa, "KQ_mask_swa");
        ggml_set_input(out_h.inp_mask_swa);
    }
    if (state.has_kda()) {
        out_h.inp_rs_read  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, std::max<int32_t>(1, n_seqs));
        out_h.inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, std::max<int32_t>(1, n_seqs));
        ggml_set_name(out_h.inp_rs_read, "inp_rs_read");   ggml_set_input(out_h.inp_rs_read);
        ggml_set_name(out_h.inp_rs_write, "inp_rs_write"); ggml_set_input(out_h.inp_rs_write);
    }
    if (arch.kind == ArchKind::MistralLarge4) {
        out_h.inp_ssmax_logpos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_tokens);
        ggml_set_name(out_h.inp_ssmax_logpos, "inp_ssmax_logpos");
        ggml_set_input(out_h.inp_ssmax_logpos);
    }

    ggml_tensor * inpL = ggml_get_rows(ctx, model.tok_embd(), out_h.inp_tokens);
    if (has_hc) {
        inpL = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, inpL, arch.n_embd, 1, n_tokens), arch.n_embd, hc, n_tokens, 1);
    }

    const auto & rs = arch.rope_scaling;
    const float inv_fs_log = (rs.freq_scale > 0.0f) ? std::log(1.0f / rs.freq_scale) : 0.0f;
    const float attn_factor_org = (rs.ext_factor != 0.0f)
        ? (rs.attn_factor * (1.0f + 0.1f * inv_fs_log)) : rs.attn_factor;
    const float mscale = attn_factor_org * (1.0f + 0.1f * rs.yarn_log_mul * inv_fs_log);
    const float base_kq_scale = (mscale * mscale) / std::sqrt(static_cast<float>(hd_k));

    int32_t engram_idx = 0;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const auto & bl = model.layers()[i];
        const auto & wl = w4->layers[i];
        const int64_t nh_l  = arch.head_at(il);
        const int64_t hkv_l = arch.head_kv_at(il);

        if (has_hc && w4->is_ple_layer[i] && model.per_layer_tok_embd() && wl.engram_kv) {
            ggml_tensor * e_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, w4->ple_n_heads * n_tokens);
            ggml_tensor * e_val = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w4->ple_n_heads * n_tokens);
            ggml_set_name(e_ids, ("engram_ids_" + std::to_string(engram_idx)).c_str());
            ggml_set_name(e_val, ("engram_val_" + std::to_string(engram_idx)).c_str());
            ggml_set_input(e_ids);
            ggml_set_input(e_val);
            out_h.inp_engram_ids.push_back(e_ids);
            out_h.inp_engram_valid.push_back(e_val);
            inpL = build_engram_delta(ctx, inpL, model.per_layer_tok_embd(), wl, *w4, e_ids, e_val, arch.norm_eps);
            engram_idx++;
        }

        hc::HcPreOut hc_a{};
        ggml_tensor * x_attn_in = inpL;
        if (w4->use_ihc) {
            hc_a = hc::build_ihc_pre(ctx, inpL, wl.hc_attn_fn, wl.hc_attn_scale, wl.hc_attn_base,
                                     w4->hc_eps, w4->hc_magnitude, arch.norm_eps);
            x_attn_in = hc_a.reduced;
        } else if (w4->use_mhc) {
            hc_a = hc::build_mhc_pre(ctx, inpL, wl.hc_attn_fn, wl.hc_attn_scale, wl.hc_attn_base,
                                     w4->hc_eps, w4->hc_sinkhorn_iters, arch.norm_eps);
            x_attn_in = hc_a.reduced;
        }

        ggml_tensor * cur = ops::build_norm(ctx, x_attn_in, bl.attn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * attn_normed = cur;
        ggml_tensor * ao = nullptr;

        if (w4->is_kda_layer[i]) {
            ao = build_kda_layer(ctx, gf, cur, wl, state.layers()[i], *w4, arch, il,
                                 n_tokens, n_seqs, out_h.inp_rs_read, out_h.inp_rs_write);
        } else {
            const int32_t kv_src = (w4->kv_source_layer[i] >= 0) ? w4->kv_source_layer[i] : static_cast<int32_t>(il);
            const auto & kv_ls = state.layers()[static_cast<size_t>(kv_src)];
            const bool is_own_kv = (kv_src == il);
            const bool use_rope = w4->use_rope_layer[i] != 0;
            const bool is_swa = (out_h.inp_mask_swa != nullptr) && (w4->is_swa_layer[i] != 0);
            ggml_tensor * layer_mask = is_swa ? out_h.inp_mask_swa : out_h.inp_mask;
            const float rbase = (is_swa && arch.rope_freq_base_swa > 0.0f) ? arch.rope_freq_base_swa : arch.rope_freq_base;

            ggml_tensor * qr = nullptr;
            ggml_tensor * q_all = nullptr;
            if (wl.wq_a && wl.wq_a_norm && wl.wq_b) {
                qr = ops::build_norm(ctx, ggml_mul_mat(ctx, wl.wq_a, cur), wl.wq_a_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
                q_all = ggml_mul_mat(ctx, wl.wq_b, qr);
            } else {
                q_all = ggml_mul_mat(ctx, wl.wq, cur);
            }
            q_all = ggml_reshape_3d(ctx, q_all, hd_k, nh_l, n_tokens);

            // Optional DSA / MSA sparse indexer mask.
            if (w4->is_indexer_full[i] && w4->idx_top_k > 0 && !is_gqa_msa && state.layers()[i].idx_k &&
                ((wl.idx_q_b && qr) || wl.idx_q_proj) && wl.idx_k && wl.idx_proj) {
                ggml_tensor * iq_raw = (wl.idx_q_b && qr)
                    ? ggml_mul_mat(ctx, wl.idx_q_b, qr)
                    : ggml_mul_mat(ctx, wl.idx_q_proj, cur);
                if (wl.idx_q_norm && iq_raw->ne[0] == wl.idx_q_norm->ne[0]) {
                    iq_raw = ops::build_norm(ctx, iq_raw, wl.idx_q_norm, wl.idx_q_norm_b, NormKind::LayerNorm, arch.norm_eps);
                }
                ggml_tensor * iq = ggml_reshape_3d(ctx, iq_raw, w4->idx_head_size, w4->idx_n_head, n_tokens);
                ggml_tensor * ik = ggml_mul_mat(ctx, wl.idx_k, cur);
                ik = ops::build_norm(ctx, ik, wl.idx_k_norm, wl.idx_k_norm_b,
                                     wl.idx_k_norm_b ? NormKind::LayerNorm : NormKind::RmsNorm, arch.norm_eps);
                ik = ggml_reshape_3d(ctx, ik, w4->idx_head_size, 1, n_tokens);
                if (use_rope) {
                    const int64_t irot = std::min<int64_t>(n_rot, w4->idx_head_size);
                    ggml_tensor * iq_n = ggml_view_3d(ctx, iq, w4->idx_head_size - irot, w4->idx_n_head, n_tokens, iq->nb[1], iq->nb[2], 0);
                    ggml_tensor * iq_r = ggml_view_3d(ctx, iq, irot, w4->idx_n_head, n_tokens, iq->nb[1], iq->nb[2], ggml_row_size(iq->type, w4->idx_head_size - irot));
                    iq_r = ops::build_rope(ctx, iq_r, out_h.inp_pos, w4->rope_freqs, arch.rope_mode, irot, arch.n_ctx_train, rbase, arch.rope_freq_scale, nullptr, &rs);
                    iq = (w4->idx_head_size > irot) ? ggml_concat(ctx, iq_n, iq_r, 0) : iq_r;

                    ggml_tensor * ik_n = ggml_view_3d(ctx, ik, w4->idx_head_size - irot, 1, n_tokens, ik->nb[1], ik->nb[2], 0);
                    ggml_tensor * ik_r = ggml_view_3d(ctx, ik, irot, 1, n_tokens, ik->nb[1], ik->nb[2], ggml_row_size(ik->type, w4->idx_head_size - irot));
                    ik_r = ops::build_rope(ctx, ik_r, out_h.inp_pos, w4->rope_freqs, arch.rope_mode, irot, arch.n_ctx_train, rbase, arch.rope_freq_scale, nullptr, &rs);
                    ik = (w4->idx_head_size > irot) ? ggml_concat(ctx, ik_n, ik_r, 0) : ik_r;
                }
                ggml_tensor * ik_2d = ggml_reshape_2d(ctx, ik, w4->idx_head_size, n_tokens);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, state.layers()[i].idx_k, ik_2d, out_h.inp_kv_idxs));
                ggml_tensor * ik_rd = ggml_view_2d(ctx, state.layers()[i].idx_k, w4->idx_head_size, n_kv, state.layers()[i].idx_k->nb[1], 0);
                ggml_tensor * iw = ggml_scale(ctx, ggml_mul_mat(ctx, wl.idx_proj, cur),
                                              1.0f / std::sqrt(static_cast<float>(w4->idx_head_size * w4->idx_n_head)));
                if (wl.idx_ssmax_w && out_h.inp_ssmax_logpos) {
                    ggml_tensor * sc = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, wl.idx_ssmax_w, 1, w4->idx_n_head), out_h.inp_ssmax_logpos);
                    if (wl.idx_ssmax_b) { sc = ggml_add(ctx, sc, ggml_reshape_2d(ctx, wl.idx_ssmax_b, w4->idx_n_head, 1)); }
                    iw = ggml_mul(ctx, iw, sc);
                }
                layer_mask = idx::build_dsa_top_k_mask(
                    ctx, iq, iw, ik_rd, state.hadamard_idx(), layer_mask,
                    w4->idx_top_k, w4->idx_kpool,
                    wl.idx_kpool_val, wl.idx_kpool_gate, wl.idx_kpool_ape, wl.idx_comp_norm, arch.norm_eps);
            }

            if (is_gqa_msa) {
                ggml_tensor * k_cur = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wl.wk, cur), hd_k, hkv_l, n_tokens);
                ggml_tensor * v_cur = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, wl.wv, cur), hd_v, hkv_l, n_tokens);
                if (wl.attn_q_norm) { q_all = ops::build_qk_norm(ctx, q_all, wl.attn_q_norm, NormKind::RmsNorm, arch.norm_eps, hd_k, nh_l, n_tokens); }
                if (wl.attn_k_norm) { k_cur = ops::build_qk_norm(ctx, k_cur, wl.attn_k_norm, NormKind::RmsNorm, arch.norm_eps, hd_k, hkv_l, n_tokens); }
                if (use_rope) {
                    q_all = ops::build_rope(ctx, q_all, out_h.inp_pos, w4->rope_freqs, arch.rope_mode, n_rot, arch.n_ctx_train, rbase, arch.rope_freq_scale, nullptr, &rs);
                    k_cur = ops::build_rope(ctx, k_cur, out_h.inp_pos, w4->rope_freqs, arch.rope_mode, n_rot, arch.n_ctx_train, rbase, arch.rope_freq_scale, nullptr, &rs);
                }
                if (is_own_kv) {
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_ls.k_lat, ggml_reshape_2d(ctx, k_cur, hkv_l * hd_k, n_tokens), out_h.inp_kv_idxs));
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_ls.v_lat, ggml_reshape_2d(ctx, v_cur, hkv_l * hd_v, n_tokens), out_h.inp_kv_idxs));
                }
                ggml_tensor * k_rd = ggml_view_3d(ctx, kv_ls.k_lat, hd_k, hkv_l, n_kv, ggml_row_size(kv_ls.k_lat->type, hd_k), kv_ls.k_lat->nb[1], 0);
                ggml_tensor * v_rd = ggml_view_3d(ctx, kv_ls.v_lat, hd_v, hkv_l, n_kv, ggml_row_size(kv_ls.v_lat->type, hd_v), kv_ls.v_lat->nb[1], 0);
                if (w4->idx_block_size > 1 && w4->idx_top_k > 0) {
                    ggml_tensor * k0 = ggml_cont(ctx, ggml_view_2d(ctx, k_rd, hd_k, n_kv, k_rd->nb[2], 0));
                    layer_mask = idx::build_msa_block_sparse_mask(
                        ctx, q_all, k0, layer_mask, w4->idx_block_size, w4->idx_top_k, w4->idx_local_blocks);
                }
                ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, k_rd, 0, 2, 1, 3), ggml_permute(ctx, q_all, 0, 2, 1, 3));
                ggml_prec_set_acc(kq, GGML_PREC_F32);
                kq = ggml_soft_max_ext(ctx, kq, layer_mask, 1.0f / std::sqrt(static_cast<float>(hd_k)), 0.0f);
                ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, v_rd, 0, 2, 1, 3)));
                ao = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, vt, kq), 0, 2, 1, 3), nh_l * hd_v, n_tokens);
                ao = ggml_mul_mat(ctx, wl.wo, ao);
            } else if (is_raw_mla) {
                const int64_t n_nope = hd_k - n_rot;
                ggml_tensor * q_nope = ggml_view_3d(ctx, q_all, n_nope, nh_l, n_tokens, q_all->nb[1], q_all->nb[2], 0);
                ggml_tensor * q_pe   = ggml_view_3d(ctx, q_all, n_rot,  nh_l, n_tokens, q_all->nb[1], q_all->nb[2], ggml_row_size(q_all->type, n_nope));
                if (use_rope) {
                    q_pe = ops::build_rope(ctx, q_pe, out_h.inp_pos, w4->rope_freqs, arch.rope_mode, n_rot, arch.n_ctx_train, rbase, arch.rope_freq_scale, nullptr, &rs);
                }
                ggml_tensor * q_cur = ggml_concat(ctx, q_nope, q_pe, 0);
                if (is_own_kv) {
                    ggml_tensor * kv_cur = ops::build_norm(ctx, ggml_mul_mat(ctx, wl.wkv, cur), wl.wkv_a_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
                    kv_cur = ggml_reshape_3d(ctx, kv_cur, hd_k, 1, n_tokens);
                    ggml_tensor * k_n = ggml_view_3d(ctx, kv_cur, n_nope, 1, n_tokens, kv_cur->nb[1], kv_cur->nb[2], 0);
                    ggml_tensor * k_r = ggml_view_3d(ctx, kv_cur, n_rot,  1, n_tokens, kv_cur->nb[1], kv_cur->nb[2], ggml_row_size(kv_cur->type, n_nope));
                    if (use_rope) {
                        k_r = ops::build_rope(ctx, k_r, out_h.inp_pos, w4->rope_freqs, arch.rope_mode, n_rot, arch.n_ctx_train, rbase, arch.rope_freq_scale, nullptr, &rs);
                    }
                    ggml_tensor * kv_rot = ggml_reshape_2d(ctx, ggml_concat(ctx, k_n, k_r, 0), hd_k, n_tokens);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_ls.k_lat, kv_rot, out_h.inp_kv_idxs));
                }
                ggml_tensor * kv_rd = ggml_view_3d(ctx, kv_ls.k_lat, hd_k, 1, n_kv, kv_ls.k_lat->nb[1], kv_ls.k_lat->nb[1], 0);
                ggml_tensor * k_p = ggml_permute(ctx, kv_rd, 0, 2, 1, 3);
                ggml_tensor * q_p = ggml_permute(ctx, q_cur, 0, 2, 1, 3);
                ggml_tensor * kq = ggml_mul_mat(ctx, k_p, q_p);
                ggml_prec_set_acc(kq, GGML_PREC_F32);
                kq = wl.attn_sinks
                    ? apply_attn_sinks(ctx, kq, layer_mask, wl.attn_sinks, base_kq_scale)
                    : ggml_soft_max_ext(ctx, kq, layer_mask, base_kq_scale, 0.0f);
                ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, k_p));
                ggml_tensor * kqv_r = ggml_mul_mat(ctx, vt, kq);
                if (hd_v < hd_k) {
                    kqv_r = ggml_cont(ctx, ggml_view_3d(ctx, kqv_r, hd_v, n_tokens, nh_l, kqv_r->nb[1], kqv_r->nb[2], 0));
                }
                ao = ggml_cont_2d(ctx, ggml_permute(ctx, kqv_r, 0, 2, 1, 3), nh_l * hd_v, n_tokens);
                ao = apply_grouped_wo(ctx, ao, wl, *w4, n_tokens);
            } else {
                // Absorbed MLA path (deepseek32, glm-dsa, glm5-next full, bailingmoe3 full, mistral-large4, hy_v4, hy_v4_flash).
                const int64_t kv_lr  = w4->kv_lora_rank;
                const int64_t n_nope = hd_k - n_rot;
                ggml_tensor * q_nope = ggml_view_3d(ctx, q_all, n_nope, nh_l, n_tokens, q_all->nb[1], q_all->nb[2], 0);
                ggml_tensor * q_pe   = ggml_view_3d(ctx, q_all, n_rot,  nh_l, n_tokens, q_all->nb[1], q_all->nb[2], ggml_row_size(q_all->type, n_nope));
                if (use_rope) {
                    q_pe = ops::build_rope(ctx, q_pe, out_h.inp_pos, w4->rope_freqs, arch.rope_mode, n_rot, arch.n_ctx_train, rbase, arch.rope_freq_scale, nullptr, &rs);
                }
                q_nope = ggml_permute(ctx, q_nope, 0, 2, 1, 3);
                q_nope = ggml_permute(ctx, ggml_mul_mat(ctx, wl.wk_b, q_nope), 0, 2, 1, 3);
                ggml_tensor * q_cur = ggml_concat(ctx, q_nope, q_pe, 0);
                if (wl.attn_ssmax_w && out_h.inp_ssmax_logpos) {
                    ggml_tensor * sc = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, wl.attn_ssmax_w, 1, nh_l), out_h.inp_ssmax_logpos);
                    if (wl.attn_ssmax_b) { sc = ggml_add(ctx, sc, ggml_reshape_2d(ctx, wl.attn_ssmax_b, nh_l, 1)); }
                    q_cur = ggml_mul(ctx, q_cur, ggml_reshape_3d(ctx, sc, 1, nh_l, n_tokens));
                }
                if (is_own_kv) {
                    ggml_tensor * kv_pe = ggml_mul_mat(ctx, wl.wkv_a_mqa, cur);
                    ggml_tensor * kv_c  = ggml_view_2d(ctx, kv_pe, kv_lr, n_tokens, ggml_row_size(kv_pe->type, kv_lr + n_rot), 0);
                    ggml_tensor * k_pe  = ggml_view_3d(ctx, kv_pe, n_rot, 1, n_tokens,
                                                       ggml_row_size(kv_pe->type, kv_lr + n_rot),
                                                       ggml_row_size(kv_pe->type, kv_lr + n_rot),
                                                       ggml_row_size(kv_pe->type, kv_lr));
                    if (use_rope) {
                        k_pe = ops::build_rope(ctx, k_pe, out_h.inp_pos, w4->rope_freqs, arch.rope_mode, n_rot, arch.n_ctx_train, rbase, arch.rope_freq_scale, nullptr, &rs);
                    }
                    kv_c = ops::build_norm(ctx, kv_c, wl.wkv_a_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
                    ggml_tensor * kv_flat = ggml_reshape_2d(ctx, ggml_concat(ctx, ggml_reshape_3d(ctx, kv_c, kv_lr, 1, n_tokens), k_pe, 0), kv_lr + n_rot, n_tokens);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_ls.k_lat, kv_flat, out_h.inp_kv_idxs));
                }
                ggml_tensor * k_rd = ggml_view_3d(ctx, kv_ls.k_lat, kv_lr + n_rot, 1, n_kv, kv_ls.k_lat->nb[1], kv_ls.k_lat->nb[1], 0);
                ggml_tensor * v_rd = ggml_view_3d(ctx, kv_ls.k_lat, kv_lr, 1, n_kv, kv_ls.k_lat->nb[1], kv_ls.k_lat->nb[1], 0);
                ggml_tensor * k_p = ggml_permute(ctx, k_rd, 0, 2, 1, 3);
                ggml_tensor * q_p = ggml_permute(ctx, q_cur, 0, 2, 1, 3);
                ggml_tensor * kq = ggml_mul_mat(ctx, k_p, q_p);
                ggml_prec_set_acc(kq, GGML_PREC_F32);
                kq = wl.attn_sinks
                    ? apply_attn_sinks(ctx, kq, layer_mask, wl.attn_sinks, base_kq_scale)
                    : ggml_soft_max_ext(ctx, kq, layer_mask, base_kq_scale, 0.0f);
                ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, v_rd, 0, 2, 1, 3)));
                ggml_tensor * kqv = ggml_mul_mat(ctx, wl.wv_b, ggml_mul_mat(ctx, vt, kq));
                ao = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), nh_l * hd_v, n_tokens);
                if (wl.attn_gate) {
                    ggml_tensor * ag = ggml_sigmoid(ctx, ggml_mul_mat(ctx, wl.attn_gate, attn_normed));
                    if (w4->attn_gate_per_head) {
                        ao = ggml_reshape_3d(ctx, ao, hd_v, nh_l, n_tokens);
                        ao = ggml_reshape_2d(ctx, ggml_mul(ctx, ao, ggml_reshape_3d(ctx, ag, 1, nh_l, n_tokens)), nh_l * hd_v, n_tokens);
                    } else {
                        ao = ggml_mul(ctx, ao, ag);
                    }
                }
                ao = ggml_mul_mat(ctx, wl.wo, ao);
            }
        }

        if (wl.attn_post_norm) {
            ao = ops::build_norm(ctx, ao, wl.attn_post_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        }
        if (w4->use_ihc) {
            inpL = hc::build_ihc_post(ctx, ao, inpL, hc_a.post);
        } else if (w4->use_mhc) {
            inpL = hc::build_mhc_post(ctx, ao, inpL, hc_a.post, hc_a.comb);
        } else {
            inpL = ggml_add(ctx, inpL, ao);
        }

        hc::HcPreOut hc_f{};
        ggml_tensor * x_ffn_in = inpL;
        if (w4->use_ihc) {
            hc_f = hc::build_ihc_pre(ctx, inpL, wl.hc_ffn_fn, wl.hc_ffn_scale, wl.hc_ffn_base,
                                     w4->hc_eps, w4->hc_magnitude, arch.norm_eps);
            x_ffn_in = hc_f.reduced;
        } else if (w4->use_mhc) {
            hc_f = hc::build_mhc_pre(ctx, inpL, wl.hc_ffn_fn, wl.hc_ffn_scale, wl.hc_ffn_base,
                                     w4->hc_eps, w4->hc_sinkhorn_iters, arch.norm_eps);
            x_ffn_in = hc_f.reduced;
        }

        cur = ops::build_norm(ctx, x_ffn_in, bl.ffn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * ffn = build_w4_ffn(ctx, gf, cur, bl, wl, *w4, arch, out_h.inp_tokens, il);
        if (wl.ffn_post_norm) {
            ffn = ops::build_norm(ctx, ffn, wl.ffn_post_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        }
        if (w4->use_ihc) {
            inpL = hc::build_ihc_post(ctx, ffn, inpL, hc_f.post);
        } else if (w4->use_mhc) {
            inpL = hc::build_mhc_post(ctx, ffn, inpL, hc_f.post, hc_f.comb);
        } else {
            inpL = ggml_add(ctx, inpL, ffn);
        }
    }

    ggml_tensor * h = inpL;
    if (has_hc) {
        h = (w4->hc_head_fn && w4->hc_head_scale && w4->hc_head_base)
            ? hc::build_hc_head(ctx, inpL, w4->hc_head_fn, w4->hc_head_scale, w4->hc_head_base, w4->hc_eps, arch.norm_eps)
            : hc::build_hc_mean(ctx, inpL);
    }
    h = ops::build_norm(ctx, h, model.output_norm(), nullptr, NormKind::RmsNorm, arch.norm_eps);

    out_h.n_outputs = static_cast<int32_t>(out_ids.size());
    if (out_h.n_outputs > 0 && out_h.n_outputs < n_tokens) {
        out_h.inp_out_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, out_h.n_outputs);
        ggml_set_name(out_h.inp_out_id, "inp_out_ids");
        ggml_set_input(out_h.inp_out_id);
        h = ggml_get_rows(ctx, h, out_h.inp_out_id);
    }
    ggml_tensor * logits = ggml_mul_mat(ctx, model.output(), h);
    if (arch.final_logit_softcap > 0.0f) {
        logits = ops::build_softcap(ctx, logits, arch.final_logit_softcap);
    }
    ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    out_h.logits = logits;
    return true;
}

} // namespace zwaan::native
