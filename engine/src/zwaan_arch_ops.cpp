// Zwaan Reusable Native Architecture Graph Primitives (Z4.1).
// Zero llama.cpp dependencies (pure libggml compute ops).

#include "zwaan_arch_ops.h"

#include <cmath>
#include <cstdio>

namespace zwaan::native::ops {

void set_indexed_name(ggml_tensor * t, const char * base, int32_t il) {
    if (!t || !base) { return; }
    if (il < 0) {
        ggml_set_name(t, base);
    } else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s-%d", base, il);
        ggml_set_name(t, buf);
    }
}

ggml_tensor * apply_hadamard_rot(ggml_context * ctx, ggml_tensor * x, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];
    ggml_tensor * r = ggml_is_contiguous(x)
        ? ggml_reshape_2d(ctx, x, n, ggml_nelements(x) / n)
        : ggml_cont_2d(ctx, x, n, ggml_nelements(x) / n);
    r = ggml_mul_mat(ctx, rot, r);
    ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
    return ggml_reshape_4d(ctx, r, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
}

ggml_tensor * build_norm(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  weight,
        ggml_tensor *  bias,
        NormKind       kind,
        float          eps) {
    ggml_tensor * cur = (kind == NormKind::LayerNorm)
        ? ggml_norm(ctx, x, eps)
        : ggml_rms_norm(ctx, x, eps);
    if (weight) {
        cur = ggml_mul(ctx, cur, weight);
    }
    if (bias) {
        cur = ggml_add(ctx, cur, bias);
    }
    return cur;
}

ggml_tensor * build_qk_norm(
        ggml_context * ctx,
        ggml_tensor *  x_3d,
        ggml_tensor *  weight,
        NormKind       kind,
        float          eps,
        int64_t        head_dim,
        int64_t        n_heads,
        int64_t        n_tokens) {
    if (!weight) {
        return x_3d;
    }
    if (weight->ne[0] == head_dim) {
        return build_norm(ctx, x_3d, weight, nullptr, kind, eps);
    }
    // Full-width Q/K norm (e.g. OLMo2 / OLMoE): normalize across [n_heads * head_dim] then reshape back.
    ggml_tensor * flat = ggml_is_contiguous(x_3d)
        ? ggml_reshape_2d(ctx, x_3d, head_dim * n_heads, n_tokens)
        : ggml_cont_2d(ctx, x_3d, head_dim * n_heads, n_tokens);
    flat = build_norm(ctx, flat, weight, nullptr, kind, eps);
    return ggml_reshape_3d(ctx, flat, head_dim, n_heads, n_tokens);
}

ggml_tensor * build_rope(
        ggml_context *          ctx,
        ggml_tensor *           x_3d,
        ggml_tensor *           inp_pos,
        ggml_tensor *           rope_freqs,
        RopeMode                mode,
        int64_t                 rope_dim,
        int64_t                 n_ctx_train,
        float                   freq_base,
        float                   freq_scale,
        const int32_t *         rope_sections,
        const RopeScalingSpec * scaling) {
    if (mode == RopeMode::None || rope_dim <= 0) {
        return x_3d;
    }
    const int   eff_ctx_orig = (scaling && scaling->n_ctx_orig > 0)
        ? static_cast<int>(scaling->n_ctx_orig)
        : static_cast<int>(n_ctx_train);
    const float ext_factor   = scaling ? scaling->ext_factor  : 0.0f;
    const float attn_factor  = scaling ? scaling->attn_factor : 1.0f;
    const float beta_fast    = scaling ? scaling->beta_fast   : 32.0f;
    const float beta_slow    = scaling ? scaling->beta_slow   : 1.0f;
    if (mode == RopeMode::Imrope && rope_sections != nullptr) {
        int secs[GGML_MROPE_SECTIONS] = {
            rope_sections[0], rope_sections[1], rope_sections[2], rope_sections[3]
        };
        return ggml_rope_multi(
            ctx, x_3d, inp_pos, rope_freqs,
            static_cast<int>(rope_dim),
            secs,
            static_cast<int>(mode),
            eff_ctx_orig,
            freq_base,
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast,
            beta_slow);
    }
    return ggml_rope_ext(
        ctx, x_3d, inp_pos, rope_freqs,
        static_cast<int>(rope_dim),
        static_cast<int>(mode),
        eff_ctx_orig,
        freq_base,
        freq_scale,
        ext_factor,
        attn_factor,
        beta_fast,
        beta_slow);
}

ggml_tensor * build_softcap(ggml_context * ctx, ggml_tensor * x, float cap) {
    if (!(cap > 0.0f)) {
        return x;
    }
    ggml_tensor * cur = ggml_scale(ctx, x, 1.0f / cap);
    cur = ggml_tanh(ctx, cur);
    return ggml_scale(ctx, cur, cap);
}

ggml_tensor * build_gated_activation(
        ggml_context * ctx,
        ggml_tensor *  gate,
        ggml_tensor *  up,
        FfnActivation  act) {
    switch (act) {
        case FfnActivation::SwiGlu:     return ggml_swiglu_split(ctx, gate, up);
        case FfnActivation::GeGlu:      return ggml_geglu_split(ctx, gate, up);
        case FfnActivation::GeGluErf:   return ggml_geglu_erf_split(ctx, gate, up);
        case FfnActivation::GeGluQuick: return ggml_geglu_quick_split(ctx, gate, up);
        case FfnActivation::ReGlu:      return ggml_reglu_split(ctx, gate, up);
        case FfnActivation::SwiGluOai:  return ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f);
    }
    return ggml_swiglu_split(ctx, gate, up);
}

ggml_tensor * build_dense_ffn(
        ggml_context * ctx,
        ggml_tensor *  cur,
        ggml_tensor *  w_gate,
        ggml_tensor *  b_gate,
        ggml_tensor *  w_up,
        ggml_tensor *  b_up,
        ggml_tensor *  w_down,
        ggml_tensor *  b_down,
        FfnActivation  act,
        int32_t        layer_idx) {
    if (!w_gate && w_up && act == FfnActivation::SwiGlu) {
        // Fused [gate | up] projection (phi3.cpp:52,133-138).
        ggml_tensor * up = ggml_mul_mat(ctx, w_up, cur);
        if (b_up) { up = ggml_add(ctx, up, b_up); }
        cur = ggml_swiglu(ctx, up);
        set_indexed_name(cur, "ffn_act", layer_idx);
        cur = ggml_mul_mat(ctx, w_down, cur);
        if (b_down) { cur = ggml_add(ctx, cur, b_down); }
        return cur;
    }
    ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, cur);
    if (b_gate) { gate = ggml_add(ctx, gate, b_gate); }
    ggml_tensor * up = ggml_mul_mat(ctx, w_up, cur);
    if (b_up) { up = ggml_add(ctx, up, b_up); }
    cur = build_gated_activation(ctx, gate, up, act);
    set_indexed_name(cur, "ffn_act", layer_idx);
    cur = ggml_mul_mat(ctx, w_down, cur);
    if (b_down) { cur = ggml_add(ctx, cur, b_down); }
    return cur;
}

ggml_tensor * build_moe_ffn(
        ggml_context *       ctx,
        ggml_cgraph *        gf,
        ggml_tensor *        cur,
        const LayerWeights & lw,
        const MoeSpec &      moe,
        FfnActivation        act,
        int32_t              layer_idx,
        ggml_tensor *        logits_in,
        ggml_tensor *        override_gate_exps,
        ggml_tensor *        override_up_exps,
        ggml_tensor *        override_down_exps,
        ggml_tensor *        override_gu_exps,
        ggml_tensor *        override_down_s) {
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_exp    = moe.n_expert;
    const int64_t n_used   = moe.n_expert_used;

    // 1. Router logits [n_expert, n_tokens] (or caller-provided logits, e.g. Gemma 4 MoE)
    ggml_tensor * logits = logits_in ? logits_in : ggml_mul_mat(ctx, lw.ffn_gate_inp, cur);
    set_indexed_name(logits, "ffn_moe_logits", layer_idx);
    if (lw.ffn_gate_inp_b) {
        logits = ggml_add(ctx, logits, lw.ffn_gate_inp_b);
    }

    ggml_tensor * probs = nullptr;
    switch (moe.gating) {
        case MoeGatingFunc::Softmax:        probs = ggml_soft_max(ctx, logits); break;
        case MoeGatingFunc::Sigmoid:        probs = ggml_sigmoid(ctx, logits); break;
        case MoeGatingFunc::SoftmaxWeight:  probs = logits; break;
        case MoeGatingFunc::SqrtSoftplus:   probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits)); break;
    }
    set_indexed_name(probs, "ffn_moe_probs", layer_idx);

    // 2. Top-k expert selection (optional DeepSeek V3 selection bias & group top-k routing)
    ggml_tensor * selection_probs = probs;
    if (lw.ffn_exp_probs_b) {
        selection_probs = ggml_add(ctx, probs, lw.ffn_exp_probs_b);
        set_indexed_name(selection_probs, "ffn_moe_probs_biased", layer_idx);
    }
    if (moe.n_expert_groups > 1 && moe.n_group_used > 0 && n_tokens > 0) {
        // Matches llama.cpp llama-graph.cpp:2543-2564 (sum of top-2 scores per group).
        const int64_t n_exp_per_group = n_exp / moe.n_expert_groups;
        ggml_tensor * sel_groups = ggml_reshape_3d(
            ctx, selection_probs, n_exp_per_group, moe.n_expert_groups, n_tokens);
        ggml_tensor * g_top2 = ggml_argsort_top_k(ctx, sel_groups, 2);
        ggml_tensor * g_scores = ggml_get_rows(
            ctx,
            ggml_reshape_4d(ctx, sel_groups, 1, sel_groups->ne[0], sel_groups->ne[1], sel_groups->ne[2]),
            g_top2);
        g_scores = ggml_sum_rows(
            ctx, ggml_reshape_3d(ctx, g_scores, g_scores->ne[1], g_scores->ne[2], g_scores->ne[3]));
        g_scores = ggml_reshape_2d(ctx, g_scores, g_scores->ne[1], g_scores->ne[2]);
        ggml_tensor * exp_groups = ggml_argsort_top_k(ctx, g_scores, static_cast<int>(moe.n_group_used));
        set_indexed_name(exp_groups, "ffn_moe_group_topk", layer_idx);
        ggml_tensor * kept = ggml_get_rows(ctx, sel_groups, exp_groups);
        ggml_tensor * masked = ggml_set_rows(ctx, ggml_fill(ctx, sel_groups, -INFINITY), kept, exp_groups);
        selection_probs = ggml_reshape_2d(ctx, masked, n_exp, n_tokens);
    }
    ggml_tensor * selected_experts = ggml_argsort_top_k(ctx, selection_probs, static_cast<int>(n_used));
    set_indexed_name(selected_experts, "ffn_moe_topk", layer_idx);

    ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, n_exp, n_tokens);
    ggml_tensor * weights  = ggml_get_rows(ctx, probs_3d, selected_experts); // [1, n_used, n_tokens]

    if (moe.gating == MoeGatingFunc::SoftmaxWeight) {
        weights = ggml_reshape_2d(ctx, weights, n_used, n_tokens);
        weights = ggml_soft_max(ctx, weights);
        weights = ggml_reshape_3d(ctx, weights, 1, n_used, n_tokens);
    }
    if (moe.norm_weights) {
        weights = ggml_reshape_2d(ctx, weights, n_used, n_tokens);
        ggml_tensor * wsum = ggml_sum_rows(ctx, weights);
        wsum = ggml_clamp(ctx, wsum, 6.103515625e-5f, INFINITY);
        weights = ggml_div(ctx, weights, wsum);
        weights = ggml_reshape_3d(ctx, weights, 1, n_used, n_tokens);
    }
    if (moe.weights_scale != 0.0f && moe.weights_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, moe.weights_scale);
    }
    set_indexed_name(weights, "ffn_moe_weights", layer_idx);
    ggml_build_forward_expand(gf, selected_experts);
    ggml_build_forward_expand(gf, weights);
    ggml_build_forward_expand(gf, cur);

    // 3. Routed expert projections via ggml_mul_mat_id / ggml_mul_mat_id_ext
    ggml_tensor * w_gu   = override_gu_exps   ? override_gu_exps   : lw.ffn_gate_up_exps;
    ggml_tensor * w_gate = override_gate_exps ? override_gate_exps : lw.ffn_gate_exps;
    ggml_tensor * w_up   = override_up_exps   ? override_up_exps   : lw.ffn_up_exps;
    ggml_tensor * w_down = override_down_exps ? override_down_exps : lw.ffn_down_exps;
    ggml_tensor * w_ds   = override_down_s    ? override_down_s    : lw.ffn_down_exps_s;
    q40::CustomQ40MatMulCtx * z_gu   = override_gu_exps   ? nullptr : lw.ffn_gate_up_exps_z40;
    q40::CustomQ40MatMulCtx * z_gate = override_gate_exps ? nullptr : lw.ffn_gate_exps_z40;
    q40::CustomQ40MatMulCtx * z_up   = override_up_exps   ? nullptr : lw.ffn_up_exps_z40;
    q40::CustomQ40MatMulCtx * z_down = override_down_exps ? nullptr : lw.ffn_down_exps_z40;

    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    ggml_tensor * gate = nullptr;
    ggml_tensor * up   = nullptr;
    if (w_gu) {
        ggml_tensor * gu = build_moe_proj_id(ctx, w_gu, z_gu, cur_3d, selected_experts);
        const int64_t n_ff_exp = gu->ne[0] / 2;
        gate = ggml_view_3d(ctx, gu, n_ff_exp, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
        up   = ggml_view_3d(ctx, gu, n_ff_exp, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2],
                            static_cast<size_t>(n_ff_exp) * gu->nb[0]);
    } else {
        gate = build_moe_proj_id(ctx, w_gate, z_gate, cur_3d, selected_experts);
        up   = build_moe_proj_id(ctx, w_up,   z_up,   cur_3d, selected_experts);
        if (lw.ffn_gate_exps_b) { gate = ggml_add_id(ctx, gate, lw.ffn_gate_exps_b, selected_experts); }
        if (lw.ffn_up_exps_b)   { up   = ggml_add_id(ctx, up,   lw.ffn_up_exps_b,   selected_experts); }
    }
    ggml_tensor * h = build_gated_activation(ctx, gate, up, act);
    ggml_tensor * experts = build_moe_proj_id(ctx, w_down, z_down, h, selected_experts, w_ds); // [n_embd, n_used, n_tokens]
    if (lw.ffn_down_exps_b) {
        experts = ggml_add_id(ctx, experts, lw.ffn_down_exps_b, selected_experts);
    }
    set_indexed_name(experts, "ffn_moe_down", layer_idx);

    // 4. Weighted sum over selected experts -> [n_embd, n_tokens]
    experts = ggml_mul(ctx, experts, weights);
    ggml_tensor * out = ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0);
    for (int64_t k = 1; k < n_used; ++k) {
        ggml_tensor * slot = ggml_view_2d(
            ctx, experts, n_embd, n_tokens, experts->nb[2],
            static_cast<size_t>(k) * experts->nb[1]);
        out = ggml_add(ctx, out, slot);
    }
    set_indexed_name(out, "ffn_moe_out", layer_idx);

    // 5. Optional shared expert (e.g. Qwen2MoE with sigmoid gate, Granite MoE without gate)
    if (lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp) {
        ggml_tensor * sh = build_dense_ffn(
            ctx, cur,
            lw.ffn_gate_shexp, nullptr,
            lw.ffn_up_shexp,   nullptr,
            lw.ffn_down_shexp, nullptr,
            act, layer_idx);
        if (lw.ffn_gate_inp_shexp) {
            ggml_tensor * sh_gate_inp = ggml_mul_mat(ctx, lw.ffn_gate_inp_shexp, cur);
            ggml_tensor * sh_gate = ggml_sigmoid(ctx, sh_gate_inp);
            sh = ggml_mul(ctx, sh, sh_gate);
        }
        set_indexed_name(sh, "ffn_shexp_out", layer_idx);
        out = ggml_add(ctx, out, sh);
    }

    return out;
}

} // namespace zwaan::native::ops
