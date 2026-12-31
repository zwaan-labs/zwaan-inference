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
        int64_t        n_tokens,
        ggml_tensor *  bias,
        bool           no_weight) {
    if (no_weight) {
        return build_norm(ctx, x_3d, nullptr, nullptr, kind, eps);
    }
    if (!weight) {
        return x_3d;
    }
    if (weight->ne[0] == head_dim) {
        return build_norm(ctx, x_3d, weight, bias, kind, eps);
    }
    // Full-width Q/K norm (e.g. OLMo2 / OLMoE / MPT / MiniMax-M2): normalize across [n_heads * head_dim] then reshape back.
    ggml_tensor * flat = ggml_is_contiguous(x_3d)
        ? ggml_reshape_2d(ctx, x_3d, head_dim * n_heads, n_tokens)
        : ggml_cont_2d(ctx, x_3d, head_dim * n_heads, n_tokens);
    flat = build_norm(ctx, flat, weight, bias, kind, eps);
    return ggml_reshape_3d(ctx, flat, head_dim, n_heads, n_tokens);
}

void fill_attn_temp_scale(
        const int32_t * pos,
        int32_t         n_tokens,
        float           temp_scale,
        float           temp_offset,
        int64_t         floor_scale,
        float *         dst) {
    const double fs = (floor_scale > 0) ? static_cast<double>(floor_scale) : 1.0;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const double p = static_cast<double>(pos[i]) + static_cast<double>(temp_offset);
        const double fl = std::floor(p / fs);
        const double val = std::log(std::max(0.0, fl) + 1.0) * static_cast<double>(temp_scale) + 1.0;
        dst[i] = static_cast<float>(val);
    }
}

ggml_tensor * build_dense_layer_attn(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_tensor *         cur,
        const LayerWeights &  lw,
        const ModelArchDesc & arch,
        int64_t               il,
        bool                  is_swa,
        int32_t               cur_n_rows,
        int32_t               layer_n_kv,
        ggml_tensor *         cur_pos,
        ggml_tensor *         layer_kv_idxs,
        ggml_tensor *         layer_mask,
        ggml_tensor *         kv_k_dst,
        ggml_tensor *         kv_v_dst,
        ggml_tensor *         kv_k_read,
        ggml_tensor *         kv_v_read,
        ggml_tensor *         k_rot,
        ggml_tensor *         v_rot,
        ggml_tensor *         eff_rope_factors,
        ggml_tensor *         inp_attn_scale,
        bool                  use_flash_attn) {
    const int32_t layer_idx  = static_cast<int32_t>(il);
    const int64_t hd_k       = arch.head_dim_k_at(il);
    const int64_t hd_v       = arch.head_dim_v_at(il);
    const int64_t n_head_l   = arch.head_at(il);
    const int64_t hkv_l      = arch.head_kv_at(il);
    const bool    use_rope_l = arch.use_rope_at(il);
    const int64_t rope_dim   = arch.rope_dim_at(il, is_swa);
    const float   rope_base  = is_swa ? arch.rope_freq_base_swa : arch.rope_freq_base;
    ggml_tensor * attn_inp   = cur;
    if (arch.ignore_rope_freqs) { eff_rope_factors = nullptr; }
    if (arch.allow_zero_attn_or_ffn && n_head_l > 0 && hkv_l == 0) {
        ggml_tensor * out = ggml_mul_mat(ctx, lw.wo, cur);
        if (lw.bo) { out = ggml_add(ctx, out, lw.bo); }
        set_indexed_name(out, "attn_out", layer_idx);
        return out;
    }
    const float   attn_scale = (arch.attn_scale > 0.0f)
        ? arch.attn_scale
        : (1.0f / std::sqrt(static_cast<float>(hd_k)));
    const float   kq_scale   = arch.prescale_q ? 1.0f : attn_scale;
    const bool    has_kv_l   = (lw.wk != nullptr || lw.wqkv_dense != nullptr || lw.wkv_a_mqa != nullptr);
    const NormKind qk_norm_kind = arch.qk_norm_layer_norm ? NormKind::LayerNorm : arch.norm_kind;

    ggml_tensor * Qcur = nullptr;
    ggml_tensor * Kcur = nullptr;
    ggml_tensor * Vcur = nullptr;
    if (lw.wqkv_dense) {
        ggml_tensor * qkv = ggml_mul_mat(ctx, lw.wqkv_dense, cur);
        if (lw.bqkv_dense) { qkv = ggml_add(ctx, qkv, lw.bqkv_dense); }
        const int64_t q_dim = n_head_l * hd_k;
        const int64_t k_dim = hkv_l * hd_k;
        const int64_t v_dim = hkv_l * hd_v;
        const size_t  esize = ggml_element_size(qkv);
        Qcur = ggml_cont(ctx, ggml_view_2d(ctx, qkv, q_dim, cur_n_rows, qkv->nb[1], 0));
        Kcur = ggml_cont(ctx, ggml_view_2d(ctx, qkv, k_dim, cur_n_rows, qkv->nb[1], static_cast<size_t>(q_dim) * esize));
        Vcur = ggml_cont(ctx, ggml_view_2d(ctx, qkv, v_dim, cur_n_rows, qkv->nb[1], static_cast<size_t>(q_dim + k_dim) * esize));
        Qcur = ggml_reshape_3d(ctx, Qcur, hd_k, n_head_l, cur_n_rows);
        Kcur = ggml_reshape_3d(ctx, Kcur, hd_k, hkv_l, cur_n_rows);
    } else {
        Qcur = ggml_mul_mat(ctx, lw.wq, cur);
        if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
        set_indexed_name(Qcur, "Qcur_proj", layer_idx);
        Qcur = ggml_reshape_3d(ctx, Qcur, hd_k, n_head_l, cur_n_rows);
        if (has_kv_l) {
            Kcur = ggml_mul_mat(ctx, lw.wk, cur);
            if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
            set_indexed_name(Kcur, "Kcur_proj", layer_idx);
            Vcur = lw.wv ? ggml_mul_mat(ctx, lw.wv, cur) : Kcur;
            if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }
            Kcur = ggml_reshape_3d(ctx, Kcur, hd_k, hkv_l, cur_n_rows);
        }
    }

    const bool apply_qk_norm = arch.use_qk_norm && (!arch.qk_norm_no_weight || use_rope_l);
    if (apply_qk_norm && !arch.qk_norm_after_rope) {
        Qcur = build_qk_norm(ctx, Qcur, lw.attn_q_norm, qk_norm_kind, arch.norm_eps,
                             hd_k, n_head_l, cur_n_rows, lw.attn_q_norm_b, arch.qk_norm_no_weight);
        set_indexed_name(Qcur, "Qcur_normed", layer_idx);
    }
    if (use_rope_l) {
        Qcur = build_rope(ctx, Qcur, cur_pos, eff_rope_factors, arch.rope_mode,
                          rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale,
                          nullptr, &arch.rope_scaling);
    }
    if (inp_attn_scale && (!arch.swa_chunked || !use_rope_l)) {
        Qcur = ggml_mul(ctx, Qcur, inp_attn_scale);
        set_indexed_name(Qcur, "Qcur_attn_temp_scaled", layer_idx);
    }
    set_indexed_name(Qcur, "Qcur", layer_idx);
    if (apply_qk_norm && arch.qk_norm_after_rope) {
        Qcur = build_qk_norm(ctx, Qcur, lw.attn_q_norm, qk_norm_kind, arch.norm_eps,
                             hd_k, n_head_l, cur_n_rows, lw.attn_q_norm_b, arch.qk_norm_no_weight);
        set_indexed_name(Qcur, "Qcur_normed", layer_idx);
    }
    if (arch.prescale_q) {
        Qcur = ggml_scale(ctx, Qcur, attn_scale);
    }
    if (k_rot) {
        Qcur = apply_hadamard_rot(ctx, Qcur, k_rot);
    }

    if (has_kv_l) {
        // Keep K norm->mul->rope->view->set_rows contiguous for GGML CUDA fusion matching (OPT-10).
        if (apply_qk_norm && !arch.qk_norm_after_rope) {
            Kcur = build_qk_norm(ctx, Kcur, lw.attn_k_norm, qk_norm_kind, arch.norm_eps,
                                 hd_k, hkv_l, cur_n_rows, lw.attn_k_norm_b, arch.qk_norm_no_weight);
            set_indexed_name(Kcur, "Kcur_normed", layer_idx);
        }
        if (use_rope_l) {
            Kcur = build_rope(ctx, Kcur, cur_pos, eff_rope_factors, arch.rope_mode,
                              rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale,
                              nullptr, &arch.rope_scaling);
        }
        set_indexed_name(Kcur, "Kcur", layer_idx);
        if (apply_qk_norm && arch.qk_norm_after_rope) {
            Kcur = build_qk_norm(ctx, Kcur, lw.attn_k_norm, qk_norm_kind, arch.norm_eps,
                                 hd_k, hkv_l, cur_n_rows, lw.attn_k_norm_b, arch.qk_norm_no_weight);
            set_indexed_name(Kcur, "Kcur_normed", layer_idx);
        }
        if (k_rot) {
            Kcur = apply_hadamard_rot(ctx, Kcur, k_rot);
        }
        ggml_tensor * k_flat = ggml_view_2d(ctx, Kcur, hd_k * hkv_l, cur_n_rows, Kcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k_dst, k_flat, layer_kv_idxs));

        if (arch.v_unscaled_rms_norm) {
            Vcur = ggml_reshape_3d(ctx, Vcur, hd_v, hkv_l, cur_n_rows);
            Vcur = ggml_rms_norm(ctx, Vcur, arch.norm_eps);
            set_indexed_name(Vcur, "Vcur_normed", layer_idx);
        }
        set_indexed_name(Vcur, "Vcur", layer_idx);
        if (v_rot) {
            Vcur = apply_hadamard_rot(ctx, Vcur, v_rot);
        }
        ggml_tensor * v_flat = ggml_reshape_2d(ctx, Vcur, hd_v * hkv_l, cur_n_rows);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v_dst, v_flat, layer_kv_idxs));
    }

    ggml_tensor * q4 = ggml_view_4d(
        ctx, Qcur, Qcur->ne[0], Qcur->ne[1], cur_n_rows, 1,
        Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * cur_n_rows, 0);
    ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
    ggml_tensor * k_perm = ggml_permute(ctx, kv_k_read, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, kv_v_read, 0, 2, 1, 3);

    ggml_tensor * out = nullptr;
    if (use_flash_attn) {
        out = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, layer_mask,
                                  kq_scale, arch.max_alibi_bias, arch.attn_logit_softcap);
        if (lw.attn_sinks) { ggml_flash_attn_ext_set_sinks(out, lw.attn_sinks); }
        const int32_t fa_n_kv_max = (is_swa && !arch.swa_chunked && arch.sliding_window > 0)
            ? static_cast<int32_t>(std::min<int64_t>(arch.sliding_window, layer_n_kv))
            : 0;
        ggml_flash_attn_ext_set_n_kv_max(out, fa_n_kv_max);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        set_indexed_name(out, "__fattn__", layer_idx);
        if (v_rot) { out = apply_hadamard_rot(ctx, out, v_rot); }
        out = ggml_reshape_2d(ctx, out, hd_v * n_head_l, cur_n_rows);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        if (arch.attn_logit_softcap > 0.0f) {
            kq = ggml_scale(ctx, kq, kq_scale);
            kq = build_softcap(ctx, kq, arch.attn_logit_softcap);
            kq = ggml_soft_max_ext(ctx, kq, layer_mask, 1.0f, arch.max_alibi_bias);
        } else {
            kq = ggml_soft_max_ext(ctx, kq, layer_mask, kq_scale, arch.max_alibi_bias);
        }
        if (lw.attn_sinks) { ggml_soft_max_add_sinks(kq, lw.attn_sinks); }
        ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_perm));
        ggml_tensor * kqv = ggml_mul_mat(ctx, v_t, kq);
        out = ggml_permute(ctx, kqv, 0, 2, 1, 3);
        out = ggml_cont_2d(ctx, out, hd_v * n_head_l, cur_n_rows);
    }

    if (lw.wqkv_gate && arch.attn_gate_kind != 0) {
        ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.wqkv_gate, attn_inp));
        if (arch.attn_gate_kind == 1) {
            ggml_tensor * a3 = ggml_reshape_3d(ctx, out, hd_v, n_head_l, cur_n_rows);
            ggml_tensor * g3 = ggml_reshape_3d(ctx, gate, 1, n_head_l, cur_n_rows);
            out = ggml_reshape_2d(ctx, ggml_mul(ctx, a3, g3), hd_v * n_head_l, cur_n_rows);
        } else {
            out = ggml_mul(ctx, out, gate);
        }
        set_indexed_name(out, "attn_gated", layer_idx);
    }
    out = ggml_mul_mat(ctx, lw.wo, out);
    if (lw.bo) { out = ggml_add(ctx, out, lw.bo); }
    if (arch.attn_value_scale != 1.0f) {
        out = ggml_scale(ctx, out, arch.attn_value_scale);
    }
    set_indexed_name(out, "attn_out", layer_idx);
    return out;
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
        case FfnActivation::Gelu:
        case FfnActivation::ReluSqr:
        case FfnActivation::XIelu:      break;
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
        int32_t        layer_idx,
        const float *  xielu_params) {
    if (!w_gate && w_up && act == FfnActivation::XIelu && xielu_params) {
        ggml_tensor * up = ggml_mul_mat(ctx, w_up, cur);
        if (b_up) { up = ggml_add(ctx, up, b_up); }
        cur = ggml_xielu(ctx, up, xielu_params[0], xielu_params[1], xielu_params[2], xielu_params[3]);
        set_indexed_name(cur, "ffn_xielu", layer_idx);
        cur = ggml_mul_mat(ctx, w_down, cur);
        if (b_down) { cur = ggml_add(ctx, cur, b_down); }
        return cur;
    }
    if (!w_gate && w_up && (act == FfnActivation::Gelu || act == FfnActivation::ReluSqr)) {
        ggml_tensor * up = ggml_mul_mat(ctx, w_up, cur);
        if (b_up) { up = ggml_add(ctx, up, b_up); }
        cur = (act == FfnActivation::ReluSqr)
            ? ggml_sqr(ctx, ggml_relu(ctx, up))
            : ggml_gelu(ctx, up);
        set_indexed_name(cur, "ffn_act", layer_idx);
        cur = ggml_mul_mat(ctx, w_down, cur);
        if (b_down) { cur = ggml_add(ctx, cur, b_down); }
        return cur;
    }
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
        ggml_tensor *        override_down_s,
        float                router_logit_softcap) {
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
    if (router_logit_softcap > 0.0f) {
        logits = build_softcap(ctx, logits, router_logit_softcap);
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
    // Expand weights before selected_experts so argsort->view->get_rows->...->weights stays contiguous for topk_moe fusion (OPT-07).
    ggml_build_forward_expand(gf, weights);
    ggml_build_forward_expand(gf, selected_experts);
    ggml_build_forward_expand(gf, cur);

    // 3. Routed expert projections via ggml_mul_mat_id / ggml_mul_mat_id_ext
    ggml_tensor * w_gu   = override_gu_exps   ? override_gu_exps   : lw.ffn_gate_up_exps;
    ggml_tensor * w_gate = override_gate_exps ? override_gate_exps : lw.ffn_gate_exps;
    ggml_tensor * w_up   = override_up_exps   ? override_up_exps   : lw.ffn_up_exps;
    ggml_tensor * w_down = override_down_exps ? override_down_exps : lw.ffn_down_exps;
    ggml_tensor * w_ds   = override_down_s    ? override_down_s    : lw.ffn_down_exps_s;
// [Z10F-C2-NATIVE-BEGIN]
    q40::CustomQ40MatMulCtx * z_gu   = override_gu_exps   ? nullptr : lw.ffn_gate_up_exps_z40;
    q40::CustomQ40MatMulCtx * z_gate = override_gate_exps ? nullptr : lw.ffn_gate_exps_z40;
    q40::CustomQ40MatMulCtx * z_up   = override_up_exps   ? nullptr : lw.ffn_up_exps_z40;
    q40::CustomQ40MatMulCtx * z_down = override_down_exps ? nullptr : lw.ffn_down_exps_z40;
    q4k::CustomQ4KMatMulCtx * k_gu   = override_gu_exps   ? nullptr : lw.ffn_gate_up_exps_z4k;
    q4k::CustomQ4KMatMulCtx * k_gate = override_gate_exps ? nullptr : lw.ffn_gate_exps_z4k;
    q4k::CustomQ4KMatMulCtx * k_up   = override_up_exps   ? nullptr : lw.ffn_up_exps_z4k;
    q4k::CustomQ4KMatMulCtx * k_down = override_down_exps ? nullptr : lw.ffn_down_exps_z4k;

    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    ggml_tensor * gate = nullptr;
    ggml_tensor * up   = nullptr;
    if (w_gu) {
        ggml_tensor * gu = build_moe_proj_id(ctx, w_gu, z_gu, cur_3d, selected_experts, nullptr, k_gu);
        const int64_t n_ff_exp = gu->ne[0] / 2;
        gate = ggml_view_3d(ctx, gu, n_ff_exp, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
        up   = ggml_view_3d(ctx, gu, n_ff_exp, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2],
                            static_cast<size_t>(n_ff_exp) * gu->nb[0]);
    } else {
        gate = build_moe_proj_id(ctx, w_gate, z_gate, cur_3d, selected_experts, nullptr, k_gate);
        up   = build_moe_proj_id(ctx, w_up,   z_up,   cur_3d, selected_experts, nullptr, k_up);
        if (lw.ffn_gate_exps_b) { gate = ggml_add_id(ctx, gate, lw.ffn_gate_exps_b, selected_experts); }
        if (lw.ffn_up_exps_b)   { up   = ggml_add_id(ctx, up,   lw.ffn_up_exps_b,   selected_experts); }
    }
    const float clamp_exp = (layer_idx >= 0 && layer_idx < static_cast<int32_t>(moe.swiglu_clamp_exp.size()))
        ? moe.swiglu_clamp_exp[static_cast<size_t>(layer_idx)] : 0.0f;
    ggml_tensor * h = (clamp_exp > 0.0f && act == FfnActivation::SwiGlu)
        ? ggml_swiglu_clamp(ctx, gate, up, clamp_exp)
        : build_gated_activation(ctx, gate, up, act);
    ggml_tensor * experts = build_moe_proj_id(ctx, w_down, z_down, h, selected_experts, w_ds, k_down); // [n_embd, n_used, n_tokens]
// [Z10F-C2-NATIVE-END]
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

    // 5. Optional shared expert (split or fused ffn_up_shexp, optional sigmoid gate, optional swiglu clamp)
    if (lw.ffn_up_shexp && lw.ffn_down_shexp && (lw.ffn_gate_shexp || moe.has_fused_shexp_up)) {
        const float clamp_sh = (layer_idx >= 0 && layer_idx < static_cast<int32_t>(moe.swiglu_clamp_shexp.size()))
            ? moe.swiglu_clamp_shexp[static_cast<size_t>(layer_idx)] : 0.0f;
        ggml_tensor * sh = nullptr;
        if (clamp_sh > 0.0f && lw.ffn_gate_shexp && act == FfnActivation::SwiGlu) {
            ggml_tensor * sg = ggml_mul_mat(ctx, lw.ffn_gate_shexp, cur);
            ggml_tensor * su = ggml_mul_mat(ctx, lw.ffn_up_shexp, cur);
            sh = ggml_mul_mat(ctx, lw.ffn_down_shexp, ggml_swiglu_clamp(ctx, sg, su, clamp_sh));
        } else {
            sh = build_dense_ffn(
                ctx, cur,
                lw.ffn_gate_shexp, nullptr,
                lw.ffn_up_shexp,   nullptr,
                lw.ffn_down_shexp, nullptr,
                act, layer_idx);
        }
        if (lw.ffn_gate_inp_shexp) {
            ggml_tensor * sh_gate_inp = ggml_mul_mat(ctx, lw.ffn_gate_inp_shexp, cur);
            ggml_tensor * sh_gate = ggml_sigmoid(ctx, sh_gate_inp);
            sh = ggml_mul(ctx, sh, sh_gate);
        }
        set_indexed_name(sh, "ffn_shexp_out", layer_idx);
        out = ggml_add(ctx, out, sh);
        if (moe.n_expert_shared == 0 && !lw.ffn_gate_inp_shexp && moe.expert_group_scale == 0.5f) {
            out = ggml_scale(ctx, out, 0.5f); // cohere2moe.cpp:240-241
        }
    }

    return out;
}

// [Z10F-C2-DENSE-BEGIN]
ggml_tensor * build_grovemoe_chexps(
        ggml_context *       ctx,
        ggml_cgraph *        gf,
        ggml_tensor *        cur,
        ggml_tensor *        logits,
        const LayerWeights & lw,
        const MoeSpec &      moe,
        int32_t              layer_idx) {
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_ch     = moe.n_expert / moe.n_group_experts;
    const int64_t n_used   = std::min<int64_t>(moe.n_expert_used, n_ch);
    ggml_tensor * probs = ggml_soft_max(ctx, logits);
    ggml_tensor * sel_full = ggml_argsort_top_k(ctx, probs, static_cast<int>(n_used));
    // Match llama-graph.cpp:2574-2583: map selected expert indices into chunk-expert groups [0, n_ch).
    ggml_tensor * sel = ggml_cast(
        ctx, ggml_scale(ctx, ggml_cast(ctx, sel_full, GGML_TYPE_F32),
                        1.0f / static_cast<float>(moe.n_group_experts)), GGML_TYPE_I32);
    ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, probs->ne[0], n_tokens), sel);
    w = ggml_reshape_2d(ctx, w, n_used, n_tokens);
    ggml_tensor * wsum = ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5f, INFINITY);
    w = ggml_reshape_3d(ctx, ggml_div(ctx, w, wsum), 1, n_used, n_tokens);
    if (moe.weights_scale != 0.0f && moe.weights_scale != 1.0f) {
        w = ggml_scale(ctx, w, moe.weights_scale);
    }
    ggml_build_forward_expand(gf, sel);
    ggml_build_forward_expand(gf, w);
    ggml_tensor * cur3 = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    ggml_tensor * g = ggml_mul_mat_id(ctx, lw.ffn_gate_chexps, cur3, sel);
    ggml_tensor * u = ggml_mul_mat_id(ctx, lw.ffn_up_chexps, cur3, sel);
    ggml_tensor * h = ggml_swiglu_split(ctx, g, u);
    ggml_tensor * y = ggml_mul(ctx, ggml_mul_mat_id(ctx, lw.ffn_down_chexps, h, sel), w);
    ggml_tensor * out = ggml_view_2d(ctx, y, n_embd, n_tokens, y->nb[2], 0);
    for (int64_t k = 1; k < n_used; ++k) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, y, n_embd, n_tokens, y->nb[2], static_cast<size_t>(k) * y->nb[1]));
    }
    set_indexed_name(out, "ffn_adj_moe_out", layer_idx);
    return ggml_add(ctx, cur, ggml_scale(ctx, out, moe.expert_group_scale));
}
// [Z10F-C2-DENSE-END]

} // namespace zwaan::native::ops
