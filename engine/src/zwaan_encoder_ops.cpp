// Zwaan Bidirectional Encoder, Pooling & BitNet Ternary Execution Ops (Z10F).
// Zero llama.cpp dependencies (pure libggml compute substrate).
//
// Supports:
// - Bidirectional encoders: bert, nomic-bert, jina-bert-v2 (ALiBi), modern-bert (SWA+RoPE), gritlm.
// - BitNet: attn_sub_norm / ffn_sub_norm with TQ1_0/TQ2_0 on CPU (CUDA lacks TQ1_0/TQ2_0 kernels in ggml 1579b02).

#include "zwaan_ssm_ops.h"
#include "zwaan_arch_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace zwaan::native::encoder {

namespace {

ArchValidationResult fail_enc(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

float alibi_head_slope(int32_t h, int32_t n_head, float max_bias) {
    if (n_head <= 0 || max_bias <= 0.0f) { return 0.0f; }
    const int32_t n_head_log2_floor = 1 << static_cast<int32_t>(std::floor(std::log2(static_cast<double>(n_head))));
    const float m0 = std::pow(2.0f, -max_bias / static_cast<float>(n_head_log2_floor));
    const float m1 = std::pow(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2_floor));
    if (h < n_head_log2_floor) {
        return std::pow(m0, static_cast<float>(h + 1));
    }
    return std::pow(m1, static_cast<float>(2 * (h - n_head_log2_floor) + 1));
}

ggml_tensor * build_enc_ffn(
        ggml_context *              ctx,
        ggml_tensor *               cur,
        const EncoderLayerWeights & lw,
        const EncoderConfig &       cfg,
        int32_t                     layer_idx) {
    if (lw.ffn_gate) {
        return ops::build_dense_ffn(ctx, cur, lw.ffn_gate, nullptr, lw.ffn_up, lw.ffn_up_b,
                                    lw.ffn_down, lw.ffn_down_b, cfg.ffn_act, layer_idx);
    }
    // ModernBERT / Jina-BERT-v2 fused [gate | up] inside ffn_up (ne[1] == 2 * n_ff).
    if (cfg.ffn_gated || (lw.ffn_up && lw.ffn_up->ne[1] == 2 * cfg.n_ff)) {
        ggml_tensor * ug = ggml_mul_mat(ctx, lw.ffn_up, cur);
        if (lw.ffn_up_b) { ug = ggml_add(ctx, ug, lw.ffn_up_b); }
        const int64_t half = ug->ne[0] / 2;
        const size_t  es   = ggml_element_size(ug);
        ggml_tensor * a = ggml_cont(ctx, ggml_view_2d(ctx, ug, half, ug->ne[1], ug->nb[1], 0));
        ggml_tensor * b = ggml_cont(ctx, ggml_view_2d(ctx, ug, half, ug->ne[1], ug->nb[1], static_cast<size_t>(half) * es));
        ggml_tensor * h = ops::build_gated_activation(ctx, a, b, cfg.ffn_act);
        ggml_tensor * y = ggml_mul_mat(ctx, lw.ffn_down, h);
        if (lw.ffn_down_b) { y = ggml_add(ctx, y, lw.ffn_down_b); }
        return y;
    }
    ggml_tensor * h = ggml_mul_mat(ctx, lw.ffn_up, cur);
    if (lw.ffn_up_b) { h = ggml_add(ctx, h, lw.ffn_up_b); }
    h = (cfg.ffn_act == FfnActivation::GeGluErf) ? ggml_gelu_erf(ctx, h) : ggml_gelu(ctx, h);
    ggml_tensor * y = ggml_mul_mat(ctx, lw.ffn_down, h);
    if (lw.ffn_down_b) { y = ggml_add(ctx, y, lw.ffn_down_b); }
    return y;
}

} // namespace

ArchValidationResult extract_encoder_config(
        const NativeGgufModel & model,
        ArchKind                kind,
        EncoderConfig &         c) {
    c = EncoderConfig{};
    const auto & m = model.metadata();
    const std::string & p = m.architecture;
    c.kind        = kind;
    {
        std::string lerr;
        if (!resolve_trunk_layers(m, c.n_layers, lerr)) { return fail_enc(lerr); }
    }
    c.n_embd      = m.embedding_length;
    c.n_ff        = m.feed_forward_length;
    c.n_head      = m.head_count;
    c.n_head_kv   = m.head_count_kv > 0 ? m.head_count_kv : m.head_count;
    c.head_dim    = m.key_length > 0 ? m.key_length : (c.n_head > 0 ? c.n_embd / c.n_head : 0);
    c.n_vocab     = m.vocab_size;
    c.n_ctx_train = m.context_length;
    c.n_embd_out  = model.kv_i64(p + ".embedding_length_out").value_or(c.n_embd);
    c.causal      = model.kv_bool(p + ".attention.causal").value_or(false);
    c.norm_eps    = m.layer_norm_eps > 0.0f ? m.layer_norm_eps : (m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-12f);
    c.rope_freq_base = m.rope_freq_base > 0.0f ? m.rope_freq_base : 10000.0f;
    c.rope_freq_base_swa = m.rope_freq_base_swa > 0.0f ? m.rope_freq_base_swa : c.rope_freq_base;
    c.sliding_window = m.sliding_window;

    if (c.n_layers <= 0 || c.n_embd <= 0 || c.n_head <= 0 || c.head_dim <= 0 || c.n_vocab <= 0 || c.n_ff <= 0) {
        return fail_enc(p + " requires positive block_count, embedding_length, feed_forward_length, head_count, vocab_size");
    }
    if (c.n_head_kv <= 0 || (c.n_head % c.n_head_kv) != 0) {
        return fail_enc(p + " invalid head_count/head_count_kv");
    }

    const int64_t pool_id = model.kv_i64(p + ".pooling_type").value_or(1); // 1=MEAN, 2=CLS, 3=LAST, 0=NONE
    if (pool_id == 0)      { c.pooling = PoolingKind::None; }
    else if (pool_id == 2) { c.pooling = PoolingKind::Cls; }
    else if (pool_id == 3) { c.pooling = PoolingKind::Last; }
    else                   { c.pooling = PoolingKind::Mean; }

    c.is_swa_layer.assign(static_cast<size_t>(c.n_layers), 0u);
    if (kind == ArchKind::Bert) {
        c.use_pos_embd  = true;
        c.use_type_embd = (model.find_tensor("token_types.weight") != nullptr);
        c.pre_norm      = false;
        c.norm_kind     = NormKind::LayerNorm;
        c.ffn_act       = FfnActivation::GeGlu;
    } else if (kind == ArchKind::NomicBert) {
        c.use_type_embd = (model.find_tensor("token_types.weight") != nullptr);
        c.use_rope      = true;
        c.pre_norm      = false;
        c.norm_kind     = NormKind::LayerNorm;
        c.ffn_act       = FfnActivation::SwiGlu;
        c.ffn_gated     = true;
    } else if (kind == ArchKind::JinaBertV2) {
        c.use_type_embd  = (model.find_tensor("token_types.weight") != nullptr);
        c.use_alibi      = true;
        c.alibi_max_bias = 8.0f;
        c.pre_norm       = false;
        c.norm_kind      = NormKind::LayerNorm;
        c.ffn_act        = FfnActivation::GeGlu;
    } else if (kind == ArchKind::ModernBert) {
        c.use_rope      = true;
        c.pre_norm      = true;
        c.norm_has_bias = false;
        c.norm_kind     = NormKind::LayerNorm;
        c.ffn_act       = FfnActivation::GeGluErf;
        c.ffn_gated     = true;
        if (const auto hact = model.kv_string(p + ".hidden_act"); hact && (*hact == "silu" || *hact == "swiglu")) {
            c.ffn_act = FfnActivation::SwiGlu;
        }
        if (c.sliding_window > 0) {
            for (int64_t il = 0; il < c.n_layers; ++il) {
                const bool is_swa = !m.sliding_window_pattern.empty() && il < static_cast<int64_t>(m.sliding_window_pattern.size())
                    ? (m.sliding_window_pattern[static_cast<size_t>(il)] != 0)
                    : ((il % 3) != 0);
                c.is_swa_layer[static_cast<size_t>(il)] = is_swa ? 1u : 0u;
            }
        }
    } else if (kind == ArchKind::GritLm) {
        c.use_rope      = true;
        c.pre_norm      = true;
        c.norm_has_bias = false;
        c.norm_kind     = NormKind::RmsNorm;
        c.ffn_act       = FfnActivation::SwiGlu;
        c.ffn_gated     = true;
        c.causal        = false; // GritLM embedding pass overrides decoder mask to bidirectional
    } else {
        return fail_enc("unsupported encoder arch kind");
    }
    return {true, {}};
}

void fill_bidirectional_mask(
        float * data,
        int32_t n_tokens,
        int32_t n_head,
        bool    causal,
        int32_t swa_window,
        bool    use_alibi,
        float   alibi_max_bias,
        int32_t head_idx_if_per_head) {
    const int32_t h_begin = (head_idx_if_per_head >= 0) ? head_idx_if_per_head : 0;
    const int32_t h_end   = (head_idx_if_per_head >= 0) ? (head_idx_if_per_head + 1) : (use_alibi ? n_head : 1);
    for (int32_t h = h_begin; h < h_end; ++h) {
        const float slope = use_alibi ? alibi_head_slope(h, n_head, alibi_max_bias) : 0.0f;
        float * slice = data + static_cast<size_t>(h - h_begin) * static_cast<size_t>(n_tokens) * static_cast<size_t>(n_tokens);
        for (int32_t q = 0; q < n_tokens; ++q) {
            for (int32_t k = 0; k < n_tokens; ++k) {
                const bool blocked_causal = causal && (k > q);
                const bool blocked_swa    = (swa_window > 0) && (std::abs(q - k) > swa_window);
                if (blocked_causal || blocked_swa) {
                    slice[static_cast<size_t>(q) * static_cast<size_t>(n_tokens) + static_cast<size_t>(k)] = -INFINITY;
                } else if (use_alibi) {
                    slice[static_cast<size_t>(q) * static_cast<size_t>(n_tokens) + static_cast<size_t>(k)] =
                        -slope * static_cast<float>(std::abs(q - k));
                } else {
                    slice[static_cast<size_t>(q) * static_cast<size_t>(n_tokens) + static_cast<size_t>(k)] = 0.0f;
                }
            }
        }
    }
}

std::vector<float> apply_pooling_and_norm(
        const float * token_embds,
        int32_t       n_tokens,
        int32_t       dim,
        PoolingKind   pooling,
        bool          l2_normalize) {
    if (!token_embds || n_tokens <= 0 || dim <= 0) { return {}; }
    std::vector<float> out(static_cast<size_t>(dim), 0.0f);
    if (pooling == PoolingKind::Cls) {
        std::copy(token_embds, token_embds + dim, out.begin());
    } else if (pooling == PoolingKind::Last) {
        const float * src = token_embds + static_cast<size_t>(n_tokens - 1) * static_cast<size_t>(dim);
        std::copy(src, src + dim, out.begin());
    } else {
        for (int32_t t = 0; t < n_tokens; ++t) {
            const float * src = token_embds + static_cast<size_t>(t) * static_cast<size_t>(dim);
            for (int32_t d = 0; d < dim; ++d) { out[static_cast<size_t>(d)] += src[d]; }
        }
        const float inv = 1.0f / static_cast<float>(n_tokens);
        for (int32_t d = 0; d < dim; ++d) { out[static_cast<size_t>(d)] *= inv; }
    }
    if (l2_normalize) {
        double sq = 0.0;
        for (float v : out) { sq += static_cast<double>(v) * static_cast<double>(v); }
        const float inv_n = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
        for (float & v : out) { v *= inv_n; }
    }
    return out;
}

bool build_bidirectional_encoder_graph(
        ggml_context *              ctx,
        ggml_cgraph *               gf,
        const EncoderConfig &       cfg,
        const EncoderModelWeights & weights,
        int32_t                     n_tokens,
        EncoderGraphInputs &        out_inp) {
    out_inp = EncoderGraphInputs{};
    if (!ctx || !gf || !weights.tok_embd || n_tokens <= 0 ||
        static_cast<int64_t>(weights.layers.size()) != cfg.n_layers) {
        return false;
    }
    const int64_t hd = cfg.head_dim;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    out_inp.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out_inp.inp_tokens, "inp_tokens");
    ggml_set_input(out_inp.inp_tokens);
    if (cfg.use_pos_embd || cfg.use_rope) {
        out_inp.inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(out_inp.inp_pos, "inp_pos");
        ggml_set_input(out_inp.inp_pos);
    }
    const int64_t mask_heads = cfg.use_alibi ? cfg.n_head : 1;
    out_inp.inp_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_tokens, n_tokens, mask_heads, 1);
    ggml_set_name(out_inp.inp_mask, "enc_mask");
    ggml_set_input(out_inp.inp_mask);

    bool any_swa = false;
    for (uint8_t f : cfg.is_swa_layer) { if (f) { any_swa = true; break; } }
    if (any_swa) {
        out_inp.inp_mask_swa = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_tokens, n_tokens, 1, 1);
        ggml_set_name(out_inp.inp_mask_swa, "enc_mask_swa");
        ggml_set_input(out_inp.inp_mask_swa);
    }

    ggml_tensor * inpL = ggml_get_rows(ctx, weights.tok_embd, out_inp.inp_tokens);
    if (cfg.use_type_embd && weights.type_embd) {
        inpL = ggml_add(ctx, inpL, ggml_view_1d(ctx, weights.type_embd, cfg.n_embd, 0));
    }
    if (cfg.use_pos_embd && weights.pos_embd) {
        inpL = ggml_add(ctx, inpL, ggml_get_rows(ctx, weights.pos_embd, out_inp.inp_pos));
    }
    if (weights.tok_norm) {
        inpL = ops::build_norm(ctx, inpL, weights.tok_norm, cfg.norm_has_bias ? weights.tok_norm_b : nullptr, cfg.norm_kind, cfg.norm_eps);
    }

    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const auto & lw   = weights.layers[static_cast<size_t>(il)];
        const int32_t li  = static_cast<int32_t>(il);
        const bool is_swa = (il < static_cast<int64_t>(cfg.is_swa_layer.size()) && cfg.is_swa_layer[static_cast<size_t>(il)] != 0);
        ggml_tensor * cur = (cfg.pre_norm && lw.attn_norm)
            ? ops::build_norm(ctx, inpL, lw.attn_norm, cfg.norm_has_bias ? lw.attn_norm_b : nullptr, cfg.norm_kind, cfg.norm_eps)
            : inpL;

        ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr;
        if (lw.wqkv) {
            ggml_tensor * qkv = ggml_mul_mat(ctx, lw.wqkv, cur);
            if (lw.bqkv) { qkv = ggml_add(ctx, qkv, lw.bqkv); }
            const int64_t qd = cfg.n_head * hd;
            const int64_t kvd = cfg.n_head_kv * hd;
            const size_t es = ggml_element_size(qkv);
            q = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, qkv, qd, n_tokens, qkv->nb[1], 0)), hd, cfg.n_head, n_tokens);
            k = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, qkv, kvd, n_tokens, qkv->nb[1], static_cast<size_t>(qd) * es)), hd, cfg.n_head_kv, n_tokens);
            v = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, qkv, kvd, n_tokens, qkv->nb[1], static_cast<size_t>(qd + kvd) * es)), hd, cfg.n_head_kv, n_tokens);
        } else {
            q = ggml_mul_mat(ctx, lw.wq, cur); if (lw.bq) { q = ggml_add(ctx, q, lw.bq); }
            k = ggml_mul_mat(ctx, lw.wk, cur); if (lw.bk) { k = ggml_add(ctx, k, lw.bk); }
            v = ggml_mul_mat(ctx, lw.wv, cur); if (lw.bv) { v = ggml_add(ctx, v, lw.bv); }
            q = ggml_reshape_3d(ctx, q, hd, cfg.n_head, n_tokens);
            k = ggml_reshape_3d(ctx, k, hd, cfg.n_head_kv, n_tokens);
            v = ggml_reshape_3d(ctx, v, hd, cfg.n_head_kv, n_tokens);
        }
        if (lw.attn_q_norm) {
            q = ggml_reshape_3d(ctx, ops::build_norm(ctx, ggml_reshape_2d(ctx, q, cfg.n_head * hd, n_tokens),
                                                     lw.attn_q_norm, lw.attn_q_norm_b, NormKind::LayerNorm, cfg.norm_eps), hd, cfg.n_head, n_tokens);
        }
        if (lw.attn_k_norm) {
            k = ggml_reshape_3d(ctx, ops::build_norm(ctx, ggml_reshape_2d(ctx, k, cfg.n_head_kv * hd, n_tokens),
                                                     lw.attn_k_norm, lw.attn_k_norm_b, NormKind::LayerNorm, cfg.norm_eps), hd, cfg.n_head_kv, n_tokens);
        }
        if (cfg.use_rope) {
            const float fbase = is_swa ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
            q = ops::build_rope(ctx, q, out_inp.inp_pos, nullptr, cfg.rope_mode, hd, cfg.n_ctx_train > 0 ? cfg.n_ctx_train : n_tokens, fbase, 1.0f);
            k = ops::build_rope(ctx, k, out_inp.inp_pos, nullptr, cfg.rope_mode, hd, cfg.n_ctx_train > 0 ? cfg.n_ctx_train : n_tokens, fbase, 1.0f);
        }

        ggml_tensor * qp = ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd, cfg.n_head, n_tokens, 1), 0, 2, 1, 3);
        ggml_tensor * kp = ggml_permute(ctx, ggml_reshape_4d(ctx, k, hd, cfg.n_head_kv, n_tokens, 1), 0, 2, 1, 3);
        ggml_tensor * vp = ggml_permute(ctx, ggml_reshape_4d(ctx, v, hd, cfg.n_head_kv, n_tokens, 1), 0, 2, 1, 3);
        ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx, kq, (is_swa && out_inp.inp_mask_swa) ? out_inp.inp_mask_swa : out_inp.inp_mask, kq_scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq);
        ggml_tensor * attn = ggml_mul_mat(ctx, lw.wo, ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd * cfg.n_head, n_tokens));
        if (lw.bo) { attn = ggml_add(ctx, attn, lw.bo); }

        ggml_tensor * ffn_inp = ggml_add(ctx, attn, inpL);
        if (!cfg.pre_norm && lw.attn_out_norm) {
            ffn_inp = ops::build_norm(ctx, ffn_inp, lw.attn_out_norm, lw.attn_out_norm_b, cfg.norm_kind, cfg.norm_eps);
        }
        ggml_tensor * ffn_in = (cfg.pre_norm && lw.ffn_norm)
            ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, cfg.norm_has_bias ? lw.ffn_norm_b : nullptr, cfg.norm_kind, cfg.norm_eps)
            : ffn_inp;
        ggml_tensor * ffn_out = build_enc_ffn(ctx, ffn_in, lw, cfg, li);
        inpL = ggml_add(ctx, ffn_out, ffn_inp);
        if (!cfg.pre_norm && lw.layer_out_norm) {
            inpL = ops::build_norm(ctx, inpL, lw.layer_out_norm, lw.layer_out_norm_b, cfg.norm_kind, cfg.norm_eps);
        }
        ops::set_indexed_name(inpL, "enc_l_out", li);
    }

    if (weights.output_norm) {
        inpL = ops::build_norm(ctx, inpL, weights.output_norm, nullptr, cfg.norm_kind, cfg.norm_eps);
    }
    if (weights.dense_2) {
        inpL = ggml_mul_mat(ctx, weights.dense_2, inpL);
        if (weights.dense_2_b) { inpL = ggml_add(ctx, inpL, weights.dense_2_b); }
    }
    out_inp.embeddings = inpL;
    ggml_set_name(out_inp.embeddings, "result_embd");
    ggml_set_output(out_inp.embeddings);
    ggml_build_forward_expand(gf, out_inp.embeddings);
    return true;
}

} // namespace zwaan::native::encoder

namespace zwaan::native::bitnet {

bool ggml_supports_ternary_type(ggml_type type, bool on_gpu) {
    if (type != GGML_TYPE_TQ1_0 && type != GGML_TYPE_TQ2_0) { return false; }
    // Empirically verified against pinned ggml 1579b02:
    // - ggml-cpu/ggml-cpu.c:410,416 implements vec_dot_tq1_0_q8_K & vec_dot_tq2_0_q8_K.
    // - ggml-cuda/ contains zero TQ1_0 / TQ2_0 matmul kernels (fail-closed on GPU).
    return !on_gpu;
}

bool build_bitnet_model_graph(
        ggml_context *             ctx,
        ggml_cgraph *              gf,
        const BitNetConfig &       cfg,
        const BitNetModelWeights & weights,
        int32_t                    n_tokens,
        BitNetGraphInputs &        out_inp) {
    out_inp = BitNetGraphInputs{};
    if (!ctx || !gf || !weights.tok_embd || !weights.output_norm || n_tokens <= 0 ||
        static_cast<int64_t>(weights.layers.size()) != cfg.n_layers) {
        return false;
    }
    const int64_t hd = cfg.head_dim;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    out_inp.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out_inp.inp_tokens, "inp_tokens");
    ggml_set_input(out_inp.inp_tokens);
    out_inp.inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out_inp.inp_pos, "inp_pos");
    ggml_set_input(out_inp.inp_pos);
    out_inp.inp_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_tokens, n_tokens, 1, 1);
    ggml_set_name(out_inp.inp_mask, "KQ_mask");
    ggml_set_input(out_inp.inp_mask);

    ggml_tensor * inpL = ggml_get_rows(ctx, weights.tok_embd, out_inp.inp_tokens);
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const auto & lw = weights.layers[static_cast<size_t>(il)];
        if (!lw.attn_sub_norm || !lw.ffn_sub_norm) { return false; }
        ggml_tensor * inpSA = inpL;
        ggml_tensor * cur = ops::build_norm(ctx, inpL, lw.attn_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);

        ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wq, cur), hd, cfg.n_head, n_tokens);
        ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wk, cur), hd, cfg.n_head_kv, n_tokens);
        ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wv, cur), hd, cfg.n_head_kv, n_tokens);
        q = ops::build_rope(ctx, q, out_inp.inp_pos, nullptr, cfg.rope_mode, cfg.rope_dim > 0 ? cfg.rope_dim : hd, cfg.n_ctx_train, cfg.rope_freq_base, 1.0f);
        k = ops::build_rope(ctx, k, out_inp.inp_pos, nullptr, cfg.rope_mode, cfg.rope_dim > 0 ? cfg.rope_dim : hd, cfg.n_ctx_train, cfg.rope_freq_base, 1.0f);

        ggml_tensor * qp = ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd, cfg.n_head, n_tokens, 1), 0, 2, 1, 3);
        ggml_tensor * kp = ggml_permute(ctx, ggml_reshape_4d(ctx, k, hd, cfg.n_head_kv, n_tokens, 1), 0, 2, 1, 3);
        ggml_tensor * vp = ggml_permute(ctx, ggml_reshape_4d(ctx, v, hd, cfg.n_head_kv, n_tokens, 1), 0, 2, 1, 3);
        ggml_tensor * kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, kp, qp), out_inp.inp_mask, kq_scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq);
        ggml_tensor * attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd * cfg.n_head, n_tokens);
        // BitNet sub-layer RMSNorm immediately before wo projection.
        attn = ops::build_norm(ctx, attn, lw.attn_sub_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        cur  = ggml_mul_mat(ctx, lw.wo, attn);
        if (lw.wo_b) { cur = ggml_add(ctx, cur, lw.wo_b); }

        ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
        cur = ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        ggml_tensor * gate = ggml_mul_mat(ctx, lw.ffn_gate, cur);
        ggml_tensor * up   = ggml_mul_mat(ctx, lw.ffn_up, cur);
        ggml_tensor * act  = cfg.use_relu_sqr ? ggml_sqr(ctx, ggml_relu(ctx, gate)) : ggml_silu(ctx, gate);
        ggml_tensor * sub  = ggml_mul(ctx, act, up);
        // BitNet sub-layer RMSNorm immediately before ffn_down projection.
        sub = ops::build_norm(ctx, sub, lw.ffn_sub_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        inpL = ggml_add(ctx, ggml_mul_mat(ctx, lw.ffn_down, sub), ffn_inp);
    }

    ggml_tensor * out_n = ops::build_norm(ctx, inpL, weights.output_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
    out_inp.logits = ggml_mul_mat(ctx, weights.output ? weights.output : weights.tok_embd, out_n);
    ggml_set_name(out_inp.logits, "result_output");
    ggml_set_output(out_inp.logits);
    ggml_build_forward_expand(gf, out_inp.logits);
    return true;
}

} // namespace zwaan::native::bitnet
