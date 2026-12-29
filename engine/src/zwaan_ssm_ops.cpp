// Zwaan Reusable SSM, Hybrid-Attention, ShortConv & KDA Compute Ops (Z10F).
// Zero llama.cpp dependencies (pure libggml compute substrate + RecurrentStateStore).

#include "zwaan_ssm_ops.h"
#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace zwaan::native::ssm {

namespace {

ArchValidationResult fail_ssm(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

int64_t kv_i64_or_arr0(const NativeGgufModel & m, const std::string & key, int64_t fallback = 0) {
    if (auto v = m.kv_i64(key)) { return *v; }
    if (auto a = m.kv_i64_array(key); a && !a->empty()) { return (*a)[0]; }
    return fallback;
}

ggml_tensor * build_relu_sqr_ffn(
        ggml_context * ctx,
        ggml_tensor *  cur,
        ggml_tensor *  w_up,
        ggml_tensor *  b_up,
        ggml_tensor *  w_down,
        ggml_tensor *  b_down) {
    ggml_tensor * h = ggml_mul_mat(ctx, w_up, cur);
    if (b_up) { h = ggml_add(ctx, h, b_up); }
    h = ggml_sqr(ctx, ggml_relu(ctx, h));
    ggml_tensor * y = ggml_mul_mat(ctx, w_down, h);
    if (b_down) { y = ggml_add(ctx, y, b_down); }
    return y;
}

ggml_tensor * build_ungated_moe_ffn(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_tensor *         cur,
        const SsmLayerWeights & lw,
        const MoeSpec &       moe,
        bool                  use_relu_sqr,
        int32_t               layer_idx) {
    const auto & l = lw.attn_ffn;
    const int64_t n_tok = cur->ne[1];
    ggml_tensor * inp_lat = lw.ffn_latent_down ? ggml_mul_mat(ctx, lw.ffn_latent_down, cur) : cur;
    ggml_tensor * logits = ggml_mul_mat(ctx, l.ffn_gate_inp, cur);
    ops::set_indexed_name(logits, "ffn_moe_logits", layer_idx);

    ggml_tensor * probs = (moe.gating == MoeGatingFunc::Sigmoid)
        ? ggml_sigmoid(ctx, logits)
        : ggml_soft_max(ctx, logits);
    ggml_tensor * sel_probs = l.ffn_exp_probs_b ? ggml_add(ctx, probs, l.ffn_exp_probs_b) : probs;
    ggml_tensor * topk = ggml_argsort_top_k(ctx, sel_probs, static_cast<int>(moe.n_expert_used));
    ops::set_indexed_name(topk, "ffn_moe_topk", layer_idx);
    ggml_build_forward_expand(gf, topk);

    ggml_tensor * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, moe.n_expert, n_tok), topk);
    if (moe.norm_weights) {
        ggml_tensor * w2 = ggml_reshape_2d(ctx, weights, moe.n_expert_used, n_tok);
        ggml_tensor * wsum = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
        weights = ggml_reshape_3d(ctx, ggml_div(ctx, w2, wsum), 1, moe.n_expert_used, n_tok);
    }
    if (moe.weights_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, moe.weights_scale);
    }

    ggml_tensor * up = ggml_mul_mat_id(ctx, l.ffn_up_exps, ggml_reshape_3d(ctx, inp_lat, inp_lat->ne[0], 1, n_tok), topk);
    ggml_tensor * act = use_relu_sqr ? ggml_sqr(ctx, ggml_relu(ctx, up)) : ggml_silu(ctx, up);
    if (l.ffn_gate_exps) {
        ggml_tensor * gate = ggml_mul_mat_id(ctx, l.ffn_gate_exps, ggml_reshape_3d(ctx, inp_lat, inp_lat->ne[0], 1, n_tok), topk);
        act = ggml_mul(ctx, ggml_silu(ctx, gate), act);
    }
    ggml_tensor * exp_out = ggml_mul_mat_id(ctx, l.ffn_down_exps, act, topk);
    exp_out = ggml_mul(ctx, exp_out, weights);
    ggml_tensor * out = ggml_view_2d(ctx, exp_out, exp_out->ne[0], n_tok, exp_out->nb[2], 0);
    out = ggml_cont(ctx, out);
    for (int64_t k = 1; k < moe.n_expert_used; ++k) {
        ggml_tensor * sl = ggml_view_2d(ctx, exp_out, exp_out->ne[0], n_tok, exp_out->nb[2],
                                        static_cast<size_t>(k) * exp_out->nb[1]);
        out = ggml_add(ctx, out, sl);
    }
    if (lw.ffn_latent_up) {
        out = ggml_mul_mat(ctx, lw.ffn_latent_up, out);
    }
    if (l.ffn_up_shexp && l.ffn_down_shexp) {
        ggml_tensor * sh = (!l.ffn_gate_shexp && use_relu_sqr)
            ? build_relu_sqr_ffn(ctx, cur, l.ffn_up_shexp, nullptr, l.ffn_down_shexp, nullptr)
            : ops::build_dense_ffn(ctx, cur, l.ffn_gate_shexp, nullptr, l.ffn_up_shexp, nullptr,
                                   l.ffn_down_shexp, nullptr, FfnActivation::SwiGlu, layer_idx);
        out = ggml_add(ctx, out, sh);
    }
    return out;
}

ggml_tensor * build_causal_attn_sublayer(
        ggml_context *          ctx,
        ggml_cgraph *           gf,
        ggml_tensor *           cur,
        const LayerWeights &    lw,
        const SsmHybridConfig & cfg,
        int64_t                 n_head_l,
        int64_t                 n_head_kv_l,
        ggml_tensor *           inp_pos,
        ggml_tensor *           inp_kv_idxs,
        ggml_tensor *           inp_mask,
        ggml_tensor *           k_cache,
        ggml_tensor *           v_cache,
        int32_t                 n_tokens,
        int32_t                 n_kv,
        int32_t                 layer_idx) {
    const int64_t hd_k = cfg.head_dim_k;
    const int64_t hd_v = cfg.head_dim_v > 0 ? cfg.head_dim_v : hd_k;
    const float kq_scale = (cfg.attn_scale > 0.0f) ? cfg.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd_k)));

    ggml_tensor * q = ggml_mul_mat(ctx, lw.wq, cur);
    if (lw.bq) { q = ggml_add(ctx, q, lw.bq); }
    q = ggml_reshape_3d(ctx, q, hd_k, n_head_l, n_tokens);

    ggml_tensor * k = ggml_mul_mat(ctx, lw.wk, cur);
    if (lw.bk) { k = ggml_add(ctx, k, lw.bk); }
    k = ggml_reshape_3d(ctx, k, hd_k, n_head_kv_l, n_tokens);

    ggml_tensor * v = ggml_mul_mat(ctx, lw.wv, cur);
    if (lw.bv) { v = ggml_add(ctx, v, lw.bv); }
    v = ggml_reshape_3d(ctx, v, hd_v, n_head_kv_l, n_tokens);

    if (cfg.use_qk_norm && lw.attn_q_norm && lw.attn_k_norm) {
        q = ops::build_qk_norm(ctx, q, lw.attn_q_norm, NormKind::RmsNorm, cfg.norm_eps, hd_k, n_head_l, n_tokens);
        k = ops::build_qk_norm(ctx, k, lw.attn_k_norm, NormKind::RmsNorm, cfg.norm_eps, hd_k, n_head_kv_l, n_tokens);
    }
    if (cfg.use_rope && inp_pos) {
        const int64_t rdim = cfg.rope_dim > 0 ? cfg.rope_dim : hd_k;
        q = ops::build_rope(ctx, q, inp_pos, lw.rope_freqs, cfg.rope_mode, rdim, n_kv,
                            cfg.rope_freq_base, cfg.rope_freq_scale, nullptr, nullptr);
        k = ops::build_rope(ctx, k, inp_pos, lw.rope_freqs, cfg.rope_mode, rdim, n_kv,
                            cfg.rope_freq_base, cfg.rope_freq_scale, nullptr, nullptr);
    }

    ggml_tensor * k_flat = ggml_view_2d(ctx, k, hd_k * n_head_kv_l, n_tokens, k->nb[2], 0);
    ggml_tensor * v_flat = ggml_reshape_2d(ctx, v, hd_v * n_head_kv_l, n_tokens);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, k_flat, inp_kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, v_flat, inp_kv_idxs));

    const int64_t kv_cap = k_cache->ne[1];
    if (kv_cap < n_kv || v_cache->ne[1] < n_kv ||
        k_cache->ne[0] != hd_k * n_head_kv_l || v_cache->ne[0] != hd_v * n_head_kv_l) {
        return nullptr;
    }
    ggml_tensor * k_read = ggml_view_4d(
        ctx, k_cache, hd_k, n_head_kv_l, n_kv, 1,
        ggml_row_size(k_cache->type, hd_k),
        ggml_row_size(k_cache->type, hd_k * n_head_kv_l),
        ggml_row_size(k_cache->type, hd_k * n_head_kv_l * kv_cap), 0);
    ggml_tensor * v_read = ggml_view_4d(
        ctx, v_cache, hd_v, n_head_kv_l, n_kv, 1,
        ggml_row_size(v_cache->type, hd_v),
        ggml_row_size(v_cache->type, hd_v * n_head_kv_l),
        ggml_row_size(v_cache->type, hd_v * n_head_kv_l * v_cache->ne[1]), 0);
    ggml_tensor * q_perm = ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd_k, n_head_l, n_tokens, 1), 0, 2, 1, 3);
    ggml_tensor * k_perm = ggml_permute(ctx, k_read, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_read, 0, 2, 1, 3);

    ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
    ggml_prec_set_acc(kq, GGML_PREC_F32);
    kq = ggml_soft_max_ext(ctx, kq, inp_mask, kq_scale, 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v_perm)), kq);
    ggml_tensor * attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd_v * n_head_l, n_tokens);
    ggml_tensor * out = ggml_mul_mat(ctx, lw.wo, attn);
    if (lw.bo) { out = ggml_add(ctx, out, lw.bo); }
    ops::set_indexed_name(out, "hybrid_attn_out", layer_idx);
    return out;
}

ggml_tensor * build_kimi_mla_sublayer(
        ggml_context *          ctx,
        ggml_cgraph *           gf,
        ggml_tensor *           cur,
        const LayerWeights &    lw,
        const SsmHybridConfig & cfg,
        ggml_tensor *           inp_kv_idxs,
        ggml_tensor *           inp_mask,
        ggml_tensor *           k_cache,
        ggml_tensor *           v_cache,
        int32_t                 n_tokens,
        int32_t                 n_kv,
        int32_t                 layer_idx) {
    // Kimi-Linear MLA has NO RoPE (rotary_emb=None in vLLM, kimi-linear.cpp:239,389).
    const int64_t n_head  = cfg.n_head;
    const int64_t kv_rank = cfg.kv_lora_rank;
    const int64_t k_mla   = cfg.key_length_mla;
    const int64_t v_mla   = cfg.value_length_mla;
    const int64_t rope_hd = cfg.rope_dim;
    const int64_t nope_hd = k_mla - rope_hd;
    const float kq_scale  = 1.0f / std::sqrt(static_cast<float>(k_mla));

    ggml_tensor * q_raw = lw.wq_a
        ? ggml_mul_mat(ctx, lw.wq_b, ops::build_norm(ctx, ggml_mul_mat(ctx, lw.wq_a, cur), lw.wq_a_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps))
        : ggml_mul_mat(ctx, lw.wq, cur);
    ggml_tensor * kv_pe = ggml_mul_mat(ctx, lw.wkv_a_mqa, cur);
    const size_t row_nb = ggml_row_size(kv_pe->type, kv_rank + rope_hd);
    ggml_tensor * kv_c = ggml_view_2d(ctx, kv_pe, kv_rank, n_tokens, row_nb, 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx, kv_pe, rope_hd, 1, n_tokens, row_nb, row_nb, ggml_row_size(kv_pe->type, kv_rank));
    kv_c = ops::build_norm(ctx, kv_c, lw.wkv_a_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);

    ggml_tensor * q_nope = ggml_view_3d(ctx, q_raw, nope_hd, n_head, n_tokens,
                                        ggml_row_size(q_raw->type, k_mla), ggml_row_size(q_raw->type, k_mla) * n_head, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx, q_raw, rope_hd, n_head, n_tokens,
                                      ggml_row_size(q_raw->type, k_mla), ggml_row_size(q_raw->type, k_mla) * n_head,
                                      ggml_row_size(q_raw->type, nope_hd));
    ggml_tensor * q_abs = ggml_permute(ctx, ggml_mul_mat(ctx, lw.wk_b, ggml_permute(ctx, q_nope, 0, 2, 1, 3)), 0, 2, 1, 3);
    ggml_tensor * q_cur = ggml_concat(ctx, q_abs, q_pe, 0);
    ggml_tensor * kv_c3 = ggml_reshape_3d(ctx, kv_c, kv_rank, 1, n_tokens);
    ggml_tensor * k_cur = ggml_concat(ctx, kv_c3, k_pe, 0);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, ggml_reshape_2d(ctx, k_cur, kv_rank + rope_hd, n_tokens), inp_kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, ggml_reshape_2d(ctx, kv_c3, kv_rank, n_tokens), inp_kv_idxs));

    ggml_tensor * k_rd = ggml_permute(ctx, ggml_reshape_4d(ctx, k_cache, kv_rank + rope_hd, 1, n_kv, 1), 0, 2, 1, 3);
    ggml_tensor * v_rd = ggml_permute(ctx, ggml_reshape_4d(ctx, v_cache, kv_rank, 1, n_kv, 1), 0, 2, 1, 3);
    ggml_tensor * q_p  = ggml_permute(ctx, ggml_reshape_4d(ctx, q_cur, kv_rank + rope_hd, n_head, n_tokens, 1), 0, 2, 1, 3);

    ggml_tensor * kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k_rd, q_p), inp_mask, kq_scale, 0.0f);
    ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v_rd)), kq); // [kv_rank, n_tokens, n_head]
    ggml_tensor * proj = ggml_mul_mat(ctx, lw.wv_b, ggml_reshape_3d(ctx, kqv, kv_rank, n_tokens, n_head)); // [v_mla, n_tokens, n_head]
    ggml_tensor * attn = ggml_cont_2d(ctx, ggml_permute(ctx, proj, 0, 2, 1, 3), v_mla * n_head, n_tokens);
    ggml_tensor * out = ggml_mul_mat(ctx, lw.wo, attn);
    ops::set_indexed_name(out, "kimi_mla_out", layer_idx);
    return out;
}

ggml_tensor * build_kimi_kda_conv1d(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  conv_states_all,
        ggml_tensor *  conv_rows,
        int64_t        qkv_slot,
        ggml_tensor *  x_proj,
        ggml_tensor *  conv_w,
        int64_t        d_conv,
        int64_t        head_dim,
        int64_t        n_head,
        int32_t        n_seq_tokens,
        int32_t        n_seqs,
        ggml_tensor *& out_tail_2d) {
    (void)gf;
    (void)conv_states_all;
    const int64_t d_inner = head_dim * n_head;
    const int64_t c_cols  = d_conv - 1;
    const int64_t c_elems = c_cols * d_inner;
    const size_t  es      = ggml_element_size(conv_rows);
    ggml_tensor * st = ggml_view_3d(ctx, conv_rows, c_cols, d_inner, n_seqs,
                                    static_cast<size_t>(c_cols) * es, conv_rows->nb[1],
                                    static_cast<size_t>(qkv_slot * c_elems) * es);
    ggml_tensor * x3 = ggml_reshape_3d(ctx, x_proj, d_inner, n_seq_tokens, n_seqs);
    ggml_tensor * cx = ggml_concat(ctx, st, ggml_transpose(ctx, x3), 0);
    ggml_tensor * tail = ggml_view_3d(ctx, cx, c_cols, d_inner, n_seqs, cx->nb[1], cx->nb[2],
                                      static_cast<size_t>(n_seq_tokens) * cx->nb[0]);
    out_tail_2d = ggml_cont_2d(ctx, tail, c_elems, n_seqs);
    ggml_tensor * cw = ggml_reshape_2d(ctx, conv_w, d_conv, d_inner);
    ggml_tensor * co = ggml_silu(ctx, ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cx, cw), d_inner, static_cast<int64_t>(n_seq_tokens) * n_seqs));
    return ggml_reshape_4d(ctx, co, head_dim, n_head, n_seq_tokens, n_seqs);
}

} // namespace

bool build_recurrent_store_config(
        const ModelArchDesc &  desc,
        int32_t                n_seq_max,
        bool                   offload_to_gpu,
        bool                   enable_tx_backups,
        RecurrentStoreConfig & out_cfg,
        std::string *          err_out) {
    out_cfg = RecurrentStoreConfig{};
    if (n_seq_max <= 0 || n_seq_max > 256) {
        if (err_out) { *err_out = "n_seq_max must be in [1, 256]"; }
        return false;
    }
    if (!desc.recurrent.active() || desc.n_layers <= 0) {
        if (err_out) { *err_out = "architecture does not declare an active recurrent state schema"; }
        return false;
    }
    out_cfg.schema            = desc.recurrent;
    out_cfg.n_seq_max         = n_seq_max;
    out_cfg.offload_to_gpu    = offload_to_gpu;
    out_cfg.enable_tx_backups = enable_tx_backups;
    out_cfg.compat.arch_name  = desc.arch_name;
    out_cfg.compat.arch_kind  = arch_kind_name(desc.kind);
    out_cfg.compat.recurrent_schema = desc.recurrent;
    out_cfg.layers.resize(static_cast<size_t>(desc.n_layers));

    const int64_t conv_cols_ssm = desc.recurrent.conv_kernel > 1 ? static_cast<int64_t>(desc.recurrent.conv_kernel - 1) : 0;
    const bool is_mamba1 = (desc.kind == ArchKind::Mamba || desc.kind == ArchKind::Jamba || desc.kind == ArchKind::Plamo2);
    const bool is_rwkv   = (desc.kind == ArchKind::Rwkv6 || desc.kind == ArchKind::Rwkv6Qwen2 ||
                            desc.kind == ArchKind::Rwkv7 || desc.kind == ArchKind::Arwkv7);
    const bool is_lfm    = (desc.kind == ArchKind::Lfm2 || desc.kind == ArchKind::Lfm2Moe);
    const bool is_kimi   = (desc.kind == ArchKind::KimiLinear);

    for (int64_t il = 0; il < desc.n_layers; ++il) {
        auto & ls = out_cfg.layers[static_cast<size_t>(il)];
        ls.layer_idx = static_cast<int32_t>(il);
        const bool is_recr = (il < static_cast<int64_t>(desc.hybrid.is_recurrent_layer.size()))
            ? (desc.hybrid.is_recurrent_layer[static_cast<size_t>(il)] != 0)
            : true;
        if (!is_recr) { continue; }
        ls.is_recurrent = true;
        if (is_rwkv) {
            ls.conv_cols     = static_cast<int64_t>(desc.recurrent.shortconv_l_cache > 0 ? desc.recurrent.shortconv_l_cache : 2);
            ls.conv_channels = desc.n_embd;
            ls.ssm_elems     = desc.n_embd * static_cast<int64_t>(desc.recurrent.wkv_head_size);
        } else if (is_lfm) {
            ls.conv_cols     = static_cast<int64_t>(desc.recurrent.shortconv_l_cache - 1);
            ls.conv_channels = desc.n_embd;
            ls.ssm_elems     = 0;
        } else if (is_kimi) {
            const int64_t hd = static_cast<int64_t>(desc.recurrent.state_size);
            const int64_t d_inner = hd * desc.n_head;
            ls.conv_cols     = conv_cols_ssm;
            ls.conv_channels = 3 * d_inner;
            ls.ssm_elems     = hd * hd * desc.n_head;
        } else if (is_mamba1) {
            ls.conv_cols     = conv_cols_ssm;
            ls.conv_channels = static_cast<int64_t>(desc.recurrent.inner_size);
            ls.ssm_elems     = static_cast<int64_t>(desc.recurrent.state_size * desc.recurrent.inner_size);
        } else {
            // Mamba-2, Falcon-H1, Nemotron-H, GraniteHybrid, Qwen DeltaNet
            const int64_t conv_dim = static_cast<int64_t>(desc.recurrent.inner_size + 2 * desc.recurrent.group_count * desc.recurrent.state_size);
            ls.conv_cols     = conv_cols_ssm;
            ls.conv_channels = conv_dim;
            if (desc.recurrent.kind == RecurrentStateKind::DeltaNet) {
                const int64_t hv = static_cast<int64_t>(desc.recurrent.state_size);
                const int64_t nhv = static_cast<int64_t>(desc.recurrent.time_step_rank);
                ls.ssm_elems = hv * hv * nhv;
            } else {
                ls.ssm_elems = static_cast<int64_t>(desc.recurrent.state_size * desc.recurrent.inner_size);
            }
        }
    }
    return true;
}

RecurrentMemoryEstimate estimate_recurrent_memory_bytes(
        const ModelArchDesc & desc,
        int32_t               n_ctx,
        int32_t               n_seq_max,
        bool                  enable_tx_backups) {
    RecurrentMemoryEstimate est{};
    const uint64_t seqs = static_cast<uint64_t>(std::max<int32_t>(0, n_seq_max));
    const uint64_t ctx  = static_cast<uint64_t>(std::max<int32_t>(0, n_ctx));
    est.conv_bytes_seq    = desc.recurrent.conv_bytes_seq;
    est.ssm_bytes_seq     = desc.recurrent.ssm_bytes_seq;
    est.state_bytes_seq   = desc.recurrent.state_bytes_seq;
    est.total_state_bytes = est.state_bytes_seq * seqs;
    est.tx_backup_bytes   = enable_tx_backups ? est.total_state_bytes : 0;
    for (int64_t il = 0; il < desc.n_layers; ++il) {
        const int32_t kvs = desc.kv_source_at(il);
        if (kvs == -2) {
            est.recurrent_layers += 1;
        } else if (kvs == -1) {
            est.kv_attn_layers += 1;
            const uint64_t kv_dim = static_cast<uint64_t>(desc.head_kv_at(il)) *
                                    static_cast<uint64_t>(desc.head_dim_k_at(il) + desc.head_dim_v_at(il));
            est.kv_cache_bytes_f32 += ctx * kv_dim * sizeof(float);
        }
    }
    return est;
}

ArchValidationResult extract_ssm_hybrid_config(
        const NativeGgufModel & model,
        ArchKind                kind,
        SsmHybridConfig &       c) {
    c = SsmHybridConfig{};
    const auto & m = model.metadata();
    const std::string & p = m.architecture;
    c.kind               = kind;
    {
        std::string lerr;
        if (!resolve_trunk_layers(m, c.n_layers, lerr)) { return fail_ssm(lerr); }
    }
    c.n_embd             = m.embedding_length;
    c.n_vocab            = m.vocab_size;
    c.n_ff               = m.feed_forward_length;
    c.n_head             = kv_i64_or_arr0(model, p + ".attention.head_count", m.head_count);
    c.n_head_kv          = m.head_count_kv;
    c.head_dim_k         = m.key_length;
    c.head_dim_v         = m.value_length > 0 ? m.value_length : m.key_length;
    c.rope_dim           = m.rope_dim_count > 0 ? m.rope_dim_count : m.key_length;
    c.rope_freq_base     = m.rope_freq_base > 0.0f ? m.rope_freq_base : 10000.0f;
    c.rope_freq_scale    = static_cast<float>(model.kv_f64(p + ".rope.scale_linear").value_or(1.0));
    if (c.rope_freq_scale <= 0.0f) { c.rope_freq_scale = 1.0f; }
    c.norm_eps           = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : (m.layer_norm_eps > 0.0f ? m.layer_norm_eps : 1e-5f);
    c.ssm_norm_eps       = static_cast<float>(model.kv_f64(p + ".ssm.norm_epsilon").value_or(0.0));
    c.embd_scale         = static_cast<float>(model.kv_f64(p + ".embedding_scale").value_or(1.0));
    c.residual_scale     = static_cast<float>(model.kv_f64(p + ".residual_scale").value_or(1.0));
    c.attn_scale         = static_cast<float>(model.kv_f64(p + ".attention.scale").value_or(0.0));
    c.logit_scale        = static_cast<float>(model.kv_f64(p + ".logit_scale").value_or(1.0));
    c.ssm_conv_kernel    = m.ssm_conv_kernel;
    c.ssm_inner_size     = m.ssm_inner_size;
    c.ssm_state_size     = m.ssm_state_size;
    c.ssm_time_step_rank = m.ssm_time_step_rank;
    c.ssm_group_count    = (kind == ArchKind::Plamo2) ? 0 : (m.ssm_group_count > 0 ? m.ssm_group_count : 1);
    c.ssm_dt_b_c_rms     = model.kv_bool(p + ".ssm.dt_b_c_rms").value_or(false);
    c.shortconv_l_cache  = m.shortconv_l_cache;
    c.kda_head_dim       = model.kv_i64(p + ".kda.head_dim").value_or(0);
    c.kv_lora_rank       = m.kv_lora_rank;
    c.q_lora_rank        = m.q_lora_rank;
    c.key_length_mla     = model.kv_i64(p + ".attention.key_length_mla").value_or(0);
    c.value_length_mla   = model.kv_i64(p + ".attention.value_length_mla").value_or(0);
    c.leading_dense_blocks = m.leading_dense_block_count;

    if (c.n_layers <= 0 || c.n_embd <= 0 || c.n_vocab <= 0) {
        return fail_ssm(p + " requires positive block_count, embedding_length, and vocab_size");
    }

    auto h_arr   = model.kv_i64_array(p + ".attention.head_count");
    auto hkv_arr = m.head_count_kv_per_layer;
    auto ff_arr  = model.kv_i64_array(p + ".feed_forward_length");
    c.n_head_per_layer.assign(static_cast<size_t>(c.n_layers), c.n_head);
    c.n_head_kv_per_layer.assign(static_cast<size_t>(c.n_layers), c.n_head_kv);
    c.n_ff_per_layer.assign(static_cast<size_t>(c.n_layers), c.n_ff);
    for (int64_t il = 0; il < c.n_layers; ++il) {
        if (h_arr && il < static_cast<int64_t>(h_arr->size())) { c.n_head_per_layer[static_cast<size_t>(il)] = (*h_arr)[static_cast<size_t>(il)]; }
        if (il < static_cast<int64_t>(hkv_arr.size()))           { c.n_head_kv_per_layer[static_cast<size_t>(il)] = hkv_arr[static_cast<size_t>(il)]; }
        if (ff_arr && il < static_cast<int64_t>(ff_arr->size())) { c.n_ff_per_layer[static_cast<size_t>(il)] = (*ff_arr)[static_cast<size_t>(il)]; }
    }

    if (m.expert_count > 0) {
        c.moe.enabled                = true;
        c.moe.n_expert               = m.expert_count;
        c.moe.n_expert_used          = m.expert_used_count;
        c.moe.n_ff_exp               = m.expert_ffn_length > 0 ? m.expert_ffn_length : (c.n_ff > 0 && m.expert_used_count > 0 ? c.n_ff / m.expert_used_count : 0);
        c.moe.n_ff_shexp             = m.expert_shared_ffn_length;
        c.moe.norm_weights           = m.has_expert_weights_norm ? m.expert_weights_norm : (kind == ArchKind::GraniteHybrid || kind == ArchKind::Lfm2Moe || kind == ArchKind::KimiLinear);
        c.moe.weights_scale          = m.expert_weights_scale > 0.0f ? m.expert_weights_scale : 1.0f;
        c.moe.has_shared_expert      = (c.moe.n_ff_shexp > 0 || kind == ArchKind::KimiLinear || kind == ArchKind::NemotronHMoe);
        c.moe.gating                 = (kind == ArchKind::NemotronHMoe || m.expert_gating_func == 2) ? MoeGatingFunc::Sigmoid : MoeGatingFunc::Softmax;
        if (c.moe.n_expert_used <= 0 || c.moe.n_expert_used > c.moe.n_expert) {
            return fail_ssm(p + " invalid expert_count/expert_used_count");
        }
    }

    c.use_rope         = (kind == ArchKind::FalconH1 || kind == ArchKind::Lfm2 || kind == ArchKind::Lfm2Moe ||
                          kind == ArchKind::Plamo2 ||
                          (kind == ArchKind::GraniteHybrid && model.kv_bool(p + ".rope.scaling.finetuned").value_or(true)));
    // Matches llama.cpp-v240/src/llama-model.cpp:3844,3882,3910,3938-3939.
    c.rope_mode        = !c.use_rope ? RopeMode::None
                       : (kind == ArchKind::GraniteHybrid ? RopeMode::Normal : RopeMode::Neox);
    c.use_qk_norm      = (kind == ArchKind::Lfm2 || kind == ArchKind::Lfm2Moe || kind == ArchKind::Plamo2);
    c.use_relu_sqr_ffn = (kind == ArchKind::NemotronH || kind == ArchKind::NemotronHMoe);

    c.layer_kinds.resize(static_cast<size_t>(c.n_layers));
    c.is_moe_layer.assign(static_cast<size_t>(c.n_layers), 0u);
    for (int64_t il = 0; il < c.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const int64_t hkv_i = c.n_head_kv_per_layer[i];
        const int64_t ff_i  = c.n_ff_per_layer[i];
        if (kind == ArchKind::Mamba) {
            c.layer_kinds[i] = HybridLayerKind::Mamba1;
        } else if (kind == ArchKind::Mamba2) {
            c.layer_kinds[i] = HybridLayerKind::Mamba2;
        } else if (kind == ArchKind::FalconH1) {
            c.layer_kinds[i] = HybridLayerKind::ParallelAttnMamba2;
        } else if (kind == ArchKind::Jamba) {
            c.layer_kinds[i] = (hkv_i == 0) ? HybridLayerKind::Mamba1 : HybridLayerKind::Attention;
            c.is_moe_layer[i] = (c.moe.enabled && model.find_tensor("blk." + std::to_string(il) + ".ffn_gate_inp.weight") != nullptr) ? 1u : 0u;
        } else if (kind == ArchKind::NemotronH || kind == ArchKind::NemotronHMoe) {
            c.layer_kinds[i] = (hkv_i == 0 && ff_i == 0) ? HybridLayerKind::Mamba2
                             : (ff_i == 0) ? HybridLayerKind::Attention : HybridLayerKind::FfnOnly;
            c.is_moe_layer[i] = (c.layer_kinds[i] == HybridLayerKind::FfnOnly && c.moe.enabled) ? 1u : 0u;
        } else if (kind == ArchKind::GraniteHybrid) {
            c.layer_kinds[i] = (hkv_i == 0) ? HybridLayerKind::Mamba2 : HybridLayerKind::Attention;
            c.is_moe_layer[i] = c.moe.enabled ? 1u : 0u;
        } else if (kind == ArchKind::Lfm2 || kind == ArchKind::Lfm2Moe) {
            c.layer_kinds[i] = (hkv_i == 0) ? HybridLayerKind::ShortConv : HybridLayerKind::Attention;
            c.is_moe_layer[i] = (c.moe.enabled && il >= c.leading_dense_blocks) ? 1u : 0u;
        } else if (kind == ArchKind::Plamo2) {
            c.layer_kinds[i] = (hkv_i == 0) ? HybridLayerKind::Mamba1 : HybridLayerKind::Attention;
        } else if (kind == ArchKind::KimiLinear) {
            c.layer_kinds[i] = (hkv_i == 0) ? HybridLayerKind::Kda : HybridLayerKind::MlaAttention;
            c.is_moe_layer[i] = (c.moe.enabled && il >= c.leading_dense_blocks) ? 1u : 0u;
        } else {
            return fail_ssm("unsupported SSM/hybrid arch kind");
        }
    }
    return {true, {}};
}

ggml_tensor * build_mamba_layer(
        ggml_context *          ctx,
        ggml_cgraph *           gf,
        ggml_tensor *           cur,
        const SsmLayerWeights & lw,
        const SsmHybridConfig & cfg,
        ggml_tensor *           conv_states_all,
        ggml_tensor *           ssm_states_all,
        ggml_tensor *           inp_rs_read_i32,
        ggml_tensor *           inp_rs_write_i64,
        int32_t                 n_seq_tokens,
        int32_t                 n_seqs,
        int32_t                 layer_idx) {
    const int64_t d_conv   = cfg.ssm_conv_kernel;
    const int64_t c_cols   = d_conv - 1;
    const int64_t d_inner  = cfg.ssm_inner_size;
    const int64_t d_state  = cfg.ssm_state_size;
    const int64_t dt_rank  = cfg.ssm_time_step_rank;
    const int64_t n_tokens = static_cast<int64_t>(n_seq_tokens) * n_seqs;

    ggml_tensor * conv_rows = ggml_get_rows(ctx, conv_states_all, inp_rs_read_i32);
    ggml_tensor * conv_st   = ggml_reshape_3d(ctx, conv_rows, c_cols, d_inner, n_seqs);
    ggml_tensor * cur3      = ggml_reshape_3d(ctx, cur, cur->ne[0], n_seq_tokens, n_seqs);
    ggml_tensor * xz        = ggml_mul_mat(ctx, lw.ssm_in, cur3);
    const size_t  es        = ggml_element_size(xz);
    ggml_tensor * x = ggml_view_3d(ctx, xz, d_inner, n_seq_tokens, n_seqs, xz->nb[1], xz->nb[2], 0);
    ggml_tensor * z = ggml_view_3d(ctx, xz, d_inner, n_seq_tokens, n_seqs, xz->nb[1], xz->nb[2], static_cast<size_t>(d_inner) * es);

    ggml_tensor * conv_in   = ggml_concat(ctx, conv_st, ggml_transpose(ctx, x), 0);
    ggml_tensor * conv_tail = ggml_view_3d(ctx, conv_in, c_cols, d_inner, n_seqs, conv_in->nb[1], conv_in->nb[2],
                                           static_cast<size_t>(n_seq_tokens) * conv_in->nb[0]);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, conv_states_all, ggml_cont_2d(ctx, conv_tail, c_cols * d_inner, n_seqs), inp_rs_write_i64));

    x = ggml_ssm_conv(ctx, conv_in, lw.ssm_conv1d);
    if (lw.ssm_conv1d_b) { x = ggml_add(ctx, x, lw.ssm_conv1d_b); }
    x = ggml_silu(ctx, x);

    ggml_tensor * x_db = ggml_mul_mat(ctx, lw.ssm_x, x);
    ggml_tensor * dt   = ggml_view_3d(ctx, x_db, dt_rank, n_seq_tokens, n_seqs, x_db->nb[1], x_db->nb[2], 0);
    ggml_tensor * B    = ggml_view_4d(ctx, x_db, d_state, 1, n_seq_tokens, n_seqs, d_state * x_db->nb[0],
                                      x_db->nb[1], x_db->nb[2], static_cast<size_t>(dt_rank) * ggml_element_size(x_db));
    ggml_tensor * C    = ggml_view_4d(ctx, x_db, d_state, 1, n_seq_tokens, n_seqs, d_state * x_db->nb[0],
                                      x_db->nb[1], x_db->nb[2], static_cast<size_t>(dt_rank + d_state) * ggml_element_size(x_db));
    if (cfg.ssm_dt_b_c_rms || (lw.ssm_dt_norm && lw.ssm_b_norm && lw.ssm_c_norm)) {
        dt = ops::build_norm(ctx, dt, lw.ssm_dt_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        B  = ops::build_norm(ctx, B,  lw.ssm_b_norm,  nullptr, NormKind::RmsNorm, cfg.norm_eps);
        C  = ops::build_norm(ctx, C,  lw.ssm_c_norm,  nullptr, NormKind::RmsNorm, cfg.norm_eps);
    } else {
        dt = ggml_cont(ctx, dt);
    }
    dt = ggml_add(ctx, ggml_mul_mat(ctx, lw.ssm_dt, dt), lw.ssm_dt_b);

    ggml_tensor * x_skip = x;
    ggml_tensor * x4     = ggml_reshape_4d(ctx, x, 1, d_inner, n_seq_tokens, n_seqs);
    ggml_tensor * s4     = ggml_reshape_4d(ctx, ssm_states_all, d_state, 1, d_inner, ssm_states_all->ne[1]);
    ggml_tensor * y_ssm  = ggml_ssm_scan(ctx, s4, x4, dt, lw.ssm_a, B, C, inp_rs_read_i32, 1);
    ggml_tensor * new_st = ggml_view_2d(ctx, y_ssm, d_state * d_inner, n_seqs,
                                        ggml_row_size(y_ssm->type, d_state * d_inner),
                                        static_cast<size_t>(ggml_nelements(x4)) * ggml_element_size(x4));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ssm_states_all, new_st, inp_rs_write_i64));

    ggml_tensor * y = ggml_view_3d(ctx, y_ssm, d_inner, n_seq_tokens, n_seqs, x4->nb[2], x4->nb[3], 0);
    y = ggml_add(ctx, y, ggml_mul(ctx, x_skip, lw.ssm_d));
    y = ggml_mul(ctx, ggml_silu(ctx, ggml_cont(ctx, z)), y);
    ggml_tensor * out = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, lw.ssm_out, y), cfg.n_embd, n_tokens);
    ops::set_indexed_name(out, "mamba1_out", layer_idx);
    return out;
}

ggml_tensor * build_mamba2_layer(
        ggml_context *          ctx,
        ggml_cgraph *           gf,
        ggml_tensor *           cur,
        const SsmLayerWeights & lw,
        const SsmHybridConfig & cfg,
        ggml_tensor *           conv_states_all,
        ggml_tensor *           ssm_states_all,
        ggml_tensor *           inp_rs_read_i32,
        ggml_tensor *           inp_rs_write_i64,
        int32_t                 n_seq_tokens,
        int32_t                 n_seqs,
        int32_t                 layer_idx) {
    const int64_t d_conv   = cfg.ssm_conv_kernel;
    const int64_t c_cols   = d_conv - 1;
    const int64_t d_inner  = cfg.ssm_inner_size;
    const int64_t d_state  = cfg.ssm_state_size;
    const int64_t n_head   = cfg.ssm_time_step_rank;
    const int64_t head_dim = d_inner / n_head;
    const int64_t n_group  = cfg.ssm_group_count;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t n_tokens = static_cast<int64_t>(n_seq_tokens) * n_seqs;

    ggml_tensor * conv_rows = ggml_get_rows(ctx, conv_states_all, inp_rs_read_i32);
    ggml_tensor * conv_st   = ggml_reshape_3d(ctx, conv_rows, c_cols, conv_dim, n_seqs);
    ggml_tensor * zxBCdt    = ggml_mul_mat(ctx, lw.ssm_in, cur);
    zxBCdt = ggml_reshape_3d(ctx, zxBCdt, zxBCdt->ne[0], n_seq_tokens, n_seqs);
    const size_t es = ggml_element_size(zxBCdt);

    ggml_tensor * z   = ggml_view_4d(ctx, zxBCdt, head_dim, n_head, n_seq_tokens, n_seqs, head_dim * zxBCdt->nb[0],
                                     zxBCdt->nb[1], zxBCdt->nb[2], 0);
    ggml_tensor * xBC = ggml_view_3d(ctx, zxBCdt, conv_dim, n_seq_tokens, n_seqs, zxBCdt->nb[1], zxBCdt->nb[2],
                                     static_cast<size_t>(d_inner) * es);
    ggml_tensor * dt  = ggml_view_3d(ctx, zxBCdt, n_head, n_seq_tokens, n_seqs, zxBCdt->nb[1], zxBCdt->nb[2],
                                     static_cast<size_t>(2 * d_inner + 2 * n_group * d_state) * es);

    ggml_tensor * conv_in   = ggml_concat(ctx, conv_st, ggml_transpose(ctx, xBC), 0);
    ggml_tensor * conv_tail = ggml_view_3d(ctx, conv_in, c_cols, conv_dim, n_seqs, conv_in->nb[1], conv_in->nb[2],
                                           static_cast<size_t>(n_seq_tokens) * conv_in->nb[0]);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, conv_states_all, ggml_cont_2d(ctx, conv_tail, c_cols * conv_dim, n_seqs), inp_rs_write_i64));

    xBC = ggml_ssm_conv(ctx, conv_in, lw.ssm_conv1d);
    if (lw.ssm_conv1d_b) { xBC = ggml_add(ctx, xBC, lw.ssm_conv1d_b); }
    xBC = ggml_silu(ctx, xBC);

    ggml_tensor * x = ggml_view_4d(ctx, xBC, head_dim, n_head, n_seq_tokens, n_seqs, head_dim * xBC->nb[0],
                                   xBC->nb[1], xBC->nb[2], 0);
    ggml_tensor * B = ggml_view_4d(ctx, xBC, d_state, n_group, n_seq_tokens, n_seqs, d_state * xBC->nb[0],
                                   xBC->nb[1], xBC->nb[2], static_cast<size_t>(d_inner) * ggml_element_size(xBC));
    ggml_tensor * C = ggml_view_4d(ctx, xBC, d_state, n_group, n_seq_tokens, n_seqs, d_state * xBC->nb[0],
                                   xBC->nb[1], xBC->nb[2], static_cast<size_t>(d_inner + n_group * d_state) * ggml_element_size(xBC));
    dt = ggml_add(ctx, ggml_cont(ctx, dt), lw.ssm_dt_b);

    ggml_tensor * s4     = ggml_reshape_4d(ctx, ssm_states_all, d_state, head_dim, n_head, ssm_states_all->ne[1]);
    ggml_tensor * y_ssm  = ggml_ssm_scan(ctx, s4, x, dt, lw.ssm_a, B, C, inp_rs_read_i32, 1);
    ggml_tensor * new_st = ggml_view_2d(ctx, y_ssm, d_state * d_inner, n_seqs,
                                        ggml_row_size(y_ssm->type, d_state * d_inner),
                                        static_cast<size_t>(ggml_nelements(x)) * ggml_element_size(x));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ssm_states_all, new_st, inp_rs_write_i64));

    ggml_tensor * y = ggml_view_4d(ctx, y_ssm, head_dim, n_head, n_seq_tokens, n_seqs,
                                   x->nb[1], static_cast<size_t>(n_head) * x->nb[1],
                                   static_cast<size_t>(n_seq_tokens * n_head) * x->nb[1], 0);
    y = ggml_add(ctx, y, ggml_mul(ctx, x, lw.ssm_d));
    y = ggml_mul(ctx, ggml_silu(ctx, ggml_cont(ctx, z)), y);
    if (lw.ssm_norm) {
        y = ggml_reshape_4d(ctx, y, d_inner / n_group, n_group, n_seq_tokens, n_seqs);
        const float eps = (cfg.ssm_norm_eps > 0.0f) ? cfg.ssm_norm_eps : cfg.norm_eps;
        y = ggml_mul(ctx, ggml_rms_norm(ctx, y, eps), lw.ssm_norm);
    }
    ggml_tensor * out = ggml_mul_mat(ctx, lw.ssm_out, ggml_reshape_2d(ctx, y, d_inner, n_tokens));
    ops::set_indexed_name(out, "mamba2_out", layer_idx);
    return out;
}

ggml_tensor * build_lfm_shortconv_layer(
        ggml_context *          ctx,
        ggml_cgraph *           gf,
        ggml_tensor *           cur,
        const SsmLayerWeights & lw,
        const SsmHybridConfig & cfg,
        ggml_tensor *           conv_states_all,
        ggml_tensor *           inp_rs_read_i32,
        ggml_tensor *           inp_rs_write_i64,
        int32_t                 n_seq_tokens,
        int32_t                 n_seqs,
        int32_t                 layer_idx) {
    const int64_t c_cols   = cfg.shortconv_l_cache - 1;
    const int64_t n_embd   = cfg.n_embd;
    const int64_t n_tokens = static_cast<int64_t>(n_seq_tokens) * n_seqs;

    ggml_tensor * bcx = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.shortconv_in, cur), 3 * n_embd, n_seq_tokens, n_seqs);
    const size_t  es  = ggml_element_size(bcx);
    ggml_tensor * b   = ggml_view_3d(ctx, bcx, n_embd, n_seq_tokens, n_seqs, bcx->nb[1], bcx->nb[2], 0);
    ggml_tensor * c   = ggml_view_3d(ctx, bcx, n_embd, n_seq_tokens, n_seqs, bcx->nb[1], bcx->nb[2], static_cast<size_t>(n_embd) * es);
    ggml_tensor * x   = ggml_view_3d(ctx, bcx, n_embd, n_seq_tokens, n_seqs, bcx->nb[1], bcx->nb[2], static_cast<size_t>(2 * n_embd) * es);

    ggml_tensor * conv_rows = ggml_get_rows(ctx, conv_states_all, inp_rs_read_i32);
    ggml_tensor * conv_st   = ggml_reshape_3d(ctx, conv_rows, c_cols, n_embd, n_seqs);
    ggml_tensor * bx        = ggml_concat(ctx, conv_st, ggml_transpose(ctx, ggml_mul(ctx, b, x)), 0);
    ggml_tensor * tail      = ggml_view_3d(ctx, bx, c_cols, n_embd, n_seqs, bx->nb[1], bx->nb[2],
                                           static_cast<size_t>(n_seq_tokens) * bx->nb[0]);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, conv_states_all, ggml_cont_2d(ctx, tail, c_cols * n_embd, n_seqs), inp_rs_write_i64));

    ggml_tensor * co  = ggml_ssm_conv(ctx, bx, lw.shortconv_conv);
    ggml_tensor * y   = ggml_reshape_2d(ctx, ggml_mul(ctx, c, co), n_embd, n_tokens);
    ggml_tensor * out = ggml_mul_mat(ctx, lw.shortconv_out, y);
    ops::set_indexed_name(out, "lfm_shortconv_out", layer_idx);
    return out;
}

ggml_tensor * build_kimi_kda_layer(
        ggml_context *          ctx,
        ggml_cgraph *           gf,
        ggml_tensor *           cur,
        const SsmLayerWeights & lw,
        const SsmHybridConfig & cfg,
        ggml_tensor *           conv_states_all,
        ggml_tensor *           ssm_states_all,
        ggml_tensor *           inp_rs_read_i32,
        ggml_tensor *           inp_rs_write_i64,
        int32_t                 n_seq_tokens,
        int32_t                 n_seqs,
        int32_t                 layer_idx) {
    const int64_t n_head   = cfg.n_head;
    const int64_t head_dim = cfg.kda_head_dim;
    const int64_t d_conv   = cfg.ssm_conv_kernel;
    const int64_t d_inner  = n_head * head_dim;
    const int64_t n_tokens = static_cast<int64_t>(n_seq_tokens) * n_seqs;
    const auto &  l        = lw.attn_ffn;

    ggml_tensor * conv_rows = ggml_get_rows(ctx, conv_states_all, inp_rs_read_i32);
    ggml_tensor * q_in = ggml_mul_mat(ctx, l.wq, cur);
    ggml_tensor * k_in = ggml_mul_mat(ctx, l.wk, cur);
    ggml_tensor * v_in = ggml_mul_mat(ctx, l.wv, cur);
    ggml_tensor * qt = nullptr, * kt = nullptr, * vt = nullptr;
    ggml_tensor * q = build_kimi_kda_conv1d(ctx, gf, conv_states_all, conv_rows, 0, q_in, lw.kda_q_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, qt);
    ggml_tensor * k = build_kimi_kda_conv1d(ctx, gf, conv_states_all, conv_rows, 1, k_in, lw.kda_k_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, kt);
    ggml_tensor * v = build_kimi_kda_conv1d(ctx, gf, conv_states_all, conv_rows, 2, v_in, lw.kda_v_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs, vt);
    ggml_tensor * all_tail = ggml_concat(ctx, ggml_concat(ctx, qt, kt, 0), vt, 0);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, conv_states_all, all_tail, inp_rs_write_i64));

    ggml_tensor * g1 = ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, lw.kda_f_b, ggml_mul_mat(ctx, lw.kda_f_a, cur)), lw.ssm_dt_b));
    g1 = ggml_mul(ctx, ggml_reshape_3d(ctx, g1, head_dim, n_head, n_tokens), ggml_reshape_3d(ctx, lw.ssm_a, 1, n_head, 1));
    g1 = ggml_reshape_4d(ctx, g1, head_dim, n_head, n_seq_tokens, n_seqs);
    ggml_tensor * beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, lw.kda_beta, cur), 1, n_head, n_seq_tokens, n_seqs));

    q = hybrid::build_gdn_l2_norm(ctx, q, cfg.norm_eps);
    k = hybrid::build_gdn_l2_norm(ctx, k, cfg.norm_eps);

    const int64_t ssm_row_elems = head_dim * head_dim * n_head;
    ggml_tensor * s_rows = ggml_get_rows(ctx, ssm_states_all, inp_rs_read_i32);
    ggml_tensor * state  = ggml_reshape_4d(ctx, s_rows, head_dim, head_dim, n_head, n_seqs);
    ggml_tensor * res    = ggml_gated_delta_net_ext(ctx, q, k, v, g1, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * out4   = ggml_view_4d(ctx, res, head_dim, n_head, n_seq_tokens, n_seqs,
                                        ggml_row_size(res->type, head_dim),
                                        ggml_row_size(res->type, d_inner),
                                        ggml_row_size(res->type, d_inner * n_seq_tokens), 0);
    ggml_tensor * new_st = ggml_view_2d(ctx, res, ssm_row_elems, n_seqs,
                                        ggml_row_size(res->type, ssm_row_elems),
                                        ggml_row_size(res->type, d_inner * n_seq_tokens * n_seqs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ssm_states_all, new_st, inp_rs_write_i64));

    ggml_tensor * g2     = ggml_sigmoid(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.kda_g_b, ggml_mul_mat(ctx, lw.kda_g_a, cur)), head_dim, n_head, n_tokens));
    ggml_tensor * normed = ops::build_norm(ctx, ggml_reshape_3d(ctx, ggml_cont(ctx, out4), head_dim, n_head, n_tokens),
                                           lw.kda_o_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
    ggml_tensor * gated  = ggml_cont_2d(ctx, ggml_mul(ctx, normed, g2), d_inner, n_tokens);
    ggml_tensor * out    = ggml_mul_mat(ctx, l.wo, gated);
    ops::set_indexed_name(out, "kimi_kda_out", layer_idx);
    return out;
}

bool build_hybrid_model_graph(
        ggml_context *                     ctx,
        ggml_cgraph *                      gf,
        const SsmHybridConfig &            cfg,
        const SsmModelWeights &            weights,
        RecurrentStateStore &              state_store,
        const std::vector<ggml_tensor *> & k_caches,
        const std::vector<ggml_tensor *> & v_caches,
        int32_t                            n_seq_tokens,
        int32_t                            n_seqs,
        int32_t                            n_kv,
        HybridGraphInputs &                out_inp) {
    out_inp = HybridGraphInputs{};
    if (!ctx || !gf || !weights.tok_embd || !weights.output_norm || !weights.output ||
        n_seq_tokens <= 0 || n_seqs <= 0 || static_cast<int64_t>(weights.layers.size()) != cfg.n_layers) {
        return false;
    }
    const int32_t n_tokens = n_seq_tokens * n_seqs;
    bool need_attn = false;
    for (auto lk : cfg.layer_kinds) {
        if (lk == HybridLayerKind::Attention || lk == HybridLayerKind::MlaAttention || lk == HybridLayerKind::ParallelAttnMamba2) {
            need_attn = true;
            break;
        }
    }

    out_inp.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out_inp.inp_tokens, "inp_tokens");
    ggml_set_input(out_inp.inp_tokens);
    out_inp.inp_rs_read = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
    ggml_set_name(out_inp.inp_rs_read, "inp_rs_read");
    ggml_set_input(out_inp.inp_rs_read);
    out_inp.inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_seqs);
    ggml_set_name(out_inp.inp_rs_write, "inp_rs_write");
    ggml_set_input(out_inp.inp_rs_write);

    if (need_attn) {
        if (n_kv <= 0) { return false; }
        out_inp.inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(out_inp.inp_kv_idxs, "inp_kv_idxs");
        ggml_set_input(out_inp.inp_kv_idxs);
        out_inp.inp_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
        ggml_set_name(out_inp.inp_mask, "KQ_mask");
        ggml_set_input(out_inp.inp_mask);
        if (cfg.use_rope) {
            out_inp.inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_name(out_inp.inp_pos, "inp_pos");
            ggml_set_input(out_inp.inp_pos);
        }
    }

    ggml_tensor * inpL = ggml_get_rows(ctx, weights.tok_embd, out_inp.inp_tokens);
    if (cfg.embd_scale != 1.0f) { inpL = ggml_scale(ctx, inpL, cfg.embd_scale); }
    ggml_set_name(inpL, "inp_embd");
    out_inp.layer0_inp = inpL;

    const bool pure_ssm = (cfg.kind == ArchKind::Mamba || cfg.kind == ArchKind::Mamba2);
    const bool single_sublayer = pure_ssm || cfg.kind == ArchKind::NemotronH || cfg.kind == ArchKind::NemotronHMoe;
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const auto & lw = weights.layers[static_cast<size_t>(il)];
        const auto lk   = cfg.layer_kinds[static_cast<size_t>(il)];
        const int32_t li = static_cast<int32_t>(il);
        ggml_tensor * res_in = inpL;
        ggml_tensor * cur = ops::build_norm(ctx, inpL, lw.attn_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        ggml_build_forward_expand(gf, cur);

        if (lk == HybridLayerKind::Mamba1) {
            cur = build_mamba_layer(ctx, gf, cur, lw, cfg, state_store.conv_layer(li), state_store.ssm_layer(li),
                                    out_inp.inp_rs_read, out_inp.inp_rs_write, n_seq_tokens, n_seqs, li);
        } else if (lk == HybridLayerKind::Mamba2) {
            cur = build_mamba2_layer(ctx, gf, cur, lw, cfg, state_store.conv_layer(li), state_store.ssm_layer(li),
                                     out_inp.inp_rs_read, out_inp.inp_rs_write, n_seq_tokens, n_seqs, li);
        } else if (lk == HybridLayerKind::ShortConv) {
            cur = build_lfm_shortconv_layer(ctx, gf, cur, lw, cfg, state_store.conv_layer(li),
                                            out_inp.inp_rs_read, out_inp.inp_rs_write, n_seq_tokens, n_seqs, li);
        } else if (lk == HybridLayerKind::Kda) {
            cur = build_kimi_kda_layer(ctx, gf, cur, lw, cfg, state_store.conv_layer(li), state_store.ssm_layer(li),
                                       out_inp.inp_rs_read, out_inp.inp_rs_write, n_seq_tokens, n_seqs, li);
        } else if (lk == HybridLayerKind::Attention) {
            if (static_cast<size_t>(il) >= k_caches.size() || !k_caches[static_cast<size_t>(il)] || !v_caches[static_cast<size_t>(il)]) {
                return false;
            }
            cur = build_causal_attn_sublayer(ctx, gf, cur, lw.attn_ffn, cfg,
                                             cfg.n_head_per_layer[static_cast<size_t>(il)],
                                             cfg.n_head_kv_per_layer[static_cast<size_t>(il)],
                                             out_inp.inp_pos, out_inp.inp_kv_idxs, out_inp.inp_mask,
                                             k_caches[static_cast<size_t>(il)], v_caches[static_cast<size_t>(il)],
                                             n_tokens, n_kv, li);
        } else if (lk == HybridLayerKind::MlaAttention) {
            if (static_cast<size_t>(il) >= k_caches.size() || !k_caches[static_cast<size_t>(il)] || !v_caches[static_cast<size_t>(il)]) {
                return false;
            }
            cur = build_kimi_mla_sublayer(ctx, gf, cur, lw.attn_ffn, cfg, out_inp.inp_kv_idxs, out_inp.inp_mask,
                                          k_caches[static_cast<size_t>(il)], v_caches[static_cast<size_t>(il)],
                                          n_tokens, n_kv, li);
        } else if (lk == HybridLayerKind::ParallelAttnMamba2) {
            if (static_cast<size_t>(il) >= k_caches.size() || !k_caches[static_cast<size_t>(il)] || !v_caches[static_cast<size_t>(il)]) {
                return false;
            }
            ggml_tensor * attn_o = build_causal_attn_sublayer(ctx, gf, cur, lw.attn_ffn, cfg,
                                                              cfg.n_head_per_layer[static_cast<size_t>(il)],
                                                              cfg.n_head_kv_per_layer[static_cast<size_t>(il)],
                                                              out_inp.inp_pos, out_inp.inp_kv_idxs, out_inp.inp_mask,
                                                              k_caches[static_cast<size_t>(il)], v_caches[static_cast<size_t>(il)],
                                                              n_tokens, n_kv, li);
            ggml_tensor * ssm_o = build_mamba2_layer(ctx, gf, cur, lw, cfg, state_store.conv_layer(li), state_store.ssm_layer(li),
                                                     out_inp.inp_rs_read, out_inp.inp_rs_write, n_seq_tokens, n_seqs, li);
            cur = ggml_add(ctx, attn_o, ssm_o);
        } else if (lk == HybridLayerKind::FfnOnly) {
            cur = cfg.is_moe_layer[static_cast<size_t>(il)]
                ? build_ungated_moe_ffn(ctx, gf, cur, lw, cfg.moe, cfg.use_relu_sqr_ffn, li)
                : (cfg.use_relu_sqr_ffn
                       ? build_relu_sqr_ffn(ctx, cur, lw.attn_ffn.ffn_up, lw.attn_ffn.ffn_up_b, lw.attn_ffn.ffn_down, lw.attn_ffn.ffn_down_b)
                       : ops::build_dense_ffn(ctx, cur, lw.attn_ffn.ffn_gate, lw.attn_ffn.ffn_gate_b,
                                              lw.attn_ffn.ffn_up, lw.attn_ffn.ffn_up_b,
                                              lw.attn_ffn.ffn_down, lw.attn_ffn.ffn_down_b, FfnActivation::SwiGlu, li));
        }
        if (!cur) { return false; }

        if (cfg.residual_scale != 1.0f && !single_sublayer) {
            cur = ggml_scale(ctx, cur, cfg.residual_scale);
        }
        inpL = ggml_add(ctx, cur, res_in);
        if (single_sublayer) {
            ops::set_indexed_name(inpL, "l_out", li);
            continue;
        }

        ggml_tensor * ffn_in = ops::build_norm(ctx, inpL, lw.ffn_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        ggml_tensor * ffn_o = nullptr;
        if (cfg.is_moe_layer[static_cast<size_t>(il)]) {
            ffn_o = (lw.attn_ffn.ffn_gate_exps != nullptr)
                ? ops::build_moe_ffn(ctx, gf, ffn_in, lw.attn_ffn, cfg.moe, FfnActivation::SwiGlu, li)
                : build_ungated_moe_ffn(ctx, gf, ffn_in, lw, cfg.moe, false, li);
        } else {
            ffn_o = ops::build_dense_ffn(ctx, ffn_in, lw.attn_ffn.ffn_gate, lw.attn_ffn.ffn_gate_b,
                                         lw.attn_ffn.ffn_up, lw.attn_ffn.ffn_up_b,
                                         lw.attn_ffn.ffn_down, lw.attn_ffn.ffn_down_b, FfnActivation::SwiGlu, li);
        }
        if (cfg.residual_scale != 1.0f) { ffn_o = ggml_scale(ctx, ffn_o, cfg.residual_scale); }
        inpL = ggml_add(ctx, ffn_o, inpL);
        ops::set_indexed_name(inpL, "l_out", li);
    }

    out_inp.pre_norm_final = inpL;
    ggml_tensor * out_n = ops::build_norm(ctx, inpL, weights.output_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
    ggml_set_name(out_n, "result_norm");
    out_inp.logits = ggml_mul_mat(ctx, weights.output, out_n);
    if (cfg.logit_scale != 1.0f && cfg.logit_scale != 0.0f) {
        out_inp.logits = ggml_scale(ctx, out_inp.logits, 1.0f / cfg.logit_scale);
    }
    ggml_set_name(out_inp.logits, "result_output");
    ggml_set_output(out_inp.logits);
    ggml_build_forward_expand(gf, out_inp.logits);
    return true;
}

} // namespace zwaan::native::ssm
