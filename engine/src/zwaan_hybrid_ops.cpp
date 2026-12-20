// Zwaan Reusable Hybrid Attention / Gated DeltaNet / HyperConn / PLE-Conv Ops (Z4.2).
// Zero llama.cpp dependencies (pure libggml compute substrate).

#include "zwaan_hybrid_ops.h"
#include "zwaan_arch_ops.h"

#include <algorithm>
#include <cmath>

namespace zwaan::native::hybrid {

ggml_tensor * build_gdn_l2_norm(ggml_context * ctx, ggml_tensor * x, float eps) {
    const float n = static_cast<float>(x->ne[0]);
    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps / n), 1.0f / std::sqrt(n));
}

ggml_tensor * build_gated_delta_net_layer(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_tensor *         cur,
        const LayerWeights &  lw,
        const ModelArchDesc & arch,
        ggml_tensor *         conv_states_all,
        ggml_tensor *         ssm_states_all,
        ggml_tensor *         inp_rs_read_i32,
        ggml_tensor *         inp_rs_write_i64,
        int32_t               n_seq_tokens,
        int32_t               n_seqs,
        int32_t               layer_idx) {
    const int64_t head_k_dim   = arch.hybrid.ssm_state_size;
    const int64_t head_v_dim   = arch.hybrid.ssm_state_size;
    const int64_t num_k_heads  = arch.hybrid.ssm_group_count;
    const int64_t num_v_heads  = arch.hybrid.ssm_time_step_rank;
    const int64_t key_dim      = head_k_dim * num_k_heads;
    const int64_t value_dim    = head_v_dim * num_v_heads;
    const int64_t conv_dim     = key_dim * 2 + value_dim;
    const int64_t n_tokens     = static_cast<int64_t>(n_seq_tokens) * static_cast<int64_t>(n_seqs);
    const int64_t conv_k       = lw.ssm_conv1d->ne[0];
    const int64_t conv_state_c = conv_k - 1;

    // 1. QKV + Z projections (3 GGUF layouts matching 1579b02).
    ggml_tensor * qkv_mixed = nullptr;
    ggml_tensor * z         = nullptr;
    if (lw.wqkv_z) {
        // qwen35/qwen35moe/qwen4exp flat merged [qkv | z]
        ggml_tensor * qkvz = ggml_mul_mat(ctx, lw.wqkv_z, cur);
        ops::set_indexed_name(qkvz, "linear_attn_qkvz", layer_idx);
        qkv_mixed = ggml_view_3d(ctx, qkvz, conv_dim, n_seq_tokens, n_seqs,
                                 qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        z = ggml_view_2d(ctx, qkvz, value_dim, n_tokens,
                         qkvz->nb[1], ggml_row_size(qkvz->type, conv_dim));
    } else if (lw.ssm_in) {
        // legacy qwen3next interleaved per-k-head [q | k | v | z]
        ggml_tensor * mixed_qkvz = ggml_mul_mat(ctx, lw.ssm_in, cur);
        const int64_t ratio = num_v_heads / num_k_heads;
        const int64_t qkvz_per_k = 2 * head_k_dim + 2 * head_v_dim * ratio;
        ggml_tensor * m4 = ggml_reshape_4d(ctx, mixed_qkvz, qkvz_per_k, num_k_heads, n_seq_tokens, n_seqs);
        const size_t es = ggml_element_size(m4);
        ggml_tensor * qv = ggml_view_4d(ctx, m4, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                        m4->nb[1], m4->nb[2], m4->nb[3], 0);
        ggml_tensor * kv = ggml_view_4d(ctx, m4, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                        m4->nb[1], m4->nb[2], m4->nb[3], head_k_dim * es);
        ggml_tensor * vv = ggml_view_4d(ctx, m4, head_v_dim * ratio, num_k_heads, n_seq_tokens, n_seqs,
                                        m4->nb[1], m4->nb[2], m4->nb[3], 2 * head_k_dim * es);
        ggml_tensor * zv = ggml_view_4d(ctx, m4, head_v_dim * ratio, num_k_heads, n_seq_tokens, n_seqs,
                                        m4->nb[1], m4->nb[2], m4->nb[3], (2 * head_k_dim + head_v_dim * ratio) * es);
        z = ggml_cont(ctx, zv);
        ggml_tensor * qf = ggml_cont_3d(ctx, qv, key_dim, n_seq_tokens, n_seqs);
        ggml_tensor * kf = ggml_cont_3d(ctx, kv, key_dim, n_seq_tokens, n_seqs);
        ggml_tensor * vf = ggml_cont_3d(ctx, vv, value_dim, n_seq_tokens, n_seqs);
        qkv_mixed = ggml_concat(ctx, ggml_concat(ctx, qf, kf, 0), vf, 0);
    } else {
        // separate attn_qkv + attn_gate
        ggml_tensor * qkv_2d = ggml_mul_mat(ctx, lw.wqkv, cur);
        qkv_mixed = ggml_reshape_3d(ctx, qkv_2d, qkv_2d->ne[0], n_seq_tokens, n_seqs);
        z = ggml_mul_mat(ctx, lw.wqkv_gate, cur);
    }

    // 2. Beta & alpha projections (interleaved for qwen3next vs flat [beta|alpha] for qwen35/qwen4exp).
    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (lw.ssm_beta_alpha) {
        ggml_tensor * ba = ggml_mul_mat(ctx, lw.ssm_beta_alpha, cur);
        if (arch.hybrid.interleaved_ba) {
            const int64_t ratio = num_v_heads / num_k_heads;
            ggml_tensor * ba4 = ggml_reshape_4d(ctx, ba, 2 * ratio, num_k_heads, n_seq_tokens, n_seqs);
            ggml_tensor * b_raw = ggml_view_4d(ctx, ba4, ratio, num_k_heads, n_seq_tokens, n_seqs,
                                               ba4->nb[1], ba4->nb[2], ba4->nb[3], 0);
            ggml_tensor * a_raw = ggml_view_4d(ctx, ba4, ratio, num_k_heads, n_seq_tokens, n_seqs,
                                               ba4->nb[1], ba4->nb[2], ba4->nb[3], ratio * ggml_element_size(ba4));
            beta  = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, b_raw), 1, num_v_heads, n_seq_tokens, n_seqs);
            alpha = ggml_cont_3d(ctx, a_raw, num_v_heads, n_seq_tokens, n_seqs);
        } else {
            ggml_tensor * b_raw = ggml_view_4d(ctx, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                                               ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
            alpha = ggml_view_3d(ctx, ba, num_v_heads, n_seq_tokens, n_seqs,
                                 ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
            beta  = ggml_sigmoid(ctx, b_raw);
        }
    } else {
        beta  = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, lw.ssm_beta, cur), 1, num_v_heads, n_seq_tokens, n_seqs);
        beta  = ggml_sigmoid(ctx, beta);
        alpha = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.ssm_alpha, cur), num_v_heads, n_seq_tokens, n_seqs);
    }

    ggml_tensor * gate = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, lw.ssm_dt)), lw.ssm_a);
    gate = ggml_reshape_4d(ctx, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    // 3. Persistent conv state gather -> concat -> writeback tail -> ggml_ssm_conv + SiLU.
    ggml_tensor * conv_rows = ggml_get_rows(ctx, conv_states_all, inp_rs_read_i32); // [conv_state_c * conv_dim, n_seqs]
    ggml_tensor * conv_st3d = ggml_reshape_3d(ctx, conv_rows, conv_state_c, conv_dim, n_seqs);
    ggml_tensor * conv_in   = ggml_concat(ctx, conv_st3d, ggml_transpose(ctx, qkv_mixed), 0); // [conv_state_c + n_seq_tokens, conv_dim, n_seqs]

    ggml_tensor * conv_tail = ggml_view_3d(
        ctx, conv_in, conv_state_c, conv_dim, n_seqs,
        conv_in->nb[1], conv_in->nb[2],
        static_cast<size_t>(n_seq_tokens) * ggml_element_size(conv_in));
    ggml_tensor * conv_tail_2d = ggml_cont_2d(ctx, conv_tail, conv_state_c * conv_dim, n_seqs);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, conv_states_all, conv_tail_2d, inp_rs_write_i64));

    ggml_tensor * conv_out = ggml_ssm_conv(ctx, conv_in, lw.ssm_conv1d);
    ops::set_indexed_name(conv_out, "conv_output_raw", layer_idx);
    conv_out = ggml_silu(ctx, conv_out);
    ops::set_indexed_name(conv_out, "conv_output_silu", layer_idx);

    // 4. Split Q/K/V from conv_out and apply GDN L2 normalization.
    const size_t nb1_qkv = ggml_row_size(conv_out->type, conv_dim);
    ggml_tensor * q_conv = ggml_view_4d(ctx, conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                        ggml_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
    ggml_tensor * k_conv = ggml_view_4d(ctx, conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                        ggml_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                                        static_cast<size_t>(key_dim) * ggml_element_size(conv_out));
    ggml_tensor * v_conv = ggml_view_4d(ctx, conv_out, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                                        ggml_row_size(conv_out->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                                        ggml_row_size(conv_out->type, 2 * key_dim));
    ops::set_indexed_name(q_conv, "q_conv", layer_idx);
    ops::set_indexed_name(k_conv, "k_conv", layer_idx);
    ops::set_indexed_name(v_conv, "v_conv", layer_idx);

    q_conv = build_gdn_l2_norm(ctx, q_conv, arch.norm_eps);
    k_conv = build_gdn_l2_norm(ctx, k_conv, arch.norm_eps);

    // Optional interleaved head repeat for qwen3next (when num_k_heads != num_v_heads).
    if (arch.hybrid.interleaved_ba && num_k_heads != num_v_heads) {
        const int64_t rep = num_v_heads / num_k_heads;
        ggml_tensor * qr = ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, q_conv, head_k_dim, 1, num_k_heads, n_tokens),
                                          head_k_dim, rep, num_k_heads, n_tokens);
        ggml_tensor * kr = ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, k_conv, head_k_dim, 1, num_k_heads, n_tokens),
                                          head_k_dim, rep, num_k_heads, n_tokens);
        q_conv = ggml_reshape_4d(ctx, qr, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_reshape_4d(ctx, kr, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    // 5. Gather SSM state -> ggml_gated_delta_net_ext -> split output + new state -> writeback.
    const int64_t ssm_row_elems = head_v_dim * head_v_dim * num_v_heads;
    ggml_tensor * s_rows = ggml_get_rows(ctx, ssm_states_all, inp_rs_read_i32);
    ggml_tensor * state  = ggml_reshape_4d(ctx, s_rows, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    ops::set_indexed_name(state, "state_predelta", layer_idx);

    ggml_tensor * result = ggml_gated_delta_net_ext(ctx, q_conv, k_conv, v_conv, gate, beta, state,
                                                    nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * out_4d = ggml_view_4d(ctx, result,
                                        head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                                        ggml_row_size(result->type, head_v_dim),
                                        ggml_row_size(result->type, head_v_dim * num_v_heads),
                                        ggml_row_size(result->type, head_v_dim * num_v_heads * n_seq_tokens), 0);
    ggml_tensor * new_st = ggml_view_2d(ctx, result, ssm_row_elems, n_seqs,
                                        ggml_row_size(result->type, ssm_row_elems),
                                        ggml_row_size(result->type, head_v_dim * num_v_heads * n_seq_tokens * n_seqs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ssm_states_all, new_st, inp_rs_write_i64));

    // 6. Gated RMSNorm -> ssm_out projection.
    // qwen4exp.cpp:791 uses sigmoid output gate; qwen35/qwen35moe/qwen3next use silu.
    ggml_tensor * z_4d = lw.wqkv_z
        ? ggml_view_4d(ctx, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                       ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0)
        : ggml_reshape_4d(ctx, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
    ggml_tensor * normed = ops::build_norm(ctx, out_4d, lw.ssm_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
    ggml_tensor * z_gate = (arch.kind == ArchKind::Qwen4Exp) ? ggml_sigmoid(ctx, z_4d) : ggml_silu(ctx, z_4d);
    ggml_tensor * gated  = ggml_mul(ctx, normed, z_gate);
    ggml_tensor * flat   = ggml_reshape_2d(ctx, gated, value_dim, n_tokens);
    ggml_tensor * y      = ggml_mul_mat(ctx, lw.ssm_out, flat);
    ops::set_indexed_name(y, "linear_attn_out", layer_idx);
    return y;
}

ggml_tensor * build_qwen_gated_attention(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_tensor *         cur,
        const LayerWeights &  lw,
        const ModelArchDesc & arch,
        ggml_tensor *         inp_pos,
        ggml_tensor *         inp_kv_idxs,
        ggml_tensor *         inp_mask,
        ggml_tensor *         k_cache,
        ggml_tensor *         v_cache,
        ggml_tensor *         k_read,
        ggml_tensor *         v_read,
        ggml_tensor *         k_rot,
        ggml_tensor *         v_rot,
        bool                  use_flash_attn,
        int32_t               n_tokens,
        int32_t               layer_idx,
        ggml_tensor *         qsa_sel_mask) {
    const int64_t hd = arch.head_dim_k;
    const float kq_scale = (arch.attn_scale > 0.0f) ? arch.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd)));

    // Joint [Q, gate] projection: interleaved [hd * 2, n_head, n_tokens].
    ggml_tensor * qg_full = ggml_mul_mat(ctx, lw.wq, cur);
    const size_t es = ggml_element_size(qg_full);
    ggml_tensor * q_cur = ggml_view_3d(ctx, qg_full, hd, arch.n_head, n_tokens,
                                       es * hd * 2, es * hd * 2 * arch.n_head, 0);
    ggml_tensor * gate  = ggml_view_3d(ctx, qg_full, hd, arch.n_head, n_tokens,
                                       es * hd * 2, es * hd * 2 * arch.n_head, es * hd);
    gate = ggml_cont_2d(ctx, gate, hd * arch.n_head, n_tokens);

    ggml_tensor * k_cur = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wk, cur), hd, arch.n_head_kv, n_tokens);
    ggml_tensor * v_cur = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wv, cur), hd, arch.n_head_kv, n_tokens);

    q_cur = ops::build_qk_norm(ctx, q_cur, lw.attn_q_norm, NormKind::RmsNorm, arch.norm_eps, hd, arch.n_head, n_tokens);
    k_cur = ops::build_qk_norm(ctx, k_cur, lw.attn_k_norm, NormKind::RmsNorm, arch.norm_eps, hd, arch.n_head_kv, n_tokens);
    ops::set_indexed_name(q_cur, "Qcur_normed", layer_idx);
    ops::set_indexed_name(k_cur, "Kcur_normed", layer_idx);

    int32_t rsecs[4] = {
        static_cast<int32_t>(arch.hybrid.rope_sections[0]),
        static_cast<int32_t>(arch.hybrid.rope_sections[1]),
        static_cast<int32_t>(arch.hybrid.rope_sections[2]),
        static_cast<int32_t>(arch.hybrid.rope_sections[3]),
    };
    const int32_t * rsecs_ptr = (arch.rope_mode == RopeMode::Imrope) ? rsecs : nullptr;
    q_cur = ops::build_rope(ctx, q_cur, inp_pos, lw.rope_freqs, arch.rope_mode,
                            arch.rope_dim, arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale, rsecs_ptr);
    k_cur = ops::build_rope(ctx, k_cur, inp_pos, lw.rope_freqs, arch.rope_mode,
                            arch.rope_dim, arch.n_ctx_train, arch.rope_freq_base, arch.rope_freq_scale, rsecs_ptr);
    ops::set_indexed_name(q_cur, "Qcur", layer_idx);
    ops::set_indexed_name(k_cur, "Kcur", layer_idx);

    if (k_rot) {
        q_cur = ops::apply_hadamard_rot(ctx, q_cur, k_rot);
        k_cur = ops::apply_hadamard_rot(ctx, k_cur, k_rot);
    }
    if (v_rot) {
        v_cur = ops::apply_hadamard_rot(ctx, v_cur, v_rot);
    }

    ggml_tensor * k_flat = ggml_view_2d(ctx, k_cur, hd * arch.n_head_kv, n_tokens, k_cur->nb[2], 0);
    ggml_tensor * v_flat = ggml_reshape_2d(ctx, v_cur, hd * arch.n_head_kv, n_tokens);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, k_flat, inp_kv_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, v_flat, inp_kv_idxs));

    ggml_tensor * q4 = ggml_view_4d(ctx, q_cur, q_cur->ne[0], q_cur->ne[1], n_tokens, 1,
                                    q_cur->nb[1], q_cur->nb[2], q_cur->nb[2] * n_tokens, 0);
    ggml_tensor * q_perm = ggml_permute(ctx, q4, 0, 2, 1, 3);
    ggml_tensor * k_perm = ggml_permute(ctx, k_read, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_read, 0, 2, 1, 3);

    ggml_tensor * eff_mask = qsa_sel_mask ? qsa_sel_mask : inp_mask;
    ggml_tensor * attn = nullptr;
    if (use_flash_attn) {
        attn = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, eff_mask, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(attn, 0);
        ggml_prec_set_acc(attn, GGML_PREC_F32);
        ops::set_indexed_name(attn, "__fattn__", layer_idx);
        if (v_rot) { attn = ops::apply_hadamard_rot(ctx, attn, v_rot); }
        attn = ggml_reshape_2d(ctx, attn, hd * arch.n_head, n_tokens);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx, k_perm, q_perm);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx, kq, eff_mask, kq_scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v_perm)), kq);
        attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd * arch.n_head, n_tokens);
    }

    attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate));
    ggml_tensor * out = ggml_mul_mat(ctx, lw.wo, attn);
    ops::set_indexed_name(out, "attn_out", layer_idx);
    return out;
}

HcMixResult build_hc_mix(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int64_t        n_embd,
        int64_t        hc,
        float          eps,
        int32_t        layer_idx) {
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];
    const float   inv_hc = 1.0f / static_cast<float>(hc);

    ggml_tensor * wn = ggml_reshape_2d(ctx, w_norm, n_embd, hc);
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), wn);
    xn = ggml_reshape_2d(ctx, xn, hc_dim, nt);
    ops::set_indexed_name(xn, "hc_norm", layer_idx);

    ggml_tensor * lo     = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * li = ggml_scale(ctx, ggml_mul_mat(ctx, w_down_inject, xn), inv_hc);
        lo     = ggml_view_2d(ctx, li, n_lo, nt, li->nb[1], 0);
        inject = ggml_view_2d(ctx, li, hc, nt, li->nb[1], ggml_row_size(li->type, n_lo));
    } else {
        lo = ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), inv_hc);
        if (w_inject) {
            inject = ggml_scale(ctx, ggml_mul_mat(ctx, w_inject, xn), inv_hc);
        }
    }
    ggml_tensor * gate = ggml_mul_mat(ctx, w_up, ggml_silu(ctx, lo));
    ggml_tensor * gated = ggml_reshape_3d(ctx, ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate)), n_embd, hc, nt);

    ggml_tensor * mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, n_embd, nt,
                                                      ggml_row_size(gated->type, n_embd) * hc, 0));
    for (int64_t c = 1; c < hc; ++c) {
        ggml_tensor * s = ggml_view_2d(ctx, gated, n_embd, nt,
                                       ggml_row_size(gated->type, n_embd) * hc,
                                       ggml_row_size(gated->type, n_embd) * c);
        mixed = ggml_add(ctx, mixed, s);
    }
    mixed = ggml_scale(ctx, mixed, inv_hc);
    ops::set_indexed_name(mixed, "hc_mixed", layer_idx);
    return {mixed, inject};
}

ggml_tensor * build_hc_combine(
        ggml_context * ctx,
        ggml_tensor *  residual,
        ggml_tensor *  block_out,
        ggml_tensor *  inject,
        int64_t        n_embd,
        int64_t        hc,
        int32_t        layer_idx) {
    const int64_t nt = residual->ne[2];
    ggml_tensor * w = ggml_reshape_3d(ctx, ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f), 1, hc, nt);
    ggml_tensor * b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, block_out, n_embd, 1, nt), n_embd, hc, nt, 1);
    ggml_tensor * cur = ggml_add(ctx, residual, ggml_mul(ctx, b, w));
    ops::set_indexed_name(cur, "hc_combine", layer_idx);
    return cur;
}

void compute_qwen4_ple_rows(
        const PleNgramSpec &   spec,
        const int32_t *        tokens,
        const int32_t *        prev_tokens,
        int32_t                n_tokens,
        std::vector<int32_t> & out_rows) {
    const int64_t n_gram   = spec.ngram_size;
    const int64_t n_heads  = spec.n_heads;
    const int64_t per_gram = spec.heads_per_ngram;
    const int64_t eos      = spec.eos_token_id;
    const int64_t n_prev   = n_gram - 1;
    out_rows.resize(static_cast<size_t>(n_heads) * static_cast<size_t>(n_tokens));
    std::vector<int64_t> wctx(static_cast<size_t>(n_gram));

    for (int32_t i = 0; i < n_tokens; ++i) {
        wctx[0] = tokens[i];
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const int32_t t = cut ? -1 : prev_tokens[static_cast<size_t>(i) * static_cast<size_t>(n_prev) + static_cast<size_t>(n_prev - s)];
            cut = cut || t < 0 || t == eos;
            wctx[static_cast<size_t>(s)] = cut ? eos : t;
        }
        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(wctx[0]) * spec.layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(wctx[static_cast<size_t>(j)]) * spec.layer_multipliers[static_cast<size_t>(j)];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const size_t h_i = static_cast<size_t>(base + g);
                out_rows[static_cast<size_t>(i) * static_cast<size_t>(n_heads) + h_i] =
                    static_cast<int32_t>(mixed % spec.head_vocab_sizes[h_i] + spec.head_offsets[h_i]);
            }
        }
    }
}

ggml_tensor * build_ple_ngram_conv(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        ggml_tensor *         ple_emb,
        ggml_tensor *         hidden_hc,
        const LayerWeights &  lw,
        const ModelArchDesc & arch,
        ggml_tensor *         ple_states_all,
        ggml_tensor *         inp_rs_read_i32,
        ggml_tensor *         inp_rs_write_i64,
        int32_t               n_seq_tokens,
        int32_t               n_seqs,
        int32_t               layer_idx) {
    const int64_t hc       = arch.hc.count;
    const int64_t n_embd   = arch.n_embd;
    const int64_t hc_dim   = hc * n_embd;
    const int64_t n_tokens = static_cast<int64_t>(n_seq_tokens) * static_cast<int64_t>(n_seqs);
    const int64_t kern     = arch.ple_ngram.conv_kernel;
    const int64_t dil      = arch.ple_ngram.ngram_size;
    const int64_t hist     = (kern - 1) * dil;

    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t  = ggml_reshape_3d(ctx, x, n_embd, hc, n_tokens);
        ggml_tensor * wn = ggml_reshape_2d(ctx, w, n_embd, hc);
        return ggml_mul(ctx, ggml_rms_norm(ctx, t, arch.norm_eps), wn);
    };

    ggml_tensor * key   = grouped_norm(ggml_mul_mat(ctx, lw.ple_key, ple_emb), lw.ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden_hc, lw.ple_norm_query);
    ggml_tensor * s     = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, key, query)), 1.0f / std::sqrt(static_cast<float>(n_embd)));
    ggml_tensor * mag   = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
    ggml_tensor * gate  = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));
    ggml_tensor * val   = ggml_mul_mat(ctx, lw.ple_value, ple_emb);
    ggml_tensor * v3    = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, val, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    ggml_tensor * gated = ggml_mul(ctx, v3, gate);

    ggml_tensor * norm_conv = ggml_reshape_2d(ctx, grouped_norm(ggml_reshape_2d(ctx, gated, hc_dim, n_tokens), lw.ple_norm_conv),
                                              hc_dim, n_tokens);
    ggml_tensor * x3 = ggml_reshape_3d(ctx, norm_conv, hc_dim, n_seq_tokens, n_seqs);

    ggml_tensor * prev_rows = ggml_get_rows(ctx, ple_states_all, inp_rs_read_i32);
    ggml_tensor * prev_st   = ggml_reshape_3d(ctx, prev_rows, hist, hc_dim, n_seqs);
    ggml_tensor * padded    = ggml_concat(ctx, prev_st, ggml_transpose(ctx, x3), 0); // [hist + n_seq_tokens, hc_dim, n_seqs]

    ggml_tensor * tail = ggml_view_3d(ctx, padded, hist, hc_dim, n_seqs,
                                      padded->nb[1], padded->nb[2],
                                      static_cast<size_t>(n_seq_tokens) * ggml_element_size(padded));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, ple_states_all,
                                                ggml_cont_2d(ctx, tail, hist * hc_dim, n_seqs), inp_rs_write_i64));

    // Portable dilated depthwise causal conv via im2col + mul_mat (CPU, SM86, SM75 identical).
    ggml_tensor * p2     = ggml_reshape_3d(ctx, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im     = ggml_im2col(ctx, kshape, p2, 1, 0, 0, 0, static_cast<int>(dil), 0, false, GGML_TYPE_F32);
    ggml_tensor * x_im   = ggml_reshape_4d(ctx, im, kern, n_seq_tokens, hc_dim, n_seqs);
    ggml_tensor * w3     = ggml_reshape_3d(ctx, lw.ple_conv1d, kern, 1, hc_dim);
    ggml_tensor * y      = ggml_mul_mat(ctx, w3, x_im);
    ggml_tensor * conv_o = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 2, 1, 0, 3)), hc_dim, n_seq_tokens, n_seqs);
    conv_o = ggml_reshape_3d(ctx, ggml_silu(ctx, conv_o), n_embd, hc, n_tokens);
    ops::set_indexed_name(conv_o, "ple_conv_out", layer_idx);
    return ggml_add(ctx, hidden_hc, ggml_add(ctx, gated, conv_o));
}

} // namespace zwaan::native::hybrid
