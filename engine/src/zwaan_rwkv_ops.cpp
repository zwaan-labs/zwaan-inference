// Zwaan Reusable RWKV-6 & RWKV-7 Time-Mix, Channel-Mix & Token-Shift Ops (Z10F).
// Zero llama.cpp dependencies (pure libggml compute substrate + RecurrentStateStore).
// Matches pinned llama.cpp (1579b02) rwkv6-base.cpp, rwkv6.cpp, rwkv7-base.cpp, rwkv7.cpp.

#include "zwaan_ssm_ops.h"
#include "zwaan_arch_ops.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace zwaan::native::rwkv {

namespace {

ArchValidationResult fail_rwkv(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

} // namespace

ArchValidationResult extract_rwkv_config(
        const NativeGgufModel & model,
        ArchKind                kind,
        RwkvConfig &            c) {
    c = RwkvConfig{};
    const auto & m = model.metadata();
    const std::string & p = m.architecture;
    c.kind              = kind;
    {
        std::string lerr;
        if (!resolve_trunk_layers(m, c.n_layers, lerr)) { return fail_rwkv(lerr); }
    }
    c.n_embd            = m.embedding_length;
    c.n_vocab           = m.vocab_size;
    c.n_ff              = m.feed_forward_length;
    c.wkv_head_size     = m.wkv_head_size;
    c.token_shift_count = model.kv_i64(p + ".token_shift_count").value_or(2);
    c.norm_eps          = m.layer_norm_eps > 0.0f ? m.layer_norm_eps : (m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-5f);
    if (c.n_layers <= 0 || c.n_embd <= 0 || c.n_vocab <= 0 || c.wkv_head_size <= 0 || (c.n_embd % c.wkv_head_size) != 0) {
        return fail_rwkv(p + " requires positive block_count/embedding_length/vocab_size and wkv.head_size dividing embedding_length");
    }
    if (c.token_shift_count != 2) {
        return fail_rwkv(p + " currently requires token_shift_count == 2");
    }
    if (kind == ArchKind::Rwkv6 || kind == ArchKind::Rwkv6Qwen2) {
        c.time_mix_extra_dim   = model.kv_i64(p + ".time_mix_extra_dim").value_or(0);
        c.time_decay_extra_dim = model.kv_i64(p + ".time_decay_extra_dim").value_or(0);
        c.rescale_every_n      = model.kv_i64(p + ".rescale_every_n_layers").value_or(0);
        if (c.time_mix_extra_dim <= 0 || c.time_decay_extra_dim <= 0) {
            return fail_rwkv(p + " requires positive time_mix_extra_dim and time_decay_extra_dim");
        }
    } else if (kind == ArchKind::Rwkv7 || kind == ArchKind::Arwkv7) {
        if ((c.wkv_head_size % 64) != 0) {
            return fail_rwkv(p + " requires wkv.head_size to be a multiple of 64 (pinned ggml_rwkv_wkv7 AVX-512 GGML_F32_STEP=64 lacks tail guard)");
        }
        c.decay_lora_rank     = model.kv_i64(p + ".attention.decay_lora_rank").value_or(0);
        c.iclr_lora_rank      = model.kv_i64(p + ".attention.iclr_lora_rank").value_or(0);
        c.v_res_mix_lora_rank = model.kv_i64(p + ".attention.value_residual_mix_lora_rank").value_or(0);
        c.gate_lora_rank      = model.kv_i64(p + ".attention.gate_lora_rank").value_or(0);
        if (c.decay_lora_rank <= 0 || c.iclr_lora_rank <= 0 || c.v_res_mix_lora_rank <= 0) {
            return fail_rwkv(p + " requires positive decay/iclr/value_residual_mix lora ranks");
        }
    } else {
        return fail_rwkv("unsupported RWKV arch kind");
    }
    return {true, {}};
}

ggml_tensor * build_rwkv6_time_mix(
        ggml_context *           ctx,
        ggml_cgraph *            gf,
        ggml_tensor *            cur,
        ggml_tensor *            x_prev,
        const RwkvLayerWeights & lw,
        const RwkvConfig &       cfg,
        ggml_tensor *            wkv_states_all,
        ggml_tensor *            inp_rs_read_i32,
        ggml_tensor *            inp_rs_write_i64,
        int32_t                  n_seq_tokens,
        int32_t                  n_seqs,
        int32_t                  layer_idx) {
    const int64_t n_embd    = cfg.n_embd;
    const int64_t head_size = cfg.wkv_head_size;
    const int64_t n_head    = n_embd / head_size;
    const int64_t n_tokens  = static_cast<int64_t>(n_seq_tokens) * n_seqs;
    const bool    is_qrwkv  = (lw.tm_first == nullptr);

    ggml_tensor * sx2  = ggml_reshape_2d(ctx, ggml_sub(ctx, x_prev, cur), n_embd, n_tokens);
    ggml_tensor * cur2 = ggml_reshape_2d(ctx, cur, n_embd, n_tokens);
    ggml_tensor * xxx  = ggml_add(ctx, ggml_mul(ctx, sx2, lw.tm_lerp_x), cur2);
    xxx = ggml_reshape_4d(ctx, ggml_tanh(ctx, ggml_mul_mat(ctx, lw.tm_w1, xxx)),
                          lw.tm_w1->ne[1] / 5, 1, 5, n_tokens);
    xxx = ggml_cont(ctx, ggml_permute(ctx, xxx, 0, 1, 3, 2));
    xxx = ggml_mul_mat(ctx, ggml_reshape_4d(ctx, lw.tm_w2, lw.tm_w2->ne[0], lw.tm_w2->ne[1], 1, 5), xxx);

    const size_t es = ggml_element_size(xxx);
    const size_t block_bytes = static_cast<size_t>(n_embd * n_tokens) * es;
    ggml_tensor * xw = nullptr, * xk = nullptr, * xv = nullptr, * xr = nullptr, * xg = nullptr;
    if (lw.tm_lerp_fused) {
        ggml_tensor * sx3 = ggml_reshape_3d(ctx, sx2, n_embd, 1, n_tokens);
        ggml_tensor * c3  = ggml_reshape_3d(ctx, cur2, n_embd, 1, n_tokens);
        xxx = ggml_add(ctx, ggml_mul(ctx, ggml_add(ctx, xxx, lw.tm_lerp_fused), sx3), c3);
        xw = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], 0);
        xk = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 1);
        xv = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 2);
        xr = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 3);
        xg = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 4);
    } else {
        xw = ggml_add(ctx, ggml_mul(ctx, ggml_add(ctx, ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], 0),               lw.tm_lerp_w), sx2), cur2);
        xk = ggml_add(ctx, ggml_mul(ctx, ggml_add(ctx, ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 1), lw.tm_lerp_k), sx2), cur2);
        xv = ggml_add(ctx, ggml_mul(ctx, ggml_add(ctx, ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 2), lw.tm_lerp_v), sx2), cur2);
        xr = ggml_add(ctx, ggml_mul(ctx, ggml_add(ctx, ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 3), lw.tm_lerp_r), sx2), cur2);
        xg = ggml_add(ctx, ggml_mul(ctx, ggml_add(ctx, ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 4), lw.tm_lerp_g), sx2), cur2);
    }

    ggml_tensor * r = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.tm_receptance, xr), head_size, n_head, n_tokens);
    ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.tm_key, xk), head_size, n_head, n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.tm_value, xv), head_size, n_head, n_tokens);
    ggml_tensor * g = ggml_mul_mat(ctx, lw.tm_gate, xg);
    g = is_qrwkv ? ggml_sigmoid(ctx, g) : ggml_silu(ctx, g);

    ggml_tensor * w = ggml_mul_mat(ctx, lw.tm_decay_w2, ggml_tanh(ctx, ggml_mul_mat(ctx, lw.tm_decay_w1, xw)));
    w = ggml_exp(ctx, ggml_neg(ctx, ggml_exp(ctx, ggml_add(ctx, w, lw.tm_decay))));
    w = ggml_reshape_3d(ctx, w, head_size, n_head, n_tokens);
    if (is_qrwkv) { k = ggml_sub(ctx, k, ggml_mul(ctx, k, w)); }

    const int64_t state_row_elems = n_embd * head_size;
    ggml_tensor * wkv_state = ggml_get_rows(ctx, wkv_states_all, inp_rs_read_i32);
    ggml_tensor * wkv_out = is_qrwkv
        ? ggml_gated_linear_attn(ctx, k, v, r, w, wkv_state, std::pow(static_cast<float>(head_size), -0.5f))
        : ggml_rwkv_wkv6(ctx, k, v, r, lw.tm_first, w, wkv_state);

    ggml_tensor * y_tok  = ggml_view_1d(ctx, wkv_out, n_embd * n_tokens, 0);
    ggml_tensor * new_st = ggml_view_2d(ctx, wkv_out, state_row_elems, n_seqs,
                                        ggml_row_size(wkv_out->type, state_row_elems),
                                        ggml_row_size(wkv_out->type, n_embd * n_tokens));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, wkv_states_all, new_st, inp_rs_write_i64));

    ggml_tensor * y = nullptr;
    if (!is_qrwkv) {
        y = ggml_norm(ctx, ggml_reshape_3d(ctx, y_tok, head_size, n_head, n_tokens), 64e-5f);
        y = ggml_add(ctx, ggml_mul(ctx, ggml_reshape_2d(ctx, y, n_embd, n_tokens), lw.tm_ln), lw.tm_ln_b);
    } else {
        y = ggml_reshape_2d(ctx, y_tok, n_embd, n_tokens);
    }
    y = ggml_mul_mat(ctx, lw.tm_output, ggml_mul(ctx, y, g));
    ops::set_indexed_name(y, "rwkv6_time_mix_out", layer_idx);
    return ggml_reshape_3d(ctx, y, n_embd, n_seq_tokens, n_seqs);
}

ggml_tensor * build_rwkv6_channel_mix(
        ggml_context *           ctx,
        ggml_tensor *            cur,
        ggml_tensor *            x_prev,
        const RwkvLayerWeights & lw) {
    ggml_tensor * sx = ggml_sub(ctx, x_prev, cur);
    ggml_tensor * xk = ggml_add(ctx, ggml_mul(ctx, sx, lw.cm_lerp_k), cur);
    ggml_tensor * xr = ggml_add(ctx, ggml_mul(ctx, sx, lw.cm_lerp_r), cur);
    ggml_tensor * r  = ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.cm_receptance, xr));
    ggml_tensor * k  = ggml_sqr(ctx, ggml_relu(ctx, ggml_mul_mat(ctx, lw.cm_key, xk)));
    return ggml_mul(ctx, r, ggml_mul_mat(ctx, lw.cm_value, k));
}

ggml_tensor * build_rwkv7_time_mix(
        ggml_context *           ctx,
        ggml_cgraph *            gf,
        ggml_tensor *            cur,
        ggml_tensor *            x_prev,
        ggml_tensor *&           first_layer_value,
        const RwkvLayerWeights & lw,
        const RwkvConfig &       cfg,
        ggml_tensor *            wkv_states_all,
        ggml_tensor *            inp_rs_read_i32,
        ggml_tensor *            inp_rs_write_i64,
        int32_t                  n_seq_tokens,
        int32_t                  n_seqs,
        int32_t                  layer_idx) {
    const int64_t n_embd     = cfg.n_embd;
    const int64_t head_size  = cfg.wkv_head_size;
    const int64_t head_count = n_embd / head_size;
    const int64_t n_tokens   = static_cast<int64_t>(n_seq_tokens) * n_seqs;
    const bool    has_gating = (lw.tm_g1 != nullptr && lw.tm_g2 != nullptr);
    if ((head_size % 64) != 0) {
        return nullptr;
    }

    ggml_tensor * sx = ggml_sub(ctx, x_prev, cur);
    ggml_tensor * sx_rep = ggml_repeat(ctx, sx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, n_seq_tokens, n_seqs, has_gating ? 6 : 5));
    ggml_tensor * xxx = ggml_add(ctx, ggml_mul(ctx, sx_rep, lw.tm_lerp_fused), cur);

    const size_t es = ggml_element_size(xxx);
    const size_t block_bytes = static_cast<size_t>(n_embd * n_tokens) * es;
    ggml_tensor * xr = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 0);
    ggml_tensor * xw = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 1);
    ggml_tensor * xk = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 2);
    ggml_tensor * xv = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 3);
    ggml_tensor * xa = ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 4);
    ggml_tensor * xg = has_gating ? ggml_view_2d(ctx, xxx, n_embd, n_tokens, xxx->nb[1], block_bytes * 5) : nullptr;

    ggml_tensor * r = ggml_mul_mat(ctx, lw.tm_receptance, xr);
    ggml_tensor * w = ggml_add(ctx, ggml_mul_mat(ctx, lw.tm_w2, ggml_tanh(ctx, ggml_mul_mat(ctx, lw.tm_w1, xw))), lw.tm_w0);
    w = ggml_exp(ctx, ggml_scale(ctx, ggml_sigmoid(ctx, w), -0.606531f));

    ggml_tensor * k = ggml_mul_mat(ctx, lw.tm_key, xk);
    ggml_tensor * v = ggml_mul_mat(ctx, lw.tm_value, xv);
    if (first_layer_value == nullptr) {
        first_layer_value = v;
    } else {
        ggml_tensor * vmix = ggml_sigmoid(ctx, ggml_add(ctx, ggml_mul_mat(ctx, lw.tm_v2, ggml_mul_mat(ctx, lw.tm_v1, xv)), lw.tm_v0));
        v = ggml_add(ctx, v, ggml_mul(ctx, ggml_sub(ctx, first_layer_value, v), vmix));
    }
    ggml_tensor * g = has_gating ? ggml_mul_mat(ctx, lw.tm_g2, ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.tm_g1, xg))) : nullptr;
    ggml_tensor * a = ggml_sigmoid(ctx, ggml_add(ctx, ggml_mul_mat(ctx, lw.tm_a2, ggml_mul_mat(ctx, lw.tm_a1, xa)), lw.tm_a0));

    ggml_tensor * kk = ggml_l2_norm(ctx, ggml_reshape_3d(ctx, ggml_mul(ctx, k, lw.tm_k_k), head_size, head_count, n_tokens), 1e-12f);
    ggml_tensor * ka = ggml_mul(ctx, k, lw.tm_k_a);
    k = ggml_add(ctx, k, ggml_sub(ctx, ggml_mul(ctx, a, ka), ka));

    r = ggml_reshape_3d(ctx, r, head_size, head_count, n_tokens);
    w = ggml_reshape_3d(ctx, w, head_size, head_count, n_tokens);
    k = ggml_reshape_3d(ctx, k, head_size, head_count, n_tokens);
    v = ggml_reshape_3d(ctx, v, head_size, head_count, n_tokens);
    a = ggml_reshape_3d(ctx, a, head_size, head_count, n_tokens);

    const int64_t state_row_elems = n_embd * head_size;
    ggml_tensor * wkv_state = ggml_get_rows(ctx, wkv_states_all, inp_rs_read_i32);
    ggml_tensor * wkv_out   = ggml_rwkv_wkv7(ctx, r, w, k, v, ggml_neg(ctx, kk), ggml_mul(ctx, kk, a), wkv_state);
    ggml_tensor * y_tok     = ggml_view_1d(ctx, wkv_out, n_embd * n_tokens, 0);
    ggml_tensor * new_st    = ggml_view_2d(ctx, wkv_out, state_row_elems, n_seqs,
                                           ggml_row_size(wkv_out->type, state_row_elems),
                                           ggml_row_size(wkv_out->type, n_embd * n_tokens));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, wkv_states_all, new_st, inp_rs_write_i64));

    ggml_tensor * y = nullptr;
    if (lw.tm_ln && lw.tm_ln_b) {
        y = ggml_norm(ctx, ggml_reshape_3d(ctx, y_tok, head_size, head_count, n_tokens), 64e-5f);
        y = ggml_add(ctx, ggml_mul(ctx, ggml_reshape_2d(ctx, y, n_embd, n_tokens), lw.tm_ln), lw.tm_ln_b);
    } else {
        y = ggml_reshape_2d(ctx, y_tok, n_embd, n_tokens);
    }
    ggml_tensor * rk = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_mul(ctx, k, r), ggml_reshape_2d(ctx, lw.tm_r_k, head_size, head_count)));
    y = ggml_add(ctx, y, ggml_reshape_2d(ctx, ggml_mul(ctx, v, rk), n_embd, n_tokens));
    if (has_gating) { y = ggml_mul(ctx, y, g); }
    y = ggml_mul_mat(ctx, lw.tm_output, y);
    ops::set_indexed_name(y, "rwkv7_time_mix_out", layer_idx);
    return ggml_reshape_3d(ctx, y, n_embd, n_seq_tokens, n_seqs);
}

ggml_tensor * build_rwkv7_channel_mix(
        ggml_context *           ctx,
        ggml_tensor *            cur,
        ggml_tensor *            x_prev,
        const RwkvLayerWeights & lw) {
    ggml_tensor * sx = ggml_sub(ctx, x_prev, cur);
    ggml_tensor * xk = ggml_add(ctx, ggml_mul(ctx, sx, lw.cm_lerp_k), cur);
    ggml_tensor * k  = ggml_sqr(ctx, ggml_relu(ctx, ggml_mul_mat(ctx, lw.cm_key, xk)));
    return ggml_mul_mat(ctx, lw.cm_value, k);
}

bool build_rwkv_model_graph(
        ggml_context *           ctx,
        ggml_cgraph *            gf,
        const RwkvConfig &       cfg,
        const RwkvModelWeights & weights,
        RecurrentStateStore &    state_store,
        int32_t                  n_seq_tokens,
        int32_t                  n_seqs,
        RwkvGraphInputs &        out_inp) {
    out_inp = RwkvGraphInputs{};
    const bool is_v7         = (cfg.kind == ArchKind::Rwkv7 || cfg.kind == ArchKind::Arwkv7);
    const bool is_hybrid_mlp = (cfg.kind == ArchKind::Rwkv6Qwen2 || cfg.kind == ArchKind::Arwkv7);
    const NormKind norm_kind = is_hybrid_mlp ? NormKind::RmsNorm : NormKind::LayerNorm;
    if (!ctx || !gf || !weights.tok_embd || (!is_hybrid_mlp && !weights.tok_norm) ||
        !weights.output_norm || !weights.output ||
        n_seq_tokens <= 0 || n_seqs <= 0 || static_cast<int64_t>(weights.layers.size()) != cfg.n_layers) {
        return false;
    }

    const int64_t n_embd   = cfg.n_embd;
    const int32_t n_tokens = n_seq_tokens * n_seqs;
    out_inp.inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(out_inp.inp_tokens, "inp_tokens");
    ggml_set_input(out_inp.inp_tokens);
    out_inp.inp_rs_read = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
    ggml_set_name(out_inp.inp_rs_read, "inp_rs_read");
    ggml_set_input(out_inp.inp_rs_read);
    out_inp.inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_seqs);
    ggml_set_name(out_inp.inp_rs_write, "inp_rs_write");
    ggml_set_input(out_inp.inp_rs_write);

    ggml_tensor * inpL = ggml_get_rows(ctx, weights.tok_embd, out_inp.inp_tokens);
    if (!is_hybrid_mlp) {
        inpL = ops::build_norm(ctx, inpL, weights.tok_norm, weights.tok_norm_b, norm_kind, cfg.norm_eps);
    }
    ggml_set_name(inpL, "inp_embd");
    out_inp.layer0_inp = inpL;
    ggml_tensor * v_first = nullptr;

    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const auto & lw  = weights.layers[static_cast<size_t>(il)];
        const int32_t li = static_cast<int32_t>(il);
        ggml_tensor * shift_all = state_store.conv_layer(li);
        ggml_tensor * wkv_all   = state_store.ssm_layer(li);
        if (!shift_all || !wkv_all) { return false; }

        inpL = ggml_reshape_3d(ctx, inpL, n_embd, n_seq_tokens, n_seqs);
        ggml_tensor * tok_shift = ggml_reshape_3d(ctx, ggml_get_rows(ctx, shift_all, out_inp.inp_rs_read), n_embd, 2, n_seqs);
        const size_t  es = ggml_element_size(tok_shift);
        ggml_tensor * att_shift = ggml_view_3d(ctx, tok_shift, n_embd, 1, n_seqs, tok_shift->nb[1], tok_shift->nb[2], 0);
        ggml_tensor * ffn_shift = ggml_view_3d(ctx, tok_shift, n_embd, 1, n_seqs, tok_shift->nb[1], tok_shift->nb[2], static_cast<size_t>(n_embd) * es);

        ggml_tensor * att_n = ops::build_norm(ctx, inpL, lw.attn_norm, is_hybrid_mlp ? nullptr : lw.attn_norm_b, norm_kind, cfg.norm_eps);
        ggml_tensor * x_prev_att = (n_seq_tokens > 1)
            ? ggml_concat(ctx, att_shift, ggml_view_3d(ctx, att_n, n_embd, n_seq_tokens - 1, n_seqs, att_n->nb[1], att_n->nb[2], 0), 1)
            : ggml_cont(ctx, att_shift);

        ggml_tensor * tm_out = is_v7
            ? build_rwkv7_time_mix(ctx, gf, att_n, x_prev_att, v_first, lw, cfg, wkv_all, out_inp.inp_rs_read, out_inp.inp_rs_write, n_seq_tokens, n_seqs, li)
            : build_rwkv6_time_mix(ctx, gf, att_n, x_prev_att, lw, cfg, wkv_all, out_inp.inp_rs_read, out_inp.inp_rs_write, n_seq_tokens, n_seqs, li);
        if (!tm_out) { return false; }

        ggml_tensor * ffn_inp = ggml_add(ctx, tm_out, inpL);
        ggml_tensor * ffn_n   = ops::build_norm(ctx, ffn_inp, lw.ffn_norm, is_hybrid_mlp ? nullptr : lw.ffn_norm_b, norm_kind, cfg.norm_eps);
        ggml_tensor * att_last = ggml_view_3d(ctx, att_n, n_embd, 1, n_seqs, att_n->nb[1], att_n->nb[2], static_cast<size_t>((n_seq_tokens - 1) * n_embd) * ggml_element_size(att_n));
        if (is_hybrid_mlp) {
            if (!lw.ffn_gate || !lw.ffn_up || !lw.ffn_down) { return false; }
            ggml_tensor * new_shift = ggml_concat(ctx, att_last, att_last, 1);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, shift_all, ggml_cont_2d(ctx, new_shift, 2 * n_embd, n_seqs), out_inp.inp_rs_write));
            ggml_tensor * fi2 = ggml_reshape_2d(ctx, ffn_inp, n_embd, n_tokens);
            ggml_tensor * fn2 = ggml_reshape_2d(ctx, ffn_n, n_embd, n_tokens);
            inpL = ggml_add(ctx, ops::build_dense_ffn(ctx, fn2, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, FfnActivation::SwiGlu, li), fi2);
        } else {
            ggml_tensor * x_prev_ffn = (n_seq_tokens > 1)
                ? ggml_concat(ctx, ffn_shift, ggml_view_3d(ctx, ffn_n, n_embd, n_seq_tokens - 1, n_seqs, ffn_n->nb[1], ffn_n->nb[2], 0), 1)
                : ggml_cont(ctx, ffn_shift);
            ggml_tensor * new_shift = ggml_concat(ctx, att_last,
                ggml_view_3d(ctx, ffn_n, n_embd, 1, n_seqs, ffn_n->nb[1], ffn_n->nb[2], static_cast<size_t>((n_seq_tokens - 1) * n_embd) * ggml_element_size(ffn_n)), 1);
            ggml_build_forward_expand(gf, x_prev_ffn);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, shift_all, ggml_cont_2d(ctx, new_shift, 2 * n_embd, n_seqs), out_inp.inp_rs_write));
            ggml_tensor * fi2 = ggml_reshape_2d(ctx, ffn_inp, n_embd, n_tokens);
            ggml_tensor * fn2 = ggml_reshape_2d(ctx, ffn_n, n_embd, n_tokens);
            ggml_tensor * xp2 = ggml_reshape_2d(ctx, x_prev_ffn, n_embd, n_tokens);
            ggml_tensor * cm_out = is_v7 ? build_rwkv7_channel_mix(ctx, fn2, xp2, lw) : build_rwkv6_channel_mix(ctx, fn2, xp2, lw);
            inpL = ggml_add(ctx, cm_out, fi2);
        }
        if (!is_v7 && cfg.rescale_every_n > 0 && ((il + 1) % cfg.rescale_every_n) == 0) {
            inpL = ggml_scale(ctx, inpL, 0.5f);
        }
        ops::set_indexed_name(inpL, "l_out", li);
    }

    out_inp.pre_norm_final = inpL;
    ggml_tensor * out_n = ops::build_norm(ctx, inpL, weights.output_norm, is_hybrid_mlp ? nullptr : weights.output_norm_b, norm_kind, cfg.norm_eps);
    ggml_set_name(out_n, "result_norm");
    out_inp.logits = ggml_mul_mat(ctx, weights.output, out_n);
    ggml_set_name(out_inp.logits, "result_output");
    ggml_set_output(out_inp.logits);
    ggml_build_forward_expand(gf, out_inp.logits);
    return true;
}

} // namespace zwaan::native::rwkv
