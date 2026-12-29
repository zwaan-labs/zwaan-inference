// Zwaan Z10-Final Hybrid/SSM/RWKV Compute Graph Dispatch Adapter.
// Maps NativeWeightModel + sidecar Z10fHybridExtraWeights into zwaan_ssm_ops /
// zwaan_rwkv_ops graph builders without duplicating Qwen2Runner.

#include "zwaan_arch_inkling.h"
#include "zwaan_arch_kimi.h"
#include "zwaan_arch_lfm3.h"
#include "zwaan_arch_lightning.h"
#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_dispatch.h"
#include "zwaan_rel_pos_ops.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cmath>

namespace zwaan::native {

namespace {

void copy_base_to_layer_weights(const Qwen2LayerWeights & bw, LayerWeights & out) {
    out = LayerWeights{};
    out.wq              = bw.wq;
    out.wk              = bw.wk;
    out.wv              = bw.wv;
    out.wo              = bw.wo;
    out.bq              = bw.bq;
    out.bk              = bw.bk;
    out.bv              = bw.bv;
    out.bo              = bw.bo;
    out.attn_q_norm     = bw.attn_q_norm;
    out.attn_k_norm     = bw.attn_k_norm;
    out.ffn_gate        = bw.ffn_gate;
    out.ffn_up          = bw.ffn_up;
    out.ffn_down        = bw.ffn_down;
    out.ffn_gate_b      = bw.ffn_gate_b;
    out.ffn_up_b        = bw.ffn_up_b;
    out.ffn_down_b      = bw.ffn_down_b;
    out.ffn_gate_inp    = bw.ffn_gate_inp;
    out.ffn_exp_probs_b = bw.ffn_exp_probs_b;
    out.ffn_gate_exps   = bw.ffn_gate_exps;
    out.ffn_up_exps     = bw.ffn_up_exps;
    out.ffn_down_exps   = bw.ffn_down_exps;
    out.ffn_gate_shexp  = bw.ffn_gate_shexp;
    out.ffn_up_shexp    = bw.ffn_up_shexp;
    out.ffn_down_shexp  = bw.ffn_down_shexp;
}

ggml_tensor * slice_logits_for_out_ids(
        ggml_context *               ctx,
        ggml_cgraph *                gf,
        ggml_tensor *                full_logits,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids,
        ggml_tensor *&               out_inp_id,
        int32_t &                    out_n_outputs) {
    out_inp_id = nullptr;
    out_n_outputs = static_cast<int32_t>(out_ids.size());
    if (!full_logits || out_n_outputs <= 0) {
        out_n_outputs = 0;
        return nullptr;
    }
    if (out_n_outputs < n_tokens) {
        out_inp_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, out_n_outputs);
        ggml_set_name(out_inp_id, "inp_out_ids");
        ggml_set_input(out_inp_id);
        ggml_tensor * sliced = ggml_get_rows(ctx, full_logits, out_inp_id);
        ggml_set_name(sliced, "result_output");
        ggml_set_output(sliced);
        ggml_build_forward_expand(gf, sliced);
        return sliced;
    }
    return full_logits;
}

bool build_bitnet_kv_graph(
        ggml_context *                     ctx,
        ggml_cgraph *                      gf,
        const NativeWeightModel &          model,
        const Z10fHybridExtraWeights &     extra,
        const std::vector<ggml_tensor *> & k_layers,
        const std::vector<ggml_tensor *> & v_layers,
        int32_t                            n_tokens,
        int32_t                            n_kv,
        const std::vector<int32_t> &       out_ids,
        Z10fHybridGraphInputs &            out) {
    const auto & arch = model.arch();
    const int64_t hd = arch.head_dim_k;
    if (hd <= 0 || n_kv <= 0) { return false; }
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    out.inp_tokens  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    out.inp_mask    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
    ggml_set_name(out.inp_tokens, "inp_tokens");   ggml_set_input(out.inp_tokens);
    ggml_set_name(out.inp_pos, "inp_pos");         ggml_set_input(out.inp_pos);
    ggml_set_name(out.inp_kv_idxs, "inp_kv_idxs"); ggml_set_input(out.inp_kv_idxs);
    ggml_set_name(out.inp_mask, "KQ_mask");        ggml_set_input(out.inp_mask);

    ggml_tensor * inpL = ggml_get_rows(ctx, model.tok_embd(), out.inp_tokens);
    ggml_set_name(inpL, "inp_embd");
    out.layer0_inp = inpL;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const auto & bw = model.layers()[i];
        const auto & ew = extra.layers[i];
        if (!ew.attn_sub_norm || !ew.ffn_sub_norm || i >= k_layers.size() || !k_layers[i] || !v_layers[i]) {
            return false;
        }
        ggml_tensor * inpSA = inpL;
        ggml_tensor * cur = ops::build_norm(ctx, inpL, bw.attn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wq, cur), hd, arch.n_head, n_tokens);
        ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wk, cur), hd, arch.n_head_kv, n_tokens);
        ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wv, cur), hd, arch.n_head_kv, n_tokens);
        q = ops::build_rope(ctx, q, out.inp_pos, nullptr, arch.rope_mode, arch.rope_dim, arch.n_ctx_train, arch.rope_freq_base, 1.0f);
        k = ops::build_rope(ctx, k, out.inp_pos, nullptr, arch.rope_mode, arch.rope_dim, arch.n_ctx_train, arch.rope_freq_base, 1.0f);

        ggml_tensor * kc = k_layers[i], * vc = v_layers[i];
        const int64_t kv_cap = kc->ne[1];
        if (kv_cap < n_kv || vc->ne[1] < n_kv || kc->ne[0] != hd * arch.n_head_kv || vc->ne[0] != hd * arch.n_head_kv) {
            return false;
        }
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_view_2d(ctx, k, hd * arch.n_head_kv, n_tokens, k->nb[2], 0), out.inp_kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, v, hd * arch.n_head_kv, n_tokens), out.inp_kv_idxs));
        ggml_tensor * kr = ggml_view_4d(ctx, kc, hd, arch.n_head_kv, n_kv, 1,
            ggml_row_size(kc->type, hd), ggml_row_size(kc->type, hd * arch.n_head_kv),
            ggml_row_size(kc->type, hd * arch.n_head_kv * kv_cap), 0);
        ggml_tensor * vr = ggml_view_4d(ctx, vc, hd, arch.n_head_kv, n_kv, 1,
            ggml_row_size(vc->type, hd), ggml_row_size(vc->type, hd * arch.n_head_kv),
            ggml_row_size(vc->type, hd * arch.n_head_kv * vc->ne[1]), 0);
        ggml_tensor * qp = ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd, arch.n_head, n_tokens, 1), 0, 2, 1, 3);
        ggml_tensor * kp = ggml_permute(ctx, kr, 0, 2, 1, 3);
        ggml_tensor * vp = ggml_permute(ctx, vr, 0, 2, 1, 3);
        ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx, kq, out.inp_mask, kq_scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq);
        ggml_tensor * attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd * arch.n_head, n_tokens);
        attn = ops::build_norm(ctx, attn, ew.attn_sub_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        cur  = ggml_mul_mat(ctx, bw.wo, attn);
        if (bw.bo) { cur = ggml_add(ctx, cur, bw.bo); }
        ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
        cur = ops::build_norm(ctx, ffn_inp, bw.ffn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * gate = ggml_mul_mat(ctx, bw.ffn_gate, cur);
        ggml_tensor * up   = ggml_mul_mat(ctx, bw.ffn_up, cur);
        ggml_tensor * act  = extra.bitnet_relu_sqr ? ggml_sqr(ctx, ggml_relu(ctx, gate)) : ggml_silu(ctx, gate);
        ggml_tensor * sub  = ops::build_norm(ctx, ggml_mul(ctx, act, up), ew.ffn_sub_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        inpL = ggml_add(ctx, ggml_mul_mat(ctx, bw.ffn_down, sub), ffn_inp);
        ops::set_indexed_name(inpL, "l_out", static_cast<int32_t>(il));
    }
    out.pre_norm_final = inpL;
    ggml_tensor * out_n = ops::build_norm(ctx, inpL, model.output_norm(), nullptr, NormKind::RmsNorm, arch.norm_eps);
    ggml_set_name(out_n, "result_norm");
    ggml_tensor * logits = ggml_mul_mat(ctx, model.output(), out_n);
    ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    out.logits = slice_logits_for_out_ids(ctx, gf, logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
    return true;
}

bool build_plamo2_graph(
        ggml_context *                     ctx,
        ggml_cgraph *                      gf,
        const NativeWeightModel &          model,
        const Z10fHybridExtraWeights &     extra,
        RecurrentStateStore &              recr,
        const std::vector<ggml_tensor *> & k_layers,
        const std::vector<ggml_tensor *> & v_layers,
        int32_t                            n_tokens,
        int32_t                            n_seq_tokens,
        int32_t                            n_seqs,
        int32_t                            n_kv,
        const std::vector<int32_t> &       out_ids,
        Z10fHybridGraphInputs &            out) {
    const auto & arch = model.arch();
    const auto & cfg = extra.ssm_cfg;
    const int64_t hd_k = cfg.head_dim_k;
    const int64_t hd_v = cfg.head_dim_v > 0 ? cfg.head_dim_v : hd_k;
    const int64_t d_conv = cfg.ssm_conv_kernel;
    const int64_t d_inner = cfg.ssm_inner_size;
    const int64_t d_state = cfg.ssm_state_size;
    const int64_t n_heads_ssm = cfg.ssm_time_step_rank;
    const int64_t ssm_hd = n_heads_ssm > 0 ? (d_inner / n_heads_ssm) : 0;
    const int64_t dt_dim = std::max<int64_t>(64, cfg.n_embd / 16);
    if (ssm_hd <= 0 || d_inner % n_heads_ssm != 0 || d_conv < 2) { return false; }

    bool need_attn = false;
    for (auto lk : cfg.layer_kinds) { if (lk == ssm::HybridLayerKind::Attention) { need_attn = true; } }
    if (need_attn && n_kv <= 0) { return false; }

    out.inp_tokens   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_rs_read  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
    out.inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_seqs);
    ggml_set_name(out.inp_tokens, "inp_tokens");     ggml_set_input(out.inp_tokens);
    ggml_set_name(out.inp_rs_read, "inp_rs_read");   ggml_set_input(out.inp_rs_read);
    ggml_set_name(out.inp_rs_write, "inp_rs_write"); ggml_set_input(out.inp_rs_write);
    if (need_attn) {
        out.inp_pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        out.inp_kv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        out.inp_mask    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
        ggml_set_name(out.inp_pos, "inp_pos");         ggml_set_input(out.inp_pos);
        ggml_set_name(out.inp_kv_idxs, "inp_kv_idxs"); ggml_set_input(out.inp_kv_idxs);
        ggml_set_name(out.inp_mask, "KQ_mask");        ggml_set_input(out.inp_mask);
    }

    ggml_tensor * inpL = ggml_get_rows(ctx, model.tok_embd(), out.inp_tokens);
    ggml_set_name(inpL, "inp_embd");
    out.layer0_inp = inpL;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const int32_t li = static_cast<int32_t>(il);
        const auto & bw = model.layers()[i];
        const auto & ew = extra.layers[i];
        ggml_tensor * res = inpL;
        ggml_tensor * cur = ops::build_norm(ctx, inpL, bw.attn_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);

        if (cfg.layer_kinds[i] == ssm::HybridLayerKind::Mamba1) {
            ggml_tensor * cs = recr.conv_layer(li);
            ggml_tensor * ss = recr.ssm_layer(li);
            if (!cs || !ss) { return false; }
            ggml_tensor * conv = ggml_reshape_3d(ctx, ggml_get_rows(ctx, cs, out.inp_rs_read), d_conv - 1, d_inner, n_seqs);
            ggml_tensor * cur3 = ggml_reshape_3d(ctx, cur, cur->ne[0], n_seq_tokens, n_seqs);
            ggml_tensor * zx = ggml_cont_4d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, bw.ssm_in, cur3), 0, 2, 1, 3),
                                            ssm_hd * 2, n_heads_ssm, n_seq_tokens, n_seqs);
            const size_t es = ggml_element_size(zx);
            ggml_tensor * z = ggml_view_4d(ctx, zx, ssm_hd, n_heads_ssm, n_seq_tokens, n_seqs, zx->nb[1], zx->nb[2], zx->nb[3], 0);
            ggml_tensor * x = ggml_cont_3d(ctx, ggml_view_4d(ctx, zx, ssm_hd, n_heads_ssm, n_seq_tokens, n_seqs, zx->nb[1], zx->nb[2], zx->nb[3], ssm_hd * es),
                                           d_inner, n_seq_tokens, n_seqs);
            ggml_tensor * conv_x = ggml_concat(ctx, conv, ggml_transpose(ctx, x), 0);
            ggml_tensor * last_c = ggml_view_3d(ctx, conv_x, d_conv - 1, d_inner, n_seqs, conv_x->nb[1], conv_x->nb[2], static_cast<size_t>(n_seq_tokens) * conv_x->nb[0]);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cs, ggml_cont_2d(ctx, last_c, (d_conv - 1) * d_inner, n_seqs), out.inp_rs_write));
            x = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_x, bw.ssm_conv1d));
            ggml_tensor * x_bcdt = ggml_mul_mat(ctx, ew.ssm_x, x);
            ggml_tensor * B_v  = ggml_cont(ctx, ggml_view_3d(ctx, x_bcdt, d_state, n_seq_tokens, n_seqs, x_bcdt->nb[1], x_bcdt->nb[2], 0));
            ggml_tensor * C_v  = ggml_cont(ctx, ggml_view_3d(ctx, x_bcdt, d_state, n_seq_tokens, n_seqs, x_bcdt->nb[1], x_bcdt->nb[2], static_cast<size_t>(d_state) * ggml_element_size(x_bcdt)));
            ggml_tensor * dt_v = ggml_cont(ctx, ggml_view_3d(ctx, x_bcdt, dt_dim,  n_seq_tokens, n_seqs, x_bcdt->nb[1], x_bcdt->nb[2], static_cast<size_t>(2 * d_state) * ggml_element_size(x_bcdt)));
            ggml_tensor * B  = ops::build_norm(ctx, B_v,  ew.ssm_b_norm,  nullptr, NormKind::RmsNorm, cfg.norm_eps);
            ggml_tensor * C  = ops::build_norm(ctx, C_v,  ew.ssm_c_norm,  nullptr, NormKind::RmsNorm, cfg.norm_eps);
            ggml_tensor * dt = ops::build_norm(ctx, dt_v, ew.ssm_dt_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
            dt = ggml_add(ctx, ggml_mul_mat(ctx, ew.ssm_dt_proj, dt), bw.ssm_dt);
            ggml_tensor * A = ggml_reshape_2d(ctx, bw.ssm_a, 1, n_heads_ssm);
            ggml_tensor * x4 = ggml_reshape_4d(ctx, x, ssm_hd, n_heads_ssm, n_seq_tokens, n_seqs);
            ggml_tensor * B4 = ggml_view_4d(ctx, B, d_state, 1, n_seq_tokens, n_seqs, d_state * B->nb[0], B->nb[1], B->nb[2], 0);
            ggml_tensor * C4 = ggml_view_4d(ctx, C, d_state, 1, n_seq_tokens, n_seqs, d_state * C->nb[0], C->nb[1], C->nb[2], 0);
            ggml_tensor * s4 = ggml_reshape_4d(ctx, ss, d_state, ssm_hd, n_heads_ssm, ss->ne[1]);
            ggml_tensor * y_ssm = ggml_ssm_scan(ctx, s4, x4, dt, A, B4, C4, out.inp_rs_read, 1);
            ggml_tensor * new_st = ggml_view_2d(ctx, y_ssm, d_state * d_inner, n_seqs, ggml_row_size(y_ssm->type, d_state * d_inner),
                                                static_cast<size_t>(ggml_nelements(x4)) * ggml_element_size(x4));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, ss, new_st, out.inp_rs_write));
            ggml_tensor * y = ggml_view_4d(ctx, y_ssm, ssm_hd, n_heads_ssm, n_seq_tokens, n_seqs, x4->nb[1], x4->nb[2], x4->nb[3], 0);
            y = ggml_add(ctx, y, ggml_mul(ctx, x4, ggml_reshape_2d(ctx, ew.ssm_d, 1, n_heads_ssm)));
            y = ggml_swiglu_split(ctx, ggml_cont(ctx, z), y);
            cur = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, bw.ssm_out, ggml_view_3d(ctx, y, d_inner, n_seq_tokens, n_seqs, y->nb[2], y->nb[3], 0)), cfg.n_embd, n_tokens);
        } else {
            if (i >= k_layers.size() || !k_layers[i] || !v_layers[i]) { return false; }
            const int64_t nh = cfg.n_head_per_layer[i], hkv = cfg.n_head_kv_per_layer[i];
            ggml_tensor * qkv = ggml_mul_mat(ctx, bw.wqkv, cur);
            const size_t es = ggml_element_size(qkv);
            ggml_tensor * q = ggml_cont(ctx, ggml_view_3d(ctx, qkv, hd_k, nh, n_tokens, hd_k * es, qkv->nb[1], 0));
            ggml_tensor * k = ggml_cont(ctx, ggml_view_3d(ctx, qkv, hd_k, hkv, n_tokens, hd_k * es, qkv->nb[1], static_cast<size_t>(hd_k * nh) * es));
            ggml_tensor * v = ggml_view_3d(ctx, qkv, hd_v, hkv, n_tokens, hd_v * es, qkv->nb[1], static_cast<size_t>(hd_k * (nh + hkv)) * es);
            const int64_t rope_ctx = arch.n_ctx_train > 0 ? arch.n_ctx_train : n_kv;
            q = ops::build_rope(ctx, ops::build_norm(ctx, q, bw.attn_q_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps), out.inp_pos, nullptr, cfg.rope_mode, cfg.rope_dim, rope_ctx, cfg.rope_freq_base, cfg.rope_freq_scale);
            k = ops::build_rope(ctx, ops::build_norm(ctx, k, bw.attn_k_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps), out.inp_pos, nullptr, cfg.rope_mode, cfg.rope_dim, rope_ctx, cfg.rope_freq_base, cfg.rope_freq_scale);
            ggml_tensor * kc = k_layers[i], * vc = v_layers[i];
            if (kc->ne[1] < n_kv || vc->ne[1] < n_kv || kc->ne[0] != hd_k * hkv || vc->ne[0] != hd_v * hkv) {
                return false;
            }
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_cont_2d(ctx, k, hd_k * hkv, n_tokens), out.inp_kv_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, ggml_cont_2d(ctx, v, hd_v * hkv, n_tokens), out.inp_kv_idxs));
            ggml_tensor * kr = ggml_view_4d(ctx, kc, hd_k, hkv, n_kv, 1, ggml_row_size(kc->type, hd_k), ggml_row_size(kc->type, hd_k * hkv), ggml_row_size(kc->type, hd_k * hkv * kc->ne[1]), 0);
            ggml_tensor * vr = ggml_view_4d(ctx, vc, hd_v, hkv, n_kv, 1, ggml_row_size(vc->type, hd_v), ggml_row_size(vc->type, hd_v * hkv), ggml_row_size(vc->type, hd_v * hkv * vc->ne[1]), 0);
            ggml_tensor * qp = ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd_k, nh, n_tokens, 1), 0, 2, 1, 3);
            ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, kr, 0, 2, 1, 3), qp);
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, out.inp_mask, 1.0f / std::sqrt(static_cast<float>(hd_v)), 0.0f);
            ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, vr, 0, 2, 1, 3))), kq);
            cur = ggml_mul_mat(ctx, bw.wo, ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd_v * nh, n_tokens));
        }
        cur = ops::build_norm(ctx, cur, bw.attn_post_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        res = ggml_add(ctx, cur, res);
        ggml_tensor * fn = ops::build_norm(ctx, res, bw.ffn_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        ggml_tensor * fo = ggml_mul_mat(ctx, bw.ffn_down, ggml_swiglu(ctx, ggml_mul_mat(ctx, bw.ffn_up, fn)));
        fo = ops::build_norm(ctx, fo, bw.ffn_post_norm, nullptr, NormKind::RmsNorm, cfg.norm_eps);
        inpL = ggml_add(ctx, fo, res);
        ops::set_indexed_name(inpL, "l_out", li);
    }
    out.pre_norm_final = inpL;
    ggml_tensor * out_n = ops::build_norm(ctx, inpL, model.output_norm(), nullptr, NormKind::RmsNorm, cfg.norm_eps);
    ggml_set_name(out_n, "result_norm");
    ggml_tensor * logits = ggml_mul_mat(ctx, model.output(), out_n);
    ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    out.logits = slice_logits_for_out_ids(ctx, gf, logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
    return true;
}

} // namespace

bool build_z10f_hybrid_graph(
        ggml_context *                     ctx,
        ggml_cgraph *                      gf,
        const NativeWeightModel &          model,
        RecurrentStateStore &              recr,
        const std::vector<ggml_tensor *> & k_layers,
        const std::vector<ggml_tensor *> & v_layers,
        int32_t                            n_tokens,
        int32_t                            n_seq_tokens,
        int32_t                            n_seqs,
        int32_t                            n_kv,
        const std::vector<int32_t> &       out_ids,
        Z10fHybridGraphInputs &            out) {
    out = Z10fHybridGraphInputs{};
    const auto * extra = model.hybrid_extra();
    if (!ctx || !gf || !extra || n_tokens <= 0 || n_seq_tokens <= 0 || n_seqs <= 0 ||
        n_seq_tokens * n_seqs != n_tokens) {
        return false;
    }
    const auto & base_layers = model.layers();
    if (base_layers.size() != extra->layers.size()) { return false; }

    if (is_z10f_rwkv_arch(model.arch().kind)) {
        rwkv::RwkvModelWeights mw{};
        mw.tok_embd      = model.tok_embd();
        mw.tok_norm      = model.tok_norm();
        mw.tok_norm_b    = model.tok_norm_b();
        mw.output_norm   = model.output_norm();
        mw.output_norm_b = model.output_norm_b();
        mw.output        = model.output();
        mw.layers.resize(base_layers.size());
        for (size_t i = 0; i < base_layers.size(); ++i) {
            const auto & bw = base_layers[i];
            const auto & ew = extra->layers[i];
            auto & lw = mw.layers[i];
            lw.attn_norm     = bw.attn_norm;
            lw.attn_norm_b   = bw.attn_norm_b;
            lw.ffn_norm      = bw.ffn_norm;
            lw.ffn_norm_b    = bw.ffn_norm_b;
            lw.tm_lerp_x     = ew.tm_lerp_x;
            lw.tm_lerp_fused = ew.tm_lerp_fused;
            lw.tm_lerp_w     = ew.tm_lerp_w;
            lw.tm_lerp_k     = ew.tm_lerp_k;
            lw.tm_lerp_v     = ew.tm_lerp_v;
            lw.tm_lerp_r     = ew.tm_lerp_r;
            lw.tm_lerp_g     = ew.tm_lerp_g;
            lw.tm_w0         = ew.tm_w0;
            lw.tm_w1         = ew.tm_w1;
            lw.tm_w2         = ew.tm_w2;
            lw.tm_a0         = ew.tm_a0;
            lw.tm_a1         = ew.tm_a1;
            lw.tm_a2         = ew.tm_a2;
            lw.tm_v0         = ew.tm_v0;
            lw.tm_v1         = ew.tm_v1;
            lw.tm_v2         = ew.tm_v2;
            lw.tm_g1         = ew.tm_g1;
            lw.tm_g2         = ew.tm_g2;
            lw.tm_k_k        = ew.tm_k_k;
            lw.tm_k_a        = ew.tm_k_a;
            lw.tm_r_k        = ew.tm_r_k;
            lw.tm_first      = ew.tm_first;
            lw.tm_decay      = ew.tm_decay;
            lw.tm_decay_w1   = ew.tm_decay_w1;
            lw.tm_decay_w2   = ew.tm_decay_w2;
            lw.tm_key        = ew.tm_key;
            lw.tm_value      = ew.tm_value;
            lw.tm_receptance = ew.tm_receptance;
            lw.tm_gate       = ew.tm_gate;
            lw.tm_ln         = ew.tm_ln;
            lw.tm_ln_b       = ew.tm_ln_b;
            lw.tm_output     = ew.tm_output;
            lw.cm_lerp_k     = ew.cm_lerp_k;
            lw.cm_lerp_r     = ew.cm_lerp_r;
            lw.cm_key        = ew.cm_key;
            lw.cm_value      = ew.cm_value;
            lw.cm_receptance = ew.cm_receptance;
            lw.ffn_gate      = bw.ffn_gate;
            lw.ffn_up        = bw.ffn_up;
            lw.ffn_down      = bw.ffn_down;
        }
        rwkv::RwkvGraphInputs rinp{};
        if (!rwkv::build_rwkv_model_graph(ctx, gf, extra->rwkv_cfg, mw, recr, n_seq_tokens, n_seqs, rinp)) {
            return false;
        }
        out.inp_tokens     = rinp.inp_tokens;
        out.inp_rs_read    = rinp.inp_rs_read;
        out.inp_rs_write   = rinp.inp_rs_write;
        out.layer0_inp     = rinp.layer0_inp;
        out.pre_norm_final = rinp.pre_norm_final;
        out.logits         = slice_logits_for_out_ids(ctx, gf, rinp.logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
        return true;
    }

    if (model.arch().kind == ArchKind::BitNet) {
        return build_bitnet_kv_graph(ctx, gf, model, *extra, k_layers, v_layers, n_tokens, n_kv, out_ids, out);
    }
    if (model.arch().kind == ArchKind::Plamo2) {
        return build_plamo2_graph(ctx, gf, model, *extra, recr, k_layers, v_layers, n_tokens, n_seq_tokens, n_seqs, n_kv, out_ids, out);
    }
    if (model.arch().kind == ArchKind::Inkling2 || model.arch().kind == ArchKind::Inkling2Loop) {
        if (!inkling::build_inkling_graph(ctx, gf, model, *extra, recr, k_layers, v_layers, n_tokens, n_seq_tokens, n_seqs, n_kv, out)) { return false; }
        out.logits = slice_logits_for_out_ids(ctx, gf, out.logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
        return true;
    }
    if (model.arch().kind == ArchKind::Lfm3) {
        if (!lfm3::build_lfm3_graph(ctx, gf, model, *extra, recr, k_layers, v_layers, n_tokens, n_seq_tokens, n_seqs, n_kv, out)) { return false; }
        out.logits = slice_logits_for_out_ids(ctx, gf, out.logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
        return true;
    }
    if (model.arch().kind == ArchKind::KimiLinear || model.arch().kind == ArchKind::KimiK3 || model.arch().kind == ArchKind::KimiK31) {
        if (!kimi::build_kimi_graph(ctx, gf, model, *extra, recr, k_layers, v_layers, n_tokens, n_seq_tokens, n_seqs, n_kv, out)) { return false; }
        out.logits = slice_logits_for_out_ids(ctx, gf, out.logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
        return true;
    }
    if (model.arch().kind == ArchKind::MiniMax01 || model.arch().kind == ArchKind::MiniMaxM1) {
        if (!lightning::build_lightning_graph(ctx, gf, model, *extra, recr, k_layers, v_layers, n_tokens, n_seq_tokens, n_seqs, n_kv, out)) { return false; }
        out.logits = slice_logits_for_out_ids(ctx, gf, out.logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
        return true;
    }

    ssm::SsmModelWeights mw{};
    mw.tok_embd    = model.tok_embd();
    mw.output_norm = model.output_norm();
    mw.output      = model.output();
    mw.layers.resize(base_layers.size());
    for (size_t i = 0; i < base_layers.size(); ++i) {
        const auto & bw = base_layers[i];
        const auto & ew = extra->layers[i];
        auto & lw = mw.layers[i];
        lw.attn_norm          = bw.attn_norm;
        lw.ffn_norm           = bw.ffn_norm;
        lw.ssm_in             = bw.ssm_in;
        lw.ssm_conv1d         = bw.ssm_conv1d;
        lw.ssm_conv1d_b       = ew.ssm_conv1d_b;
        lw.ssm_x              = ew.ssm_x;
        lw.ssm_dt             = ew.ssm_dt_proj;
        lw.ssm_dt_b           = bw.ssm_dt;
        lw.ssm_a              = bw.ssm_a;
        lw.ssm_d              = ew.ssm_d;
        lw.ssm_dt_norm        = ew.ssm_dt_norm;
        lw.ssm_b_norm         = ew.ssm_b_norm;
        lw.ssm_c_norm         = ew.ssm_c_norm;
        lw.ssm_norm           = bw.ssm_norm;
        lw.ssm_out            = bw.ssm_out;
        lw.shortconv_conv = ew.shortconv_conv;
        lw.shortconv_in   = ew.shortconv_in_proj;
        lw.shortconv_out  = ew.shortconv_out_proj;
        lw.ffn_latent_down    = ew.ffn_latent_down;
        lw.ffn_latent_up      = ew.ffn_latent_up;
        copy_base_to_layer_weights(bw, lw.attn_ffn);
    }
    ssm::HybridGraphInputs sinp{};
    if (!ssm::build_hybrid_model_graph(
            ctx, gf, extra->ssm_cfg, mw, recr, k_layers, v_layers,
            n_seq_tokens, n_seqs, n_kv, sinp)) {
        return false;
    }
    out.inp_tokens     = sinp.inp_tokens;
    out.inp_pos        = sinp.inp_pos;
    out.inp_kv_idxs    = sinp.inp_kv_idxs;
    out.inp_mask       = sinp.inp_mask;
    out.inp_rs_read    = sinp.inp_rs_read;
    out.inp_rs_write   = sinp.inp_rs_write;
    out.layer0_inp     = sinp.layer0_inp;
    out.pre_norm_final = sinp.pre_norm_final;
    out.logits         = slice_logits_for_out_ids(ctx, gf, sinp.logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
    return true;
}

void populate_z10f_dsub4_inputs(
        const Z10fDsub4GraphInputs & dsub4,
        int64_t                      n_head,
        int32_t                      n_tokens,
        int32_t                      n_seq_tokens,
        int32_t                      n_seqs,
        int32_t                      n_kv,
        const int32_t *              q_positions,
        const int32_t *              k_positions) {
    if (dsub4.inp_la_slopes && dsub4.inp_la_slopes->buffer && n_head > 0) {
        std::vector<float> slopes(static_cast<size_t>(n_head));
        std::vector<float> qd(static_cast<size_t>(n_head) * n_seq_tokens * n_seqs);
        std::vector<float> kd(static_cast<size_t>(n_head) * n_seq_tokens * n_seqs);
        std::vector<float> dd(static_cast<size_t>(n_seq_tokens) * n_seq_tokens * n_head * n_seqs);
        lightning::fill_lightning_decay_inputs(n_head, n_seq_tokens, n_seqs, q_positions,
                                               slopes.data(), qd.data(), kd.data(), dd.data());
        ggml_backend_tensor_set(dsub4.inp_la_slopes, slopes.data(), 0, slopes.size() * sizeof(float));
        if (dsub4.inp_la_q_decay && dsub4.inp_la_q_decay->buffer) {
            ggml_backend_tensor_set(dsub4.inp_la_q_decay, qd.data(), 0, qd.size() * sizeof(float));
        }
        if (dsub4.inp_la_k_decay && dsub4.inp_la_k_decay->buffer) {
            ggml_backend_tensor_set(dsub4.inp_la_k_decay, kd.data(), 0, kd.size() * sizeof(float));
        }
        if (dsub4.inp_la_diag_decay && dsub4.inp_la_diag_decay->buffer) {
            ggml_backend_tensor_set(dsub4.inp_la_diag_decay, dd.data(), 0, dd.size() * sizeof(float));
        }
    }
    if ((dsub4.inp_rel_idx_swa || dsub4.inp_rel_idx_full) && q_positions && k_positions && n_tokens > 0 && n_kv > 0) {
        std::vector<int32_t> buf(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_kv));
        if (dsub4.inp_rel_idx_swa && dsub4.inp_rel_idx_swa->buffer && dsub4.rel_extent_swa > 0) {
            relpos::fill_causal_rel_distances(q_positions, n_tokens, k_positions, n_kv, dsub4.rel_extent_swa, buf.data());
            ggml_backend_tensor_set(dsub4.inp_rel_idx_swa, buf.data(), 0, buf.size() * sizeof(int32_t));
        }
        if (dsub4.inp_rel_idx_full && dsub4.inp_rel_idx_full->buffer && dsub4.rel_extent_full > 0) {
            relpos::fill_causal_rel_distances(q_positions, n_tokens, k_positions, n_kv, dsub4.rel_extent_full, buf.data());
            ggml_backend_tensor_set(dsub4.inp_rel_idx_full, buf.data(), 0, buf.size() * sizeof(int32_t));
        }
    }
}

} // namespace zwaan::native
