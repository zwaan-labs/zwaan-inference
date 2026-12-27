// Zwaan Z10-Final Hybrid/SSM/RWKV Compute Graph Dispatch Adapter.
// Maps NativeWeightModel + sidecar Z10fHybridExtraWeights into zwaan_ssm_ops /
// zwaan_rwkv_ops graph builders without duplicating Qwen2Runner.

#include "zwaan_hybrid_dispatch.h"
#include "zwaan_weight_loader.h"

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
        }
        rwkv::RwkvGraphInputs rinp{};
        if (!rwkv::build_rwkv_model_graph(ctx, gf, extra->rwkv_cfg, mw, recr, n_seq_tokens, n_seqs, rinp)) {
            return false;
        }
        out.inp_tokens   = rinp.inp_tokens;
        out.inp_rs_read  = rinp.inp_rs_read;
        out.inp_rs_write = rinp.inp_rs_write;
        out.logits       = slice_logits_for_out_ids(ctx, gf, rinp.logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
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
    out.inp_tokens   = sinp.inp_tokens;
    out.inp_pos      = sinp.inp_pos;
    out.inp_kv_idxs  = sinp.inp_kv_idxs;
    out.inp_mask     = sinp.inp_mask;
    out.inp_rs_read  = sinp.inp_rs_read;
    out.inp_rs_write = sinp.inp_rs_write;
    out.logits       = slice_logits_for_out_ids(ctx, gf, sinp.logits, n_tokens, out_ids, out.inp_out_id, out.n_outputs);
    return true;
}

} // namespace zwaan::native
