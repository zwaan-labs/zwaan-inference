// Zwaan MiniMax-01 / MiniMax-M1 Lightning Attention Hybrid (Z10-Final D-SUB-4c).
// Matches llama.cpp-v240/src/models/minimax-01.cpp using pure libggml ops + host decay inputs
// (zero GGML patch; works on both CPU and CUDA with full RecurrentStateStore rollback/checkpoint).

#include "zwaan_arch_lightning.h"
#include "zwaan_arch_ops.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace zwaan::native::lightning {

namespace {

ArchValidationResult fail_la(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

MaterializeResult reg_req(const NativeGgufModel & gguf, const HybridRegisterFn & reg,
                          const std::string & name, bool on_gpu, ggml_tensor *& slot) {
    if (!gguf.find_tensor(name)) { return {false, "lightning missing required tensor '" + name + "'"}; }
    return reg(name, on_gpu, slot);
}

MaterializeResult reg_opt(const NativeGgufModel & gguf, const HybridRegisterFn & reg,
                          const std::string & name, bool on_gpu, ggml_tensor *& slot) {
    if (!gguf.find_tensor(name)) { return {true, {}}; }
    return reg(name, on_gpu, slot);
}

uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

ggml_tensor * build_la_moe(
        ggml_context *            ctx,
        ggml_cgraph *             gf,
        ggml_tensor *             cur,
        const Qwen2LayerWeights & bw,
        const MoeSpec &           moe,
        int32_t                   il) {
    const int64_t n_embd = cur->ne[0];
    const int64_t n_tok  = cur->ne[1];
    ggml_tensor * logits = ggml_mul_mat(ctx, bw.ffn_gate_inp, cur);
    ggml_tensor * probs  = ggml_soft_max(ctx, logits);
    ggml_tensor * topk   = ggml_argsort_top_k(ctx, probs, static_cast<int>(moe.n_expert_used));
    ggml_build_forward_expand(gf, topk);
    ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, moe.n_expert, n_tok), topk);
    if (moe.norm_weights) {
        ggml_tensor * w2 = ggml_reshape_2d(ctx, w, moe.n_expert_used, n_tok);
        ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
        w = ggml_reshape_3d(ctx, ggml_div(ctx, w2, ws), 1, moe.n_expert_used, n_tok);
    }
    if (moe.weights_scale != 1.0f && moe.weights_scale != 0.0f) {
        w = ggml_scale(ctx, w, moe.weights_scale);
    }
    ggml_tensor * cur3 = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tok);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, bw.ffn_up_exps, cur3, topk);
    ggml_tensor * act  = bw.ffn_gate_exps
        ? ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, bw.ffn_gate_exps, cur3, topk), up)
        : ggml_silu(ctx, up);
    ggml_tensor * y = ggml_mul(ctx, ggml_mul_mat_id(ctx, bw.ffn_down_exps, act, topk), w);
    ggml_tensor * out = ggml_cont(ctx, ggml_view_2d(ctx, y, n_embd, n_tok, y->nb[2], 0));
    for (int64_t k = 1; k < moe.n_expert_used; ++k) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, y, n_embd, n_tok, y->nb[2], static_cast<size_t>(k) * y->nb[1]));
    }
    ops::set_indexed_name(out, "la_moe_out", il);
    return out;
}

} // namespace

ArchValidationResult validate_lightning_arch(const NativeGgufModel & model, ModelArchDesc & d) {
    const auto & m = model.metadata();
    int64_t trunk_layers = 0;
    std::string lerr;
    if (!resolve_trunk_layers(m, trunk_layers, lerr)) { return fail_la(lerr); }
    if (m.embedding_length <= 0 || m.vocab_size <= 0 ||
        m.head_count <= 0 || m.key_length <= 0) {
        return fail_la(m.architecture + " requires positive embedding_length, vocab_size, head_count, key_length");
    }
    d.kind            = (m.architecture == "minimax-m1") ? ArchKind::MiniMaxM1 : ArchKind::MiniMax01;
    d.arch_name       = m.architecture;
    d.n_layers        = trunk_layers;
    d.n_embd          = m.embedding_length;
    d.n_ff            = m.feed_forward_length > 0 ? m.feed_forward_length : m.expert_ffn_length;
    d.n_vocab         = m.vocab_size;
    d.n_ctx_train     = m.context_length > 0 ? m.context_length : 0;
    d.n_head          = m.head_count;
    d.n_head_kv       = m.head_count_kv > 0 ? m.head_count_kv : m.head_count;
    d.head_dim_k      = m.key_length;
    d.head_dim_v      = m.value_length > 0 ? m.value_length : m.key_length;
    if (d.head_dim_k != d.head_dim_v) {
        return fail_la(m.architecture + " requires equal key_length and value_length");
    }
    d.norm_eps        = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-5f;
    d.norm_kind       = NormKind::RmsNorm;
    d.rope_mode       = RopeMode::Neox; // llama-model.cpp:3946
    d.rope_dim        = m.rope_dim_count > 0 ? m.rope_dim_count : d.head_dim_k;
    d.rope_freq_base  = m.rope_freq_base > 0.0f ? m.rope_freq_base : 10000.0f;
    d.rope_freq_scale = 1.0f;
    d.residual_scale  = static_cast<float>(model.kv_f64(m.architecture + ".residual_scale").value_or(1.0));
    d.tie_word_embeddings = !model.find_tensor("output.weight");

    if (m.expert_count > 0) {
        if (m.expert_used_count <= 0 || m.expert_used_count > m.expert_count) {
            return fail_la(m.architecture + " invalid expert_count/expert_used_count");
        }
        d.moe.enabled       = true;
        d.moe.n_expert      = m.expert_count;
        d.moe.n_expert_used = m.expert_used_count;
        d.moe.n_ff_exp      = m.expert_ffn_length > 0 ? m.expert_ffn_length : d.n_ff;
        d.moe.norm_weights  = true;
        d.moe.weights_scale = m.expert_weights_scale > 0.0f ? m.expert_weights_scale : 1.0f;
        d.moe.gating        = MoeGatingFunc::Softmax;
    }

    const int64_t interval = m.full_attention_interval > 0 ? m.full_attention_interval : 8;
    d.hybrid.enabled = true;
    d.hybrid.ssm_state_size = d.head_dim_k;
    d.hybrid.is_recurrent_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.n_head_kv_per_layer.assign(static_cast<size_t>(d.n_layers), d.n_head_kv);
    d.head_dim_k_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_k);
    d.head_dim_v_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_v);
    d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -1);

    auto & rs = d.recurrent;
    rs.kind = RecurrentStateKind::Other;
    uint64_t dig = 14695981039346656037ULL;
    const uint64_t ssm_elems = static_cast<uint64_t>(d.head_dim_k * d.head_dim_k * d.n_head);
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const bool is_recr = (i < m.recurrent_layers.size())
            ? (m.recurrent_layers[i] != 0)
            : (((il + 1) % interval) != 0);
        d.hybrid.is_recurrent_layer[i] = is_recr ? 1u : 0u;
        if (is_recr) {
            d.kv_source_layer[i] = -2;
            d.n_head_kv_per_layer[i] = 0;
            rs.recurrent_layers += 1;
            rs.ssm_bytes_seq += ssm_elems * sizeof(float);
        }
        dig = fnv1a_u64(dig, static_cast<uint64_t>(is_recr ? 1 : 2));
    }
    rs.state_bytes_seq = rs.ssm_bytes_seq;
    rs.layer_map_digest = dig;
    return {true, {}};
}

MaterializeResult register_lightning_weights(
        const NativeGgufModel &          gguf,
        const ModelArchDesc &            arch,
        int64_t                          gpu_layers,
        bool                             offload_output,
        bool                             offload_tok,
        const HybridRegisterFn &         reg,
        ggml_tensor *&                   tok_embd,
        ggml_tensor *&                   output_norm,
        ggml_tensor *&                   output,
        std::vector<Qwen2LayerWeights> & base_layers,
        Z10fHybridExtraWeights &         extra,
        bool &                           tied_output_out) {
    tied_output_out = false;
    if (auto r = reg_req(gguf, reg, "token_embd.weight", offload_tok, tok_embd); !r) { return r; }
    if (auto r = reg_req(gguf, reg, "output_norm.weight", offload_output, output_norm); !r) { return r; }
    if (arch.tie_word_embeddings || !gguf.find_tensor("output.weight")) {
        output = tok_embd;
        tied_output_out = true;
    } else if (auto r = reg_req(gguf, reg, "output.weight", offload_output, output); !r) {
        return r;
    }
    base_layers.resize(static_cast<size_t>(arch.n_layers));
    extra.layers.resize(static_cast<size_t>(arch.n_layers));
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const bool lgpu = (il < gpu_layers);
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bw = base_layers[i];
        auto & ew = extra.layers[i];
        if (auto r = reg_req(gguf, reg, p + "attn_norm.weight", lgpu, bw.attn_norm); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_output.weight", lgpu, bw.wo); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
        if (arch.hybrid.is_recurrent_layer[i]) {
            if (auto r = reg_req(gguf, reg, p + "attn_norm_2.weight", lgpu, ew.attn_norm_2); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_qkv.weight", lgpu, bw.wqkv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_gate.weight", lgpu, ew.attn_gate); !r) { return r; }
        } else {
            if (auto r = reg_req(gguf, reg, p + "attn_q.weight", lgpu, bw.wq); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k.weight", lgpu, bw.wk); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_v.weight", lgpu, bw.wv); !r) { return r; }
        }
        if (arch.moe.enabled) {
            if (auto r = reg_req(gguf, reg, p + "ffn_gate_inp.weight", lgpu, bw.ffn_gate_inp); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_gate_exps.weight", lgpu, bw.ffn_gate_exps); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up_exps.weight", lgpu, bw.ffn_up_exps); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down_exps.weight", lgpu, bw.ffn_down_exps); !r) { return r; }
        } else {
            if (auto r = reg_req(gguf, reg, p + "ffn_gate.weight", lgpu, bw.ffn_gate); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up.weight", lgpu, bw.ffn_up); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down.weight", lgpu, bw.ffn_down); !r) { return r; }
        }
    }
    return {true, {}};
}

void fill_lightning_decay_inputs(
        int64_t         n_head,
        int32_t         n_seq_tokens,
        int32_t         n_seqs,
        const int32_t * positions,
        float *         out_slopes,
        float *         out_q_decay,
        float *         out_k_decay,
        float *         out_diag_decay) {
    if (n_head <= 0 || n_seq_tokens <= 0 || n_seqs <= 0 || !out_slopes) { return; }
    // Exact slope schedule from minimax-01.cpp:98-103.
    const float start = std::pow(2.0f, -std::pow(2.0f, -(std::log2(static_cast<float>(n_head)) - 3.0f)));
    for (int64_t h = 0; h < n_head; ++h) {
        out_slopes[h] = start * std::pow(start, static_cast<float>(h));
    }
    for (int32_t s = 0; s < n_seqs; ++s) {
        int32_t p0 = std::numeric_limits<int32_t>::max();
        for (int32_t i = 0; i < n_seq_tokens; ++i) {
            const int32_t pos = positions ? positions[s * n_seq_tokens + i] : i;
            if (pos < p0) { p0 = pos; }
        }
        if (out_q_decay) {
            for (int32_t i = 0; i < n_seq_tokens; ++i) {
                const int32_t pos_rel = (positions ? positions[s * n_seq_tokens + i] : i) - p0;
                for (int64_t h = 0; h < n_head; ++h) {
                    out_q_decay[static_cast<size_t>(s) * n_head * n_seq_tokens + i * n_head + h] =
                        -out_slopes[h] * static_cast<float>(pos_rel + 1);
                }
            }
        }
        if (out_k_decay) {
            for (int32_t i = 0; i < n_seq_tokens; ++i) {
                const int32_t pos_rel = (positions ? positions[s * n_seq_tokens + i] : i) - p0;
                for (int64_t h = 0; h < n_head; ++h) {
                    out_k_decay[static_cast<size_t>(s) * n_head * n_seq_tokens + i * n_head + h] =
                        -out_slopes[h] * static_cast<float>(n_seq_tokens - pos_rel - 1);
                }
            }
        }
        if (out_diag_decay) {
            for (int64_t h = 0; h < n_head; ++h) {
                for (int32_t j = 0; j < n_seq_tokens; ++j) {
                    const int32_t pj = (positions ? positions[s * n_seq_tokens + j] : j) - p0;
                    for (int32_t i = 0; i < n_seq_tokens; ++i) {
                        const int32_t pi = (positions ? positions[s * n_seq_tokens + i] : i) - p0;
                        const int32_t d = pj - pi;
                        const size_t idx = (static_cast<size_t>(s) * n_head + static_cast<size_t>(h)) *
                                           static_cast<size_t>(n_seq_tokens) * static_cast<size_t>(n_seq_tokens) +
                                           static_cast<size_t>(j) * static_cast<size_t>(n_seq_tokens) + static_cast<size_t>(i);
                        out_diag_decay[idx] = (d >= 0) ? (-out_slopes[h] * static_cast<float>(d)) : -INFINITY;
                    }
                }
            }
        }
    }
}

bool build_lightning_graph(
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
        Z10fHybridGraphInputs &            out) {
    const auto & arch = model.arch();
    const int64_t nh = arch.n_head;
    const int64_t hd = arch.head_dim_k;
    if (nh <= 0 || hd <= 0 || n_kv <= 0) { return false; }
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    out.inp_tokens   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_pos      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_kv_idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    out.inp_mask     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
    out.inp_rs_read  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
    out.inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_seqs);
    out.dsub4.inp_la_slopes     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh);
    out.dsub4.inp_la_q_decay    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, nh, n_seq_tokens, n_seqs);
    out.dsub4.inp_la_k_decay    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, nh, n_seq_tokens, n_seqs);
    out.dsub4.inp_la_diag_decay = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_seq_tokens, n_seq_tokens, nh, n_seqs);
    ggml_set_name(out.inp_tokens, "inp_tokens");     ggml_set_input(out.inp_tokens);
    ggml_set_name(out.inp_pos, "inp_pos");           ggml_set_input(out.inp_pos);
    ggml_set_name(out.inp_kv_idxs, "inp_kv_idxs");   ggml_set_input(out.inp_kv_idxs);
    ggml_set_name(out.inp_mask, "KQ_mask");          ggml_set_input(out.inp_mask);
    ggml_set_name(out.inp_rs_read, "inp_rs_read");   ggml_set_input(out.inp_rs_read);
    ggml_set_name(out.inp_rs_write, "inp_rs_write"); ggml_set_input(out.inp_rs_write);
    ggml_set_name(out.dsub4.inp_la_slopes, "la_slopes");         ggml_set_input(out.dsub4.inp_la_slopes);
    ggml_set_name(out.dsub4.inp_la_q_decay, "la_q_decay");       ggml_set_input(out.dsub4.inp_la_q_decay);
    ggml_set_name(out.dsub4.inp_la_k_decay, "la_k_decay");       ggml_set_input(out.dsub4.inp_la_k_decay);
    ggml_set_name(out.dsub4.inp_la_diag_decay, "la_diag_decay"); ggml_set_input(out.dsub4.inp_la_diag_decay);

    ggml_tensor * inpL = ggml_get_rows(ctx, model.tok_embd(), out.inp_tokens);
    ggml_set_name(inpL, "inp_embd");
    out.layer0_inp = inpL;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const auto & bw = model.layers()[i];
        const auto & ew = extra.layers[i];
        ggml_tensor * cur = ops::build_norm(ctx, inpL, bw.attn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * res = cur;

        if (arch.hybrid.is_recurrent_layer[i]) {
            ggml_tensor * ss = recr.ssm_layer(static_cast<int32_t>(il));
            if (!ss) { return false; }
            const float slope_scale = (arch.n_layers > 1)
                ? (1.0f - static_cast<float>(il) / static_cast<float>(arch.n_layers - 1) + 1e-5f)
                : 1.0f;
            ggml_tensor * slope_rate = ggml_scale(ctx, out.dsub4.inp_la_slopes, slope_scale);
            ggml_tensor * cur4 = ggml_reshape_4d(ctx, cur, cur->ne[0], n_seq_tokens, 1, n_seqs);
            ggml_tensor * qkv3 = ggml_reshape_4d(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, bw.wqkv, cur4)), hd * 3, nh, n_seq_tokens, n_seqs);
            const size_t es = ggml_element_size(qkv3);
            ggml_tensor * Q = ggml_view_4d(ctx, qkv3, hd, nh, n_seq_tokens, n_seqs, qkv3->nb[1], qkv3->nb[2], qkv3->nb[3], 0);
            ggml_tensor * K = ggml_view_4d(ctx, qkv3, hd, nh, n_seq_tokens, n_seqs, qkv3->nb[1], qkv3->nb[2], qkv3->nb[3], static_cast<size_t>(hd) * es);
            ggml_tensor * V = ggml_view_4d(ctx, qkv3, hd, nh, n_seq_tokens, n_seqs, qkv3->nb[1], qkv3->nb[2], qkv3->nb[3], static_cast<size_t>(2 * hd) * es);
            ggml_tensor * kv_old = ggml_reshape_4d(ctx, ggml_get_rows(ctx, ss, out.inp_rs_read), hd, hd, nh, n_seqs);

            ggml_tensor * q_decay = ggml_exp(ctx, ggml_scale(ctx, out.dsub4.inp_la_q_decay, slope_scale));
            ggml_tensor * k_decay = ggml_exp(ctx, ggml_scale(ctx, out.dsub4.inp_la_k_decay, slope_scale));
            ggml_tensor * d_decay = ggml_exp(ctx, ggml_scale(ctx, out.dsub4.inp_la_diag_decay, slope_scale));

            ggml_tensor * q_s_t = ggml_permute(ctx, ggml_mul(ctx, Q, q_decay), 0, 2, 1, 3);
            ggml_tensor * qkv_nd = ggml_mul_mat(ctx, kv_old, q_s_t);
            ggml_tensor * qk = ggml_mul(ctx, ggml_mul_mat(ctx, ggml_permute(ctx, K, 0, 2, 1, 3), ggml_permute(ctx, Q, 0, 2, 1, 3)), d_decay);
            ggml_tensor * v_t = ggml_cont(ctx, ggml_permute(ctx, V, 1, 2, 0, 3));
            ggml_tensor * qkv = ggml_add(ctx, qkv_nd, ggml_mul_mat(ctx, v_t, qk));

            ggml_tensor * bdec = ggml_reshape_3d(ctx, ggml_exp(ctx, ggml_scale(ctx, slope_rate, -static_cast<float>(n_seq_tokens))), 1, 1, nh);
            ggml_tensor * k_dec_t = ggml_cont(ctx, ggml_permute(ctx, ggml_mul(ctx, K, k_decay), 1, 2, 0, 3));
            ggml_tensor * kv_new = ggml_add(ctx, ggml_mul(ctx, kv_old, bdec), ggml_mul_mat(ctx, k_dec_t, v_t));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, ss, ggml_cont_2d(ctx, kv_new, hd * hd * nh, n_seqs), out.inp_rs_write));

            ggml_tensor * qkv_p = ggml_cont(ctx, ggml_permute(ctx, qkv, 0, 2, 1, 3));
            ggml_tensor * qkv_n = ops::build_norm(ctx, ggml_reshape_4d(ctx, qkv_p, qkv_p->ne[0] * qkv_p->ne[1], qkv_p->ne[2], 1, qkv_p->ne[3]),
                                                  ew.attn_norm_2, nullptr, NormKind::RmsNorm, arch.norm_eps);
            ggml_tensor * g = ggml_sigmoid(ctx, ggml_mul_mat(ctx, ew.attn_gate, cur4));
            cur = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, bw.wo, ggml_mul(ctx, g, qkv_n)), arch.n_embd, n_tokens);
        } else {
            if (i >= k_layers.size() || !k_layers[i] || !v_layers[i]) { return false; }
            const int64_t hkv = arch.n_head_kv_per_layer[i];
            ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wq, cur), hd, nh, n_tokens);
            ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wk, cur), hd, hkv, n_tokens);
            ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wv, cur), hd, hkv, n_tokens);
            const int64_t rctx = arch.n_ctx_train > 0 ? arch.n_ctx_train : n_kv;
            q = ops::build_rope(ctx, q, out.inp_pos, nullptr, arch.rope_mode, arch.rope_dim, rctx, arch.rope_freq_base, 1.0f);
            k = ops::build_rope(ctx, k, out.inp_pos, nullptr, arch.rope_mode, arch.rope_dim, rctx, arch.rope_freq_base, 1.0f);
            ggml_tensor * kc = k_layers[i], * vc = v_layers[i];
            if (kc->ne[1] < n_kv || vc->ne[1] < n_kv || kc->ne[0] != hd * hkv || vc->ne[0] != hd * hkv) { return false; }
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_cont_2d(ctx, k, hd * hkv, n_tokens), out.inp_kv_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, ggml_cont_2d(ctx, v, hd * hkv, n_tokens), out.inp_kv_idxs));
            ggml_tensor * kr = ggml_view_4d(ctx, kc, hd, hkv, n_kv, 1, ggml_row_size(kc->type, hd), ggml_row_size(kc->type, hd * hkv), ggml_row_size(kc->type, hd * hkv * kc->ne[1]), 0);
            ggml_tensor * vr = ggml_view_4d(ctx, vc, hd, hkv, n_kv, 1, ggml_row_size(vc->type, hd), ggml_row_size(vc->type, hd * hkv), ggml_row_size(vc->type, hd * hkv * vc->ne[1]), 0);
            ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, kr, 0, 2, 1, 3), ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd, nh, n_tokens, 1), 0, 2, 1, 3));
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, out.inp_mask, kq_scale, 0.0f);
            ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, vr, 0, 2, 1, 3))), kq);
            cur = ggml_mul_mat(ctx, bw.wo, ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd * nh, n_tokens));
        }
        res = ggml_scale(ctx, res, arch.residual_scale);
        ggml_tensor * ffn_inp = ggml_add(ctx, cur, res);
        ggml_tensor * fn = ops::build_norm(ctx, ffn_inp, bw.ffn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * ffn_res = ggml_scale(ctx, fn, arch.residual_scale);
        ggml_tensor * fo = arch.moe.enabled
            ? build_la_moe(ctx, gf, fn, bw, arch.moe, static_cast<int32_t>(il))
            : ops::build_dense_ffn(ctx, fn, bw.ffn_gate, nullptr, bw.ffn_up, nullptr, bw.ffn_down, nullptr, FfnActivation::SwiGlu, static_cast<int32_t>(il));
        inpL = ggml_add(ctx, fo, ffn_res);
        ops::set_indexed_name(inpL, "l_out", static_cast<int32_t>(il));
    }
    out.pre_norm_final = inpL;
    ggml_tensor * out_n = ops::build_norm(ctx, inpL, model.output_norm(), nullptr, NormKind::RmsNorm, arch.norm_eps);
    ggml_set_name(out_n, "result_norm");
    ggml_tensor * logits = ggml_mul_mat(ctx, model.output(), out_n);
    ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    out.logits = logits;
    return true;
}

} // namespace zwaan::native::lightning
