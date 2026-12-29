// Zwaan Kimi-Linear, Kimi-K3 & Kimi-K3.1 Architecture (Z10-Final D-SUB-4a / #51 / #53).
// Matches llama.cpp-v240/src/models/{kimi-linear,kimi-k3,kimi-k31}.cpp.
// Zero llama.cpp dependencies (pure libggml + RecurrentStateStore + asymmetric MLA KvCache).

#include "zwaan_arch_kimi.h"
#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native::kimi {

namespace {

ArchValidationResult fail_kimi(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

MaterializeResult reg_req(const NativeGgufModel & gguf, const HybridRegisterFn & reg,
                          const std::string & name, bool on_gpu, ggml_tensor *& slot) {
    if (!gguf.find_tensor(name)) { return {false, "kimi missing required tensor '" + name + "'"}; }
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

ggml_tensor * situ_act(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up, float beta, float lin_beta) {
    ggml_tensor * a = ggml_mul(ctx, ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate, 1.0f / beta)), beta), ggml_sigmoid(ctx, gate));
    if (lin_beta > 0.0f) {
        up = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / lin_beta)), lin_beta);
    }
    return ggml_mul(ctx, a, up);
}

ggml_tensor * res_mix(ggml_context * ctx, ggml_tensor * stack, ggml_tensor * cur, ggml_tensor * score_w, int64_t n_tokens, float eps) {
    if (!stack || !score_w) { return cur; }
    const int64_t n_ckpt = stack->ne[1];
    ggml_tensor * sc_src = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, stack, eps), score_w)), n_ckpt, n_tokens);
    ggml_tensor * sc_cur = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), score_w)); // [1, n_tokens]
    ggml_tensor * probs  = ggml_soft_max(ctx, ggml_concat(ctx, sc_src, sc_cur, 0));
    ggml_tensor * p_src  = ggml_cont(ctx, ggml_view_2d(ctx, probs, n_ckpt, n_tokens, probs->nb[1], 0));
    ggml_tensor * p_cur  = ggml_cont(ctx, ggml_view_2d(ctx, probs, 1, n_tokens, probs->nb[1], static_cast<size_t>(n_ckpt) * probs->nb[0]));
    return ggml_add(ctx, ggml_dsv4_hc_pre(ctx, stack, p_src), ggml_mul(ctx, cur, p_cur));
}

ggml_tensor * kda_conv1d(
        ggml_context * ctx,
        ggml_tensor *  conv_rows,
        int64_t        qkv_slot,
        ggml_tensor *  x_proj,
        ggml_tensor *  conv_w,
        int64_t        d_conv,
        int64_t        head_dim,
        int64_t        n_head,
        int32_t        n_seq_tokens,
        int32_t        n_seqs,
        ggml_tensor *& out_tail) {
    const int64_t d_inner = head_dim * n_head;
    const int64_t c_cols  = d_conv - 1;
    const int64_t c_elems = c_cols * d_inner;
    const size_t  es      = ggml_element_size(conv_rows);
    ggml_tensor * st = ggml_view_3d(ctx, conv_rows, c_cols, d_inner, n_seqs,
                                    static_cast<size_t>(c_cols) * es, conv_rows->nb[1],
                                    static_cast<size_t>(qkv_slot * c_elems) * es);
    ggml_tensor * cx = ggml_concat(ctx, st, ggml_transpose(ctx, ggml_reshape_3d(ctx, x_proj, d_inner, n_seq_tokens, n_seqs)), 0);
    out_tail = ggml_cont_2d(ctx, ggml_view_3d(ctx, cx, c_cols, d_inner, n_seqs, cx->nb[1], cx->nb[2], static_cast<size_t>(n_seq_tokens) * cx->nb[0]), c_elems, n_seqs);
    ggml_tensor * co = ggml_silu(ctx, ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cx, ggml_reshape_2d(ctx, conv_w, d_conv, d_inner)), d_inner, static_cast<int64_t>(n_seq_tokens) * n_seqs));
    return ggml_reshape_4d(ctx, co, head_dim, n_head, n_seq_tokens, n_seqs);
}

ggml_tensor * build_kimi_moe(
        ggml_context *            ctx,
        ggml_cgraph *             gf,
        ggml_tensor *             cur,
        const Qwen2LayerWeights & bw,
        const Z10fHybridExtraLayerWeights & ew,
        const MoeSpec &           moe,
        bool                      use_situ,
        float                     situ_beta,
        float                     situ_lin_beta,
        float                     eps) {
    const int64_t n_embd = cur->ne[0], n_tok = cur->ne[1];
    ggml_tensor * routed_in = ew.ffn_latent_down ? ggml_mul_mat(ctx, ew.ffn_latent_down, cur) : cur;
    ggml_tensor * logits = ggml_mul_mat(ctx, bw.ffn_gate_inp, cur);
    ggml_tensor * probs  = (moe.gating == MoeGatingFunc::Sigmoid) ? ggml_sigmoid(ctx, logits) : ggml_soft_max(ctx, logits);
    ggml_tensor * sel_p  = bw.ffn_exp_probs_b ? ggml_add(ctx, probs, bw.ffn_exp_probs_b) : probs;
    ggml_tensor * topk   = ggml_argsort_top_k(ctx, sel_p, static_cast<int>(moe.n_expert_used));
    ggml_build_forward_expand(gf, topk);
    ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, moe.n_expert, n_tok), topk);
    if (moe.norm_weights) {
        ggml_tensor * w2 = ggml_reshape_2d(ctx, w, moe.n_expert_used, n_tok);
        ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
        w = ggml_reshape_3d(ctx, ggml_div(ctx, w2, ws), 1, moe.n_expert_used, n_tok);
    }
    if (moe.weights_scale != 1.0f && moe.weights_scale != 0.0f) { w = ggml_scale(ctx, w, moe.weights_scale); }

    ggml_tensor * in3 = ggml_reshape_3d(ctx, routed_in, routed_in->ne[0], 1, n_tok);
    ggml_tensor * g = ggml_mul_mat_id(ctx, bw.ffn_gate_exps, in3, topk);
    ggml_tensor * u = ggml_mul_mat_id(ctx, bw.ffn_up_exps, in3, topk);
    ggml_tensor * h = use_situ ? situ_act(ctx, g, u, situ_beta, situ_lin_beta) : ggml_swiglu_split(ctx, g, u);
    ggml_tensor * y = ggml_mul(ctx, ggml_mul_mat_id(ctx, bw.ffn_down_exps, h, topk), w);
    ggml_tensor * out = ggml_cont(ctx, ggml_view_2d(ctx, y, y->ne[0], n_tok, y->nb[2], 0));
    for (int64_t k = 1; k < moe.n_expert_used; ++k) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, y, y->ne[0], n_tok, y->nb[2], static_cast<size_t>(k) * y->nb[1]));
    }
    if (ew.ffn_routed_norm) { out = ops::build_norm(ctx, out, ew.ffn_routed_norm, nullptr, NormKind::RmsNorm, eps); }
    if (ew.ffn_latent_up)   { out = ggml_mul_mat(ctx, ew.ffn_latent_up, out); }
    if (bw.ffn_gate_shexp && bw.ffn_up_shexp && bw.ffn_down_shexp) {
        ggml_tensor * sg = ggml_mul_mat(ctx, bw.ffn_gate_shexp, cur);
        ggml_tensor * su = ggml_mul_mat(ctx, bw.ffn_up_shexp, cur);
        ggml_tensor * sh = use_situ ? situ_act(ctx, sg, su, situ_beta, situ_lin_beta) : ggml_swiglu_split(ctx, sg, su);
        out = ggml_add(ctx, out, ggml_mul_mat(ctx, bw.ffn_down_shexp, sh));
    }
    (void)n_embd;
    return out;
}

} // namespace

ArchValidationResult validate_kimi_arch(const NativeGgufModel & model, ModelArchDesc & d) {
    const auto & m = model.metadata();
    const std::string & p = m.architecture;
    const bool is_k3  = (p == "kimi-k3" || p == "kimi-k31");
    const bool is_k31 = (p == "kimi-k31");
    const int64_t d_conv = m.ssm_conv_kernel;
    const int64_t kda_hd = model.kv_i64(p + ".kda.head_dim").value_or(0);
    const int64_t kv_lr  = m.kv_lora_rank;
    const int64_t k_mla  = model.kv_i64(p + ".attention.key_length_mla").value_or(0);
    const int64_t v_mla  = model.kv_i64(p + ".attention.value_length_mla").value_or(0);
    const int64_t r_dim  = m.rope_dim_count > 0 ? m.rope_dim_count : (k_mla > kv_lr ? (k_mla - kv_lr) : 0);
    int64_t trunk_layers = 0;
    std::string lerr;
    if (!resolve_trunk_layers(m, trunk_layers, lerr)) { return fail_kimi(lerr); }
    if (m.embedding_length <= 0 || m.vocab_size <= 0 || m.head_count <= 0 ||
        d_conv < 2 || kda_hd <= 0 || kv_lr <= 0 || k_mla <= 0 || v_mla <= 0 || r_dim <= 0 || r_dim >= k_mla) {
        return fail_kimi(p + ": invalid KDA/MLA metadata dimensions");
    }
    d.kind = is_k31 ? ArchKind::KimiK31 : (is_k3 ? ArchKind::KimiK3 : ArchKind::KimiLinear);
    d.arch_name = p;
    d.n_layers = trunk_layers;
    d.n_embd = m.embedding_length;
    d.n_ff = m.feed_forward_length > 0 ? m.feed_forward_length : m.expert_ffn_length;
    d.n_vocab = m.vocab_size;
    d.n_ctx_train = m.context_length > 0 ? m.context_length : 0;
    d.n_head = m.head_count;
    d.n_head_kv = 1; // absorbed MLA latent KV cache
    d.head_dim_k = kv_lr + r_dim;
    d.head_dim_v = kv_lr;
    d.norm_eps = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-5f;
    d.norm_kind = NormKind::RmsNorm;
    d.rope_mode = RopeMode::None;
    d.mla.present = true;
    d.mla.kv_lora_rank = kv_lr;
    d.mla.q_lora_rank = m.q_lora_rank;
    d.mla.qk_rope_head_dim = r_dim;
    d.mla.qk_nope_head_dim = k_mla - r_dim;
    d.mla.key_length_mla = k_mla;
    d.mla.value_length_mla = v_mla;
    d.tie_word_embeddings = !model.find_tensor("output.weight");
    if (m.expert_count > 0) {
        if (m.expert_used_count <= 0 || m.expert_used_count > m.expert_count) {
            return fail_kimi(p + ": invalid expert_count/expert_used_count");
        }
        d.moe.enabled = true;
        d.moe.n_expert = m.expert_count;
        d.moe.n_expert_used = m.expert_used_count;
        d.moe.n_ff_exp = m.expert_ffn_length > 0 ? m.expert_ffn_length : d.n_ff;
        d.moe.n_ff_shexp = m.expert_shared_ffn_length;
        d.moe.norm_weights = m.has_expert_weights_norm ? m.expert_weights_norm : true;
        d.moe.weights_scale = m.expert_weights_scale > 0.0f ? m.expert_weights_scale : 1.0f;
        d.moe.gating = (m.expert_gating_func == 2) ? MoeGatingFunc::Sigmoid : MoeGatingFunc::Softmax;
    }
    if (is_k31) {
        d.indexer.enabled    = (m.indexer_top_k > 0);
        d.indexer.n_head     = m.indexer_head_count;
        d.indexer.head_size  = m.indexer_key_length;
        d.indexer.top_k      = m.indexer_top_k;
        if (m.indexer_top_k > 0 && (m.indexer_head_count <= 0 || m.indexer_key_length <= 0 || m.q_lora_rank <= 0)) {
            return fail_kimi("kimi-k31 DSA indexer requires indexer.{head_count,key_length,top_k} and q_lora_rank");
        }
    }

    d.hybrid.enabled = true;
    d.hybrid.ssm_conv_kernel = d_conv;
    d.hybrid.ssm_state_size  = kda_hd;
    d.hybrid.is_recurrent_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.n_head_kv_per_layer.assign(static_cast<size_t>(d.n_layers), 1);
    d.head_dim_k_per_layer.assign(static_cast<size_t>(d.n_layers), kv_lr + r_dim);
    d.head_dim_v_per_layer.assign(static_cast<size_t>(d.n_layers), kv_lr);
    d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -1);

    auto & rs = d.recurrent;
    rs.kind = RecurrentStateKind::DeltaNet;
    rs.conv_kernel = static_cast<uint64_t>(d_conv);
    rs.state_size  = static_cast<uint64_t>(kda_hd);
    std::vector<uint8_t> idx_full(static_cast<size_t>(d.n_layers), 1u);
    if (is_k31) {
        if (auto arr = model.kv_i64_array(p + ".attention.indexer.types")) {
            for (size_t i = 0; i < arr->size() && i < idx_full.size(); ++i) {
                idx_full[i] = ((*arr)[i] != 0) ? 1u : 0u;
            }
        }
    }
    const uint64_t d_in = static_cast<uint64_t>(kda_hd * d.n_head);
    uint64_t dig = 14695981039346656037ULL;
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const int64_t hkv = (i < m.head_count_kv_per_layer.size()) ? m.head_count_kv_per_layer[i] : m.head_count_kv;
        const bool is_kda = (hkv == 0);
        d.hybrid.is_recurrent_layer[i] = is_kda ? 1u : 0u;
        if (is_kda) {
            d.kv_source_layer[i] = -2;
            d.n_head_kv_per_layer[i] = 0;
            rs.recurrent_layers += 1;
            rs.conv_bytes_seq += static_cast<uint64_t>(3 * (d_conv - 1)) * d_in * sizeof(float);
            rs.ssm_bytes_seq  += static_cast<uint64_t>(kda_hd * kda_hd * d.n_head) * sizeof(float);
        } else if (is_k31 && m.indexer_top_k > 0 && idx_full[i]) {
            // Pack indexer keys into the MLA V cache slab so PagedKV COW/fork/migration stay exact.
            d.head_dim_v_per_layer[i] = kv_lr + m.indexer_key_length;
        }
        dig = fnv1a_u64(dig, static_cast<uint64_t>(is_kda ? 1 : 2));
    }
    rs.state_bytes_seq = rs.conv_bytes_seq + rs.ssm_bytes_seq;
    rs.layer_map_digest = dig;
    return {true, {}};
}

MaterializeResult register_kimi_weights(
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
    const auto & m = gguf.metadata();
    const std::string & pk = m.architecture;
    auto & kc = extra.kimi_cfg;
    kc.is_k3  = (arch.kind == ArchKind::KimiK3 || arch.kind == ArchKind::KimiK31);
    kc.is_k31 = (arch.kind == ArchKind::KimiK31);
    kc.kda_head_dim = gguf.kv_i64(pk + ".kda.head_dim").value_or(0);
    kc.d_conv = m.ssm_conv_kernel;
    kc.kv_lora_rank = m.kv_lora_rank;
    kc.q_lora_rank = m.q_lora_rank;
    kc.k_mla = arch.mla.key_length_mla;
    kc.v_mla = arch.mla.value_length_mla;
    kc.rope_dim = arch.mla.qk_rope_head_dim;
    kc.nope_dim = arch.mla.qk_nope_head_dim;
    kc.leading_dense = m.leading_dense_block_count;
    kc.attn_res_block = gguf.kv_i64(pk + ".attn_res_block_size").value_or(0);
    kc.kda_gate_lb = static_cast<float>(gguf.kv_f64(pk + ".kda.gate_lower_bound").value_or(-INFINITY));
    kc.situ_beta = static_cast<float>(gguf.kv_f64(pk + ".activation.situ_beta").value_or(1.0));
    kc.situ_linear_beta = static_cast<float>(gguf.kv_f64(pk + ".activation.situ_linear_beta").value_or(0.0));
    kc.idx_n_head = m.indexer_head_count;
    kc.idx_head_dim = m.indexer_key_length;
    kc.idx_top_k = m.indexer_top_k;
    kc.idx_norm_eps = m.layer_norm_eps > 0.0f ? m.layer_norm_eps : 1e-5f;
    kc.is_idx_full.assign(static_cast<size_t>(arch.n_layers), 1u);
    if (auto arr = gguf.kv_i64_array(pk + ".attention.indexer.types")) {
        for (size_t i = 0; i < arr->size() && i < kc.is_idx_full.size(); ++i) {
            kc.is_idx_full[i] = ((*arr)[i] != 0) ? 1u : 0u;
        }
    }

    if (auto r = reg_req(gguf, reg, "token_embd.weight", offload_tok, tok_embd); !r) { return r; }
    if (auto r = reg_req(gguf, reg, "output_norm.weight", offload_output, output_norm); !r) { return r; }
    if (arch.tie_word_embeddings || !gguf.find_tensor("output.weight")) {
        output = tok_embd; tied_output_out = true;
    } else if (auto r = reg_req(gguf, reg, "output.weight", offload_output, output); !r) { return r; }
    if (kc.attn_res_block > 0) {
        if (auto r = reg_req(gguf, reg, "output_res_score.weight", offload_output, extra.output_res_score); !r) { return r; }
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
        if (auto r = reg_req(gguf, reg, p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
        if (kc.attn_res_block > 0) {
            if (auto r = reg_req(gguf, reg, p + "attn_res_score.weight", lgpu, ew.attn_res_score); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_res_score.weight", lgpu, ew.ffn_res_score); !r) { return r; }
        }
        if (arch.hybrid.is_recurrent_layer[i]) {
            if (auto r = reg_req(gguf, reg, p + "ssm_conv1d_q.weight", lgpu, ew.kda_q_conv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_conv1d_k.weight", lgpu, ew.kda_k_conv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_conv1d_v.weight", lgpu, ew.kda_v_conv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_q.weight", lgpu, bw.wq); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k.weight", lgpu, bw.wk); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_v.weight", lgpu, bw.wv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_f_a.weight", lgpu, ew.kda_f_a); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_f_b.weight", lgpu, ew.kda_f_b); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_beta.weight", lgpu, ew.kda_beta); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_a", lgpu, bw.ssm_a); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ssm_dt.bias", lgpu, bw.ssm_dt); !r) { return r; }
            if (kc.is_k3) {
                if (auto r = reg_req(gguf, reg, p + "ssm_g.weight", lgpu, ew.kda_g); !r) { return r; }
            } else {
                if (auto r = reg_req(gguf, reg, p + "ssm_g_a.weight", lgpu, ew.kda_g_a); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "ssm_g_b.weight", lgpu, ew.kda_g_b); !r) { return r; }
            }
            if (auto r = reg_req(gguf, reg, p + "ssm_norm.weight", lgpu, bw.ssm_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_output.weight", lgpu, bw.wo); !r) { return r; }
        } else {
            if (gguf.find_tensor(p + "attn_q_a_norm.weight")) {
                if (auto r = reg_req(gguf, reg, p + "attn_q_a_norm.weight", lgpu, bw.wq_a_norm); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "attn_q_a.weight", lgpu, bw.wq_a); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "attn_q_b.weight", lgpu, bw.wq_b); !r) { return r; }
            } else {
                if (auto r = reg_req(gguf, reg, p + "attn_q.weight", lgpu, bw.wq); !r) { return r; }
            }
            if (auto r = reg_req(gguf, reg, p + "attn_kv_a_norm.weight", lgpu, bw.wkv_a_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_kv_a_mqa.weight", lgpu, bw.wkv_a_mqa); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k_b.weight", lgpu, bw.wk_b); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_v_b.weight", lgpu, bw.wv_b); !r) { return r; }
            if (kc.is_k3) {
                if (auto r = reg_opt(gguf, reg, p + "attn_gate.weight", lgpu, ew.attn_gate); !r) { return r; }
            }
            if (kc.is_k31 && kc.idx_top_k > 0 && kc.is_idx_full[i]) {
                if (auto r = reg_req(gguf, reg, p + "indexer.attn_q_b.weight", lgpu, ew.idx_q_b); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "indexer.attn_k.weight", lgpu, ew.idx_k); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "indexer.k_norm.weight", lgpu, ew.idx_k_norm); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "indexer.k_norm.bias", lgpu, ew.idx_k_norm_b); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + "indexer.proj.weight", lgpu, ew.idx_proj); !r) { return r; }
            }
            if (auto r = reg_req(gguf, reg, p + "attn_output.weight", lgpu, bw.wo); !r) { return r; }
        }
        if (il < kc.leading_dense) {
            if (auto r = reg_req(gguf, reg, p + "ffn_gate.weight", lgpu, bw.ffn_gate); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up.weight", lgpu, bw.ffn_up); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down.weight", lgpu, bw.ffn_down); !r) { return r; }
        } else {
            if (auto r = reg_req(gguf, reg, p + "ffn_gate_inp.weight", lgpu, bw.ffn_gate_inp); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_exp_probs_b.bias", lgpu, bw.ffn_exp_probs_b); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_gate_exps.weight", lgpu, bw.ffn_gate_exps); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_up_exps.weight", lgpu, bw.ffn_up_exps); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "ffn_down_exps.weight", lgpu, bw.ffn_down_exps); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_routed_down.weight", lgpu, ew.ffn_latent_down); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_routed_up.weight", lgpu, ew.ffn_latent_up); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_routed_norm.weight", lgpu, ew.ffn_routed_norm); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_gate_shexp.weight", lgpu, bw.ffn_gate_shexp); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_up_shexp.weight", lgpu, bw.ffn_up_shexp); !r) { return r; }
            if (auto r = reg_opt(gguf, reg, p + "ffn_down_shexp.weight", lgpu, bw.ffn_down_shexp); !r) { return r; }
        }
    }
    return {true, {}};
}

bool build_kimi_graph(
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
    const auto & kc = extra.kimi_cfg;
    const int64_t nh = arch.n_head, hd_kda = kc.kda_head_dim, d_in = nh * hd_kda;
    if (nh <= 0 || hd_kda <= 0 || kc.d_conv < 2 || n_kv <= 0) { return false; }

    out.inp_tokens   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_kv_idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    out.inp_mask     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
    out.inp_rs_read  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
    out.inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_seqs);
    ggml_set_name(out.inp_tokens, "inp_tokens");     ggml_set_input(out.inp_tokens);
    ggml_set_name(out.inp_kv_idxs, "inp_kv_idxs");   ggml_set_input(out.inp_kv_idxs);
    ggml_set_name(out.inp_mask, "KQ_mask");          ggml_set_input(out.inp_mask);
    ggml_set_name(out.inp_rs_read, "inp_rs_read");   ggml_set_input(out.inp_rs_read);
    ggml_set_name(out.inp_rs_write, "inp_rs_write"); ggml_set_input(out.inp_rs_write);

    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(kc.k_mla));
    ggml_tensor * inpL = ggml_get_rows(ctx, model.tok_embd(), out.inp_tokens);
    ggml_set_name(inpL, "inp_embd");
    out.layer0_inp = inpL;
    ggml_tensor * resi_stack = nullptr;
    ggml_tensor * prev_sel = nullptr;

    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const int32_t li = static_cast<int32_t>(il);
        const auto & bw = model.layers()[i];
        const auto & ew = extra.layers[i];

        ggml_tensor * prefix_sum = inpL;
        ggml_tensor * cur = (kc.attn_res_block > 0) ? res_mix(ctx, resi_stack, prefix_sum, ew.attn_res_score, n_tokens, arch.norm_eps) : prefix_sum;
        bool banked = false;
        if (kc.attn_res_block > 0 && (il % kc.attn_res_block) == 0) {
            ggml_tensor * ckpt = ggml_reshape_3d(ctx, prefix_sum, arch.n_embd, 1, n_tokens);
            resi_stack = resi_stack ? ggml_concat(ctx, resi_stack, ckpt, 1) : ckpt;
            banked = true;
        }
        cur = ops::build_norm(ctx, cur, bw.attn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);

        if (arch.hybrid.is_recurrent_layer[i]) {
            ggml_tensor * cs = recr.conv_layer(li), * ss = recr.ssm_layer(li);
            if (!cs || !ss) { return false; }
            ggml_tensor * conv_rows = ggml_get_rows(ctx, cs, out.inp_rs_read);
            ggml_tensor * qt = nullptr, * kt = nullptr, * vt = nullptr;
            ggml_tensor * q = kda_conv1d(ctx, conv_rows, 0, ggml_mul_mat(ctx, bw.wq, cur), ew.kda_q_conv, kc.d_conv, hd_kda, nh, n_seq_tokens, n_seqs, qt);
            ggml_tensor * k = kda_conv1d(ctx, conv_rows, 1, ggml_mul_mat(ctx, bw.wk, cur), ew.kda_k_conv, kc.d_conv, hd_kda, nh, n_seq_tokens, n_seqs, kt);
            ggml_tensor * v = kda_conv1d(ctx, conv_rows, 2, ggml_mul_mat(ctx, bw.wv, cur), ew.kda_v_conv, kc.d_conv, hd_kda, nh, n_seq_tokens, n_seqs, vt);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cs, ggml_concat(ctx, ggml_concat(ctx, qt, kt, 0), vt, 0), out.inp_rs_write));

            ggml_tensor * g1 = ggml_add(ctx, ggml_mul_mat(ctx, ew.kda_f_b, ggml_mul_mat(ctx, ew.kda_f_a, cur)), bw.ssm_dt);
            ggml_tensor * A  = ggml_reshape_3d(ctx, bw.ssm_a, 1, nh, 1);
            if (std::isfinite(kc.kda_gate_lb)) {
                g1 = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, ggml_mul(ctx, ggml_reshape_3d(ctx, g1, hd_kda, nh, n_tokens), A), -1.0f)), kc.kda_gate_lb);
            } else {
                g1 = ggml_mul(ctx, ggml_reshape_3d(ctx, ggml_softplus(ctx, g1), hd_kda, nh, n_tokens), A);
            }
            g1 = ggml_reshape_4d(ctx, g1, hd_kda, nh, n_seq_tokens, n_seqs);
            ggml_tensor * beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, ew.kda_beta, cur), 1, nh, n_seq_tokens, n_seqs));
            q = hybrid::build_gdn_l2_norm(ctx, q, arch.norm_eps);
            k = hybrid::build_gdn_l2_norm(ctx, k, arch.norm_eps);
            ggml_tensor * st = ggml_reshape_4d(ctx, ggml_get_rows(ctx, ss, out.inp_rs_read), hd_kda, hd_kda, nh, n_seqs);
            ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q, k, v, g1, beta, st, nullptr, nullptr, nullptr, nullptr, false);
            ggml_tensor * o4 = ggml_view_4d(ctx, res, hd_kda, nh, n_seq_tokens, n_seqs, ggml_row_size(res->type, hd_kda), ggml_row_size(res->type, d_in), ggml_row_size(res->type, d_in * n_seq_tokens), 0);
            ggml_tensor * ns = ggml_view_2d(ctx, res, hd_kda * hd_kda * nh, n_seqs, ggml_row_size(res->type, hd_kda * hd_kda * nh), ggml_row_size(res->type, d_in * n_seq_tokens * n_seqs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, ss, ns, out.inp_rs_write));

            ggml_tensor * g2 = ew.kda_g ? ggml_mul_mat(ctx, ew.kda_g, cur) : ggml_mul_mat(ctx, ew.kda_g_b, ggml_mul_mat(ctx, ew.kda_g_a, cur));
            ggml_tensor * normed = ops::build_norm(ctx, ggml_reshape_3d(ctx, ggml_cont(ctx, o4), hd_kda, nh, n_tokens), bw.ssm_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
            cur = ggml_mul_mat(ctx, bw.wo, ggml_cont_2d(ctx, ggml_mul(ctx, normed, ggml_sigmoid(ctx, ggml_reshape_3d(ctx, g2, hd_kda, nh, n_tokens))), d_in, n_tokens));
        } else {
            if (i >= k_layers.size() || !k_layers[i] || !v_layers[i]) { return false; }
            ggml_tensor * inp_gate = cur;
            ggml_tensor * qr = nullptr, * Q = nullptr;
            if (bw.wq_a && bw.wq_a_norm && bw.wq_b) {
                qr = ops::build_norm(ctx, ggml_mul_mat(ctx, bw.wq_a, cur), bw.wq_a_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
                Q = ggml_mul_mat(ctx, bw.wq_b, qr);
            } else {
                Q = ggml_mul_mat(ctx, bw.wq, cur);
            }
            ggml_tensor * kv_pe = ggml_mul_mat(ctx, bw.wkv_a_mqa, cur);
            const size_t kv_rs = ggml_row_size(kv_pe->type, kc.kv_lora_rank + kc.rope_dim);
            ggml_tensor * kv_c = ops::build_norm(ctx, ggml_view_2d(ctx, kv_pe, kc.kv_lora_rank, n_tokens, kv_rs, 0), bw.wkv_a_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
            ggml_tensor * k_pe = ggml_view_3d(ctx, kv_pe, kc.rope_dim, 1, n_tokens, kv_rs, kv_rs, ggml_row_size(kv_pe->type, kc.kv_lora_rank));

            const size_t q_rs = ggml_row_size(Q->type, kc.k_mla);
            ggml_tensor * q_nope = ggml_permute(ctx, ggml_view_3d(ctx, Q, kc.nope_dim, nh, n_tokens, q_rs, q_rs * nh, 0), 0, 2, 1, 3);
            ggml_tensor * q_pe   = ggml_view_3d(ctx, Q, kc.rope_dim, nh, n_tokens, q_rs, q_rs * nh, ggml_row_size(Q->type, kc.nope_dim));
            ggml_tensor * q_abs  = ggml_permute(ctx, ggml_mul_mat(ctx, bw.wk_b, q_nope), 0, 2, 1, 3);
            ggml_tensor * Qa     = ggml_concat(ctx, q_abs, q_pe, 0);
            ggml_tensor * kv_c3  = ggml_reshape_3d(ctx, kv_c, kc.kv_lora_rank, 1, n_tokens);
            ggml_tensor * Ka     = ggml_concat(ctx, kv_c3, k_pe, 0);

            ggml_tensor * kv_c2d = ggml_cont_2d(ctx, kv_c3, kc.kv_lora_rank, n_tokens);
            ggml_tensor * kc_s = k_layers[i], * vc_s = v_layers[i];
            const bool is_idx_layer = kc.is_k31 && kc.idx_top_k > 0 && kc.is_idx_full[i] && ew.idx_q_b && qr;
            const int64_t v_width = kc.kv_lora_rank + (is_idx_layer ? kc.idx_head_dim : 0);
            if (kc_s->ne[1] < n_kv || vc_s->ne[1] < n_kv || kc_s->ne[0] != kc.kv_lora_rank + kc.rope_dim || vc_s->ne[0] != v_width) { return false; }

            ggml_tensor * mask = out.inp_mask;
            if (kc.is_k31 && kc.idx_top_k > 0) {
                if (is_idx_layer) {
                    ggml_tensor * iq = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ew.idx_q_b, qr), kc.idx_head_dim, kc.idx_n_head, n_tokens);
                    ggml_tensor * ik = ops::build_norm(ctx, ggml_mul_mat(ctx, ew.idx_k, cur), ew.idx_k_norm, ew.idx_k_norm_b, NormKind::LayerNorm, kc.idx_norm_eps);
                    ggml_tensor * v_pack = ggml_concat(ctx, kv_c2d, ggml_cont_2d(ctx, ik, kc.idx_head_dim, n_tokens), 0);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc_s, v_pack, out.inp_kv_idxs));
                    ggml_tensor * iw = ggml_scale(ctx, ggml_mul_mat(ctx, ew.idx_proj, cur), 1.0f / std::sqrt(static_cast<float>(kc.idx_head_dim * kc.idx_n_head)));
                    ggml_tensor * ik_r = ggml_cont(ctx, ggml_view_4d(ctx, vc_s, kc.idx_head_dim, 1, n_kv, 1, vc_s->nb[1], vc_s->nb[1], vc_s->nb[1] * static_cast<size_t>(vc_s->ne[1]), ggml_row_size(vc_s->type, kc.kv_lora_rank)));
                    if (ik_r->type != GGML_TYPE_F32) { ik_r = ggml_cast(ctx, ik_r, GGML_TYPE_F32); }
                    ggml_tensor * iq4 = ggml_reshape_4d(ctx, iq, kc.idx_head_dim, kc.idx_n_head, n_tokens, 1);
                    ggml_tensor * iw4 = ggml_reshape_4d(ctx, iw, kc.idx_n_head, n_tokens, 1, 1);
                    ggml_tensor * m16 = ggml_cast(ctx, out.inp_mask, GGML_TYPE_F16);
                    ggml_tensor * score = ggml_lightning_indexer(ctx, iq4, ik_r, iw4, m16);
                    const int64_t top_k = std::min<int64_t>(n_kv, kc.idx_top_k);
                    ggml_tensor * tk = ggml_cont(ctx, ggml_top_k(ctx, score, static_cast<int>(top_k)));
                    mask = ggml_top_k_mask(ctx, out.inp_mask, tk, nullptr, nullptr, nullptr);
                } else {
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc_s, kv_c2d, out.inp_kv_idxs));
                }
                if (mask != out.inp_mask) { prev_sel = mask; }
                else if (prev_sel) { mask = prev_sel; }
            } else {
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc_s, kv_c2d, out.inp_kv_idxs));
            }

            ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc_s, ggml_cont_2d(ctx, Ka, kc.kv_lora_rank + kc.rope_dim, n_tokens), out.inp_kv_idxs));
            ggml_tensor * kr = ggml_permute(ctx, ggml_view_4d(ctx, kc_s, kc.kv_lora_rank + kc.rope_dim, 1, n_kv, 1, kc_s->nb[1], kc_s->nb[1], kc_s->nb[1] * static_cast<size_t>(kc_s->ne[1]), 0), 0, 2, 1, 3);
            ggml_tensor * vr = ggml_permute(ctx, ggml_view_4d(ctx, vc_s, kc.kv_lora_rank, 1, n_kv, 1, vc_s->nb[1], vc_s->nb[1], vc_s->nb[1] * static_cast<size_t>(vc_s->ne[1]), 0), 0, 2, 1, 3);
            ggml_tensor * kq = ggml_mul_mat(ctx, kr, ggml_permute(ctx, ggml_reshape_4d(ctx, Qa, kc.kv_lora_rank + kc.rope_dim, nh, n_tokens, 1), 0, 2, 1, 3));
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, mask, kq_scale, 0.0f);
            ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vr)), kq);
            ggml_tensor * proj = ggml_mul_mat(ctx, bw.wv_b, ggml_reshape_3d(ctx, kqv, kc.kv_lora_rank, n_tokens, nh));
            ggml_tensor * attn = ggml_cont_2d(ctx, ggml_permute(ctx, proj, 0, 2, 1, 3), kc.v_mla * nh, n_tokens);
            if (ew.attn_gate) { attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, ggml_mul_mat(ctx, ew.attn_gate, inp_gate))); }
            cur = ggml_mul_mat(ctx, bw.wo, attn);
        }

        prefix_sum = banked ? cur : ggml_add(ctx, prefix_sum, cur);
        ggml_tensor * f_in = (kc.attn_res_block > 0) ? res_mix(ctx, resi_stack, prefix_sum, ew.ffn_res_score, n_tokens, arch.norm_eps) : prefix_sum;
        f_in = ops::build_norm(ctx, f_in, bw.ffn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * f_out = nullptr;
        if (il < kc.leading_dense) {
            if (kc.is_k3) {
                f_out = ggml_mul_mat(ctx, bw.ffn_down, situ_act(ctx, ggml_mul_mat(ctx, bw.ffn_gate, f_in), ggml_mul_mat(ctx, bw.ffn_up, f_in), kc.situ_beta, kc.situ_linear_beta));
            } else {
                f_out = ops::build_dense_ffn(ctx, f_in, bw.ffn_gate, nullptr, bw.ffn_up, nullptr, bw.ffn_down, nullptr, FfnActivation::SwiGlu, li);
            }
        } else {
            f_out = build_kimi_moe(ctx, gf, f_in, bw, ew, arch.moe, kc.is_k3, kc.situ_beta, kc.situ_linear_beta, arch.norm_eps);
        }
        inpL = ggml_add(ctx, prefix_sum, f_out);
        ops::set_indexed_name(inpL, "l_out", li);
    }

    ggml_tensor * out_h = (kc.attn_res_block > 0) ? res_mix(ctx, resi_stack, inpL, extra.output_res_score, n_tokens, arch.norm_eps) : inpL;
    out.pre_norm_final = out_h;
    out_h = ops::build_norm(ctx, out_h, model.output_norm(), nullptr, NormKind::RmsNorm, arch.norm_eps);
    ggml_set_name(out_h, "result_norm");
    ggml_tensor * logits = ggml_mul_mat(ctx, model.output(), out_h);
    ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    out.logits = logits;
    return true;
}

} // namespace zwaan::native::kimi
