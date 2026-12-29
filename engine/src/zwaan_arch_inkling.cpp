// Zwaan Inkling2 & Inkling2-Loop Architecture (Z10-Final D-SUB-4d / #53 / #55).
// Matches llama.cpp-v240/src/models/inkling2.cpp and inkling2-loop.cpp.
// Zero llama.cpp dependencies (pure libggml + RecurrentStateStore + KvCache).

#include "zwaan_arch_inkling.h"
#include "zwaan_arch_ops.h"
#include "zwaan_rel_pos_ops.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native::inkling {

namespace {

ArchValidationResult fail_ink(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

MaterializeResult reg_req(const NativeGgufModel & gguf, const HybridRegisterFn & reg,
                          const std::string & name, bool on_gpu, ggml_tensor *& slot) {
    if (!gguf.find_tensor(name)) { return {false, "inkling2 missing required tensor '" + name + "'"}; }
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

int64_t layer_phys(const Z10fInklingConfig & c, int64_t il) {
    return (il < c.n_phys) ? il : (c.loop_start + (il - c.n_phys) % (c.loop_end - c.loop_start));
}

ggml_tensor * clip_l2(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) { cur = ggml_mul(ctx, cur, scale); }
    return ggml_scale(ctx, ggml_l2_norm(ctx, cur, threshold), threshold);
}

ggml_tensor * situ_act(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up, float beta, float lin_beta) {
    ggml_tensor * a = ggml_mul(ctx, ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate, 1.0f / beta)), beta), ggml_sigmoid(ctx, gate));
    if (lin_beta > 0.0f) {
        up = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / lin_beta)), lin_beta);
    }
    return ggml_mul(ctx, a, up);
}

ggml_tensor * mix_blocks(ggml_context * ctx, const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query, int64_t n_embd, int64_t n_tokens) {
    ggml_tensor * states = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens), 1e-6f);
    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
        ggml_tensor * bn = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, *it, n_embd, 1, n_tokens), 1e-6f);
        states = ggml_concat(ctx, bn, states, 1);
    }
    ggml_tensor * queries = (n_tokens == 1)
        ? query
        : ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));
    ggml_tensor * scores = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, states, queries), nullptr, 1.0f / std::sqrt(static_cast<float>(n_embd)), 0.0f);
    return ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states))); // [n_queries, n_embd, n_tokens]
}

ggml_tensor * convolve_slot(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  cur,
        ggml_tensor *  weight,
        ggml_tensor *  dynamic,
        ggml_tensor *  conv_state,
        ggml_tensor *  conv_rows,
        ggml_tensor *  inp_rs_write,
        int64_t        n_conv,
        int64_t        n_seq_tokens,
        int64_t        n_seqs,
        int64_t        offset,
        ggml_tensor *& out_new_row,
        int64_t        n_sconv_ch) {
    (void)conv_state;
    (void)inp_rs_write;
    const int64_t c_cols = n_conv - 1;
    const int64_t n_ch   = cur->ne[0];
    const int64_t n_tok  = n_seq_tokens * n_seqs;
    ggml_tensor * past = ggml_view_3d(ctx, conv_rows, c_cols, n_ch, n_seqs, conv_rows->nb[1], conv_rows->nb[2], static_cast<size_t>(offset) * conv_rows->nb[1]);
    ggml_tensor * x = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, n_ch, n_seq_tokens, n_seqs)), 0);
    ggml_tensor * tail = ggml_cont_2d(ctx, ggml_view_3d(ctx, x, c_cols, n_ch, n_seqs, x->nb[1], x->nb[2], static_cast<size_t>(n_seq_tokens) * x->nb[0]), c_cols * n_ch, n_seqs);
    (void)n_sconv_ch;
    out_new_row = tail;

    ggml_tensor * out = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, weight), n_ch, n_tok);
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
        const int64_t n_heads = dynamic->ne[0] / n_conv;
        ggml_tensor * d3 = ggml_reshape_3d(ctx, dynamic, n_conv, n_heads, n_tok);
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap = ggml_view_3d(ctx, d3, 1, n_heads, n_tok, d3->nb[1], d3->nb[2], static_cast<size_t>(lag) * d3->nb[0]);
            ggml_tensor * win = ggml_cont(ctx, ggml_transpose(ctx, ggml_view_3d(ctx, x, n_seq_tokens, n_ch, n_seqs, x->nb[1], x->nb[2], static_cast<size_t>(n_conv - 1 - lag) * x->nb[0])));
            win = ggml_reshape_3d(ctx, win, n_ch / n_heads, n_heads, n_tok);
            out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_mul(ctx, win, tap), n_ch, n_tok));
        }
    }
    out = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f / std::sqrt(static_cast<float>((dynamic ? 2 : 1) * n_conv + 1)));
    return out;
}

ggml_tensor * loop_control(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * msg, const Z10fInklingLoopWeights & lw, int ctrl, int64_t n_embd, int64_t n_tokens) {
    ggml_tensor * cat = ggml_concat(ctx, ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx, msg, n_embd, 1, n_tokens), 1);
    ggml_tensor * gate = ggml_mul_mat(ctx, lw.ctrl_down[ctrl], ggml_reshape_2d(ctx, ggml_rms_norm(ctx, cat, 1e-6f), 2 * n_embd, n_tokens));
    ggml_tensor * gain = ggml_tanh(ctx, ggml_mul_mat(ctx, lw.ctrl_gain[ctrl], gate));
    ggml_tensor * fgt  = ggml_tanh(ctx, ggml_mul_mat(ctx, lw.ctrl_forget[ctrl], gate));
    return ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, fgt, cur)), ggml_mul(ctx, gain, msg));
}

ggml_tensor * build_situ_moe(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * cur, const Qwen2LayerWeights & bw, const MoeSpec & moe, float beta, float lin_beta) {
    const int64_t n_embd = cur->ne[0];
    const int64_t n_tok  = cur->ne[1];
    ggml_tensor * logits = ggml_mul_mat(ctx, bw.ffn_gate_inp, cur);
    ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
    ggml_tensor * sel_p  = bw.ffn_exp_probs_b ? ggml_add(ctx, probs, bw.ffn_exp_probs_b) : probs;
    ggml_tensor * topk   = ggml_argsort_top_k(ctx, sel_p, static_cast<int>(moe.n_expert_used));
    ggml_build_forward_expand(gf, topk);
    ggml_tensor * w = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, moe.n_expert, n_tok), topk), moe.n_expert_used, n_tok);
    ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w), 1e-20f, INFINITY);
    w = ggml_reshape_3d(ctx, ggml_div(ctx, w, ws), 1, moe.n_expert_used, n_tok);
    if (moe.weights_scale != 1.0f && moe.weights_scale != 0.0f) {
        w = ggml_scale(ctx, w, moe.weights_scale);
    }
    ggml_tensor * cur3 = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tok);
    ggml_tensor * gu = ggml_mul_mat_id(ctx, bw.ffn_gate_up_exps, cur3, topk);
    const int64_t ff = gu->ne[0] / 2;
    ggml_tensor * g = ggml_view_3d(ctx, gu, ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
    ggml_tensor * u = ggml_view_3d(ctx, gu, ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(ff) * gu->nb[0]);
    ggml_tensor * h = situ_act(ctx, ggml_cont(ctx, g), ggml_cont(ctx, u), beta, lin_beta);
    ggml_tensor * y = ggml_mul(ctx, ggml_mul_mat_id(ctx, bw.ffn_down_exps, h, topk), w);
    ggml_tensor * out = ggml_cont(ctx, ggml_view_2d(ctx, y, n_embd, n_tok, y->nb[2], 0));
    for (int64_t k = 1; k < moe.n_expert_used; ++k) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, y, n_embd, n_tok, y->nb[2], static_cast<size_t>(k) * y->nb[1]));
    }
    return out;
}

} // namespace

ArchValidationResult validate_inkling_arch(const NativeGgufModel & model, ModelArchDesc & d) {
    const auto & m = model.metadata();
    const std::string & p = m.architecture;
    const bool is_loop = (p == "inkling2_loop");
    const int64_t n_rel = model.kv_i64(p + ".attention.relative_length").value_or(0);
    const int64_t n_ext = model.kv_i64(p + ".attention.relative_extent").value_or(0);
    const int64_t res_bs = model.kv_i64(p + ".attn_res_block_size").value_or(0);
    const int64_t log_floor = model.kv_i64(p + ".attention.log_scale_floor").value_or(0);
    const float   log_alpha = static_cast<float>(model.kv_f64(p + ".attention.log_scale_alpha").value_or(0.0));
    const float   qk_clip = static_cast<float>(model.kv_f64(p + ".attention.qk_clip").value_or(0.0));
    const float   rel_clip = static_cast<float>(model.kv_f64(p + ".attention.relative_clip").value_or(0.0));
    const float   situ_b = static_cast<float>(model.kv_f64(p + ".activation.situ_beta").value_or(0.0));
    const float   situ_lb = static_cast<float>(model.kv_f64(p + ".activation.situ_linear_beta").value_or(0.0));
    const int64_t vocab_unpad = model.kv_i64(p + ".vocab_size_unpadded").value_or(m.vocab_size);
    int64_t n_phys = 0;
    std::string lerr;
    if (!resolve_trunk_layers(m, n_phys, lerr)) { return fail_ink(lerr); }
    if (m.embedding_length <= 0 || m.vocab_size <= 0 || n_rel <= 0 || n_ext <= 0 ||
        m.sliding_window <= 0 || res_bs <= 0 || log_floor <= 0 || m.shortconv_l_cache < 2 ||
        qk_clip <= 0.0f || rel_clip <= 0.0f || situ_b <= 0.0f || situ_lb <= 0.0f ||
        vocab_unpad <= 0 || vocab_unpad > m.vocab_size ||
        (m.sliding_window_pattern.size() != static_cast<size_t>(n_phys) &&
         m.sliding_window_pattern.size() != static_cast<size_t>(m.block_count))) {
        return fail_ink(p + ": invalid inkling2 dimensions or metadata");
    }
    int64_t loop_s = 0, loop_e = 0, n_passes = 1, gate_r = 0;
    if (is_loop) {
        loop_s   = model.kv_i64(p + ".loop.start").value_or(0);
        loop_e   = model.kv_i64(p + ".loop.end").value_or(0);
        n_passes = model.kv_i64(p + ".loop.count").value_or(0);
        gate_r   = model.kv_i64(p + ".loop.gate_rank").value_or(0);
        if (n_passes < 2 || gate_r <= 0 || loop_s <= 0 || loop_s >= loop_e || loop_e > n_phys ||
            (loop_s % res_bs) != 0 || (loop_e % res_bs) != 0) {
            return fail_ink("inkling2_loop: invalid loop core/passes/gate_rank/block alignment");
        }
    }
    const int64_t n_slot = is_loop ? (n_phys + (n_passes - 1) * (loop_e - loop_s)) : n_phys;
    if (m.expert_count <= 0 || m.expert_used_count <= 0 || m.expert_used_count > m.expert_count || m.expert_ffn_length <= 0) {
        return fail_ink(p + ": requires valid MoE metadata (expert_count, expert_used_count, expert_feed_forward_length)");
    }

    d.kind = is_loop ? ArchKind::Inkling2Loop : ArchKind::Inkling2;
    d.arch_name = p;
    d.n_layers = n_slot;
    d.n_embd = m.embedding_length;
    d.n_ff = m.expert_ffn_length;
    d.n_vocab = vocab_unpad;
    d.n_ctx_train = m.context_length > 0 ? m.context_length : 0;
    d.n_head = m.head_count;
    d.n_head_kv = m.head_count_kv > 0 ? m.head_count_kv : m.head_count;
    d.head_dim_k = m.key_length;
    d.head_dim_v = m.value_length > 0 ? m.value_length : m.key_length;
    d.norm_eps = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-6f;
    d.norm_kind = NormKind::RmsNorm;
    d.rope_mode = RopeMode::None;
    d.sliding_window = m.sliding_window;
    d.any_swa_layer = true;
    d.final_logit_softcap = m.final_logit_softcap;
    d.moe.enabled = true;
    d.moe.n_expert = m.expert_count;
    d.moe.n_expert_used = m.expert_used_count;
    d.moe.n_ff_exp = m.expert_ffn_length;
    d.moe.norm_weights = true;
    d.moe.weights_scale = m.expert_weights_scale > 0.0f ? m.expert_weights_scale : 1.0f;
    d.moe.gating = MoeGatingFunc::Sigmoid;

    uint64_t max_ch = 0;
    d.head_dim_k_per_layer.assign(static_cast<size_t>(n_slot), d.head_dim_k);
    d.head_dim_v_per_layer.assign(static_cast<size_t>(n_slot), d.head_dim_v);
    d.n_head_kv_per_layer.assign(static_cast<size_t>(n_slot), d.n_head_kv);
    d.is_swa_layer.assign(static_cast<size_t>(n_slot), 0u);
    d.kv_source_layer.assign(static_cast<size_t>(n_slot), -1);
    d.hybrid.enabled = true;
    d.hybrid.is_recurrent_layer.assign(static_cast<size_t>(n_slot), 1u);
    for (int64_t il = 0; il < n_phys; ++il) {
        max_ch = std::max<uint64_t>(max_ch, static_cast<uint64_t>(2 * d.n_head_kv * d.head_dim_k + 2 * d.n_embd));
    }
    auto & rs = d.recurrent;
    rs.kind = RecurrentStateKind::ShortConv;
    rs.shortconv_l_cache = static_cast<uint64_t>(m.shortconv_l_cache);
    rs.recurrent_layers = static_cast<uint32_t>(n_slot);
    uint64_t dig = 14695981039346656037ULL;
    for (int64_t il = 0; il < n_slot; ++il) {
        const int64_t ph = (il < n_phys) ? il : (loop_s + (il - n_phys) % (loop_e - loop_s));
        d.is_swa_layer[static_cast<size_t>(il)] = (m.sliding_window_pattern[static_cast<size_t>(ph)] != 0) ? 1u : 0u;
        rs.conv_bytes_seq += static_cast<uint64_t>(m.shortconv_l_cache - 1) * max_ch * sizeof(float);
        dig = fnv1a_u64(dig, static_cast<uint64_t>(ph * 2 + d.is_swa_layer[static_cast<size_t>(il)]));
    }
    rs.state_bytes_seq = rs.conv_bytes_seq;
    rs.inner_size = max_ch;
    rs.layer_map_digest = dig;
    (void)log_alpha;
    return {true, {}};
}

MaterializeResult register_inkling_weights(
        const NativeGgufModel &          gguf,
        const ModelArchDesc &            arch,
        int64_t                          gpu_layers,
        bool                             offload_output,
        bool                             offload_tok,
        const HybridRegisterFn &         reg,
        ggml_tensor *&                   tok_embd,
        ggml_tensor *&                   tok_norm,
        ggml_tensor *&                   output_norm,
        ggml_tensor *&                   output,
        std::vector<Qwen2LayerWeights> & base_layers,
        Z10fHybridExtraWeights &         extra,
        bool &                           tied_output_out) {
    tied_output_out = false;
    const auto & m = gguf.metadata();
    const std::string & pk = m.architecture;
    auto & ic = extra.inkling_cfg;
    ic.is_loop          = (arch.kind == ArchKind::Inkling2Loop);
    ic.n_phys           = m.block_count - m.nextn_predict_layers;
    ic.n_slots          = arch.n_layers;
    ic.n_rel            = gguf.kv_i64(pk + ".attention.relative_length").value_or(0);
    ic.n_rel_extent     = gguf.kv_i64(pk + ".attention.relative_extent").value_or(0);
    ic.n_swa            = m.sliding_window;
    ic.attn_res_block   = gguf.kv_i64(pk + ".attn_res_block_size").value_or(1);
    ic.n_conv           = m.shortconv_l_cache;
    ic.n_sconv_ch       = static_cast<int64_t>(arch.recurrent.inner_size);
    ic.log_scale_floor  = gguf.kv_i64(pk + ".attention.log_scale_floor").value_or(1);
    ic.log_scale_alpha  = static_cast<float>(gguf.kv_f64(pk + ".attention.log_scale_alpha").value_or(0.0));
    ic.qk_clip          = static_cast<float>(gguf.kv_f64(pk + ".attention.qk_clip").value_or(1.0));
    ic.rel_clip         = static_cast<float>(gguf.kv_f64(pk + ".attention.relative_clip").value_or(1.0));
    ic.situ_beta        = static_cast<float>(gguf.kv_f64(pk + ".activation.situ_beta").value_or(1.0));
    ic.situ_linear_beta = static_cast<float>(gguf.kv_f64(pk + ".activation.situ_linear_beta").value_or(1.0));
    ic.n_vocab_unpadded = gguf.kv_i64(pk + ".vocab_size_unpadded").value_or(m.vocab_size);
    ic.n_vocab_padded   = m.vocab_size;
    if (ic.is_loop) {
        ic.loop_start = gguf.kv_i64(pk + ".loop.start").value_or(0);
        ic.loop_end   = gguf.kv_i64(pk + ".loop.end").value_or(0);
        ic.loop_count = gguf.kv_i64(pk + ".loop.count").value_or(1);
        ic.gate_rank  = gguf.kv_i64(pk + ".loop.gate_rank").value_or(0);
    }

    if (auto r = reg_req(gguf, reg, "token_embd.weight", offload_tok, tok_embd); !r) { return r; }
    if (auto r = reg_req(gguf, reg, "blk.0.token_embd_norm.weight", offload_tok, tok_norm); !r) { return r; }
    if (auto r = reg_req(gguf, reg, "output.weight", offload_output, output); !r) { return r; }
    if (auto r = reg_req(gguf, reg, "output_norm.weight", offload_output, output_norm); !r) { return r; }
    if (auto r = reg_req(gguf, reg, "output_res_query.weight", offload_output, extra.output_res_query); !r) { return r; }

    base_layers.resize(static_cast<size_t>(ic.n_slots));
    extra.layers.resize(static_cast<size_t>(ic.n_slots));
    for (int64_t il = 0; il < ic.n_phys; ++il) {
        const size_t i = static_cast<size_t>(il);
        const bool lgpu = (il < gpu_layers);
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_swa = (arch.is_swa_layer[i] != 0);
        auto & bw = base_layers[i];
        auto & ew = extra.layers[i];
        if (auto r = reg_req(gguf, reg, p + "attn_q.weight", lgpu, bw.wq); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_k.weight", lgpu, bw.wk); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_v.weight", lgpu, bw.wv); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_output.weight", lgpu, bw.wo); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_gate.weight", lgpu, ew.attn_gate); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_q_clip.weight", lgpu, ew.attn_q_clip); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_sink_proj.weight", lgpu, ew.attn_sink_proj); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_rel.weight", lgpu, ew.attn_rel); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_rel_bias.weight", lgpu, ew.attn_rel_bias); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_rel_clip.weight", lgpu, ew.attn_rel_clip); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_k_conv.weight", lgpu, ew.attn_k_conv); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_v_conv.weight", lgpu, ew.attn_v_conv); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "attn_post_conv.weight", lgpu, ew.attn_post_conv); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_post_conv.weight", lgpu, ew.ffn_post_conv); !r) { return r; }
        if (is_swa) {
            if (auto r = reg_req(gguf, reg, p + "attn_norm.weight", lgpu, bw.attn_norm); !r) { return r; }
        } else {
            if (auto r = reg_req(gguf, reg, p + "attn_q_inp_norm.weight", lgpu, ew.attn_q_inp_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k_inp_norm.weight", lgpu, ew.attn_k_inp_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_v_inp_norm.weight", lgpu, ew.attn_v_inp_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k_conv_proj.weight", lgpu, ew.attn_k_conv_proj); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_v_conv_proj.weight", lgpu, ew.attn_v_conv_proj); !r) { return r; }
        }
        if (il > 0) {
            if (auto r = reg_req(gguf, reg, p + "attn_res_query.weight", lgpu, ew.attn_res_query); !r) { return r; }
        }
        if (auto r = reg_req(gguf, reg, p + "ffn_res_query.weight", lgpu, ew.ffn_res_query); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_gate_inp.weight", lgpu, bw.ffn_gate_inp); !r) { return r; }
        if (auto r = reg_opt(gguf, reg, p + "ffn_exp_probs_b.bias", lgpu, bw.ffn_exp_probs_b); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_gate_up_exps.weight", lgpu, bw.ffn_gate_up_exps); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_down_exps.weight", lgpu, bw.ffn_down_exps); !r) { return r; }
    }
    // Share physical weights across virtual loop slots (each slot owns its own KV + conv cache).
    for (int64_t il = ic.n_phys; il < ic.n_slots; ++il) {
        const size_t ph = static_cast<size_t>(layer_phys(ic, il));
        base_layers[static_cast<size_t>(il)] = base_layers[ph];
        extra.layers[static_cast<size_t>(il)] = extra.layers[ph];
    }
    if (ic.is_loop) {
        const char * dn[4] = {"loop_q_ctrl_down.weight", "loop_k_ctrl_down.weight", "loop_v_ctrl_down.weight", "loop_ffn_ctrl_down.weight"};
        const char * gn[4] = {"loop_q_ctrl_gain.weight", "loop_k_ctrl_gain.weight", "loop_v_ctrl_gain.weight", "loop_ffn_ctrl_gain.weight"};
        const char * fn[4] = {"loop_q_ctrl_forget.weight", "loop_k_ctrl_forget.weight", "loop_v_ctrl_forget.weight", "loop_ffn_ctrl_forget.weight"};
        extra.loop_layers.resize(static_cast<size_t>(ic.loop_end - ic.loop_start));
        for (int64_t il = ic.loop_start; il < ic.loop_end; ++il) {
            const bool lgpu = (il < gpu_layers);
            const std::string p = "blk." + std::to_string(il) + ".";
            auto & lw = extra.loop_layers[static_cast<size_t>(il - ic.loop_start)];
            if (auto r = reg_req(gguf, reg, p + "loop_msg_query.weight", lgpu, lw.msg_query); !r) { return r; }
            for (int c = 0; c < 4; ++c) {
                if (auto r = reg_req(gguf, reg, p + dn[c], lgpu, lw.ctrl_down[c]); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + gn[c], lgpu, lw.ctrl_gain[c]); !r) { return r; }
                if (auto r = reg_req(gguf, reg, p + fn[c], lgpu, lw.ctrl_forget[c]); !r) { return r; }
            }
        }
    }
    return {true, {}};
}

bool build_inkling_graph(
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
    const auto & ic = extra.inkling_cfg;
    const int64_t nh = arch.n_head, hkv = arch.n_head_kv, hd = arch.head_dim_k;
    const int64_t gqa = hd * hkv;
    if (nh <= 0 || hkv <= 0 || hd <= 0 || n_kv <= 0 || ic.n_conv < 2) { return false; }

    out.inp_tokens   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_pos      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_kv_idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    out.inp_mask     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
    out.inp_mask_swa = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
    out.inp_rs_read  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
    out.inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_seqs);
    out.dsub4.inp_rel_idx_swa  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_tokens);
    out.dsub4.inp_rel_idx_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_tokens);
    out.dsub4.rel_extent_swa   = static_cast<int32_t>(ic.n_swa);
    out.dsub4.rel_extent_full  = static_cast<int32_t>(ic.n_rel_extent);
    ggml_set_name(out.inp_tokens, "inp_tokens");     ggml_set_input(out.inp_tokens);
    ggml_set_name(out.inp_pos, "inp_pos");           ggml_set_input(out.inp_pos);
    ggml_set_name(out.inp_kv_idxs, "inp_kv_idxs");   ggml_set_input(out.inp_kv_idxs);
    ggml_set_name(out.inp_mask, "KQ_mask");          ggml_set_input(out.inp_mask);
    ggml_set_name(out.inp_mask_swa, "KQ_mask_swa");  ggml_set_input(out.inp_mask_swa);
    ggml_set_name(out.inp_rs_read, "inp_rs_read");   ggml_set_input(out.inp_rs_read);
    ggml_set_name(out.inp_rs_write, "inp_rs_write"); ggml_set_input(out.inp_rs_write);
    ggml_set_name(out.dsub4.inp_rel_idx_swa, "rel_idx_swa");   ggml_set_input(out.dsub4.inp_rel_idx_swa);
    ggml_set_name(out.dsub4.inp_rel_idx_full, "rel_idx_full"); ggml_set_input(out.dsub4.inp_rel_idx_full);

    ggml_tensor * cur = ops::build_norm(ctx, ggml_get_rows(ctx, model.tok_embd(), out.inp_tokens), model.tok_norm(), nullptr, NormKind::RmsNorm, arch.norm_eps);
    ggml_set_name(cur, "inp_embd");
    out.layer0_inp = cur;
    ggml_tensor * tau = ggml_scale_bias(ctx, ggml_cast(ctx, out.inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx, ggml_clamp(ctx, ggml_scale(ctx, tau, 1.0f / static_cast<float>(ic.log_scale_floor)), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx, ggml_scale_bias(ctx, tau, ic.log_scale_alpha, 1.0f), 1, 1, n_tokens);
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    auto run_layer = [&](int64_t il, int64_t ip, int32_t visit_idx, ggml_tensor * x_in, std::vector<ggml_tensor *> & blocks, ggml_tensor * messages, const Z10fInklingLoopWeights * loop) -> ggml_tensor * {
        const size_t i = static_cast<size_t>(il);
        const auto & bw = model.layers()[i];
        const auto & ew = extra.layers[i];
        const bool is_swa = (arch.is_swa_layer[i] != 0);
        ggml_tensor * cs = recr.conv_layer(static_cast<int32_t>(il));
        if (!cs || i >= k_layers.size() || !k_layers[i] || !v_layers[i]) { return nullptr; }
        ggml_tensor * conv_rows = ggml_reshape_3d(ctx, ggml_get_rows(ctx, cs, out.inp_rs_read), ic.n_conv - 1, ic.n_sconv_ch, n_seqs);
        ggml_tensor * inpSA = x_in;
        auto get_msg = [&](int c) {
            return ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, messages, 1, arch.n_embd, n_tokens, messages->nb[1], messages->nb[2], static_cast<size_t>(c) * messages->nb[0])), arch.n_embd, n_tokens);
        };
        ggml_tensor * inputs[3] = {x_in, x_in, x_in};
        if (ew.attn_res_query) {
            ggml_tensor * mx = mix_blocks(ctx, blocks, x_in, ew.attn_res_query, arch.n_embd, n_tokens);
            for (int j = 0; j < 3; ++j) {
                inputs[j] = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, mx, 1, arch.n_embd, n_tokens, mx->nb[1], mx->nb[2], static_cast<size_t>(is_swa ? 0 : j) * mx->nb[0])), arch.n_embd, n_tokens);
            }
        }
        if (messages && loop) {
            for (int j = 0; j < 3; ++j) { inputs[j] = loop_control(ctx, inputs[j], get_msg(j), *loop, j, arch.n_embd, n_tokens); }
        }
        if (is_swa && messages) {
            for (int j = 0; j < 3; ++j) { inputs[j] = ops::build_norm(ctx, inputs[j], bw.attn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps); }
        } else if (is_swa) {
            inputs[0] = ops::build_norm(ctx, inputs[0], bw.attn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
            inputs[1] = inputs[2] = inputs[0];
        } else {
            inputs[0] = ops::build_norm(ctx, inputs[0], ew.attn_q_inp_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
            inputs[1] = ops::build_norm(ctx, inputs[1], ew.attn_k_inp_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
            inputs[2] = ops::build_norm(ctx, inputs[2], ew.attn_v_inp_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        }
        ggml_tensor * tk = nullptr, * tv = nullptr, * ta = nullptr, * tf = nullptr;
        ggml_tensor * Q = ggml_mul_mat(ctx, bw.wq, inputs[0]);
        ggml_tensor * K = convolve_slot(ctx, gf, ggml_mul_mat(ctx, bw.wk, inputs[1]), ew.attn_k_conv, is_swa ? nullptr : ggml_mul_mat(ctx, ew.attn_k_conv_proj, inputs[1]), cs, conv_rows, out.inp_rs_write, ic.n_conv, n_seq_tokens, n_seqs, 0, tk, ic.n_sconv_ch);
        ggml_tensor * V = convolve_slot(ctx, gf, ggml_mul_mat(ctx, bw.wv, inputs[2]), ew.attn_v_conv, is_swa ? nullptr : ggml_mul_mat(ctx, ew.attn_v_conv_proj, inputs[2]), cs, conv_rows, out.inp_rs_write, ic.n_conv, n_seq_tokens, n_seqs, gqa, tv, ic.n_sconv_ch);
        ggml_tensor * R = ggml_mul_mat(ctx, ew.attn_rel, inputs[0]);

        Q = clip_l2(ctx, ggml_reshape_3d(ctx, Q, hd, nh, n_tokens), ew.attn_q_clip, ic.qk_clip);
        K = clip_l2(ctx, ggml_reshape_3d(ctx, K, hd, hkv, n_tokens), nullptr, ic.qk_clip);
        V = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, V, hd, hkv, n_tokens), arch.norm_eps);
        R = clip_l2(ctx, ggml_reshape_3d(ctx, R, ic.n_rel, nh, n_tokens), ew.attn_rel_clip, ic.rel_clip);
        if (!is_swa) { Q = ggml_mul(ctx, Q, tau); R = ggml_mul(ctx, R, tau); }

        ggml_tensor * sinks = ggml_mul_mat(ctx, ew.attn_sink_proj, inputs[0]);
        const int64_t ext = is_swa ? ic.n_swa : ic.n_rel_extent;
        ggml_tensor * rel_b = relpos::build_inkling_rel_bias(ctx, ew.attn_rel_bias, R, is_swa ? out.dsub4.inp_rel_idx_swa : out.dsub4.inp_rel_idx_full, sinks, ext, nh, n_tokens, n_kv);
        ggml_tensor * kc = k_layers[i], * vc = v_layers[i];
        if (kc->ne[1] < n_kv || vc->ne[1] < n_kv || kc->ne[0] != gqa || vc->ne[0] != gqa) { return nullptr; }
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_cont_2d(ctx, K, gqa, n_tokens), out.inp_kv_idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, ggml_cont_2d(ctx, V, gqa, n_tokens), out.inp_kv_idxs));
        ggml_tensor * kr = ggml_view_4d(ctx, kc, hd, hkv, n_kv, 1, ggml_row_size(kc->type, hd), ggml_row_size(kc->type, gqa), ggml_row_size(kc->type, gqa * kc->ne[1]), 0);
        ggml_tensor * vr = ggml_view_4d(ctx, vc, hd, hkv, n_kv, 1, ggml_row_size(vc->type, hd), ggml_row_size(vc->type, gqa), ggml_row_size(vc->type, gqa * vc->ne[1]), 0);
        ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, kr, 0, 2, 1, 3), ggml_permute(ctx, ggml_reshape_4d(ctx, Q, hd, nh, n_tokens, 1), 0, 2, 1, 3));
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        if (rel_b) { kq = ggml_add(ctx, kq, rel_b); }
        kq = ggml_soft_max_ext(ctx, kq, is_swa ? out.inp_mask_swa : out.inp_mask, kq_scale, 0.0f);
        ggml_tensor * zero_sink = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh), 0.0f);
        ggml_soft_max_add_sinks(kq, zero_sink);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, vr, 0, 2, 1, 3))), kq);
        ggml_tensor * attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd * nh, n_tokens);
        attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, ggml_mul_mat(ctx, ew.attn_gate, inputs[0])));
        attn = convolve_slot(ctx, gf, ggml_mul_mat(ctx, bw.wo, attn), ew.attn_post_conv, nullptr, cs, conv_rows, out.inp_rs_write, ic.n_conv, n_seq_tokens, n_seqs, 2 * gqa, ta, ic.n_sconv_ch);

        if ((ip % ic.attn_res_block) == 0) {
            blocks.push_back(inpSA);
        } else {
            attn = ggml_add(ctx, inpSA, attn);
        }
        ggml_tensor * ffn_inp = attn;
        ggml_tensor * fcur = ggml_reshape_2d(ctx, mix_blocks(ctx, blocks, ffn_inp, ew.ffn_res_query, arch.n_embd, n_tokens), arch.n_embd, n_tokens);
        if (messages && loop) { fcur = loop_control(ctx, fcur, get_msg(3), *loop, 3, arch.n_embd, n_tokens); }
        fcur = ops::build_norm(ctx, fcur, bw.ffn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * fout = build_situ_moe(ctx, gf, fcur, bw, arch.moe, ic.situ_beta, ic.situ_linear_beta);
        fout = convolve_slot(ctx, gf, fout, ew.ffn_post_conv, nullptr, cs, conv_rows, out.inp_rs_write, ic.n_conv, n_seq_tokens, n_seqs, 2 * gqa + arch.n_embd, tf, ic.n_sconv_ch);
        // Pack updated [tk | tv | ta | tf] into a single set_rows write to conv slab.
        ggml_tensor * row_cat = ggml_concat(ctx, ggml_concat(ctx, tk, tv, 0), ggml_concat(ctx, ta, tf, 0), 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, cs, row_cat, out.inp_rs_write));
        ggml_tensor * lo = ggml_add(ctx, ffn_inp, fout);
        // Match upstream inkling2-loop.cpp:89-125: index l_out by layer visit, not cache slot.
        ops::set_indexed_name(lo, "l_out", visit_idx);
        return lo;
    };

    std::vector<ggml_tensor *> blocks;
    int32_t visit = 0;
    if (!ic.is_loop) {
        for (int64_t il = 0; il < ic.n_phys; ++il) {
            cur = run_layer(il, il, visit++, cur, blocks, nullptr, nullptr);
            if (!cur) { return false; }
        }
    } else {
        for (int64_t il = 0; il < ic.loop_start; ++il) {
            cur = run_layer(il, il, visit++, cur, blocks, nullptr, nullptr);
            if (!cur) { return false; }
        }
        ggml_tensor * prelude = cur;
        const auto prelude_blocks = blocks;
        for (int64_t pass = 0; pass < ic.loop_count; ++pass) {
            std::vector<ggml_tensor *> bank;
            ggml_tensor * bank_out = nullptr;
            if (pass > 0) {
                if (blocks.size() > prelude_blocks.size() + 1) {
                    bank.assign(blocks.begin() + static_cast<ptrdiff_t>(prelude_blocks.size() + 1), blocks.end());
                }
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks;
            }
            for (int64_t ip = ic.loop_start; ip < ic.loop_end; ++ip) {
                const int64_t il = (pass == 0) ? ip : (ic.n_phys + (pass - 1) * (ic.loop_end - ic.loop_start) + (ip - ic.loop_start));
                if (pass == 0) {
                    cur = run_layer(il, ip, visit++, cur, blocks, nullptr, nullptr);
                } else {
                    const auto & lw = extra.loop_layers[static_cast<size_t>(ip - ic.loop_start)];
                    ggml_tensor * msgs = mix_blocks(ctx, bank, bank_out, lw.msg_query, arch.n_embd, n_tokens);
                    cur = run_layer(il, ip, visit++, cur, blocks, msgs, &lw);
                }
                if (!cur) { return false; }
            }
        }
        for (int64_t il = ic.loop_end; il < ic.n_phys; ++il) {
            cur = run_layer(il, il, visit++, cur, blocks, nullptr, nullptr);
            if (!cur) { return false; }
        }
    }

    cur = ggml_reshape_2d(ctx, mix_blocks(ctx, blocks, cur, extra.output_res_query, arch.n_embd, n_tokens), arch.n_embd, n_tokens);
    out.pre_norm_final = cur;
    // Upstream inkling2.cpp:445 sets t_layer_inp[n_layer] to full-sequence output_norm (HiddenTapId::ResultNorm).
    cur = ops::build_norm(ctx, cur, model.output_norm(), nullptr, NormKind::RmsNorm, arch.norm_eps);
    ggml_set_name(cur, "result_norm");
    ggml_tensor * logits = ggml_mul_mat(ctx, model.output(), cur);
    if (arch.final_logit_softcap > 0.0f) {
        logits = ops::build_softcap(ctx, logits, arch.final_logit_softcap);
    }
    if (ic.n_vocab_unpadded < ic.n_vocab_padded) {
        logits = ggml_cont(ctx, ggml_view_2d(ctx, logits, ic.n_vocab_unpadded, logits->ne[1], logits->nb[1], 0));
    }
    ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    out.logits = logits;
    return true;
}

} // namespace zwaan::native::inkling
