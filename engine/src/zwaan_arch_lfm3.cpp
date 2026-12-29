// Zwaan LFM3 Hybrid ISWA + ShortConv + Gated Attention Architecture (Z10-Final D-SUB-4b).
// Matches llama.cpp-v240/src/models/lfm3.cpp (causal serving path).
// Zero llama.cpp dependencies (pure libggml + Zwaan RecurrentStateStore / KvCache).

#include "zwaan_arch_lfm3.h"
#include "zwaan_arch_ops.h"
#include "zwaan_ssm_ops.h"
#include "zwaan_weight_loader.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace zwaan::native::lfm3 {

namespace {

ArchValidationResult fail_lfm3(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

MaterializeResult reg_req(const NativeGgufModel & gguf, const HybridRegisterFn & reg,
                          const std::string & name, bool on_gpu, ggml_tensor *& slot) {
    if (!gguf.find_tensor(name)) { return {false, "lfm3 missing required tensor '" + name + "'"}; }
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

} // namespace

ArchValidationResult validate_lfm3_arch(const NativeGgufModel & model, ModelArchDesc & d) {
    const auto & m = model.metadata();
    int64_t trunk_layers = 0;
    std::string lerr;
    if (!resolve_trunk_layers(m, trunk_layers, lerr)) { return fail_lfm3(lerr); }
    if (m.embedding_length <= 0 || m.vocab_size <= 0 || m.feed_forward_length <= 0) {
        return fail_lfm3("lfm3 requires positive embedding_length, feed_forward_length, vocab_size");
    }
    if (m.shortconv_l_cache < 2) {
        return fail_lfm3("lfm3 requires shortconv.l_cache >= 2");
    }
    if (m.sliding_window <= 0 ||
        (m.sliding_window_pattern.size() != static_cast<size_t>(trunk_layers) &&
         m.sliding_window_pattern.size() != static_cast<size_t>(m.block_count))) {
        return fail_lfm3("lfm3 requires sliding_window > 0 and per-layer sliding_window_pattern");
    }
    if (m.key_length <= 0 || m.head_count <= 0) {
        return fail_lfm3("lfm3 requires positive attention.head_count and key_length");
    }
    d.kind            = ArchKind::Lfm3;
    d.arch_name       = "lfm3";
    d.n_layers        = trunk_layers;
    d.n_embd          = m.embedding_length;
    d.n_ff            = m.feed_forward_length;
    d.n_vocab         = m.vocab_size;
    d.n_ctx_train     = m.context_length > 0 ? m.context_length : 0;
    d.n_head          = m.head_count;
    d.head_dim_k      = m.key_length;
    d.head_dim_v      = m.value_length > 0 ? m.value_length : m.key_length;
    if (d.head_dim_k != d.head_dim_v) {
        return fail_lfm3("lfm3 requires equal key and value head lengths");
    }
    d.norm_eps        = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-5f;
    d.norm_kind       = NormKind::RmsNorm;
    d.ffn_act         = FfnActivation::SwiGlu;
    d.rope_mode       = RopeMode::Neox; // llama-model.cpp:3940
    d.rope_dim        = m.rope_dim_count > 0 ? m.rope_dim_count : d.head_dim_k;
    d.rope_freq_base  = m.rope_freq_base > 0.0f ? m.rope_freq_base : 10000.0f;
    d.rope_freq_base_swa = m.rope_freq_base_swa > 0.0f ? m.rope_freq_base_swa : d.rope_freq_base;
    d.rope_freq_scale = 1.0f;
    d.sliding_window  = m.sliding_window;
    d.use_qk_norm     = true;
    d.tie_word_embeddings = !model.find_tensor("output.weight");
    d.hybrid.enabled  = true;
    d.hybrid.is_recurrent_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.n_head_kv_per_layer.assign(static_cast<size_t>(d.n_layers), 0);
    d.head_dim_k_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_k);
    d.head_dim_v_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_v);
    d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -1);

    bool any_swa = false;
    int64_t max_hkv = 0;
    uint64_t dig = 14695981039346656037ULL;
    auto & rs = d.recurrent;
    rs.kind = RecurrentStateKind::ShortConv;
    rs.shortconv_l_cache = static_cast<uint64_t>(m.shortconv_l_cache);

    for (int64_t il = 0; il < d.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const int64_t hkv = (i < m.head_count_kv_per_layer.size()) ? m.head_count_kv_per_layer[i] : m.head_count_kv;
        d.n_head_kv_per_layer[i] = hkv;
        const bool is_recr = (hkv == 0);
        const bool is_swa  = (!is_recr && m.sliding_window_pattern[i] != 0);
        d.hybrid.is_recurrent_layer[i] = is_recr ? 1u : 0u;
        d.is_swa_layer[i] = is_swa ? 1u : 0u;
        if (is_swa) { any_swa = true; }
        if (is_recr) {
            d.kv_source_layer[i] = -2;
            rs.recurrent_layers += 1;
            rs.conv_bytes_seq += static_cast<uint64_t>((m.shortconv_l_cache - 1) * d.n_embd) * sizeof(float);
        } else {
            if (hkv > max_hkv) { max_hkv = hkv; }
        }
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool has_ap = model.find_tensor(p + "post_attention_norm.weight") != nullptr;
        const bool has_fp = model.find_tensor(p + "post_ffw_norm.weight") != nullptr;
        if (has_ap != has_fp) {
            return fail_lfm3("lfm3 requires both post_attention_norm and post_ffw_norm or neither");
        }
        dig = fnv1a_u64(dig, static_cast<uint64_t>(is_recr ? 1 : (is_swa ? 2 : 3)));
    }
    if (!any_swa) {
        return fail_lfm3("lfm3 requires at least one sliding window attention layer");
    }
    d.any_swa_layer = true;
    d.n_head_kv = max_hkv;
    rs.state_bytes_seq = rs.conv_bytes_seq;
    rs.layer_map_digest = dig;
    return {true, {}};
}

MaterializeResult register_lfm3_weights(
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
    extra.ssm_cfg.n_layers = arch.n_layers;
    extra.ssm_cfg.n_embd   = arch.n_embd;
    extra.ssm_cfg.norm_eps = arch.norm_eps;
    extra.ssm_cfg.shortconv_l_cache = static_cast<int64_t>(arch.recurrent.shortconv_l_cache);

    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const bool lgpu = (il < gpu_layers);
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bw = base_layers[i];
        auto & ew = extra.layers[i];
        if (auto r = reg_req(gguf, reg, p + "attn_norm.weight", lgpu, bw.attn_norm); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_norm.weight", lgpu, bw.ffn_norm); !r) { return r; }
        if (auto r = reg_opt(gguf, reg, p + "post_attention_norm.weight", lgpu, bw.attn_post_norm); !r) { return r; }
        if (auto r = reg_opt(gguf, reg, p + "post_ffw_norm.weight", lgpu, bw.ffn_post_norm); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_gate.weight", lgpu, bw.ffn_gate); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_up.weight", lgpu, bw.ffn_up); !r) { return r; }
        if (auto r = reg_req(gguf, reg, p + "ffn_down.weight", lgpu, bw.ffn_down); !r) { return r; }
        if (arch.hybrid.is_recurrent_layer[i]) {
            if (auto r = reg_req(gguf, reg, p + "shortconv.conv.weight", lgpu, ew.shortconv_conv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "shortconv.in_proj.weight", lgpu, ew.shortconv_in_proj); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "shortconv.out_proj.weight", lgpu, ew.shortconv_out_proj); !r) { return r; }
        } else {
            if (auto r = reg_req(gguf, reg, p + "attn_q.weight", lgpu, bw.wq); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k.weight", lgpu, bw.wk); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_v.weight", lgpu, bw.wv); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_output.weight", lgpu, bw.wo); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_q_norm.weight", lgpu, bw.attn_q_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_k_norm.weight", lgpu, bw.attn_k_norm); !r) { return r; }
            if (auto r = reg_req(gguf, reg, p + "attn_gate.weight", lgpu, ew.attn_gate); !r) { return r; }
            if (!arch.is_swa_layer[i]) {
                if (auto r = reg_opt(gguf, reg, p + "rope_freqs.weight", lgpu, ew.rope_freqs); !r) { return r; }
            }
        }
    }
    return {true, {}};
}

bool build_lfm3_graph(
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
    const int64_t hd = arch.head_dim_k;
    const int64_t l_cache = static_cast<int64_t>(arch.recurrent.shortconv_l_cache);
    if (hd <= 0 || l_cache < 2 || n_kv <= 0) { return false; }
    const int64_t c_cols = l_cache - 1;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    out.inp_tokens   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_pos      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    out.inp_kv_idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    out.inp_mask     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
    out.inp_mask_swa = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_tokens, 1, 1);
    out.inp_rs_read  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
    out.inp_rs_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_seqs);
    ggml_set_name(out.inp_tokens, "inp_tokens");     ggml_set_input(out.inp_tokens);
    ggml_set_name(out.inp_pos, "inp_pos");           ggml_set_input(out.inp_pos);
    ggml_set_name(out.inp_kv_idxs, "inp_kv_idxs");   ggml_set_input(out.inp_kv_idxs);
    ggml_set_name(out.inp_mask, "KQ_mask");          ggml_set_input(out.inp_mask);
    ggml_set_name(out.inp_mask_swa, "KQ_mask_swa");  ggml_set_input(out.inp_mask_swa);
    ggml_set_name(out.inp_rs_read, "inp_rs_read");   ggml_set_input(out.inp_rs_read);
    ggml_set_name(out.inp_rs_write, "inp_rs_write"); ggml_set_input(out.inp_rs_write);

    ggml_tensor * inpL = ggml_get_rows(ctx, model.tok_embd(), out.inp_tokens);
    ggml_set_name(inpL, "inp_embd");
    out.layer0_inp = inpL;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const auto & bw = model.layers()[i];
        const auto & ew = extra.layers[i];
        ggml_tensor * prev = inpL;
        ggml_tensor * cur  = ops::build_norm(ctx, inpL, bw.attn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);

        if (arch.hybrid.is_recurrent_layer[i]) {
            ggml_tensor * cs = recr.conv_layer(static_cast<int32_t>(il));
            if (!cs) { return false; }
            ggml_tensor * bcx = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, ew.shortconv_in_proj, cur), 3 * arch.n_embd, n_seq_tokens, n_seqs);
            const size_t es = ggml_element_size(bcx);
            ggml_tensor * b = ggml_view_3d(ctx, bcx, arch.n_embd, n_seq_tokens, n_seqs, bcx->nb[1], bcx->nb[2], 0);
            ggml_tensor * c = ggml_view_3d(ctx, bcx, arch.n_embd, n_seq_tokens, n_seqs, bcx->nb[1], bcx->nb[2], static_cast<size_t>(arch.n_embd) * es);
            ggml_tensor * x = ggml_view_3d(ctx, bcx, arch.n_embd, n_seq_tokens, n_seqs, bcx->nb[1], bcx->nb[2], static_cast<size_t>(2 * arch.n_embd) * es);
            ggml_tensor * conv_st = ggml_reshape_3d(ctx, ggml_get_rows(ctx, cs, out.inp_rs_read), c_cols, arch.n_embd, n_seqs);
            ggml_tensor * bx = ggml_concat(ctx, conv_st, ggml_transpose(ctx, ggml_mul(ctx, b, x)), 0);
            ggml_tensor * tail = ggml_view_3d(ctx, bx, c_cols, arch.n_embd, n_seqs, bx->nb[1], bx->nb[2], static_cast<size_t>(n_seq_tokens) * bx->nb[0]);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cs, ggml_cont_2d(ctx, tail, c_cols * arch.n_embd, n_seqs), out.inp_rs_write));
            ggml_tensor * co = ggml_ssm_conv(ctx, bx, ew.shortconv_conv);
            cur = ggml_mul_mat(ctx, ew.shortconv_out_proj, ggml_reshape_2d(ctx, ggml_mul(ctx, c, co), arch.n_embd, n_tokens));
        } else {
            if (i >= k_layers.size() || !k_layers[i] || !v_layers[i]) { return false; }
            const int64_t nh = arch.n_head;
            const int64_t hkv = arch.n_head_kv_per_layer[i];
            const bool is_swa = (arch.is_swa_layer[i] != 0);
            const float fbase = is_swa ? arch.rope_freq_base_swa : arch.rope_freq_base;
            ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wq, cur), hd, nh, n_tokens);
            ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wk, cur), hd, hkv, n_tokens);
            ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, bw.wv, cur), hd, hkv, n_tokens);
            q = ops::build_norm(ctx, q, bw.attn_q_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
            k = ops::build_norm(ctx, k, bw.attn_k_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
            const int64_t rctx = arch.n_ctx_train > 0 ? arch.n_ctx_train : n_kv;
            q = ops::build_rope(ctx, q, out.inp_pos, is_swa ? nullptr : ew.rope_freqs, arch.rope_mode, arch.rope_dim, rctx, fbase, 1.0f);
            k = ops::build_rope(ctx, k, out.inp_pos, is_swa ? nullptr : ew.rope_freqs, arch.rope_mode, arch.rope_dim, rctx, fbase, 1.0f);

            ggml_tensor * kc = k_layers[i], * vc = v_layers[i];
            if (kc->ne[1] < n_kv || vc->ne[1] < n_kv || kc->ne[0] != hd * hkv || vc->ne[0] != hd * hkv) { return false; }
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, kc, ggml_cont_2d(ctx, k, hd * hkv, n_tokens), out.inp_kv_idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, vc, ggml_cont_2d(ctx, v, hd * hkv, n_tokens), out.inp_kv_idxs));
            ggml_tensor * kr = ggml_view_4d(ctx, kc, hd, hkv, n_kv, 1, ggml_row_size(kc->type, hd), ggml_row_size(kc->type, hd * hkv), ggml_row_size(kc->type, hd * hkv * kc->ne[1]), 0);
            ggml_tensor * vr = ggml_view_4d(ctx, vc, hd, hkv, n_kv, 1, ggml_row_size(vc->type, hd), ggml_row_size(vc->type, hd * hkv), ggml_row_size(vc->type, hd * hkv * vc->ne[1]), 0);
            ggml_tensor * qp = ggml_permute(ctx, ggml_reshape_4d(ctx, q, hd, nh, n_tokens, 1), 0, 2, 1, 3);
            ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, kr, 0, 2, 1, 3), qp);
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, is_swa ? out.inp_mask_swa : out.inp_mask, kq_scale, 0.0f);
            ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, vr, 0, 2, 1, 3))), kq);
            ggml_tensor * attn = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), hd * nh, n_tokens);
            // Per-head sigmoid output gate (lfm3.cpp:124-131).
            ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, ew.attn_gate, cur));
            attn = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_reshape_3d(ctx, attn, hd, nh, n_tokens), ggml_reshape_3d(ctx, gate, 1, nh, n_tokens)), hd * nh, n_tokens);
            cur = ggml_mul_mat(ctx, bw.wo, attn);
        }
        if (bw.attn_post_norm) {
            cur = ops::build_norm(ctx, cur, bw.attn_post_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        }
        cur = ggml_add(ctx, cur, prev);
        ggml_tensor * fn = ops::build_norm(ctx, cur, bw.ffn_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        ggml_tensor * fo = ops::build_dense_ffn(ctx, fn, bw.ffn_gate, nullptr, bw.ffn_up, nullptr, bw.ffn_down, nullptr, FfnActivation::SwiGlu, static_cast<int32_t>(il));
        if (bw.ffn_post_norm) {
            fo = ops::build_norm(ctx, fo, bw.ffn_post_norm, nullptr, NormKind::RmsNorm, arch.norm_eps);
        }
        inpL = ggml_add(ctx, fo, cur);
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

} // namespace zwaan::native::lfm3
