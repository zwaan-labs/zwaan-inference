// Zwaan Encoder-Decoder (T5) Runner with Immutable Per-Seq Cross-KV Slab (Z10F Wave 2.1, D-ABI-3).
// Real bidirectional encoder + cross-KV cache + causal decoder with relative bias.

#include "zwaan_encdec_runner.h"
#include "zwaan_arch_ops.h"
#include "zwaan_ext_common.h"
#include "zwaan_rel_pos_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace zwaan::native::ext {

namespace {

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) { if (!std::isfinite(p[i])) { return false; } }
    return true;
}

ggml_tensor * t5_ffn(
        ggml_context * ctx,
        ggml_tensor *  x,
        ggml_tensor *  w_gate,
        ggml_tensor *  w_up,
        ggml_tensor *  w_down,
        int32_t        il) {
    if (w_gate) {
        return ops::build_dense_ffn(ctx, x, w_gate, nullptr, w_up, nullptr, w_down, nullptr, FfnActivation::GeGlu, il);
    }
    return ggml_mul_mat(ctx, w_down, ggml_relu(ctx, ggml_mul_mat(ctx, w_up, x)));
}

} // namespace

EncDecRunner::~EncDecRunner() {
    if (w_buf_)   { ggml_backend_buffer_free(w_buf_); }
    if (w_ctx_)   { ggml_free(w_ctx_); }
    if (backend_) { ggml_backend_free(backend_); }
}

zwaan_status_t EncDecRunner::create(
        const std::string &             model_path,
        const zwaan_encdec_params_t &   params,
        std::unique_ptr<EncDecRunner> & out,
        std::string &                   err) {
    out.reset();
    std::unique_ptr<NativeGgufModel> gguf;
    auto gr = NativeGgufModel::open(model_path, LoaderOptions{}, gguf);
    if (!gr.ok() || !gguf) { err = gr.message.empty() ? "failed to open encdec GGUF" : gr.message; return ZWAAN_STATUS_INTERNAL_ERROR; }

    const auto & m = gguf->metadata();
    if (m.architecture != "t5") {
        err = "unsupported encoder-decoder architecture '" + m.architecture + "' (supports 't5')";
        return ZWAAN_STATUS_UNSUPPORTED;
    }

    auto r = std::make_unique<EncDecRunner>();
    r->n_enc_layers_ = m.block_count;
    r->n_dec_layers_ = gguf->kv_i64("t5.decoder_block_count").value_or(m.block_count);
    r->n_embd_       = m.embedding_length;
    r->n_ff_         = m.feed_forward_length;
    r->n_head_       = m.head_count;
    r->n_head_kv_    = m.head_count_kv > 0 ? m.head_count_kv : m.head_count;
    r->head_dim_     = m.key_length > 0 ? m.key_length : (r->n_head_ > 0 ? r->n_embd_ / r->n_head_ : 0);
    r->n_vocab_      = m.vocab_size;
    r->n_rel_bkts_   = gguf->kv_i64("t5.attention.relative_buckets_count").value_or(32);
    r->dec_start_id_ = static_cast<int32_t>(gguf->kv_i64("t5.decoder_start_token_id").value_or(0));
    r->n_ctx_        = params.n_ctx > 0 ? params.n_ctx : 256;
    r->n_seq_max_    = params.n_seq_max > 0 ? params.n_seq_max : 1;
    r->n_threads_    = params.n_threads > 0 ? params.n_threads : 2;
    r->norm_eps_     = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-6f;

    if (r->n_enc_layers_ <= 0 || r->n_dec_layers_ <= 0 || r->n_embd_ <= 0 || r->n_ff_ <= 0 ||
        r->n_head_ <= 0 || r->head_dim_ <= 0 || r->n_vocab_ <= 0 || r->n_rel_bkts_ <= 0) {
        err = "t5: invalid encoder-decoder metadata dimensions";
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }

    const uint64_t kv_dim = static_cast<uint64_t>(r->n_head_kv_ * r->head_dim_);
    r->self_kv_bytes_ = static_cast<uint64_t>(r->n_seq_max_) * static_cast<uint64_t>(r->n_dec_layers_) *
                        kv_dim * static_cast<uint64_t>(r->n_ctx_) * 2ULL * sizeof(float);
    if (params.max_memory_bytes > 0 && gguf->total_tensor_bytes() + r->self_kv_bytes_ > params.max_memory_bytes) {
        err = "t5 weights + decoder self-KV exceed max_memory_bytes admission budget";
        return ZWAAN_STATUS_ADMISSION_REJECTED;
    }

    r->backend_ = init_ext_backend(params.n_gpu_layers, r->n_threads_, err);
    if (!r->backend_) { return ZWAAN_STATUS_INTERNAL_ERROR; }

    ggml_init_params gp{static_cast<size_t>(gguf->tensor_count() + 16) * ggml_tensor_overhead(), nullptr, true};
    r->w_ctx_ = ggml_init(gp);
    if (!r->w_ctx_) { err = "failed to init t5 ggml context"; return ZWAAN_STATUS_OUT_OF_MEMORY; }

    std::vector<PendingTensor> pending;
    auto req = [&](const std::string & nm) { return create_weight_tensor(r->w_ctx_, *gguf, nm, true, pending, r->weight_bytes_, err); };
    auto opt = [&](const std::string & nm) { return create_weight_tensor(r->w_ctx_, *gguf, nm, false, pending, r->weight_bytes_, err); };
    auto req_either = [&](const std::string & primary, const std::string & fallback) {
        ggml_tensor * t = opt(primary);
        if (!t && err.empty()) { t = req(fallback); }
        return t;
    };

    r->tok_embd_     = req("token_embd.weight");
    r->out_norm_enc_ = req("enc.output_norm.weight");
    r->out_norm_dec_ = req("dec.output_norm.weight");
    r->output_       = opt("output.weight");
    if (!r->output_) { r->output_ = r->tok_embd_; }
    if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }

    r->enc_layers_.resize(static_cast<size_t>(r->n_enc_layers_));
    for (int64_t il = 0; il < r->n_enc_layers_; ++il) {
        auto & lw = r->enc_layers_[static_cast<size_t>(il)];
        const std::string p = "enc.blk." + std::to_string(il) + ".";
        lw.attn_norm  = req(p + "attn_norm.weight");
        lw.attn_rel_b = opt(p + "attn_rel_b.weight");
        lw.wq = req(p + "attn_q.weight"); lw.wk = req(p + "attn_k.weight");
        lw.wv = req(p + "attn_v.weight"); lw.wo = req_either(p + "attn_o.weight", p + "attn_output.weight");
        lw.ffn_norm = req(p + "ffn_norm.weight");
        lw.ffn_gate = opt(p + "ffn_gate.weight");
        lw.ffn_up   = req(p + "ffn_up.weight");
        lw.ffn_down = req(p + "ffn_down.weight");
        if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }
    }

    r->dec_layers_.resize(static_cast<size_t>(r->n_dec_layers_));
    for (int64_t il = 0; il < r->n_dec_layers_; ++il) {
        auto & lw = r->dec_layers_[static_cast<size_t>(il)];
        const std::string p = "dec.blk." + std::to_string(il) + ".";
        lw.attn_norm       = req(p + "attn_norm.weight");
        lw.attn_rel_b      = opt(p + "attn_rel_b.weight");
        lw.wq = req(p + "attn_q.weight"); lw.wk = req(p + "attn_k.weight");
        lw.wv = req(p + "attn_v.weight"); lw.wo = req_either(p + "attn_o.weight", p + "attn_output.weight");
        lw.attn_norm_cross = req(p + "cross_attn_norm.weight");
        lw.wq_cross = req(p + "cross_attn_q.weight"); lw.wk_cross = req(p + "cross_attn_k.weight");
        lw.wv_cross = req(p + "cross_attn_v.weight"); lw.wo_cross = req_either(p + "cross_attn_o.weight", p + "cross_attn_output.weight");
        lw.ffn_norm = req(p + "ffn_norm.weight");
        lw.ffn_gate = opt(p + "ffn_gate.weight");
        lw.ffn_up   = req(p + "ffn_up.weight");
        lw.ffn_down = req(p + "ffn_down.weight");
        if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }
    }

    if (!upload_pending_tensors(*gguf, pending, r->w_ctx_, r->backend_, r->w_buf_, err)) {
        return ZWAAN_STATUS_OUT_OF_MEMORY;
    }

    r->seqs_.resize(static_cast<size_t>(r->n_seq_max_));
    for (auto & s : r->seqs_) {
        s.k_self.assign(static_cast<size_t>(r->n_dec_layers_), std::vector<float>(static_cast<size_t>(kv_dim * r->n_ctx_), 0.0f));
        s.v_self.assign(static_cast<size_t>(r->n_dec_layers_), std::vector<float>(static_cast<size_t>(kv_dim * r->n_ctx_), 0.0f));
    }
    out = std::move(r);
    return ZWAAN_STATUS_OK;
}

void EncDecRunner::fill_info(zwaan_encdec_info_t & info) const {
    uint64_t cross_b = 0;
    for (const auto & s : seqs_) {
        for (const auto & v : s.k_cross) { cross_b += static_cast<uint64_t>(v.size()) * sizeof(float); }
        for (const auto & v : s.v_cross) { cross_b += static_cast<uint64_t>(v.size()) * sizeof(float); }
    }
    info.struct_size        = sizeof(zwaan_encdec_info_t);
    info.abi_version        = ZWAAN_ENCDEC_ABI_VERSION;
    info.n_enc_layers       = static_cast<int32_t>(n_enc_layers_);
    info.n_dec_layers       = static_cast<int32_t>(n_dec_layers_);
    info.n_embd             = static_cast<int32_t>(n_embd_);
    info.n_vocab            = static_cast<int32_t>(n_vocab_);
    info.n_seq_max          = n_seq_max_;
    info.n_ctx              = n_ctx_;
    info.dec_start_token_id = dec_start_id_;
    info.n_rel_buckets      = static_cast<int32_t>(n_rel_bkts_);
    info.weight_bytes       = weight_bytes_;
    info.cross_kv_bytes     = cross_b;
    info.self_kv_bytes      = self_kv_bytes_;
}

zwaan_status_t EncDecRunner::encode(
        zwaan_seq_id_t        seq_id,
        const zwaan_token_t * enc_tokens,
        size_t                n_enc_tokens,
        std::string &         err) {
    if (seq_id < 0 || seq_id >= n_seq_max_) { err = "seq_id out of range"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    if (!enc_tokens || n_enc_tokens == 0) { err = "empty encoder input"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    for (size_t i = 0; i < n_enc_tokens; ++i) {
        if (enc_tokens[i] < 0 || enc_tokens[i] >= n_vocab_) { err = "enc token out of vocab range"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    }
    const int32_t n_enc = static_cast<int32_t>(n_enc_tokens);
    const int64_t kv_dim = n_head_kv_ * head_dim_;

    const size_t meta_sz = static_cast<size_t>(256 + (n_enc_layers_ + n_dec_layers_) * 64) * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false);
    ggml_context * ctx = ggml_init({meta_sz, nullptr, true});
    if (!ctx) { err = "failed to init t5 encode ctx"; return ZWAAN_STATUS_OUT_OF_MEMORY; }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    ggml_tensor * inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_enc); ggml_set_input(inp_tok);
    ggml_tensor * inp_bkt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_enc, n_enc); ggml_set_input(inp_bkt);
    ggml_tensor * inpL = ggml_get_rows(ctx, tok_embd_, inp_tok);
    ggml_tensor * rel_b = nullptr;
    for (int64_t il = 0; il < n_enc_layers_; ++il) {
        const auto & lw = enc_layers_[static_cast<size_t>(il)];
        ggml_tensor * cur = ops::build_norm(ctx, inpL, lw.attn_norm, nullptr, NormKind::RmsNorm, norm_eps_);
        ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wq, cur), head_dim_, n_head_, n_enc);
        ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wk, cur), head_dim_, n_head_kv_, n_enc);
        ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wv, cur), head_dim_, n_head_kv_, n_enc);
        ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k, head_dim_, n_head_kv_, n_enc, 1), 0, 2, 1, 3),
                                             ggml_permute(ctx, ggml_reshape_4d(ctx, q, head_dim_, n_head_, n_enc, 1), 0, 2, 1, 3));
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        if (lw.attn_rel_b) { rel_b = lw.attn_rel_b; }
        if (rel_b) { kq = ggml_add(ctx, kq, relpos::gather_t5_rel_bias(ctx, rel_b, inp_bkt, false)); }
        kq = ggml_soft_max_ext(ctx, kq, nullptr, 1.0f, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v, head_dim_, n_head_kv_, n_enc, 1), 0, 2, 1, 3))), kq);
        ggml_tensor * attn = ggml_mul_mat(ctx, lw.wo, ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), head_dim_ * n_head_, n_enc));
        ggml_tensor * f_in = ggml_add(ctx, attn, inpL);
        inpL = ggml_add(ctx, t5_ffn(ctx, ops::build_norm(ctx, f_in, lw.ffn_norm, nullptr, NormKind::RmsNorm, norm_eps_), lw.ffn_gate, lw.ffn_up, lw.ffn_down, static_cast<int32_t>(il)), f_in);
    }
    ggml_tensor * embd_enc = ops::build_norm(ctx, inpL, out_norm_enc_, nullptr, NormKind::RmsNorm, norm_eps_);
    std::vector<ggml_tensor *> kc_outs(static_cast<size_t>(n_dec_layers_), nullptr);
    std::vector<ggml_tensor *> vc_outs(static_cast<size_t>(n_dec_layers_), nullptr);
    for (int64_t il = 0; il < n_dec_layers_; ++il) {
        const auto & dl = dec_layers_[static_cast<size_t>(il)];
        kc_outs[static_cast<size_t>(il)] = ggml_mul_mat(ctx, dl.wk_cross, embd_enc);
        vc_outs[static_cast<size_t>(il)] = ggml_mul_mat(ctx, dl.wv_cross, embd_enc);
        ggml_set_output(kc_outs[static_cast<size_t>(il)]);
        ggml_set_output(vc_outs[static_cast<size_t>(il)]);
        ggml_build_forward_expand(gf, kc_outs[static_cast<size_t>(il)]);
        ggml_build_forward_expand(gf, vc_outs[static_cast<size_t>(il)]);
    }

    ggml_gallocr_t alloc = nullptr;
    if (!build_ext_eval_graph(ctx, gf, backend_, alloc)) { ggml_free(ctx); err = "t5 encode alloc failed"; return ZWAAN_STATUS_OUT_OF_MEMORY; }
    std::vector<int32_t> pos(static_cast<size_t>(n_enc)), bkt(static_cast<size_t>(n_enc) * n_enc);
    for (int32_t i = 0; i < n_enc; ++i) { pos[static_cast<size_t>(i)] = i; }
    relpos::fill_rel_pos_buckets(pos.data(), n_enc, pos.data(), n_enc, true, static_cast<int32_t>(n_rel_bkts_), static_cast<int32_t>(n_rel_dist_), bkt.data());
    ggml_backend_tensor_set(inp_tok, enc_tokens, 0, static_cast<size_t>(n_enc) * sizeof(int32_t));
    ggml_backend_tensor_set(inp_bkt, bkt.data(), 0, bkt.size() * sizeof(int32_t));

    const bool ok = compute_graph_with_alloc(backend_, gf, alloc);
    auto & st = seqs_[static_cast<size_t>(seq_id)];
    if (ok) {
        st.k_cross.assign(static_cast<size_t>(n_dec_layers_), std::vector<float>(static_cast<size_t>(kv_dim * n_enc)));
        st.v_cross.assign(static_cast<size_t>(n_dec_layers_), std::vector<float>(static_cast<size_t>(kv_dim * n_enc)));
        for (int64_t il = 0; il < n_dec_layers_; ++il) {
            const size_t i = static_cast<size_t>(il);
            ggml_backend_tensor_get(kc_outs[i], st.k_cross[i].data(), 0, st.k_cross[i].size() * sizeof(float));
            ggml_backend_tensor_get(vc_outs[i], st.v_cross[i].data(), 0, st.v_cross[i].size() * sizeof(float));
        }
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    if (!ok) { err = "t5 encode compute failed"; return ZWAAN_STATUS_INTERNAL_ERROR; }
    st.has_enc = true;
    st.n_enc   = n_enc;
    st.dec_pos = 0;
    for (int64_t il = 0; il < n_dec_layers_; ++il) {
        std::fill(st.k_self[static_cast<size_t>(il)].begin(), st.k_self[static_cast<size_t>(il)].end(), 0.0f);
        std::fill(st.v_self[static_cast<size_t>(il)].begin(), st.v_self[static_cast<size_t>(il)].end(), 0.0f);
    }
    return ZWAAN_STATUS_OK;
}

zwaan_status_t EncDecRunner::decode(
        zwaan_seq_id_t               seq_id,
        const zwaan_token_t *        dec_tokens,
        size_t                       n_dec_tokens,
        zwaan_pos_t                  pos_start,
        bool                         all_logits,
        zwaan_encdec_logits_view_t & out_view,
        std::string &                err) {
    if (seq_id < 0 || seq_id >= n_seq_max_) { err = "seq_id out of range"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    auto & st = seqs_[static_cast<size_t>(seq_id)];
    if (!st.has_enc || st.n_enc <= 0) { err = "t5 encoder state not populated for seq_id"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    if (!dec_tokens || n_dec_tokens == 0) { err = "empty decoder tokens"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    const int32_t n_dec = static_cast<int32_t>(n_dec_tokens);
    if (pos_start < 0 || pos_start + n_dec > n_ctx_) { err = "decoder positions exceed n_ctx"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    for (size_t i = 0; i < n_dec_tokens; ++i) {
        if (dec_tokens[i] < 0 || dec_tokens[i] >= n_vocab_) { err = "dec token out of vocab range"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    }
    const int32_t n_kv = pos_start + n_dec;
    const int32_t n_enc = st.n_enc;
    const int64_t kv_dim = n_head_kv_ * head_dim_;

    const size_t meta_sz = static_cast<size_t>(256 + n_dec_layers_ * 96) * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false);
    ggml_context * ctx = ggml_init({meta_sz, nullptr, true});
    if (!ctx) { err = "failed to init t5 decode ctx"; return ZWAAN_STATUS_OUT_OF_MEMORY; }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    ggml_tensor * inp_tok  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_dec); ggml_set_input(inp_tok);
    ggml_tensor * inp_bkt  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_dec); ggml_set_input(inp_bkt);
    ggml_tensor * inp_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, n_dec, 1, 1); ggml_set_input(inp_mask);

    std::vector<ggml_tensor *> ks_in(static_cast<size_t>(n_dec_layers_), nullptr);
    std::vector<ggml_tensor *> vs_in(static_cast<size_t>(n_dec_layers_), nullptr);
    std::vector<ggml_tensor *> kc_in(static_cast<size_t>(n_dec_layers_), nullptr);
    std::vector<ggml_tensor *> vc_in(static_cast<size_t>(n_dec_layers_), nullptr);
    std::vector<ggml_tensor *> ks_new(static_cast<size_t>(n_dec_layers_), nullptr);
    std::vector<ggml_tensor *> vs_new(static_cast<size_t>(n_dec_layers_), nullptr);

    ggml_tensor * inpL = ggml_get_rows(ctx, tok_embd_, inp_tok);
    ggml_tensor * rel_b = nullptr;
    for (int64_t il = 0; il < n_dec_layers_; ++il) {
        const size_t i = static_cast<size_t>(il);
        const auto & dl = dec_layers_[i];
        ggml_tensor * cur = ops::build_norm(ctx, inpL, dl.attn_norm, nullptr, NormKind::RmsNorm, norm_eps_);
        ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dl.wq, cur), head_dim_, n_head_, n_dec);
        ggml_tensor * kn = ggml_mul_mat(ctx, dl.wk, cur);
        ggml_tensor * vn = ggml_mul_mat(ctx, dl.wv, cur);
        ks_new[i] = kn; vs_new[i] = vn;
        ggml_set_output(kn); ggml_set_output(vn);
        ggml_tensor * k_all = kn, * v_all = vn;
        if (pos_start > 0) {
            ks_in[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_dim, pos_start); ggml_set_input(ks_in[i]);
            vs_in[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_dim, pos_start); ggml_set_input(vs_in[i]);
            k_all = ggml_concat(ctx, ks_in[i], kn, 1);
            v_all = ggml_concat(ctx, vs_in[i], vn, 1);
        }
        ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k_all, head_dim_, n_head_kv_, n_kv, 1), 0, 2, 1, 3),
                                             ggml_permute(ctx, ggml_reshape_4d(ctx, q, head_dim_, n_head_, n_dec, 1), 0, 2, 1, 3));
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        if (dl.attn_rel_b) { rel_b = dl.attn_rel_b; }
        if (rel_b) { kq = ggml_add(ctx, kq, relpos::gather_t5_rel_bias(ctx, rel_b, inp_bkt, false)); }
        kq = ggml_soft_max_ext(ctx, kq, inp_mask, 1.0f, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v_all, head_dim_, n_head_kv_, n_kv, 1), 0, 2, 1, 3))), kq);
        ggml_tensor * sa = ggml_mul_mat(ctx, dl.wo, ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), head_dim_ * n_head_, n_dec));
        ggml_tensor * ca_inp = ggml_add(ctx, sa, inpL);

        ggml_tensor * ccur = ops::build_norm(ctx, ca_inp, dl.attn_norm_cross, nullptr, NormKind::RmsNorm, norm_eps_);
        kc_in[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_dim, n_enc); ggml_set_input(kc_in[i]);
        vc_in[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_dim, n_enc); ggml_set_input(vc_in[i]);
        ggml_tensor * cq = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, dl.wq_cross, ccur), head_dim_, n_head_, n_dec);
        ggml_tensor * ckq = ggml_mul_mat(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, kc_in[i], head_dim_, n_head_kv_, n_enc, 1), 0, 2, 1, 3),
                                              ggml_permute(ctx, ggml_reshape_4d(ctx, cq, head_dim_, n_head_, n_dec, 1), 0, 2, 1, 3));
        ggml_prec_set_acc(ckq, GGML_PREC_F32);
        ckq = ggml_soft_max_ext(ctx, ckq, nullptr, 1.0f, 0.0f);
        ggml_tensor * ckqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, vc_in[i], head_dim_, n_head_kv_, n_enc, 1), 0, 2, 1, 3))), ckq);
        ggml_tensor * ca = ggml_mul_mat(ctx, dl.wo_cross, ggml_cont_2d(ctx, ggml_permute(ctx, ckqv, 0, 2, 1, 3), head_dim_ * n_head_, n_dec));
        ggml_tensor * f_in = ggml_add(ctx, ca, ca_inp);
        inpL = ggml_add(ctx, t5_ffn(ctx, ops::build_norm(ctx, f_in, dl.ffn_norm, nullptr, NormKind::RmsNorm, norm_eps_), dl.ffn_gate, dl.ffn_up, dl.ffn_down, static_cast<int32_t>(il)), f_in);
    }

    ggml_tensor * out_n = ops::build_norm(ctx, inpL, out_norm_dec_, nullptr, NormKind::RmsNorm, norm_eps_);
    ggml_tensor * logits = ggml_mul_mat(ctx, output_, out_n);
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    for (int64_t il = 0; il < n_dec_layers_; ++il) {
        ggml_build_forward_expand(gf, ks_new[static_cast<size_t>(il)]);
        ggml_build_forward_expand(gf, vs_new[static_cast<size_t>(il)]);
    }

    ggml_gallocr_t alloc = nullptr;
    if (!build_ext_eval_graph(ctx, gf, backend_, alloc)) { ggml_free(ctx); err = "t5 decode alloc failed"; return ZWAAN_STATUS_OUT_OF_MEMORY; }

    std::vector<int32_t> qpos(static_cast<size_t>(n_dec)), kpos(static_cast<size_t>(n_kv));
    for (int32_t i = 0; i < n_dec; ++i) { qpos[static_cast<size_t>(i)] = pos_start + i; }
    for (int32_t j = 0; j < n_kv; ++j)  { kpos[static_cast<size_t>(j)] = j; }
    std::vector<int32_t> bkt(static_cast<size_t>(n_kv) * n_dec);
    relpos::fill_rel_pos_buckets(qpos.data(), n_dec, kpos.data(), n_kv, false, static_cast<int32_t>(n_rel_bkts_), static_cast<int32_t>(n_rel_dist_), bkt.data());
    std::vector<float> mask(static_cast<size_t>(n_kv) * n_dec, 0.0f);
    for (int32_t i = 0; i < n_dec; ++i) {
        for (int32_t j = 0; j < n_kv; ++j) {
            if (j > pos_start + i) { mask[static_cast<size_t>(i) * n_kv + j] = -INFINITY; }
        }
    }
    ggml_backend_tensor_set(inp_tok, dec_tokens, 0, static_cast<size_t>(n_dec) * sizeof(int32_t));
    ggml_backend_tensor_set(inp_bkt, bkt.data(), 0, bkt.size() * sizeof(int32_t));
    ggml_backend_tensor_set(inp_mask, mask.data(), 0, mask.size() * sizeof(float));
    for (int64_t il = 0; il < n_dec_layers_; ++il) {
        const size_t i = static_cast<size_t>(il);
        ggml_backend_tensor_set(kc_in[i], st.k_cross[i].data(), 0, st.k_cross[i].size() * sizeof(float));
        ggml_backend_tensor_set(vc_in[i], st.v_cross[i].data(), 0, st.v_cross[i].size() * sizeof(float));
        if (pos_start > 0) {
            const size_t nb = static_cast<size_t>(pos_start) * static_cast<size_t>(kv_dim) * sizeof(float);
            ggml_backend_tensor_set(ks_in[i], st.k_self[i].data(), 0, nb);
            ggml_backend_tensor_set(vs_in[i], st.v_self[i].data(), 0, nb);
        }
    }

    const bool ok = compute_graph_with_alloc(backend_, gf, alloc);
    std::vector<float> raw(static_cast<size_t>(n_vocab_) * n_dec, 0.0f);
    if (ok) {
        ggml_backend_tensor_get(logits, raw.data(), 0, raw.size() * sizeof(float));
        for (int64_t il = 0; il < n_dec_layers_; ++il) {
            const size_t i = static_cast<size_t>(il);
            const size_t off = static_cast<size_t>(pos_start) * static_cast<size_t>(kv_dim);
            const size_t nb  = static_cast<size_t>(n_dec) * static_cast<size_t>(kv_dim) * sizeof(float);
            ggml_backend_tensor_get(ks_new[i], st.k_self[i].data() + off, 0, nb);
            ggml_backend_tensor_get(vs_new[i], st.v_self[i].data() + off, 0, nb);
        }
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    if (!ok || !all_finite(raw.data(), raw.size())) {
        err = !ok ? "t5 decode compute failed" : "t5 decode produced non-finite logits";
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
    st.dec_pos = n_kv;
    if (all_logits) {
        last_logits_ = std::move(raw);
        out_view.n_rows = n_dec;
    } else {
        last_logits_.assign(raw.end() - static_cast<ptrdiff_t>(n_vocab_), raw.end());
        out_view.n_rows = 1;
    }
    out_view.struct_size = sizeof(zwaan_encdec_logits_view_t);
    out_view.abi_version = ZWAAN_ENCDEC_ABI_VERSION;
    out_view.data        = last_logits_.data();
    out_view.vocab_size  = static_cast<int32_t>(n_vocab_);
    out_view.dec_pos_end = n_kv;
    out_view.reserved    = 0;
    return ZWAAN_STATUS_OK;
}

zwaan_status_t EncDecRunner::rollback_decoder(zwaan_seq_id_t seq_id, zwaan_pos_t new_pos_len, std::string & err) {
    if (seq_id < 0 || seq_id >= n_seq_max_) { err = "seq_id out of range"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    auto & st = seqs_[static_cast<size_t>(seq_id)];
    if (!st.has_enc) { err = "no encoder state for seq_id"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    if (new_pos_len < 0 || new_pos_len > st.dec_pos) { err = "new_pos_len out of decoder range"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    // Immutable cross-KV is intentionally preserved; only decoder self-KV tail is cleared.
    const size_t kv_dim = static_cast<size_t>(n_head_kv_ * head_dim_);
    for (int64_t il = 0; il < n_dec_layers_; ++il) {
        const size_t i = static_cast<size_t>(il);
        const size_t beg = static_cast<size_t>(new_pos_len) * kv_dim;
        const size_t end = static_cast<size_t>(st.dec_pos) * kv_dim;
        std::fill(st.k_self[i].begin() + static_cast<ptrdiff_t>(beg), st.k_self[i].begin() + static_cast<ptrdiff_t>(end), 0.0f);
        std::fill(st.v_self[i].begin() + static_cast<ptrdiff_t>(beg), st.v_self[i].begin() + static_cast<ptrdiff_t>(end), 0.0f);
    }
    st.dec_pos = new_pos_len;
    return ZWAAN_STATUS_OK;
}

zwaan_status_t EncDecRunner::clear_encoder_state(zwaan_seq_id_t seq_id, std::string & err) {
    if (seq_id < 0 || seq_id >= n_seq_max_) { err = "seq_id out of range"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    auto & st = seqs_[static_cast<size_t>(seq_id)];
    st.has_enc = false;
    st.n_enc = 0;
    st.dec_pos = 0;
    st.k_cross.clear();
    st.v_cross.clear();
    for (auto & v : st.k_self) { std::fill(v.begin(), v.end(), 0.0f); }
    for (auto & v : st.v_self) { std::fill(v.begin(), v.end(), 0.0f); }
    return ZWAAN_STATUS_OK;
}

} // namespace zwaan::native::ext
