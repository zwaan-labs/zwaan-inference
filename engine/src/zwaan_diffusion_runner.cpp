// Zwaan Masked Diffusion LLM Runner (Z10F Wave 2.1, D-SUB-4f).
// Real non-causal bidirectional graphs for dream (shifted logits), llada, llada-moe, rnd1.
// Zero KV cache allocation.

#include "zwaan_diffusion_runner.h"
#include "zwaan_arch_ops.h"
#include "zwaan_ext_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace zwaan::native::ext {

namespace {

zwaan_diffusion_arch_t map_diff_arch(const std::string & nm) {
    if (nm == "dream")     { return ZWAAN_DIFFUSION_ARCH_DREAM; }
    if (nm == "llada")     { return ZWAAN_DIFFUSION_ARCH_LLADA; }
    if (nm == "llada-moe") { return ZWAAN_DIFFUSION_ARCH_LLADA_MOE; }
    if (nm == "rnd1")      { return ZWAAN_DIFFUSION_ARCH_RND1; }
    return ZWAAN_DIFFUSION_ARCH_UNKNOWN;
}

uint64_t splitmix64(uint64_t & s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

} // namespace

DiffusionRunner::~DiffusionRunner() {
    if (w_buf_)   { ggml_backend_buffer_free(w_buf_); }
    if (w_ctx_)   { ggml_free(w_ctx_); }
    if (backend_) { ggml_backend_free(backend_); }
}

zwaan_status_t DiffusionRunner::create(
        const std::string &                model_path,
        const zwaan_diffusion_params_t &   params,
        std::unique_ptr<DiffusionRunner> & out,
        std::string &                      err) {
    out.reset();
    std::unique_ptr<NativeGgufModel> gguf;
    auto gr = NativeGgufModel::open(model_path, LoaderOptions{}, gguf);
    if (!gr.ok() || !gguf) { err = gr.message.empty() ? "failed to open diffusion GGUF" : gr.message; return ZWAAN_STATUS_INTERNAL_ERROR; }

    const auto & m = gguf->metadata();
    const std::string & p = m.architecture;
    auto r = std::make_unique<DiffusionRunner>();
    r->arch_ = map_diff_arch(p);
    if (r->arch_ == ZWAAN_DIFFUSION_ARCH_UNKNOWN) {
        err = "unsupported diffusion architecture '" + p + "'";
        return ZWAAN_STATUS_UNSUPPORTED;
    }
    r->shift_logits_ = (r->arch_ == ZWAAN_DIFFUSION_ARCH_DREAM);
    r->is_moe_       = (r->arch_ == ZWAAN_DIFFUSION_ARCH_LLADA_MOE || r->arch_ == ZWAAN_DIFFUSION_ARCH_RND1);
    r->n_layers_     = m.block_count;
    r->n_embd_       = m.embedding_length;
    r->n_ff_         = m.feed_forward_length > 0 ? m.feed_forward_length : m.expert_ffn_length;
    r->n_head_       = m.head_count;
    r->n_head_kv_    = m.head_count_kv > 0 ? m.head_count_kv : m.head_count;
    r->head_dim_     = m.key_length > 0 ? m.key_length : (r->n_head_ > 0 ? r->n_embd_ / r->n_head_ : 0);
    r->n_vocab_      = m.vocab_size;
    r->n_ctx_train_  = m.context_length > 0 ? m.context_length : 512;
    r->rope_dim_     = m.rope_dim_count > 0 ? m.rope_dim_count : r->head_dim_;
    r->rope_base_    = m.rope_freq_base > 0.0f ? m.rope_freq_base : 10000.0f;
    r->rope_mode_    = (r->arch_ == ZWAAN_DIFFUSION_ARCH_LLADA) ? RopeMode::Normal : RopeMode::Neox;
    r->norm_eps_     = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-5f;
    r->n_expert_     = m.expert_count;
    r->n_exp_used_   = m.expert_used_count;
    r->n_threads_    = params.n_threads > 0 ? params.n_threads : 2;

    if (r->n_layers_ <= 0 || r->n_embd_ <= 0 || r->n_head_ <= 0 || r->head_dim_ <= 0 || r->n_vocab_ <= 0) {
        err = p + ": invalid diffusion metadata dimensions";
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (r->is_moe_ && (r->n_expert_ <= 0 || r->n_exp_used_ <= 0 || r->n_exp_used_ > r->n_expert_)) {
        err = p + ": invalid MoE expert_count/expert_used_count";
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (params.max_memory_bytes > 0 && gguf->total_tensor_bytes() > params.max_memory_bytes) {
        err = "diffusion weights exceed max_memory_bytes admission budget";
        return ZWAAN_STATUS_ADMISSION_REJECTED;
    }

    r->backend_ = init_ext_backend(params.n_gpu_layers, r->n_threads_, err);
    if (!r->backend_) { return ZWAAN_STATUS_INTERNAL_ERROR; }

    ggml_init_params gp{static_cast<size_t>(gguf->tensor_count() + 16) * ggml_tensor_overhead(), nullptr, true};
    r->w_ctx_ = ggml_init(gp);
    if (!r->w_ctx_) { err = "failed to init diffusion ggml context"; return ZWAAN_STATUS_OUT_OF_MEMORY; }

    std::vector<PendingTensor> pending;
    auto req = [&](const std::string & nm) { return create_weight_tensor(r->w_ctx_, *gguf, nm, true, pending, r->weight_bytes_, err); };
    auto opt = [&](const std::string & nm) { return create_weight_tensor(r->w_ctx_, *gguf, nm, false, pending, r->weight_bytes_, err); };

    r->tok_embd_    = req("token_embd.weight");
    r->output_norm_ = req("output_norm.weight");
    r->output_      = opt("output.weight");
    r->output_b_    = opt("output.bias");
    if (!r->output_) { r->output_ = r->tok_embd_; }
    if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }

    r->layers_.resize(static_cast<size_t>(r->n_layers_));
    for (int64_t il = 0; il < r->n_layers_; ++il) {
        auto & lw = r->layers_[static_cast<size_t>(il)];
        const std::string bp = "blk." + std::to_string(il) + ".";
        lw.attn_norm = req(bp + "attn_norm.weight");
        lw.wq = req(bp + "attn_q.weight"); lw.bq = opt(bp + "attn_q.bias");
        lw.wk = req(bp + "attn_k.weight"); lw.bk = opt(bp + "attn_k.bias");
        lw.wv = req(bp + "attn_v.weight"); lw.bv = opt(bp + "attn_v.bias");
        lw.wo = req(bp + "attn_output.weight"); lw.bo = opt(bp + "attn_output.bias");
        if (r->is_moe_) {
            lw.attn_q_norm = req(bp + "attn_q_norm.weight");
            lw.attn_k_norm = req(bp + "attn_k_norm.weight");
        }
        lw.ffn_norm = req(bp + "ffn_norm.weight");
        if (r->is_moe_) {
            lw.ffn_gate_inp  = req(bp + "ffn_gate_inp.weight");
            lw.ffn_gate_exps = req(bp + "ffn_gate_exps.weight");
            lw.ffn_up_exps   = req(bp + "ffn_up_exps.weight");
            lw.ffn_down_exps = req(bp + "ffn_down_exps.weight");
        } else {
            lw.ffn_gate = req(bp + "ffn_gate.weight"); lw.ffn_gate_b = opt(bp + "ffn_gate.bias");
            lw.ffn_up   = req(bp + "ffn_up.weight");   lw.ffn_up_b   = opt(bp + "ffn_up.bias");
            lw.ffn_down = req(bp + "ffn_down.weight"); lw.ffn_down_b = opt(bp + "ffn_down.bias");
        }
        if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }
    }
    if (!upload_pending_tensors(*gguf, pending, r->w_ctx_, r->backend_, r->w_buf_, err)) {
        return ZWAAN_STATUS_OUT_OF_MEMORY;
    }
    out = std::move(r);
    return ZWAAN_STATUS_OK;
}

void DiffusionRunner::fill_info(zwaan_diffusion_info_t & info) const {
    info.struct_size    = sizeof(zwaan_diffusion_info_t);
    info.abi_version    = ZWAAN_DIFFUSION_ABI_VERSION;
    info.arch           = static_cast<int32_t>(arch_);
    info.shift_logits   = shift_logits_ ? 1 : 0;
    info.n_layers       = static_cast<int32_t>(n_layers_);
    info.n_embd         = static_cast<int32_t>(n_embd_);
    info.n_vocab        = static_cast<int32_t>(n_vocab_);
    info.n_ctx_train    = static_cast<int32_t>(n_ctx_train_);
    info.kv_cache_bytes = 0; // stateless non-causal diffusion
    info.weight_bytes   = weight_bytes_;
}

zwaan_status_t DiffusionRunner::eval_logits(
        const zwaan_token_t * tokens,
        size_t                n_tokens,
        float *               out_logits,
        size_t                out_logits_len,
        std::string &         err) {
    if (!tokens || n_tokens == 0 || !out_logits) { err = "invalid diffusion inputs"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    const size_t need = n_tokens * static_cast<size_t>(n_vocab_);
    if (out_logits_len < need) { err = "out_logits buffer too small"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    for (size_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= n_vocab_) { err = "token ID out of vocab range"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    }
    const int32_t n_tok = static_cast<int32_t>(n_tokens);
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    const size_t meta_sz = static_cast<size_t>(256 + n_layers_ * 96) * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false);
    ggml_context * ctx = ggml_init({meta_sz, nullptr, true});
    if (!ctx) { err = "failed to init diffusion graph ctx"; return ZWAAN_STATUS_OUT_OF_MEMORY; }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    ggml_tensor * inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok); ggml_set_input(inp_tok);
    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok); ggml_set_input(inp_pos);
    ggml_tensor * inpL = ggml_get_rows(ctx, tok_embd_, inp_tok);

    for (int64_t il = 0; il < n_layers_; ++il) {
        const auto & lw = layers_[static_cast<size_t>(il)];
        ggml_tensor * cur = ops::build_norm(ctx, inpL, lw.attn_norm, nullptr, NormKind::RmsNorm, norm_eps_);
        ggml_tensor * q = ggml_mul_mat(ctx, lw.wq, cur); if (lw.bq) { q = ggml_add(ctx, q, lw.bq); }
        ggml_tensor * k = ggml_mul_mat(ctx, lw.wk, cur); if (lw.bk) { k = ggml_add(ctx, k, lw.bk); }
        ggml_tensor * v = ggml_mul_mat(ctx, lw.wv, cur); if (lw.bv) { v = ggml_add(ctx, v, lw.bv); }
        q = ggml_reshape_3d(ctx, q, head_dim_, n_head_, n_tok);
        k = ggml_reshape_3d(ctx, k, head_dim_, n_head_kv_, n_tok);
        v = ggml_reshape_3d(ctx, v, head_dim_, n_head_kv_, n_tok);
        if (lw.attn_q_norm) { q = ops::build_qk_norm(ctx, q, lw.attn_q_norm, NormKind::RmsNorm, norm_eps_, head_dim_, n_head_, n_tok); }
        if (lw.attn_k_norm) { k = ops::build_qk_norm(ctx, k, lw.attn_k_norm, NormKind::RmsNorm, norm_eps_, head_dim_, n_head_kv_, n_tok); }
        q = ops::build_rope(ctx, q, inp_pos, nullptr, rope_mode_, rope_dim_, n_ctx_train_, rope_base_, 1.0f);
        k = ops::build_rope(ctx, k, inp_pos, nullptr, rope_mode_, rope_dim_, n_ctx_train_, rope_base_, 1.0f);

        // Non-causal full bidirectional attention (no mask, zero KV cache).
        ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k, head_dim_, n_head_kv_, n_tok, 1), 0, 2, 1, 3),
                                             ggml_permute(ctx, ggml_reshape_4d(ctx, q, head_dim_, n_head_, n_tok, 1), 0, 2, 1, 3));
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx, kq, nullptr, kq_scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v, head_dim_, n_head_kv_, n_tok, 1), 0, 2, 1, 3))), kq);
        ggml_tensor * attn = ggml_mul_mat(ctx, lw.wo, ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), head_dim_ * n_head_, n_tok));
        if (lw.bo) { attn = ggml_add(ctx, attn, lw.bo); }
        ggml_tensor * f_in = ggml_add(ctx, attn, inpL);
        ggml_tensor * fn = ops::build_norm(ctx, f_in, lw.ffn_norm, nullptr, NormKind::RmsNorm, norm_eps_);
        ggml_tensor * fo = is_moe_
            ? build_ext_softmax_moe(ctx, gf, fn, lw.ffn_gate_inp, lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps, n_expert_, n_exp_used_, false)
            : ops::build_dense_ffn(ctx, fn, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b, lw.ffn_down, lw.ffn_down_b, FfnActivation::SwiGlu, static_cast<int32_t>(il));
        inpL = ggml_add(ctx, fo, f_in);
    }
    ggml_tensor * out_n = ops::build_norm(ctx, inpL, output_norm_, nullptr, NormKind::RmsNorm, norm_eps_);
    ggml_tensor * logits = ggml_mul_mat(ctx, output_, out_n);
    if (output_b_) { logits = ggml_add(ctx, logits, output_b_); }
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    ggml_gallocr_t alloc = nullptr;
    if (!build_ext_eval_graph(ctx, gf, backend_, alloc)) { ggml_free(ctx); err = "diffusion graph alloc failed"; return ZWAAN_STATUS_OUT_OF_MEMORY; }
    std::vector<int32_t> pos(n_tokens);
    for (size_t i = 0; i < n_tokens; ++i) { pos[i] = static_cast<int32_t>(i); }
    ggml_backend_tensor_set(inp_tok, tokens, 0, n_tokens * sizeof(int32_t));
    ggml_backend_tensor_set(inp_pos, pos.data(), 0, n_tokens * sizeof(int32_t));

    const bool ok = compute_graph_with_alloc(backend_, gf, alloc);
    std::vector<float> raw(need, 0.0f);
    if (ok) { ggml_backend_tensor_get(logits, raw.data(), 0, need * sizeof(float)); }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    if (!ok) { err = "diffusion compute failed"; return ZWAAN_STATUS_INTERNAL_ERROR; }
    for (float v : raw) {
        if (!std::isfinite(v)) { err = "diffusion produced non-finite logits"; return ZWAAN_STATUS_INTERNAL_ERROR; }
    }

    if (shift_logits_) {
        // Dream shifts logits right by 1 position: prediction for pos i comes from row i - 1.
        std::memcpy(out_logits, raw.data(), static_cast<size_t>(n_vocab_) * sizeof(float));
        if (n_tokens > 1) {
            std::memcpy(out_logits + n_vocab_, raw.data(), (n_tokens - 1) * static_cast<size_t>(n_vocab_) * sizeof(float));
        }
    } else {
        std::memcpy(out_logits, raw.data(), need * sizeof(float));
    }
    return ZWAAN_STATUS_OK;
}

zwaan_status_t DiffusionRunner::step(
        const zwaan_diffusion_step_params_t & params,
        zwaan_diffusion_step_result_t &       out_result,
        std::string &                         err) {
    if (!params.canvas_tokens || params.n_tokens == 0 || params.unmask_count < 0) {
        err = "invalid diffusion step parameters";
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    const size_t nv = static_cast<size_t>(n_vocab_);
    step_logits_.resize(params.n_tokens * nv);
    auto st = eval_logits(params.canvas_tokens, params.n_tokens, step_logits_.data(), step_logits_.size(), err);
    if (st != ZWAAN_STATUS_OK) { return st; }

    struct Cand { size_t pos; zwaan_token_t tok; float conf; };
    std::vector<Cand> masked;
    uint64_t rng = params.seed;
    for (size_t i = 0; i < params.n_tokens; ++i) {
        if (params.out_confidence) { params.out_confidence[i] = 1.0f; }
        if (params.canvas_tokens[i] != params.mask_token_id) { continue; }
        const float * row = step_logits_.data() + i * nv;
        float mx = row[0];
        size_t best_id = 0;
        for (size_t v = 1; v < nv; ++v) {
            if (row[v] > mx) { mx = row[v]; best_id = v; }
        }
        double sum_e = 0.0;
        const float inv_t = (params.temperature > 0.0f) ? (1.0f / params.temperature) : 1.0f;
        for (size_t v = 0; v < nv; ++v) { sum_e += std::exp(static_cast<double>((row[v] - mx) * inv_t)); }
        zwaan_token_t chosen = static_cast<zwaan_token_t>(best_id);
        float conf = (sum_e > 0.0) ? static_cast<float>(1.0 / sum_e) : 0.0f;
        if (params.temperature > 0.0f && sum_e > 0.0) {
            const double u = static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0) * sum_e;
            double acc = 0.0;
            for (size_t v = 0; v < nv; ++v) {
                const double pv = std::exp(static_cast<double>((row[v] - mx) * inv_t));
                acc += pv;
                if (acc >= u || v + 1 == nv) {
                    chosen = static_cast<zwaan_token_t>(v);
                    conf = static_cast<float>(pv / sum_e);
                    break;
                }
            }
        }
        if (params.out_confidence) { params.out_confidence[i] = conf; }
        masked.push_back(Cand{i, chosen, conf});
    }

    std::stable_sort(masked.begin(), masked.end(), [](const Cand & a, const Cand & b) {
        return a.conf > b.conf;
    });
    const size_t n_unmask = std::min<size_t>(masked.size(), static_cast<size_t>(params.unmask_count));
    for (size_t k = 0; k < n_unmask; ++k) {
        params.canvas_tokens[masked[k].pos] = masked[k].tok;
    }
    out_result.struct_size     = sizeof(zwaan_diffusion_step_result_t);
    out_result.abi_version     = ZWAAN_DIFFUSION_ABI_VERSION;
    out_result.unmasked_now    = static_cast<int32_t>(n_unmask);
    out_result.remaining_masks = static_cast<int32_t>(masked.size() - n_unmask);
    return ZWAAN_STATUS_OK;
}

} // namespace zwaan::native::ext
