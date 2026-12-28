// Zwaan Unified Bidirectional Encoder / Embedding / Reranker Runner (Z10F Wave 2.1, D-ABI-1).
// Real pure-libggml graphs for all 13 encoder architectures; zero KV cache.

#include "zwaan_encoder_runner.h"
#include "zwaan_arch_ops.h"
#include "zwaan_ext_common.h"
#include "zwaan_rel_pos_ops.h"
#include "zwaan_ssm_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native::ext {

namespace {

zwaan_encode_arch_t map_encode_arch(const std::string & name, ArchKind & out_kind) {
    if (name == "bert")             { out_kind = ArchKind::Bert;            return ZWAAN_ENCODE_ARCH_BERT; }
    if (name == "modern-bert")      { out_kind = ArchKind::ModernBert;      return ZWAAN_ENCODE_ARCH_MODERN_BERT; }
    if (name == "nomic-bert")       { out_kind = ArchKind::NomicBert;       return ZWAAN_ENCODE_ARCH_NOMIC_BERT; }
    if (name == "jina-bert-v2")     { out_kind = ArchKind::JinaBertV2;      return ZWAAN_ENCODE_ARCH_JINA_BERT_V2; }
    if (name == "gritlm")           { out_kind = ArchKind::GritLm;          return ZWAAN_ENCODE_ARCH_GRITLM; }
    if (name == "eurobert")         { out_kind = ArchKind::EuroBert;        return ZWAAN_ENCODE_ARCH_EUROBERT; }
    if (name == "neo-bert")         { out_kind = ArchKind::NeoBert;         return ZWAAN_ENCODE_ARCH_NEO_BERT; }
    if (name == "llama-embed")      { out_kind = ArchKind::LlamaEmbed;      return ZWAAN_ENCODE_ARCH_LLAMA_EMBED; }
    if (name == "gemma-embedding")  { out_kind = ArchKind::GemmaEmbedding;  return ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING; }
    if (name == "gemma-embedding2") { out_kind = ArchKind::GemmaEmbedding2; return ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING2; }
    if (name == "nomic-bert-moe")   { out_kind = ArchKind::NomicBertMoe;    return ZWAAN_ENCODE_ARCH_NOMIC_BERT_MOE; }
    if (name == "jina-bert-v3")     { out_kind = ArchKind::JinaBertV3;      return ZWAAN_ENCODE_ARCH_JINA_BERT_V3; }
    if (name == "t5encoder")        { out_kind = ArchKind::T5Encoder;       return ZWAAN_ENCODE_ARCH_T5_ENCODER; }
    out_kind = ArchKind::Unsupported;
    return ZWAAN_ENCODE_ARCH_UNKNOWN;
}

ggml_tensor * apply_lora(
        ggml_context * ctx,
        ggml_tensor *  base_out,
        ggml_tensor *  x,
        const std::unordered_map<std::string, EncLoraPair> & loras,
        const std::string & name,
        float scale) {
    if (scale == 0.0f || loras.empty()) { return base_out; }
    auto it = loras.find(name);
    if (it == loras.end() || !it->second.a || !it->second.b) { return base_out; }
    ggml_tensor * delta = ggml_mul_mat(ctx, it->second.b, ggml_mul_mat(ctx, it->second.a, x));
    return ggml_add(ctx, base_out, ggml_scale(ctx, delta, scale));
}

bool finite_check(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
    }
    return true;
}

} // namespace

EncoderRunner::~EncoderRunner() {
    if (lora_buf_) { ggml_backend_buffer_free(lora_buf_); }
    if (lora_ctx_) { ggml_free(lora_ctx_); }
    if (w_buf_)    { ggml_backend_buffer_free(w_buf_); }
    if (w_ctx_)    { ggml_free(w_ctx_); }
    if (backend_)  { ggml_backend_free(backend_); }
}

zwaan_status_t EncoderRunner::create(
        const std::string &              model_path,
        const zwaan_encode_params_t &    params,
        std::unique_ptr<EncoderRunner> & out,
        std::string &                    err) {
    out.reset();
    std::unique_ptr<NativeGgufModel> gguf;
    LoaderOptions lo{};
    lo.map_tensors = true;
    auto gr = NativeGgufModel::open(model_path, lo, gguf);
    if (!gr.ok() || !gguf) { err = gr.message.empty() ? "failed to open encoder GGUF" : gr.message; return ZWAAN_STATUS_INTERNAL_ERROR; }

    auto r = std::make_unique<EncoderRunner>();
    const auto & m = gguf->metadata();
    const std::string & p = m.architecture;
    r->arch_ = map_encode_arch(p, r->kind_);
    if (r->arch_ == ZWAAN_ENCODE_ARCH_UNKNOWN) {
        err = "unsupported encoder architecture '" + p + "'";
        return ZWAAN_STATUS_UNSUPPORTED;
    }

    // Some HF ModernBERT GGUFs label general.architecture="bert" while shipping ModernBERT tensors
    // (including custom enc.<il>.* layout) and/or modern-bert.* / modernbert.* metadata keys.
    const bool enc_dot_layout =
        gguf->find_tensor("enc.0.attn.q.weight") != nullptr ||
        gguf->find_tensor("enc.0.attn.qkv.weight") != nullptr ||
        gguf->find_tensor("enc.0.ln2.weight") != nullptr;
    std::vector<std::string> alt_ps;
    if (r->arch_ == ZWAAN_ENCODE_ARCH_BERT) {
        alt_ps = {"modern-bert", "modernbert"};
        const bool mb_tensors = enc_dot_layout ||
                                (!gguf->find_tensor("position_embd.weight") &&
                                 (gguf->find_tensor("blk.0.attn_qkv.weight") ||
                                  (gguf->find_tensor("blk.0.ffn_norm.weight") && !gguf->find_tensor("blk.0.attn_output_norm.weight"))));
        const bool mb_keys = gguf->has_kv("modern-bert.block_count") || gguf->has_kv("modernbert.block_count") ||
                             gguf->has_kv("modern-bert.attention.head_count") || gguf->has_kv("modernbert.attention.head_count");
        if (mb_tensors || mb_keys) {
            r->arch_ = ZWAAN_ENCODE_ARCH_MODERN_BERT;
            r->kind_ = ArchKind::ModernBert;
        }
    } else if (r->arch_ == ZWAAN_ENCODE_ARCH_MODERN_BERT) {
        alt_ps = {"modernbert", "modern-bert", "bert", "gte-modernbert", "encoder", "enc"};
    }

    auto kv_i64_or_arr = [&](const std::string & key) -> std::optional<int64_t> {
        if (auto v = gguf->kv_i64(key)) { return v; }
        if (auto a = gguf->kv_i64_array(key); a && !a->empty()) { return a->front(); }
        return std::nullopt;
    };
    auto kv_i64_meta = [&](const char * suffix) -> std::optional<int64_t> {
        if (auto v = kv_i64_or_arr(p + "." + suffix)) { return v; }
        for (const auto & ap : alt_ps) {
            if (auto v = kv_i64_or_arr(ap + "." + suffix)) { return v; }
        }
        return std::nullopt;
    };
    auto kv_f64_meta = [&](const char * suffix) -> std::optional<double> {
        if (auto v = gguf->kv_f64(p + "." + suffix)) { return v; }
        for (const auto & ap : alt_ps) {
            if (auto v = gguf->kv_f64(ap + "." + suffix)) { return v; }
        }
        return std::nullopt;
    };

    r->n_layers_    = m.block_count > 0 ? m.block_count : kv_i64_meta("block_count").value_or(0);
    if (r->n_layers_ <= 0) {
        int64_t cnt = 0;
        if (enc_dot_layout) {
            while (gguf->find_tensor("enc." + std::to_string(cnt) + ".attn.q.weight") ||
                   gguf->find_tensor("enc." + std::to_string(cnt) + ".attn.qkv.weight") ||
                   gguf->find_tensor("enc." + std::to_string(cnt) + ".attn.out.weight")) {
                ++cnt;
            }
        } else {
            const std::string lp_pfx = r->arch_ == ZWAAN_ENCODE_ARCH_T5_ENCODER ? "enc.blk." : "blk.";
            while (gguf->find_tensor(lp_pfx + std::to_string(cnt) + ".attn_output.weight") ||
                   gguf->find_tensor(lp_pfx + std::to_string(cnt) + ".attn_o.weight") ||
                   gguf->find_tensor(lp_pfx + std::to_string(cnt) + ".attn_qkv.weight")) {
                ++cnt;
            }
        }
        r->n_layers_ = cnt;
    }
    const TensorDesc * tok_td = gguf->find_tensor("token_embd.weight");
    const TensorDesc * embd_ln_td = gguf->find_tensor("embd_ln.weight");
    auto find_first_tensor = [&](std::initializer_list<const char *> names) -> const TensorDesc * {
        for (const char * nm : names) {
            if (const TensorDesc * td = gguf->find_tensor(nm)) { return td; }
        }
        return nullptr;
    };
    const TensorDesc * ffn_d0 = gguf->find_tensor((r->arch_ == ZWAAN_ENCODE_ARCH_T5_ENCODER ? "enc." : "") + std::string("blk.0.ffn_down.weight"));
    if (!ffn_d0 && enc_dot_layout) {
        ffn_d0 = find_first_tensor({
            "enc.0.ffn_down.weight", "enc.0.ffn.down.weight",
            "enc.0.mlp.down.weight", "enc.0.mlp.Wo.weight", "enc.0.mlp.w2.weight"
        });
    }
    const TensorDesc * ffn_g0 = enc_dot_layout ? find_first_tensor({
        "enc.0.ffn_gate.weight", "enc.0.ffn.gate.weight", "enc.0.mlp.gate.weight",
        "enc.0.ffn_up.weight", "enc.0.ffn.up.weight", "enc.0.mlp.up.weight",
        "enc.0.mlp.Wi.weight", "enc.0.mlp.w1.weight"
    }) : nullptr;
    const bool ffn_g0_is_fused_wi = ffn_g0 && (ffn_g0->name.find("Wi") != std::string::npos);
    r->n_embd_      = m.embedding_length > 0 ? m.embedding_length
                    : kv_i64_meta("embedding_length").value_or(tok_td ? tok_td->ne[0] : (embd_ln_td ? embd_ln_td->ne[0] : 0));
    r->n_ff_        = m.feed_forward_length > 0 ? m.feed_forward_length
                    : kv_i64_meta("feed_forward_length").value_or(
                        ffn_d0 ? ffn_d0->ne[0]
                               : (ffn_g0 ? (ffn_g0_is_fused_wi ? ffn_g0->ne[1] / 2 : ffn_g0->ne[1]) : 0));
    r->n_head_      = m.head_count > 0 ? m.head_count
                    : kv_i64_meta("attention.head_count").value_or(
                        kv_i64_meta("head_count").value_or(kv_i64_meta("num_attention_heads").value_or(
                            kv_i64_meta("n_head").value_or(0))));
    const int64_t kv_hkv = kv_i64_meta("attention.head_count_kv").value_or(
        kv_i64_meta("num_key_value_heads").value_or(0));
    r->n_head_kv_   = m.head_count_kv > 0 ? m.head_count_kv : (kv_hkv > 0 ? kv_hkv : r->n_head_);
    const int64_t kv_hd = kv_i64_meta("attention.key_length").value_or(
        kv_i64_meta("key_length").value_or(kv_i64_meta("head_dim").value_or(0)));
    r->head_dim_    = kv_hd > 0 ? kv_hd
                    : (m.key_length > 0 ? m.key_length
                    : (r->n_head_ > 0 ? r->n_embd_ / r->n_head_ : 0));
    if (r->n_head_ <= 0 && r->head_dim_ > 0 && r->n_embd_ > 0 && (r->n_embd_ % r->head_dim_) == 0) {
        r->n_head_ = r->n_embd_ / r->head_dim_;
        if (r->n_head_kv_ <= 0) { r->n_head_kv_ = r->n_head_; }
    }
    r->n_vocab_     = m.vocab_size > 0 ? m.vocab_size
                    : kv_i64_meta("vocab_size").value_or(tok_td ? tok_td->ne[1] : 0);
    r->n_ctx_train_ = m.context_length > 0 ? m.context_length : kv_i64_meta("context_length").value_or(512);
    r->n_ctx_max_   = params.n_ctx_max > 0 ? params.n_ctx_max : std::min<int64_t>(r->n_ctx_train_, 4096);
    r->n_embd_out_  = kv_i64_meta("embedding_length_out").value_or(r->n_embd_);
    r->n_embd_ple_  = m.embd_length_per_layer;
    r->swa_window_  = m.sliding_window > 0 ? m.sliding_window : kv_i64_meta("attention.sliding_window").value_or(0);
    r->n_rel_bkts_  = kv_i64_meta("attention.relative_buckets_count").value_or(32);
    r->n_expert_    = m.expert_count;
    r->n_exp_used_  = m.expert_used_count;
    r->moe_every_   = kv_i64_meta("moe_every_n_layers").value_or(0);
    r->n_threads_   = params.n_threads > 0 ? params.n_threads : 2;
    r->rope_base_   = m.rope_freq_base > 0.0f ? m.rope_freq_base : static_cast<float>(kv_f64_meta("rope.freq_base").value_or(10000.0));
    r->rope_base_swa_ = m.rope_freq_base_swa > 0.0f ? m.rope_freq_base_swa : static_cast<float>(kv_f64_meta("rope.freq_base_swa").value_or(r->rope_base_));
    const float ln_eps  = m.layer_norm_eps > 0.0f ? m.layer_norm_eps : static_cast<float>(kv_f64_meta("attention.layer_norm_epsilon").value_or(0.0));
    const float rms_eps = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : static_cast<float>(kv_f64_meta("attention.layer_norm_rms_epsilon").value_or(0.0));
    r->norm_eps_    = ln_eps > 0.0f ? ln_eps : (rms_eps > 0.0f ? rms_eps : 1e-6f);

    if (r->n_layers_ <= 0 || r->n_embd_ <= 0 || r->n_ff_ <= 0 || r->n_head_ <= 0 ||
        r->head_dim_ <= 0 || r->n_vocab_ <= 0 || r->n_head_kv_ <= 0 || (r->n_head_ % r->n_head_kv_) != 0) {
        std::string tsamp;
        const auto & all_t = gguf->tensors();
        size_t shown = 0;
        for (const auto & td : all_t) {
            if (td.name.rfind("tokenizer.", 0) == 0) { continue; }
            if (enc_dot_layout && td.name.rfind("enc.", 0) == 0 && td.name.rfind("enc.0.", 0) != 0) { continue; }
            if (shown > 0) { tsamp += ","; }
            tsamp += td.name;
            if (++shown >= 12u) { break; }
        }
        std::string missing;
        auto mark_missing = [&](bool bad, const char * k) {
            if (bad) { if (!missing.empty()) { missing += ","; } missing += k; }
        };
        mark_missing(r->n_layers_ <= 0, "block_count");
        mark_missing(r->n_embd_ <= 0, "embedding_length");
        mark_missing(r->n_ff_ <= 0, "feed_forward_length");
        mark_missing(r->n_head_ <= 0, "attention.head_count");
        mark_missing(r->head_dim_ <= 0, "attention.key_length");
        mark_missing(r->n_vocab_ <= 0, "vocab_size");
        err = p + ": invalid encoder metadata dimensions (nl=" + std::to_string(r->n_layers_) +
              ", ne=" + std::to_string(r->n_embd_) + ", nf=" + std::to_string(r->n_ff_) +
              ", nh=" + std::to_string(r->n_head_) + ", hkv=" + std::to_string(r->n_head_kv_) +
              ", hd=" + std::to_string(r->head_dim_) + ", nv=" + std::to_string(r->n_vocab_) +
              ", missing=[" + missing + "]" +
              ", nt=" + std::to_string(all_t.size()) + ", t=[" + tsamp + "])";
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }

    const int64_t pool_id = kv_i64_meta("pooling_type").value_or(1);
    r->default_pool_ = (pool_id >= 0 && pool_id <= 4) ? static_cast<int32_t>(pool_id) : ZWAAN_POOLING_MEAN;
    r->attn_scale_ = 1.0f / std::sqrt(static_cast<float>(r->head_dim_));
    r->is_swa_.assign(static_cast<size_t>(r->n_layers_), 0u);

    switch (r->arch_) {
        case ZWAAN_ENCODE_ARCH_BERT:
            r->use_pos_ = true; r->pre_norm_ = false; r->norm_kind_ = NormKind::LayerNorm; r->ffn_act_ = FfnActivation::GeGlu; break;
        case ZWAAN_ENCODE_ARCH_MODERN_BERT:
            r->use_rope_ = true; r->pre_norm_ = true; r->norm_bias_ = false; r->norm_kind_ = NormKind::LayerNorm;
            r->ffn_act_ = FfnActivation::GeGluErf; r->ffn_gated_ = true; break;
        case ZWAAN_ENCODE_ARCH_NOMIC_BERT:
            r->use_rope_ = true; r->pre_norm_ = false; r->norm_kind_ = NormKind::LayerNorm;
            r->ffn_act_ = FfnActivation::SwiGlu; r->ffn_gated_ = true; break;
        case ZWAAN_ENCODE_ARCH_JINA_BERT_V2:
            r->use_alibi_ = true; r->pre_norm_ = false; r->norm_kind_ = NormKind::LayerNorm; r->ffn_act_ = FfnActivation::GeGlu; break;
        case ZWAAN_ENCODE_ARCH_GRITLM:
        case ZWAAN_ENCODE_ARCH_EUROBERT:
        case ZWAAN_ENCODE_ARCH_LLAMA_EMBED:
            r->use_rope_ = true; r->pre_norm_ = true; r->norm_bias_ = false; r->norm_kind_ = NormKind::RmsNorm;
            r->ffn_act_ = FfnActivation::SwiGlu; r->ffn_gated_ = true; break;
        case ZWAAN_ENCODE_ARCH_NEO_BERT:
            r->use_rope_ = true; r->pre_norm_ = true; r->norm_bias_ = false; r->norm_kind_ = NormKind::RmsNorm;
            r->ffn_act_ = FfnActivation::SwiGlu; r->ffn_gated_ = true; break;
        case ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING:
            r->use_rope_ = true; r->pre_norm_ = true; r->norm_bias_ = false; r->norm_kind_ = NormKind::RmsNorm;
            r->ffn_act_ = FfnActivation::GeGlu; r->scale_embd_ = true; break;
        case ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING2:
            r->use_rope_ = true; r->pre_norm_ = true; r->norm_bias_ = false; r->norm_kind_ = NormKind::RmsNorm;
            r->ffn_act_ = FfnActivation::GeGlu; r->scale_embd_ = true; r->attn_scale_ = 1.0f;
            if (r->n_embd_ple_ <= 0) { err = "gemma-embedding2 requires embedding_length_per_layer > 0"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
            break;
        case ZWAAN_ENCODE_ARCH_NOMIC_BERT_MOE:
            r->use_rope_ = true; r->pre_norm_ = false; r->norm_kind_ = NormKind::LayerNorm; r->ffn_act_ = FfnActivation::GeGlu;
            if (r->n_expert_ <= 0 || r->n_exp_used_ <= 0 || r->n_exp_used_ > r->n_expert_) {
                err = "nomic-bert-moe requires valid expert_count/expert_used_count"; return ZWAAN_STATUS_INVALID_ARGUMENT;
            }
            break;
        case ZWAAN_ENCODE_ARCH_JINA_BERT_V3:
            r->use_alibi_ = true; r->pre_norm_ = false; r->norm_kind_ = NormKind::LayerNorm; r->ffn_act_ = FfnActivation::GeGlu; break;
        case ZWAAN_ENCODE_ARCH_T5_ENCODER:
            r->is_t5_enc_ = true; r->use_rel_b_ = true; r->pre_norm_ = true; r->norm_bias_ = false;
            r->norm_kind_ = NormKind::RmsNorm; r->ffn_act_ = FfnActivation::GeGlu; r->attn_scale_ = 1.0f; break;
        default: break;
    }

    if (r->swa_window_ > 0) {
        auto swa_pat = m.sliding_window_pattern;
        if (swa_pat.empty()) {
            for (const auto & ap : alt_ps) {
                if (auto a = gguf->kv_i64_array(ap + ".attention.sliding_window_pattern")) {
                    swa_pat = std::move(*a);
                    break;
                }
            }
        }
        for (int64_t il = 0; il < r->n_layers_; ++il) {
            const size_t i = static_cast<size_t>(il);
            if (!swa_pat.empty()) {
                r->is_swa_[i] = (i < swa_pat.size()) ? (swa_pat[i] != 0 ? 1u : 0u) : 0u;
            } else if (r->arch_ == ZWAAN_ENCODE_ARCH_MODERN_BERT) {
                r->is_swa_[i] = (il % 3) != 0 ? 1u : 0u; // modern-bert.cpp:11
            }
        }
    }

    // Fail-closed memory admission check before allocating weight buffer.
    if (params.max_memory_bytes > 0 && gguf->total_tensor_bytes() > params.max_memory_bytes) {
        err = "encoder weights exceed max_memory_bytes admission budget";
        return ZWAAN_STATUS_ADMISSION_REJECTED;
    }

    r->backend_ = init_ext_backend(params.n_gpu_layers, r->n_threads_, err);
    if (!r->backend_) { return ZWAAN_STATUS_INTERNAL_ERROR; }

    const size_t meta_sz = static_cast<size_t>(gguf->tensor_count() + 16) * ggml_tensor_overhead();
    ggml_init_params gp{meta_sz, nullptr, true};
    r->w_ctx_ = ggml_init(gp);
    if (!r->w_ctx_) { err = "failed to init encoder ggml context"; return ZWAAN_STATUS_OUT_OF_MEMORY; }

    std::vector<PendingTensor> pending;
    auto req = [&](const std::string & nm) { return create_weight_tensor(r->w_ctx_, *gguf, nm, true, pending, r->weight_bytes_, err); };
    auto opt = [&](const std::string & nm) { return create_weight_tensor(r->w_ctx_, *gguf, nm, false, pending, r->weight_bytes_, err); };

    r->tok_embd_ = req("token_embd.weight");
    if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }
    r->pos_embd_   = opt("position_embd.weight");
    r->type_embd_  = opt("token_types.weight");
    r->tok_norm_   = opt("token_embd_norm.weight");
    if (!r->tok_norm_) { r->tok_norm_ = opt("embd_ln.weight"); }
    r->tok_norm_b_ = opt("token_embd_norm.bias");
    if (!r->tok_norm_b_) { r->tok_norm_b_ = opt("embd_ln.bias"); }
    r->output_norm_ = opt(r->is_t5_enc_ || r->arch_ == ZWAAN_ENCODE_ARCH_NEO_BERT ? "enc.output_norm.weight" : "output_norm.weight");
    if (!r->output_norm_) { r->output_norm_ = opt("output_norm.weight"); }
    if (!r->output_norm_) { r->output_norm_ = opt("final_norm.weight"); }
    r->output_     = opt("output.weight");
    r->dense_2_    = opt("dense_2.weight");
    r->dense_3_    = opt("dense_3.weight");
    r->cls_        = opt("cls.weight");
    r->cls_b_      = opt("cls.bias");
    r->cls_out_    = opt("cls_out.weight");
    r->cls_out_b_  = opt("cls_out.bias");
    if (r->arch_ == ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING2) {
        r->ple_proj_ = req("per_layer_model_proj.weight");
        r->ple_norm_ = req("per_layer_proj_norm.weight");
        if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }
    }

    r->layers_.resize(static_cast<size_t>(r->n_layers_));
    for (int64_t il = 0; il < r->n_layers_; ++il) {
        auto & lw = r->layers_[static_cast<size_t>(il)];
        const std::string bp = "blk." + std::to_string(il) + ".";
        const std::string ep = r->is_t5_enc_ ? ("enc." + bp) : bp;
        if (enc_dot_layout) {
            const std::string mp = "enc." + std::to_string(il) + ".";
            lw.attn_norm = opt(mp + "ln1.weight");
            if (!lw.attn_norm) { lw.attn_norm = opt(mp + "attn_norm.weight"); }
            lw.attn_norm_b = opt(mp + "ln1.bias");
            if (!lw.attn_norm_b) { lw.attn_norm_b = opt(mp + "attn_norm.bias"); }
            lw.wqkv = opt(mp + "attn.qkv.weight");
            lw.bqkv = opt(mp + "attn.qkv.bias");
            if (!lw.wqkv) {
                lw.wq = req(mp + "attn.q.weight"); lw.bq = opt(mp + "attn.q.bias");
                lw.wk = req(mp + "attn.k.weight"); lw.bk = opt(mp + "attn.k.bias");
                lw.wv = req(mp + "attn.v.weight"); lw.bv = opt(mp + "attn.v.bias");
            }
            lw.wo = req(mp + "attn.out.weight"); lw.bo = opt(mp + "attn.out.bias");
            lw.ffn_norm = opt(mp + "ffn_norm.weight");
            if (!lw.ffn_norm) { lw.ffn_norm = opt(mp + "ln2.weight"); }
            lw.ffn_norm_b = opt(mp + "ffn_norm.bias");
            if (!lw.ffn_norm_b) { lw.ffn_norm_b = opt(mp + "ln2.bias"); }
            lw.ffn_gate   = opt(mp + "ffn_gate.weight");
            if (!lw.ffn_gate) { lw.ffn_gate = opt(mp + "ffn.gate.weight"); }
            if (!lw.ffn_gate) { lw.ffn_gate = opt(mp + "mlp.gate.weight"); }
            lw.ffn_up     = opt(mp + "ffn_up.weight");
            if (!lw.ffn_up) { lw.ffn_up = opt(mp + "ffn.up.weight"); }
            if (!lw.ffn_up) { lw.ffn_up = opt(mp + "mlp.up.weight"); }
            if (!lw.ffn_up) { lw.ffn_up = opt(mp + "mlp.Wi.weight"); }
            if (!lw.ffn_up) { lw.ffn_up = opt(mp + "mlp.w1.weight"); }
            if (!lw.ffn_up && err.empty()) { lw.ffn_up = req(mp + "ffn_up.weight"); }
            lw.ffn_up_b   = opt(mp + "ffn_up.bias");
            if (!lw.ffn_up_b) { lw.ffn_up_b = opt(mp + "mlp.up.bias"); }
            if (!lw.ffn_up_b) { lw.ffn_up_b = opt(mp + "mlp.Wi.bias"); }
            lw.ffn_down   = opt(mp + "ffn_down.weight");
            if (!lw.ffn_down) { lw.ffn_down = opt(mp + "ffn.down.weight"); }
            if (!lw.ffn_down) { lw.ffn_down = opt(mp + "mlp.down.weight"); }
            if (!lw.ffn_down) { lw.ffn_down = opt(mp + "mlp.Wo.weight"); }
            if (!lw.ffn_down) { lw.ffn_down = opt(mp + "mlp.w2.weight"); }
            if (!lw.ffn_down && err.empty()) { lw.ffn_down = req(mp + "ffn_down.weight"); }
            lw.ffn_down_b = opt(mp + "ffn_down.bias");
            if (!lw.ffn_down_b) { lw.ffn_down_b = opt(mp + "mlp.down.bias"); }
            if (!lw.ffn_down_b) { lw.ffn_down_b = opt(mp + "mlp.Wo.bias"); }
            if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }
            continue;
        }
        lw.attn_norm   = opt(ep + "attn_norm.weight");
        lw.attn_norm_b = opt(ep + "attn_norm.bias");
        lw.attn_out_norm   = opt(ep + "attn_output_norm.weight");
        lw.attn_out_norm_b = opt(ep + "attn_output_norm.bias");
        lw.attn_post_norm  = opt(ep + "post_attention_norm.weight");
        lw.wqkv = opt(ep + "attn_qkv.weight");
        lw.bqkv = opt(ep + "attn_qkv.bias");
        if (!lw.wqkv) {
            lw.wq = req(ep + "attn_q.weight"); lw.bq = opt(ep + "attn_q.bias");
            lw.wk = req(ep + "attn_k.weight"); lw.bk = opt(ep + "attn_k.bias");
            lw.wv = req(ep + "attn_v.weight"); lw.bv = opt(ep + "attn_v.bias");
        }
        if (r->is_t5_enc_) {
            lw.wo = opt(ep + "attn_o.weight");
            if (!lw.wo && err.empty()) { lw.wo = req(ep + "attn_output.weight"); }
            lw.bo = opt(ep + "attn_o.bias");
            if (!lw.bo && err.empty()) { lw.bo = opt(ep + "attn_output.bias"); }
        } else {
            lw.wo = req(ep + "attn_output.weight"); lw.bo = opt(ep + "attn_output.bias");
        }
        lw.attn_q_norm = opt(ep + "attn_q_norm.weight"); lw.attn_q_norm_b = opt(ep + "attn_q_norm.bias");
        lw.attn_k_norm = opt(ep + "attn_k_norm.weight"); lw.attn_k_norm_b = opt(ep + "attn_k_norm.bias");
        lw.attn_rel_b  = opt(ep + "attn_rel_b.weight");
        lw.ffn_norm    = opt(ep + "ffn_norm.weight");
        lw.ffn_norm_b  = opt(ep + "ffn_norm.bias");
        lw.ffn_post_norm = opt(ep + "post_ffw_norm.weight");
        lw.layer_out_norm   = opt(ep + "layer_output_norm.weight");
        lw.layer_out_norm_b = opt(ep + "layer_output_norm.bias");

        const bool is_moe_layer = (r->arch_ == ZWAAN_ENCODE_ARCH_NOMIC_BERT_MOE && r->moe_every_ > 0 && (il % r->moe_every_) == 1);
        if (is_moe_layer) {
            lw.ffn_gate_inp  = req(ep + "ffn_gate_inp.weight");
            lw.ffn_up_exps   = req(ep + "ffn_up_exps.weight");
            lw.ffn_down_exps = req(ep + "ffn_down_exps.weight");
        } else {
            lw.ffn_gate   = opt(ep + "ffn_gate.weight");
            lw.ffn_up     = req(ep + "ffn_up.weight");   lw.ffn_up_b   = opt(ep + "ffn_up.bias");
            lw.ffn_down   = req(ep + "ffn_down.weight"); lw.ffn_down_b = opt(ep + "ffn_down.bias");
        }
        if (r->arch_ == ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING2) {
            lw.per_layer_inp_gate  = req(bp + "inp_gate.weight");
            lw.per_layer_proj      = req(bp + "proj.weight");
            lw.per_layer_post_norm = req(bp + "post_norm.weight");
            lw.out_scale           = req(bp + "out_scale.weight");
        }
        if (!err.empty()) { return ZWAAN_STATUS_INVALID_ARGUMENT; }
    }

    if (!upload_pending_tensors(*gguf, pending, r->w_ctx_, r->backend_, r->w_buf_, err)) {
        return ZWAAN_STATUS_OUT_OF_MEMORY;
    }
    out = std::move(r);
    return ZWAAN_STATUS_OK;
}

void EncoderRunner::fill_info(zwaan_encode_info_t & info) const {
    info.struct_size     = sizeof(zwaan_encode_info_t);
    info.abi_version     = ZWAAN_ENCODE_ABI_VERSION;
    info.arch            = static_cast<int32_t>(arch_);
    info.default_pooling = default_pool_;
    info.n_layers        = static_cast<int32_t>(n_layers_);
    info.n_embd          = static_cast<int32_t>(n_embd_);
    info.n_embd_out      = static_cast<int32_t>(n_embd_out_);
    info.n_vocab         = static_cast<int32_t>(n_vocab_);
    info.n_ctx_train     = static_cast<int32_t>(n_ctx_train_);
    info.has_token_types = (type_embd_ != nullptr) ? 1 : 0;
    info.has_rank_head   = (cls_out_ != nullptr || cls_ != nullptr) ? 1 : 0;
    info.has_task_lora   = lora_.empty() ? 0 : 1;
    info.weight_bytes    = weight_bytes_;
}

zwaan_status_t EncoderRunner::set_task_lora(const char * adapter_gguf_path, float scale, std::string & err) {
    if (lora_buf_) { ggml_backend_buffer_free(lora_buf_); lora_buf_ = nullptr; }
    if (lora_ctx_) { ggml_free(lora_ctx_); lora_ctx_ = nullptr; }
    lora_.clear();
    lora_scale_ = 0.0f;
    if (!adapter_gguf_path || adapter_gguf_path[0] == '\0') { return ZWAAN_STATUS_OK; }

    std::unique_ptr<NativeGgufModel> ag;
    auto gr = NativeGgufModel::open(adapter_gguf_path, LoaderOptions{}, ag);
    if (!gr.ok() || !ag) { err = gr.message.empty() ? "failed to open task LoRA GGUF" : gr.message; return ZWAAN_STATUS_INTERNAL_ERROR; }

    ggml_init_params gp{static_cast<size_t>(ag->tensor_count() + 8) * ggml_tensor_overhead(), nullptr, true};
    lora_ctx_ = ggml_init(gp);
    if (!lora_ctx_) { err = "failed to init LoRA ggml context"; return ZWAAN_STATUS_OUT_OF_MEMORY; }
    std::vector<PendingTensor> pending;
    uint64_t lb = 0;
    for (const auto & td : ag->tensors()) {
        const size_t pos = td.name.find(".lora_");
        if (pos == std::string::npos) { continue; }
        const std::string base = td.name.substr(0, pos);
        const std::string suf  = td.name.substr(pos + 6);
        ggml_tensor * t = create_weight_tensor(lora_ctx_, *ag, td.name, true, pending, lb, err);
        if (!t) { ggml_free(lora_ctx_); lora_ctx_ = nullptr; return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (suf == "a") { lora_[base].a = t; }
        else if (suf == "b") { lora_[base].b = t; }
    }
    if (pending.empty() || !upload_pending_tensors(*ag, pending, lora_ctx_, backend_, lora_buf_, err)) {
        lora_.clear();
        if (lora_buf_) { ggml_backend_buffer_free(lora_buf_); lora_buf_ = nullptr; }
        if (lora_ctx_) { ggml_free(lora_ctx_); lora_ctx_ = nullptr; }
        if (err.empty()) { err = "task LoRA adapter contains no *.lora_a / *.lora_b tensors"; }
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    lora_scale_ = scale;
    return ZWAAN_STATUS_OK;
}

zwaan_status_t EncoderRunner::run(
        const zwaan_encode_input_t & input,
        zwaan_encode_view_t &        out_view,
        std::string &                err) {
    if (!input.tokens || input.n_tokens == 0) { err = "empty token input"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
    if (static_cast<int64_t>(input.n_tokens) > n_ctx_max_) {
        err = "n_tokens exceeds encoder n_ctx_max"; return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < input.n_tokens; ++i) {
        if (input.tokens[i] < 0 || input.tokens[i] >= n_vocab_) {
            err = "token ID out of vocab range"; return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
    }
    const int32_t n_tok = static_cast<int32_t>(input.n_tokens);
    const int32_t pool = (input.pooling_override >= 0) ? input.pooling_override : default_pool_;
    if (pool < ZWAAN_POOLING_NONE || pool > ZWAAN_POOLING_RANK) {
        err = "invalid pooling_override"; return ZWAAN_STATUS_INVALID_ARGUMENT;
    }

    const size_t meta_sz = static_cast<size_t>(256 + n_layers_ * 96) * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false);
    ggml_context * ctx = ggml_init({meta_sz, nullptr, true});
    if (!ctx) { err = "failed to allocate encoder graph context"; return ZWAAN_STATUS_OUT_OF_MEMORY; }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    ggml_tensor * inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok); ggml_set_input(inp_tok);
    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok); ggml_set_input(inp_pos);
    ggml_tensor * inp_typ = (type_embd_ && input.token_type_ids) ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok) : nullptr;
    if (inp_typ) { ggml_set_input(inp_typ); }
    const int64_t mask_h = use_alibi_ ? n_head_ : 1;
    ggml_tensor * inp_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_tok, n_tok, mask_h, 1); ggml_set_input(inp_mask);
    ggml_tensor * inp_mask_swa = (swa_window_ > 0) ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_tok, n_tok, 1, 1) : nullptr;
    if (inp_mask_swa) { ggml_set_input(inp_mask_swa); }
    ggml_tensor * inp_bkt = use_rel_b_ ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tok, n_tok) : nullptr;
    if (inp_bkt) { ggml_set_input(inp_bkt); }

    ggml_tensor * inpL = ggml_get_rows(ctx, tok_embd_, inp_tok);
    if (scale_embd_) { inpL = ggml_scale(ctx, inpL, std::sqrt(static_cast<float>(n_embd_))); }
    if (type_embd_) {
        inpL = inp_typ ? ggml_add(ctx, inpL, ggml_get_rows(ctx, type_embd_, inp_typ))
                       : ggml_add(ctx, inpL, ggml_view_1d(ctx, type_embd_, n_embd_, 0));
    }
    if (use_pos_ && pos_embd_) { inpL = ggml_add(ctx, inpL, ggml_get_rows(ctx, pos_embd_, inp_pos)); }
    if (tok_norm_) { inpL = ops::build_norm(ctx, inpL, tok_norm_, norm_bias_ ? tok_norm_b_ : nullptr, norm_kind_, norm_eps_); }

    ggml_tensor * ple_all = nullptr;
    if (arch_ == ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING2 && ple_proj_ && ple_norm_) {
        ggml_tensor * pr = ggml_scale(ctx, ggml_mul_mat(ctx, ple_proj_, inpL), 1.0f / std::sqrt(static_cast<float>(n_embd_)));
        ple_all = ops::build_norm(ctx, ggml_reshape_3d(ctx, pr, n_embd_ple_, n_layers_, n_tok), ple_norm_, nullptr, NormKind::RmsNorm, norm_eps_);
    }

    ggml_tensor * t5_rel_b = nullptr;
    for (int64_t il = 0; il < n_layers_; ++il) {
        const auto & lw = layers_[static_cast<size_t>(il)];
        const std::string bp = "blk." + std::to_string(il) + ".";
        const bool is_swa = (is_swa_[static_cast<size_t>(il)] != 0);
        ggml_tensor * cur = (pre_norm_ && lw.attn_norm)
            ? ops::build_norm(ctx, inpL, lw.attn_norm, norm_bias_ ? lw.attn_norm_b : nullptr, norm_kind_, norm_eps_) : inpL;

        ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr;
        if (lw.wqkv) {
            ggml_tensor * qkv = apply_lora(ctx, ggml_mul_mat(ctx, lw.wqkv, cur), cur, lora_, bp + "attn_qkv.weight", lora_scale_);
            if (lw.bqkv) { qkv = ggml_add(ctx, qkv, lw.bqkv); }
            const int64_t qd = n_head_ * head_dim_, kvd = n_head_kv_ * head_dim_;
            const size_t es = ggml_element_size(qkv);
            q = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, qkv, qd, n_tok, qkv->nb[1], 0)), head_dim_, n_head_, n_tok);
            k = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, qkv, kvd, n_tok, qkv->nb[1], static_cast<size_t>(qd) * es)), head_dim_, n_head_kv_, n_tok);
            v = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, qkv, kvd, n_tok, qkv->nb[1], static_cast<size_t>(qd + kvd) * es)), head_dim_, n_head_kv_, n_tok);
        } else {
            q = apply_lora(ctx, ggml_mul_mat(ctx, lw.wq, cur), cur, lora_, bp + "attn_q.weight", lora_scale_);
            k = apply_lora(ctx, ggml_mul_mat(ctx, lw.wk, cur), cur, lora_, bp + "attn_k.weight", lora_scale_);
            v = apply_lora(ctx, ggml_mul_mat(ctx, lw.wv, cur), cur, lora_, bp + "attn_v.weight", lora_scale_);
            if (lw.bq) { q = ggml_add(ctx, q, lw.bq); }
            if (lw.bk) { k = ggml_add(ctx, k, lw.bk); }
            if (lw.bv) { v = ggml_add(ctx, v, lw.bv); }
            q = ggml_reshape_3d(ctx, q, head_dim_, n_head_, n_tok);
            k = ggml_reshape_3d(ctx, k, head_dim_, n_head_kv_, n_tok);
            v = ggml_reshape_3d(ctx, v, head_dim_, n_head_kv_, n_tok);
        }
        if (lw.attn_q_norm) { q = ops::build_qk_norm(ctx, q, lw.attn_q_norm, norm_kind_, norm_eps_, head_dim_, n_head_, n_tok, lw.attn_q_norm_b); }
        if (lw.attn_k_norm) { k = ops::build_qk_norm(ctx, k, lw.attn_k_norm, norm_kind_, norm_eps_, head_dim_, n_head_kv_, n_tok, lw.attn_k_norm_b); }
        if (use_rope_) {
            const float fb = is_swa ? rope_base_swa_ : rope_base_;
            q = ops::build_rope(ctx, q, inp_pos, nullptr, rope_mode_, head_dim_, n_ctx_train_, fb, 1.0f);
            k = ops::build_rope(ctx, k, inp_pos, nullptr, rope_mode_, head_dim_, n_ctx_train_, fb, 1.0f);
        }
        ggml_tensor * kq = ggml_mul_mat(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, k, head_dim_, n_head_kv_, n_tok, 1), 0, 2, 1, 3),
                                             ggml_permute(ctx, ggml_reshape_4d(ctx, q, head_dim_, n_head_, n_tok, 1), 0, 2, 1, 3));
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        if (use_rel_b_) {
            if (lw.attn_rel_b) { t5_rel_b = lw.attn_rel_b; }
            if (t5_rel_b) { kq = ggml_add(ctx, kq, relpos::gather_t5_rel_bias(ctx, t5_rel_b, inp_bkt, false)); }
        }
        kq = ggml_soft_max_ext(ctx, kq, (is_swa && inp_mask_swa) ? inp_mask_swa : inp_mask, attn_scale_, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v, head_dim_, n_head_kv_, n_tok, 1), 0, 2, 1, 3))), kq);
        ggml_tensor * a2d = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), head_dim_ * n_head_, n_tok);
        ggml_tensor * attn = apply_lora(ctx, ggml_mul_mat(ctx, lw.wo, a2d), a2d, lora_, bp + "attn_output.weight", lora_scale_);
        if (lw.bo) { attn = ggml_add(ctx, attn, lw.bo); }
        if (lw.attn_post_norm) { attn = ops::build_norm(ctx, attn, lw.attn_post_norm, nullptr, norm_kind_, norm_eps_); }
        ggml_tensor * ffn_inp = ggml_add(ctx, attn, inpL);
        if (!pre_norm_ && lw.attn_out_norm) { ffn_inp = ops::build_norm(ctx, ffn_inp, lw.attn_out_norm, lw.attn_out_norm_b, norm_kind_, norm_eps_); }

        ggml_tensor * fin = (pre_norm_ && lw.ffn_norm) ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, norm_bias_ ? lw.ffn_norm_b : nullptr, norm_kind_, norm_eps_) : ffn_inp;
        ggml_tensor * fout = nullptr;
        if (lw.ffn_gate_inp && lw.ffn_up_exps && lw.ffn_down_exps) {
            fout = build_ext_softmax_moe(ctx, gf, fin, lw.ffn_gate_inp, nullptr, lw.ffn_up_exps, lw.ffn_down_exps, n_expert_, n_exp_used_, true);
        } else if (lw.ffn_gate) {
            fout = ops::build_dense_ffn(ctx, fin, lw.ffn_gate, nullptr, lw.ffn_up, lw.ffn_up_b, lw.ffn_down, lw.ffn_down_b, ffn_act_, static_cast<int32_t>(il));
        } else if (lw.ffn_up && lw.ffn_down && lw.ffn_up->ne[1] == 2 * lw.ffn_down->ne[0]) {
            ggml_tensor * ug = apply_lora(ctx, ggml_mul_mat(ctx, lw.ffn_up, fin), fin, lora_, bp + "ffn_up.weight", lora_scale_);
            if (lw.ffn_up_b) { ug = ggml_add(ctx, ug, lw.ffn_up_b); }
            const int64_t half = ug->ne[0] / 2;
            const size_t es = ggml_element_size(ug);
            ggml_tensor * h = ops::build_gated_activation(ctx,
                ggml_cont(ctx, ggml_view_2d(ctx, ug, half, ug->ne[1], ug->nb[1], 0)),
                ggml_cont(ctx, ggml_view_2d(ctx, ug, half, ug->ne[1], ug->nb[1], static_cast<size_t>(half) * es)), ffn_act_);
            fout = apply_lora(ctx, ggml_mul_mat(ctx, lw.ffn_down, h), h, lora_, bp + "ffn_down.weight", lora_scale_);
            if (lw.ffn_down_b) { fout = ggml_add(ctx, fout, lw.ffn_down_b); }
        } else {
            ggml_tensor * h = apply_lora(ctx, ggml_mul_mat(ctx, lw.ffn_up, fin), fin, lora_, bp + "ffn_up.weight", lora_scale_);
            if (lw.ffn_up_b) { h = ggml_add(ctx, h, lw.ffn_up_b); }
            h = (ffn_act_ == FfnActivation::GeGluErf) ? ggml_gelu_erf(ctx, h) : ggml_gelu(ctx, h);
            fout = apply_lora(ctx, ggml_mul_mat(ctx, lw.ffn_down, h), h, lora_, bp + "ffn_down.weight", lora_scale_);
            if (lw.ffn_down_b) { fout = ggml_add(ctx, fout, lw.ffn_down_b); }
        }
        if (lw.ffn_post_norm) { fout = ops::build_norm(ctx, fout, lw.ffn_post_norm, nullptr, norm_kind_, norm_eps_); }
        inpL = ggml_add(ctx, fout, ffn_inp);
        if (ple_all && lw.per_layer_inp_gate && lw.per_layer_proj && lw.per_layer_post_norm) {
            ggml_tensor * pl = ggml_cont(ctx, ggml_view_2d(ctx, ple_all, n_embd_ple_, n_tok, ple_all->nb[2], static_cast<size_t>(il) * ple_all->nb[1]));
            ggml_tensor * pg = ggml_mul(ctx, ggml_gelu(ctx, ggml_mul_mat(ctx, lw.per_layer_inp_gate, inpL)), pl);
            inpL = ggml_add(ctx, inpL, ops::build_norm(ctx, ggml_mul_mat(ctx, lw.per_layer_proj, pg), lw.per_layer_post_norm, nullptr, NormKind::RmsNorm, norm_eps_));
        }
        if (lw.out_scale) { inpL = ggml_mul(ctx, inpL, lw.out_scale); }
        if (!pre_norm_ && lw.layer_out_norm) { inpL = ops::build_norm(ctx, inpL, lw.layer_out_norm, lw.layer_out_norm_b, norm_kind_, norm_eps_); }
    }

    if (output_norm_) { inpL = ops::build_norm(ctx, inpL, output_norm_, nullptr, norm_kind_, norm_eps_); }
    if (dense_2_) { inpL = ggml_mul_mat(ctx, dense_2_, inpL); }
    if (dense_3_) { inpL = ggml_mul_mat(ctx, dense_3_, inpL); }
    if (arch_ == ZWAAN_ENCODE_ARCH_GEMMA_EMBEDDING2 && output_) { inpL = ggml_mul_mat(ctx, output_, inpL); }
    ggml_set_output(inpL);
    ggml_build_forward_expand(gf, inpL);

    ggml_gallocr_t alloc = nullptr;
    if (!build_ext_eval_graph(ctx, gf, backend_, alloc)) { ggml_free(ctx); err = "encoder graph allocation failed"; return ZWAAN_STATUS_OUT_OF_MEMORY; }

    std::vector<int32_t> pos(static_cast<size_t>(n_tok));
    for (int32_t i = 0; i < n_tok; ++i) { pos[static_cast<size_t>(i)] = i; }
    ggml_backend_tensor_set(inp_tok, input.tokens, 0, static_cast<size_t>(n_tok) * sizeof(int32_t));
    if (inp_pos && inp_pos->buffer) { ggml_backend_tensor_set(inp_pos, pos.data(), 0, pos.size() * sizeof(int32_t)); }
    if (inp_typ && inp_typ->buffer) { ggml_backend_tensor_set(inp_typ, input.token_type_ids, 0, static_cast<size_t>(n_tok) * sizeof(int32_t)); }

    std::vector<float> mask(static_cast<size_t>(mask_h) * n_tok * n_tok, 0.0f);
    encoder::fill_bidirectional_mask(mask.data(), n_tok, static_cast<int32_t>(n_head_), false, 0, use_alibi_, alibi_max_);
    add_mask_pad_cols(mask.data(), n_tok, static_cast<int32_t>(mask_h), input.attn_mask);
    ggml_backend_tensor_set(inp_mask, mask.data(), 0, mask.size() * sizeof(float));
    if (inp_mask_swa && inp_mask_swa->buffer) {
        std::vector<float> smask(static_cast<size_t>(n_tok) * n_tok, 0.0f);
        encoder::fill_bidirectional_mask(smask.data(), n_tok, 1, false, static_cast<int32_t>(swa_window_), false, 0.0f);
        add_mask_pad_cols(smask.data(), n_tok, 1, input.attn_mask);
        ggml_backend_tensor_set(inp_mask_swa, smask.data(), 0, smask.size() * sizeof(float));
    }
    if (inp_bkt && inp_bkt->buffer) {
        std::vector<int32_t> bkt(static_cast<size_t>(n_tok) * n_tok, 0);
        relpos::fill_rel_pos_buckets(pos.data(), n_tok, pos.data(), n_tok, true, static_cast<int32_t>(n_rel_bkts_), static_cast<int32_t>(n_rel_dist_), bkt.data());
        ggml_backend_tensor_set(inp_bkt, bkt.data(), 0, bkt.size() * sizeof(int32_t));
    }

    const bool ok = compute_graph_with_alloc(backend_, gf, alloc);
    const int32_t out_dim = static_cast<int32_t>(inpL->ne[0]);
    std::vector<float> raw(static_cast<size_t>(out_dim) * n_tok, 0.0f);
    if (ok) { ggml_backend_tensor_get(inpL, raw.data(), 0, raw.size() * sizeof(float)); }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    if (!ok || !finite_check(raw.data(), raw.size())) {
        err = !ok ? "encoder graph compute failed" : "encoder produced non-finite output";
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }

    if (pool == ZWAAN_POOLING_NONE) {
        last_out_ = std::move(raw);
        out_view.n_rows = n_tok; out_view.n_cols = out_dim; out_view.normalized = 0;
    } else if (pool == ZWAAN_POOLING_RANK) {
        // Use CLS vector through cls / cls_out head when present; otherwise scalar mean projection.
        const float * cls_vec = raw.data();
        double score = 0.0;
        if (cls_out_ && cls_out_->ne[0] == out_dim) {
            std::vector<float> w(static_cast<size_t>(out_dim), 0.0f);
            ggml_backend_tensor_get(cls_out_, w.data(), 0, w.size() * sizeof(float));
            for (int32_t d = 0; d < out_dim; ++d) { score += static_cast<double>(cls_vec[d]) * static_cast<double>(w[static_cast<size_t>(d)]); }
            if (cls_out_b_) { float b = 0.0f; ggml_backend_tensor_get(cls_out_b_, &b, 0, sizeof(float)); score += b; }
        } else {
            for (int32_t d = 0; d < out_dim; ++d) { score += cls_vec[d]; }
            score /= static_cast<double>(out_dim);
        }
        last_out_.assign(1, static_cast<float>(score));
        out_view.n_rows = 1; out_view.n_cols = 1; out_view.normalized = 0;
    } else {
        last_out_.assign(static_cast<size_t>(out_dim), 0.0f);
        if (pool == ZWAAN_POOLING_CLS) {
            std::copy(raw.data(), raw.data() + out_dim, last_out_.begin());
        } else if (pool == ZWAAN_POOLING_LAST) {
            int32_t li = n_tok - 1;
            if (input.attn_mask) {
                for (int32_t t = n_tok - 1; t >= 0; --t) { if (input.attn_mask[t] != 0u) { li = t; break; } }
            }
            const float * s = raw.data() + static_cast<size_t>(li) * out_dim;
            std::copy(s, s + out_dim, last_out_.begin());
        } else {
            int32_t cnt = 0;
            for (int32_t t = 0; t < n_tok; ++t) {
                if (input.attn_mask && input.attn_mask[t] == 0u) { continue; }
                const float * s = raw.data() + static_cast<size_t>(t) * out_dim;
                for (int32_t d = 0; d < out_dim; ++d) { last_out_[static_cast<size_t>(d)] += s[d]; }
                ++cnt;
            }
            if (cnt == 0) { err = "attn_mask masked out all tokens"; return ZWAAN_STATUS_INVALID_ARGUMENT; }
            const float inv = 1.0f / static_cast<float>(cnt);
            for (float & v : last_out_) { v *= inv; }
        }
        if (input.l2_normalize != 0) {
            double sq = 0.0;
            for (float v : last_out_) { sq += static_cast<double>(v) * v; }
            const float inv = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
            for (float & v : last_out_) { v *= inv; }
        }
        out_view.n_rows = 1; out_view.n_cols = out_dim; out_view.normalized = input.l2_normalize != 0 ? 1 : 0;
    }
    out_view.struct_size = sizeof(zwaan_encode_view_t);
    out_view.abi_version = ZWAAN_ENCODE_ABI_VERSION;
    out_view.data        = last_out_.data();
    out_view.pooling     = pool;
    return ZWAAN_STATUS_OK;
}

} // namespace zwaan::native::ext
