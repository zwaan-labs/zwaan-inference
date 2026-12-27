// Type-safe GGUF KV extractors & architecture-neutral ModelMetadata population (G2.1).
// Checks gguf_get_kv_type() before every gguf_get_val_* call (zero GGML_ABORT possible).
// Links ONLY against libggml-base (ZERO libllama dependency).

#include "zwaan_gguf_internal.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace zwaan::native {
namespace detail {

std::optional<std::string> safe_kv_str(const gguf_context * ctx, const char * key) {
    if (!ctx || !key) { return std::nullopt; }
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) { return std::nullopt; }
    const char * s = gguf_get_val_str(ctx, id);
    return s ? std::optional<std::string>(s) : std::nullopt;
}

std::optional<int64_t> safe_kv_i64(const gguf_context * ctx, const char * key) {
    if (!ctx || !key) { return std::nullopt; }
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) { return std::nullopt; }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  return static_cast<int64_t>(gguf_get_val_u8(ctx, id));
        case GGUF_TYPE_INT8:   return static_cast<int64_t>(gguf_get_val_i8(ctx, id));
        case GGUF_TYPE_UINT16: return static_cast<int64_t>(gguf_get_val_u16(ctx, id));
        case GGUF_TYPE_INT16:  return static_cast<int64_t>(gguf_get_val_i16(ctx, id));
        case GGUF_TYPE_UINT32: return static_cast<int64_t>(gguf_get_val_u32(ctx, id));
        case GGUF_TYPE_INT32:  return static_cast<int64_t>(gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_INT64:  return gguf_get_val_i64(ctx, id);
        case GGUF_TYPE_UINT64: {
            const uint64_t v = gguf_get_val_u64(ctx, id);
            if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return std::nullopt; }
            return static_cast<int64_t>(v);
        }
        case GGUF_TYPE_BOOL:   return gguf_get_val_bool(ctx, id) ? 1 : 0;
        default:               return std::nullopt;
    }
}

std::optional<uint64_t> safe_kv_u64(const gguf_context * ctx, const char * key) {
    if (!ctx || !key) { return std::nullopt; }
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) { return std::nullopt; }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  return gguf_get_val_u8(ctx, id);
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(ctx, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_UINT64: return gguf_get_val_u64(ctx, id);
        case GGUF_TYPE_INT8:   { const auto v = gguf_get_val_i8(ctx, id);  return v >= 0 ? std::optional<uint64_t>(v) : std::nullopt; }
        case GGUF_TYPE_INT16:  { const auto v = gguf_get_val_i16(ctx, id); return v >= 0 ? std::optional<uint64_t>(v) : std::nullopt; }
        case GGUF_TYPE_INT32:  { const auto v = gguf_get_val_i32(ctx, id); return v >= 0 ? std::optional<uint64_t>(v) : std::nullopt; }
        case GGUF_TYPE_INT64:  { const auto v = gguf_get_val_i64(ctx, id); return v >= 0 ? std::optional<uint64_t>(v) : std::nullopt; }
        default:               return std::nullopt;
    }
}

std::optional<double> safe_kv_f64(const gguf_context * ctx, const char * key) {
    if (!ctx || !key) { return std::nullopt; }
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) { return std::nullopt; }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_FLOAT32: return static_cast<double>(gguf_get_val_f32(ctx, id));
        case GGUF_TYPE_FLOAT64: return gguf_get_val_f64(ctx, id);
        default: {
            if (auto iv = safe_kv_i64(ctx, key)) { return static_cast<double>(*iv); }
            return std::nullopt;
        }
    }
}

std::optional<bool> safe_kv_bool(const gguf_context * ctx, const char * key) {
    if (!ctx || !key) { return std::nullopt; }
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) { return std::nullopt; }
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_BOOL) {
        return gguf_get_val_bool(ctx, id);
    }
    if (auto iv = safe_kv_i64(ctx, key)) {
        return *iv != 0;
    }
    return std::nullopt;
}

std::optional<std::vector<int64_t>> safe_kv_i64_array(const gguf_context * ctx, const char * key) {
    if (!ctx || !key) { return std::nullopt; }
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) { return std::nullopt; }
    const enum gguf_type et = gguf_get_arr_type(ctx, id);
    const size_t n = gguf_get_arr_n(ctx, id);
    if (n > 1'000'000u) { return std::nullopt; }
    const void * raw = gguf_get_arr_data(ctx, id);
    if (!raw && n > 0) { return std::nullopt; }
    std::vector<int64_t> out;
    out.reserve(n);
    switch (et) {
        case GGUF_TYPE_UINT8:  { const auto * p = static_cast<const uint8_t  *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_INT8:   { const auto * p = static_cast<const int8_t   *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_UINT16: { const auto * p = static_cast<const uint16_t *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_INT16:  { const auto * p = static_cast<const int16_t  *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_UINT32: { const auto * p = static_cast<const uint32_t *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_INT32:  { const auto * p = static_cast<const int32_t  *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_INT64:  { const auto * p = static_cast<const int64_t  *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_UINT64: {
            const auto * p = static_cast<const uint64_t *>(raw);
            for (size_t i = 0; i < n; ++i) {
                if (p[i] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return std::nullopt; }
                out.push_back(static_cast<int64_t>(p[i]));
            }
            break;
        }
        case GGUF_TYPE_BOOL: { const auto * p = static_cast<const int8_t *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i] != 0 ? 1 : 0); break; }
        default: return std::nullopt;
    }
    return out;
}

std::optional<std::vector<uint64_t>> safe_kv_u64_array(const gguf_context * ctx, const char * key) {
    if (!ctx || !key) { return std::nullopt; }
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) { return std::nullopt; }
    const enum gguf_type et = gguf_get_arr_type(ctx, id);
    const size_t n = gguf_get_arr_n(ctx, id);
    if (n > 1'000'000u) { return std::nullopt; }
    const void * raw = gguf_get_arr_data(ctx, id);
    if (!raw && n > 0) { return std::nullopt; }
    std::vector<uint64_t> out;
    out.reserve(n);
    switch (et) {
        case GGUF_TYPE_UINT8:  { const auto * p = static_cast<const uint8_t  *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_UINT16: { const auto * p = static_cast<const uint16_t *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_UINT32: { const auto * p = static_cast<const uint32_t *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_UINT64: { const auto * p = static_cast<const uint64_t *>(raw); for (size_t i = 0; i < n; ++i) out.push_back(p[i]); break; }
        case GGUF_TYPE_INT32:  { const auto * p = static_cast<const int32_t  *>(raw); for (size_t i = 0; i < n; ++i) { if (p[i] < 0) return std::nullopt; out.push_back(static_cast<uint64_t>(p[i])); } break; }
        case GGUF_TYPE_INT64:  { const auto * p = static_cast<const int64_t  *>(raw); for (size_t i = 0; i < n; ++i) { if (p[i] < 0) return std::nullopt; out.push_back(static_cast<uint64_t>(p[i])); } break; }
        default: return std::nullopt;
    }
    return out;
}

std::optional<std::vector<std::string>> safe_kv_str_array(const gguf_context * ctx, const char * key) {
    if (!ctx || !key) { return std::nullopt; }
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) { return std::nullopt; }
    if (gguf_get_arr_type(ctx, id) != GGUF_TYPE_STRING) { return std::nullopt; }
    const size_t n = gguf_get_arr_n(ctx, id);
    if (n > 2'000'000u) { return std::nullopt; }
    std::vector<std::string> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char * s = gguf_get_arr_str(ctx, id, i);
        out.emplace_back(s ? s : "");
    }
    return out;
}

void populate_model_metadata(const gguf_context * gctx, uint32_t split_count, ModelMetadata & m) {
    m.gguf_version   = gguf_get_version(gctx);
    m.alignment      = gguf_get_alignment(gctx);
    m.split_count    = split_count;
    m.total_kv_pairs = static_cast<uint64_t>(gguf_get_n_kv(gctx));

    if (auto s = safe_kv_str(gctx, "general.architecture"))       { m.architecture = *s; }
    if (auto s = safe_kv_str(gctx, "general.name"))               { m.general_name = *s; }
    if (auto s = safe_kv_str(gctx, "general.type"))               { m.general_type = *s; }
    if (auto s = safe_kv_str(gctx, "tokenizer.chat_template"))    { m.chat_template = *s; }
    if (auto u = safe_kv_u64(gctx, "general.file_type");
        u && *u <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        m.has_file_type = true;
        m.file_type = static_cast<uint32_t>(*u);
    }
    if (auto u = safe_kv_u64(gctx, "general.quantization_version");
        u && *u <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        m.has_quant_version = true;
        m.quant_version = static_cast<uint32_t>(*u);
    }
    if (auto s = safe_kv_str(gctx, "quantize.imatrix.file")) {
        m.imatrix.present = true;
        m.imatrix.file = *s;
    }
    if (auto s = safe_kv_str(gctx, "quantize.imatrix.dataset")) {
        m.imatrix.present = true;
        m.imatrix.dataset = *s;
    }
    if (auto u = safe_kv_u64(gctx, "quantize.imatrix.entries_count")) {
        m.imatrix.present = true;
        m.imatrix.has_entries_count = true;
        m.imatrix.entries_count = *u;
    }
    if (auto u = safe_kv_u64(gctx, "quantize.imatrix.chunks_count")) {
        m.imatrix.present = true;
        m.imatrix.has_chunks_count = true;
        m.imatrix.chunks_count = *u;
    }
    if (auto i = safe_kv_i64(gctx, "tokenizer.ggml.bos_token_id"))  { m.bos_token_id = *i; }
    if (auto i = safe_kv_i64(gctx, "tokenizer.ggml.eos_token_id"))  { m.eos_token_id = *i; }
    if (auto i = safe_kv_i64(gctx, "tokenizer.ggml.padding_token_id")) { m.pad_token_id = *i; }

    const std::string & arch = m.architecture;
    auto arch_key = [&](const char * suffix) -> std::string {
        return arch.empty() ? std::string(suffix) : (arch + "." + suffix);
    };
    if (auto v = safe_kv_i64(gctx, arch_key("vocab_size").c_str())) {
        m.vocab_size = *v;
    } else {
        const int64_t tok_id = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        if (tok_id >= 0 && gguf_get_kv_type(gctx, tok_id) == GGUF_TYPE_ARRAY) {
            m.vocab_size = static_cast<int64_t>(gguf_get_arr_n(gctx, tok_id));
        }
    }

    if (auto v = safe_kv_i64(gctx, arch_key("block_count").c_str()))          { m.block_count = *v; }
    if (auto v = safe_kv_i64(gctx, arch_key("nextn_predict_layers").c_str())) { m.nextn_predict_layers = *v; }
    if (auto v = safe_kv_i64(gctx, arch_key("embedding_length").c_str()))     { m.embedding_length = *v; }
    if (auto v = safe_kv_i64(gctx, arch_key("feed_forward_length").c_str()))  { m.feed_forward_length = *v; }
    if (auto v = safe_kv_i64(gctx, arch_key("context_length").c_str()))       { m.context_length = *v; }
    if (auto v = safe_kv_i64(gctx, arch_key("attention.head_count").c_str())) { m.head_count = *v; }

    const std::string hkv_key = arch_key("attention.head_count_kv");
    if (auto arr = safe_kv_i64_array(gctx, hkv_key.c_str())) {
        m.head_count_kv_per_layer = std::move(*arr);
        if (!m.head_count_kv_per_layer.empty()) {
            m.head_count_kv = m.head_count_kv_per_layer.front();
        }
    } else if (auto v = safe_kv_i64(gctx, hkv_key.c_str())) {
        m.head_count_kv = *v;
    } else if (m.head_count > 0) {
        m.head_count_kv = m.head_count;
    }

    const int64_t default_hd = (m.embedding_length > 0 && m.head_count > 0) ? (m.embedding_length / m.head_count) : 0;
    m.key_length       = safe_kv_i64(gctx, arch_key("attention.key_length").c_str()).value_or(default_hd);
    m.value_length     = safe_kv_i64(gctx, arch_key("attention.value_length").c_str()).value_or(m.key_length);
    m.key_length_swa   = safe_kv_i64(gctx, arch_key("attention.key_length_swa").c_str()).value_or(0);
    m.value_length_swa = safe_kv_i64(gctx, arch_key("attention.value_length_swa").c_str()).value_or(0);
    m.sliding_window   = safe_kv_i64(gctx, arch_key("attention.sliding_window").c_str()).value_or(0);
    if (auto swa_pat = safe_kv_i64_array(gctx, arch_key("attention.sliding_window_pattern").c_str())) {
        m.sliding_window_pattern = std::move(*swa_pat);
    }
    m.shared_kv_layers = safe_kv_i64(gctx, arch_key("attention.shared_kv_layers").c_str()).value_or(0);
    m.expert_count      = safe_kv_i64(gctx, arch_key("expert_count").c_str()).value_or(0);
    m.expert_used_count = safe_kv_i64(gctx, arch_key("expert_used_count").c_str()).value_or(0);
    m.expert_ffn_length = safe_kv_i64(gctx, arch_key("expert_feed_forward_length").c_str()).value_or(0);
    m.expert_shared_ffn_length = safe_kv_i64(gctx, arch_key("expert_shared_feed_forward_length").c_str()).value_or(0);
    m.expert_group_count      = safe_kv_i64(gctx, arch_key("expert_group_count").c_str()).value_or(0);
    m.expert_group_used_count = safe_kv_i64(gctx, arch_key("expert_group_used_count").c_str()).value_or(0);
    m.expert_weights_scale    = static_cast<float>(safe_kv_f64(gctx, arch_key("expert_weights_scale").c_str()).value_or(0.0));
    if (auto ew_norm = safe_kv_bool(gctx, arch_key("expert_weights_norm").c_str())) {
        m.has_expert_weights_norm = true;
        m.expert_weights_norm = *ew_norm;
    }
    m.expert_gating_func = safe_kv_i64(gctx, arch_key("expert_gating_func").c_str()).value_or(0);
    m.leading_dense_block_count = safe_kv_i64(gctx, arch_key("leading_dense_block_count").c_str()).value_or(0);
    m.kv_lora_rank = safe_kv_i64(gctx, arch_key("attention.kv_lora_rank").c_str()).value_or(0);
    m.q_lora_rank  = safe_kv_i64(gctx, arch_key("attention.q_lora_rank").c_str()).value_or(0);

    m.rms_norm_eps        = static_cast<float>(safe_kv_f64(gctx, arch_key("attention.layer_norm_rms_epsilon").c_str()).value_or(0.0));
    m.layer_norm_eps      = static_cast<float>(safe_kv_f64(gctx, arch_key("attention.layer_norm_epsilon").c_str()).value_or(0.0));
    m.rope_freq_base      = static_cast<float>(safe_kv_f64(gctx, arch_key("rope.freq_base").c_str()).value_or(0.0));
    m.rope_freq_base_swa  = static_cast<float>(safe_kv_f64(gctx, arch_key("rope.freq_base_swa").c_str()).value_or(0.0));
    m.rope_dim_count      = safe_kv_i64(gctx, arch_key("rope.dimension_count").c_str()).value_or(m.key_length);
    m.rope_dim_count_swa  = safe_kv_i64(gctx, arch_key("rope.dimension_count_swa").c_str()).value_or(0);
    m.attn_logit_softcap  = static_cast<float>(safe_kv_f64(gctx, arch_key("attn_logit_softcapping").c_str()).value_or(0.0));
    m.final_logit_softcap = static_cast<float>(safe_kv_f64(gctx, arch_key("final_logit_softcapping").c_str()).value_or(0.0));
    m.embd_length_per_layer = safe_kv_i64(gctx, arch_key("embedding_length_per_layer").c_str())
                                .value_or(safe_kv_i64(gctx, arch_key("embedding_length_per_layer_input").c_str()).value_or(0));

    m.ssm_conv_kernel         = safe_kv_i64(gctx, arch_key("ssm.conv_kernel").c_str()).value_or(0);
    m.ssm_inner_size          = safe_kv_i64(gctx, arch_key("ssm.inner_size").c_str()).value_or(0);
    m.ssm_state_size          = safe_kv_i64(gctx, arch_key("ssm.state_size").c_str()).value_or(0);
    m.ssm_time_step_rank      = safe_kv_i64(gctx, arch_key("ssm.time_step_rank").c_str()).value_or(0);
    m.ssm_group_count         = safe_kv_i64(gctx, arch_key("ssm.group_count").c_str()).value_or(0);
    m.full_attention_interval = safe_kv_i64(gctx, arch_key("full_attention_interval").c_str()).value_or(0);
    if (auto arr = safe_kv_i64_array(gctx, arch_key("attention.recurrent_layers").c_str())) {
        m.recurrent_layers = std::move(*arr);
    }
    if (auto arr = safe_kv_i64_array(gctx, arch_key("rope.dimension_sections").c_str())) {
        m.rope_dimension_sections = std::move(*arr);
    }
    m.hc_count           = safe_kv_i64(gctx, arch_key("hyper_connection.count").c_str()).value_or(0);
    m.hc_low_rank        = safe_kv_i64(gctx, arch_key("hyper_connection.low_rank").c_str()).value_or(0);
    m.indexer_head_count = safe_kv_i64(gctx, arch_key("attention.indexer.head_count").c_str()).value_or(0);
    m.indexer_key_length = safe_kv_i64(gctx, arch_key("attention.indexer.key_length").c_str()).value_or(0);
    m.indexer_top_k      = safe_kv_i64(gctx, arch_key("attention.indexer.top_k").c_str()).value_or(0);
    if (auto arr = safe_kv_i64_array(gctx, arch_key("attention.compress_ratios").c_str())) {
        m.compress_ratios = std::move(*arr);
    }
    if (auto arr = safe_kv_i64_array(gctx, arch_key("ple.layers").c_str())) {
        m.ple_layers = std::move(*arr);
    }
    m.ple_ngram_size      = safe_kv_i64(gctx, arch_key("ple.ngram_size").c_str()).value_or(0);
    m.ple_heads_per_ngram = safe_kv_i64(gctx, arch_key("ple.heads_per_ngram").c_str()).value_or(0);
    m.ple_conv_kernel     = safe_kv_i64(gctx, arch_key("ple.conv_kernel").c_str()).value_or(0);
    m.ple_eos_token_id    = safe_kv_i64(gctx, arch_key("ple.eos_token_id").c_str()).value_or(0);
    m.ple_image_token_id  = safe_kv_i64(gctx, arch_key("ple.image_token_id").c_str()).value_or(0);
    if (auto arr = safe_kv_u64_array(gctx, arch_key("ple.layer_multipliers").c_str())) {
        m.ple_layer_multipliers = std::move(*arr);
    }
    if (auto arr = safe_kv_u64_array(gctx, arch_key("ple.head_offsets").c_str())) {
        m.ple_head_offsets = std::move(*arr);
    }
    if (auto arr = safe_kv_u64_array(gctx, arch_key("ple.head_vocab_sizes").c_str())) {
        m.ple_head_vocab_sizes = std::move(*arr);
    }
    m.shortconv_l_cache = safe_kv_i64(gctx, arch_key("shortconv.l_cache").c_str()).value_or(0);
    m.wkv_head_size     = safe_kv_i64(gctx, arch_key("wkv.head_size").c_str()).value_or(0);

    const bool has_ssm = m.ssm_state_size > 0
                      || m.ssm_inner_size > 0
                      || m.wkv_head_size > 0
                      || m.shortconv_l_cache > 0
                      || !m.recurrent_layers.empty();
    m.has_recurrent      = has_ssm;
    m.has_sparse_indexer = m.indexer_head_count > 0 || m.indexer_key_length > 0;
    m.has_per_layer_embd = m.embd_length_per_layer > 0;
}

} // namespace detail

bool NativeGgufModel::has_kv(const std::string & key) const {
    return kv_store_ && kv_store_->primary && gguf_find_key(kv_store_->primary.get(), key.c_str()) >= 0;
}

std::optional<std::string> NativeGgufModel::kv_string(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? detail::safe_kv_str(kv_store_->primary.get(), key.c_str()) : std::nullopt;
}

std::optional<int64_t> NativeGgufModel::kv_i64(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? detail::safe_kv_i64(kv_store_->primary.get(), key.c_str()) : std::nullopt;
}

std::optional<uint64_t> NativeGgufModel::kv_u64(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? detail::safe_kv_u64(kv_store_->primary.get(), key.c_str()) : std::nullopt;
}

std::optional<double> NativeGgufModel::kv_f64(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? detail::safe_kv_f64(kv_store_->primary.get(), key.c_str()) : std::nullopt;
}

std::optional<bool> NativeGgufModel::kv_bool(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? detail::safe_kv_bool(kv_store_->primary.get(), key.c_str()) : std::nullopt;
}

std::optional<std::vector<int64_t>> NativeGgufModel::kv_i64_array(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? detail::safe_kv_i64_array(kv_store_->primary.get(), key.c_str()) : std::nullopt;
}

std::optional<std::vector<std::string>> NativeGgufModel::kv_string_array(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? detail::safe_kv_str_array(kv_store_->primary.get(), key.c_str()) : std::nullopt;
}

void NativeGgufModel::stream_tokenizer_kv(
        void (*sink)(void * user, const void * data, size_t len),
        void * user) const {
    if (!sink || !kv_store_ || !kv_store_->primary) { return; }
    const gguf_context * gctx = kv_store_->primary.get();
    auto emit_u32 = [&](uint32_t v) { sink(user, &v, sizeof(v)); };
    auto emit_u64 = [&](uint64_t v) { sink(user, &v, sizeof(v)); };
    auto emit_cstr = [&](const char * s) {
        const size_t n = s ? std::strlen(s) : 0u;
        emit_u64(static_cast<uint64_t>(n));
        if (n > 0) { sink(user, s, n); }
    };
    auto elem_bytes = [](enum gguf_type t) -> size_t {
        switch (t) {
            case GGUF_TYPE_UINT8:
            case GGUF_TYPE_INT8:
            case GGUF_TYPE_BOOL:    return 1u;
            case GGUF_TYPE_UINT16:
            case GGUF_TYPE_INT16:   return 2u;
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:
            case GGUF_TYPE_FLOAT32: return 4u;
            case GGUF_TYPE_UINT64:
            case GGUF_TYPE_INT64:
            case GGUF_TYPE_FLOAT64: return 8u;
            default:                return 0u;
        }
    };

    const int64_t n_kv = gguf_get_n_kv(gctx);
    std::vector<std::pair<std::string, int64_t>> keys;
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * k = gguf_get_key(gctx, i);
        if (k && std::strncmp(k, "tokenizer.", 10) == 0) {
            keys.emplace_back(k, i);
        }
    }
    std::sort(keys.begin(), keys.end(), [](const auto & a, const auto & b) {
        return a.first < b.first;
    });
    emit_u64(static_cast<uint64_t>(keys.size()));
    for (const auto & [key, id] : keys) {
        emit_cstr(key.c_str());
        const enum gguf_type kt = gguf_get_kv_type(gctx, id);
        emit_u32(static_cast<uint32_t>(kt));
        switch (kt) {
            case GGUF_TYPE_UINT8:   { const uint8_t v = gguf_get_val_u8(gctx, id); sink(user, &v, 1); break; }
            case GGUF_TYPE_INT8:    { const int8_t v = gguf_get_val_i8(gctx, id); sink(user, &v, 1); break; }
            case GGUF_TYPE_UINT16:  { const uint16_t v = gguf_get_val_u16(gctx, id); sink(user, &v, 2); break; }
            case GGUF_TYPE_INT16:   { const int16_t v = gguf_get_val_i16(gctx, id); sink(user, &v, 2); break; }
            case GGUF_TYPE_UINT32:  { const uint32_t v = gguf_get_val_u32(gctx, id); sink(user, &v, 4); break; }
            case GGUF_TYPE_INT32:   { const int32_t v = gguf_get_val_i32(gctx, id); sink(user, &v, 4); break; }
            case GGUF_TYPE_FLOAT32: { const float v = gguf_get_val_f32(gctx, id); sink(user, &v, 4); break; }
            case GGUF_TYPE_BOOL:    { const uint8_t v = gguf_get_val_bool(gctx, id) ? 1u : 0u; sink(user, &v, 1); break; }
            case GGUF_TYPE_UINT64:  { const uint64_t v = gguf_get_val_u64(gctx, id); sink(user, &v, 8); break; }
            case GGUF_TYPE_INT64:   { const int64_t v = gguf_get_val_i64(gctx, id); sink(user, &v, 8); break; }
            case GGUF_TYPE_FLOAT64: { const double v = gguf_get_val_f64(gctx, id); sink(user, &v, 8); break; }
            case GGUF_TYPE_STRING:  { emit_cstr(gguf_get_val_str(gctx, id)); break; }
            case GGUF_TYPE_ARRAY: {
                const enum gguf_type et = gguf_get_arr_type(gctx, id);
                const size_t n = gguf_get_arr_n(gctx, id);
                emit_u32(static_cast<uint32_t>(et));
                emit_u64(static_cast<uint64_t>(n));
                if (et == GGUF_TYPE_STRING) {
                    for (size_t j = 0; j < n; ++j) {
                        emit_cstr(gguf_get_arr_str(gctx, id, j));
                    }
                } else {
                    const size_t eb = elem_bytes(et);
                    const void * raw = gguf_get_arr_data(gctx, id);
                    if (raw && eb > 0 && n > 0 && n <= std::numeric_limits<size_t>::max() / eb) {
                        sink(user, raw, eb * n);
                    }
                }
                break;
            }
            default: break;
        }
    }
}

} // namespace zwaan::native
