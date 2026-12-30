// Thin C++ wrapper over canonical Rust `zwaan-engine-core::gguf` KV store (R4a).
// Zero gguf.h / libllama dependency.

#include "zwaan_gguf_internal.h"

#include <limits>
#include <utility>

extern "C" {
using ZwaanEcEmitBytesFn = void (*)(void * user, const uint8_t * data, size_t len);
using ZwaanEcEmitI64Fn   = void (*)(void * user, const int64_t * data, size_t len);
using ZwaanEcEmitU64Fn   = void (*)(void * user, const uint64_t * data, size_t len);
using ZwaanEcEmitF32Fn   = void (*)(void * user, const float * data, size_t len);

void    zwaan_ec_gguf_kv_info(const ZwaanEcGgufKv * kv, uint32_t * out_version, uint64_t * out_alignment, uint64_t * out_total_kv);
uint8_t zwaan_ec_gguf_kv_has(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len);
uint8_t zwaan_ec_gguf_kv_string(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, ZwaanEcEmitBytesFn emit, void * user);
uint8_t zwaan_ec_gguf_kv_i64(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, int64_t * out);
uint8_t zwaan_ec_gguf_kv_u64(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, uint64_t * out);
uint8_t zwaan_ec_gguf_kv_f64(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, double * out);
uint8_t zwaan_ec_gguf_kv_bool(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, uint8_t * out);
uint8_t zwaan_ec_gguf_kv_arr_len(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, size_t * out);
uint8_t zwaan_ec_gguf_kv_i64_array(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, ZwaanEcEmitI64Fn emit, void * user);
uint8_t zwaan_ec_gguf_kv_u64_array(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, ZwaanEcEmitU64Fn emit, void * user);
uint8_t zwaan_ec_gguf_kv_f32_array(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, ZwaanEcEmitF32Fn emit, void * user);
uint8_t zwaan_ec_gguf_kv_string_array(const ZwaanEcGgufKv * kv, const uint8_t * key, size_t key_len, ZwaanEcEmitBytesFn emit, void * user);
void    zwaan_ec_gguf_stream_tokenizer_kv(const ZwaanEcGgufKv * kv, ZwaanEcEmitBytesFn emit, void * user);
}

namespace zwaan::native {

namespace {

void sink_str(void * user, const uint8_t * data, size_t len) {
    static_cast<std::string *>(user)->assign(reinterpret_cast<const char *>(data), len);
}

void sink_str_vec(void * user, const uint8_t * data, size_t len) {
    static_cast<std::vector<std::string> *>(user)->emplace_back(reinterpret_cast<const char *>(data), len);
}

void sink_i64_vec(void * user, const int64_t * data, size_t len) {
    static_cast<std::vector<int64_t> *>(user)->assign(data, data + len);
}

void sink_u64_vec(void * user, const uint64_t * data, size_t len) {
    static_cast<std::vector<uint64_t> *>(user)->assign(data, data + len);
}

void sink_f32_vec(void * user, const float * data, size_t len) {
    static_cast<std::vector<float> *>(user)->assign(data, data + len);
}

struct StreamCtx {
    void (*sink)(void * user, const void * data, size_t len);
    void * user;
};

void sink_stream(void * user, const uint8_t * data, size_t len) {
    auto * ctx = static_cast<StreamCtx *>(user);
    ctx->sink(ctx->user, data, len);
}

std::optional<std::string> rs_str(const ZwaanEcGgufKv * kv, const std::string & k) {
    std::string out;
    if (zwaan_ec_gguf_kv_string(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &sink_str, &out) == 0) {
        return std::nullopt;
    }
    return out;
}

std::optional<int64_t> rs_i64(const ZwaanEcGgufKv * kv, const std::string & k) {
    int64_t v = 0;
    if (zwaan_ec_gguf_kv_i64(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &v) == 0) {
        return std::nullopt;
    }
    return v;
}

std::optional<uint64_t> rs_u64(const ZwaanEcGgufKv * kv, const std::string & k) {
    uint64_t v = 0;
    if (zwaan_ec_gguf_kv_u64(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &v) == 0) {
        return std::nullopt;
    }
    return v;
}

std::optional<double> rs_f64(const ZwaanEcGgufKv * kv, const std::string & k) {
    double v = 0.0;
    if (zwaan_ec_gguf_kv_f64(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &v) == 0) {
        return std::nullopt;
    }
    return v;
}

std::optional<bool> rs_bool(const ZwaanEcGgufKv * kv, const std::string & k) {
    uint8_t v = 0;
    if (zwaan_ec_gguf_kv_bool(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &v) == 0) {
        return std::nullopt;
    }
    return v != 0;
}

std::optional<std::vector<int64_t>> rs_i64_arr(const ZwaanEcGgufKv * kv, const std::string & k) {
    std::vector<int64_t> out;
    if (zwaan_ec_gguf_kv_i64_array(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &sink_i64_vec, &out) == 0) {
        return std::nullopt;
    }
    return out;
}

std::optional<std::vector<uint64_t>> rs_u64_arr(const ZwaanEcGgufKv * kv, const std::string & k) {
    std::vector<uint64_t> out;
    if (zwaan_ec_gguf_kv_u64_array(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &sink_u64_vec, &out) == 0) {
        return std::nullopt;
    }
    return out;
}

std::optional<std::vector<float>> rs_f32_arr(const ZwaanEcGgufKv * kv, const std::string & k) {
    std::vector<float> out;
    if (zwaan_ec_gguf_kv_f32_array(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &sink_f32_vec, &out) == 0) {
        return std::nullopt;
    }
    return out;
}

std::optional<std::vector<std::string>> rs_str_arr(const ZwaanEcGgufKv * kv, const std::string & k) {
    std::vector<std::string> out;
    if (zwaan_ec_gguf_kv_string_array(kv, reinterpret_cast<const uint8_t *>(k.data()), k.size(), &sink_str_vec, &out) == 0) {
        return std::nullopt;
    }
    return out;
}

} // namespace

namespace detail {

void populate_model_metadata(const ZwaanEcGgufKv * kv, uint32_t split_count, ModelMetadata & m) {
    if (!kv) { return; }
    uint32_t ver = 0;
    uint64_t align = 32, total_kv = 0;
    zwaan_ec_gguf_kv_info(kv, &ver, &align, &total_kv);
    m.gguf_version   = ver;
    m.alignment      = align;
    m.split_count    = split_count;
    m.total_kv_pairs = total_kv;

    if (auto s = rs_str(kv, "general.architecture"))    { m.architecture = *s; }
    if (auto s = rs_str(kv, "general.name"))            { m.general_name = *s; }
    if (auto s = rs_str(kv, "general.type"))            { m.general_type = *s; }
    if (auto s = rs_str(kv, "tokenizer.chat_template")) { m.chat_template = *s; }
    if (auto u = rs_u64(kv, "general.file_type");
        u && *u <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        m.has_file_type = true;
        m.file_type = static_cast<uint32_t>(*u);
    }
    if (auto u = rs_u64(kv, "general.quantization_version");
        u && *u <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        m.has_quant_version = true;
        m.quant_version = static_cast<uint32_t>(*u);
    }
    if (auto s = rs_str(kv, "quantize.imatrix.file")) {
        m.imatrix.present = true;
        m.imatrix.file = *s;
    }
    if (auto s = rs_str(kv, "quantize.imatrix.dataset")) {
        m.imatrix.present = true;
        m.imatrix.dataset = *s;
    }
    if (auto u = rs_u64(kv, "quantize.imatrix.entries_count")) {
        m.imatrix.present = true;
        m.imatrix.has_entries_count = true;
        m.imatrix.entries_count = *u;
    }
    if (auto u = rs_u64(kv, "quantize.imatrix.chunks_count")) {
        m.imatrix.present = true;
        m.imatrix.has_chunks_count = true;
        m.imatrix.chunks_count = *u;
    }
    if (auto i = rs_i64(kv, "tokenizer.ggml.bos_token_id"))     { m.bos_token_id = *i; }
    if (auto i = rs_i64(kv, "tokenizer.ggml.eos_token_id"))     { m.eos_token_id = *i; }
    if (auto i = rs_i64(kv, "tokenizer.ggml.padding_token_id")) { m.pad_token_id = *i; }

    const std::string & arch = m.architecture;
    auto ak = [&](const char * suf) -> std::string {
        return arch.empty() ? std::string(suf) : (arch + "." + suf);
    };
    if (auto v = rs_i64(kv, ak("vocab_size"))) {
        m.vocab_size = *v;
    } else {
        size_t alen = 0;
        const char * tkey = "tokenizer.ggml.tokens";
        if (zwaan_ec_gguf_kv_arr_len(kv, reinterpret_cast<const uint8_t *>(tkey), 21, &alen) != 0) {
            m.vocab_size = static_cast<int64_t>(alen);
        }
    }

    if (auto v = rs_i64(kv, ak("block_count")))          { m.block_count = *v; }
    if (auto v = rs_i64(kv, ak("nextn_predict_layers"))) { m.nextn_predict_layers = *v; }
    if (auto v = rs_i64(kv, ak("embedding_length")))     { m.embedding_length = *v; }
    if (auto v = rs_i64(kv, ak("feed_forward_length")))  { m.feed_forward_length = *v; }
    if (auto v = rs_i64(kv, ak("context_length")))       { m.context_length = *v; }
    if (auto v = rs_i64(kv, ak("attention.head_count"))) { m.head_count = *v; }

    const std::string hkv_key = ak("attention.head_count_kv");
    if (auto arr = rs_i64_arr(kv, hkv_key)) {
        m.head_count_kv_per_layer = std::move(*arr);
        if (!m.head_count_kv_per_layer.empty()) {
            m.head_count_kv = m.head_count_kv_per_layer.front();
        }
    } else if (auto v = rs_i64(kv, hkv_key)) {
        m.head_count_kv = *v;
    } else if (m.head_count > 0) {
        m.head_count_kv = m.head_count;
    }

    const int64_t def_hd = (m.embedding_length > 0 && m.head_count > 0) ? (m.embedding_length / m.head_count) : 0;
    m.key_length       = rs_i64(kv, ak("attention.key_length")).value_or(def_hd);
    m.value_length     = rs_i64(kv, ak("attention.value_length")).value_or(m.key_length);
    m.key_length_swa   = rs_i64(kv, ak("attention.key_length_swa")).value_or(0);
    m.value_length_swa = rs_i64(kv, ak("attention.value_length_swa")).value_or(0);
    m.sliding_window   = rs_i64(kv, ak("attention.sliding_window")).value_or(0);
    if (auto swa_pat = rs_i64_arr(kv, ak("attention.sliding_window_pattern"))) {
        m.sliding_window_pattern = std::move(*swa_pat);
    }
    m.shared_kv_layers          = rs_i64(kv, ak("attention.shared_kv_layers")).value_or(0);
    m.expert_count              = rs_i64(kv, ak("expert_count")).value_or(0);
    m.expert_used_count         = rs_i64(kv, ak("expert_used_count")).value_or(0);
    m.expert_ffn_length         = rs_i64(kv, ak("expert_feed_forward_length")).value_or(0);
    m.expert_shared_ffn_length  = rs_i64(kv, ak("expert_shared_feed_forward_length")).value_or(0);
    m.expert_group_count        = rs_i64(kv, ak("expert_group_count")).value_or(0);
    m.expert_group_used_count   = rs_i64(kv, ak("expert_group_used_count")).value_or(0);
    m.expert_weights_scale      = static_cast<float>(rs_f64(kv, ak("expert_weights_scale")).value_or(0.0));
    if (auto ew_norm = rs_bool(kv, ak("expert_weights_norm"))) {
        m.has_expert_weights_norm = true;
        m.expert_weights_norm = *ew_norm;
    }
    m.expert_gating_func        = rs_i64(kv, ak("expert_gating_func")).value_or(0);
    m.leading_dense_block_count = rs_i64(kv, ak("leading_dense_block_count")).value_or(0);
    m.kv_lora_rank              = rs_i64(kv, ak("attention.kv_lora_rank")).value_or(0);
    m.q_lora_rank               = rs_i64(kv, ak("attention.q_lora_rank")).value_or(0);

    m.rms_norm_eps        = static_cast<float>(rs_f64(kv, ak("attention.layer_norm_rms_epsilon")).value_or(0.0));
    m.layer_norm_eps      = static_cast<float>(rs_f64(kv, ak("attention.layer_norm_epsilon")).value_or(0.0));
    m.rope_freq_base      = static_cast<float>(rs_f64(kv, ak("rope.freq_base")).value_or(0.0));
    m.rope_freq_base_swa  = static_cast<float>(rs_f64(kv, ak("rope.freq_base_swa")).value_or(0.0));
    m.rope_dim_count      = rs_i64(kv, ak("rope.dimension_count")).value_or(m.key_length);
    m.rope_dim_count_swa  = rs_i64(kv, ak("rope.dimension_count_swa")).value_or(0);
    m.attn_logit_softcap  = static_cast<float>(rs_f64(kv, ak("attn_logit_softcapping")).value_or(0.0));
    m.final_logit_softcap = static_cast<float>(rs_f64(kv, ak("final_logit_softcapping")).value_or(0.0));
    m.embd_length_per_layer = rs_i64(kv, ak("embedding_length_per_layer"))
        .value_or(rs_i64(kv, ak("embedding_length_per_layer_input")).value_or(0));

    m.ssm_conv_kernel         = rs_i64(kv, ak("ssm.conv_kernel")).value_or(0);
    m.ssm_inner_size          = rs_i64(kv, ak("ssm.inner_size")).value_or(0);
    m.ssm_state_size          = rs_i64(kv, ak("ssm.state_size")).value_or(0);
    m.ssm_time_step_rank      = rs_i64(kv, ak("ssm.time_step_rank")).value_or(0);
    m.ssm_group_count         = rs_i64(kv, ak("ssm.group_count")).value_or(0);
    m.full_attention_interval = rs_i64(kv, ak("full_attention_interval")).value_or(0);
    if (auto arr = rs_i64_arr(kv, ak("attention.recurrent_layers"))) { m.recurrent_layers = std::move(*arr); }
    if (auto arr = rs_i64_arr(kv, ak("rope.dimension_sections")))    { m.rope_dimension_sections = std::move(*arr); }
    m.hc_count           = rs_i64(kv, ak("hyper_connection.count")).value_or(0);
    m.hc_low_rank        = rs_i64(kv, ak("hyper_connection.low_rank")).value_or(0);
    m.indexer_head_count = rs_i64(kv, ak("attention.indexer.head_count")).value_or(0);
    m.indexer_key_length = rs_i64(kv, ak("attention.indexer.key_length")).value_or(0);
    m.indexer_top_k      = rs_i64(kv, ak("attention.indexer.top_k")).value_or(0);
    if (auto arr = rs_i64_arr(kv, ak("attention.compress_ratios")))  { m.compress_ratios = std::move(*arr); }
    if (auto arr = rs_i64_arr(kv, ak("ple.layers")))                 { m.ple_layers = std::move(*arr); }
    m.ple_ngram_size      = rs_i64(kv, ak("ple.ngram_size")).value_or(0);
    m.ple_heads_per_ngram = rs_i64(kv, ak("ple.heads_per_ngram")).value_or(0);
    m.ple_conv_kernel     = rs_i64(kv, ak("ple.conv_kernel")).value_or(0);
    m.ple_eos_token_id    = rs_i64(kv, ak("ple.eos_token_id")).value_or(0);
    m.ple_image_token_id  = rs_i64(kv, ak("ple.image_token_id")).value_or(0);
    if (auto arr = rs_u64_arr(kv, ak("ple.layer_multipliers")))      { m.ple_layer_multipliers = std::move(*arr); }
    if (auto arr = rs_u64_arr(kv, ak("ple.head_offsets")))           { m.ple_head_offsets = std::move(*arr); }
    if (auto arr = rs_u64_arr(kv, ak("ple.head_vocab_sizes")))       { m.ple_head_vocab_sizes = std::move(*arr); }
    m.shortconv_l_cache = rs_i64(kv, ak("shortconv.l_cache")).value_or(0);
    m.wkv_head_size     = rs_i64(kv, ak("wkv.head_size")).value_or(0);

    m.has_recurrent = m.ssm_state_size > 0 || m.ssm_inner_size > 0 || m.wkv_head_size > 0 ||
                      m.shortconv_l_cache > 0 || !m.recurrent_layers.empty();
    m.has_sparse_indexer = m.indexer_head_count > 0 || m.indexer_key_length > 0;
    m.has_per_layer_embd = m.embd_length_per_layer > 0;
}

} // namespace detail

const void * NativeGgufModel::kv_store_raw() const {
    return (kv_store_ && kv_store_->primary) ? kv_store_->primary.get() : nullptr;
}

bool NativeGgufModel::has_kv(const std::string & key) const {
    return kv_store_ && kv_store_->primary &&
           zwaan_ec_gguf_kv_has(kv_store_->primary.get(), reinterpret_cast<const uint8_t *>(key.data()), key.size()) != 0;
}

std::optional<std::string> NativeGgufModel::kv_string(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? rs_str(kv_store_->primary.get(), key) : std::nullopt;
}

std::optional<int64_t> NativeGgufModel::kv_i64(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? rs_i64(kv_store_->primary.get(), key) : std::nullopt;
}

std::optional<uint64_t> NativeGgufModel::kv_u64(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? rs_u64(kv_store_->primary.get(), key) : std::nullopt;
}

std::optional<double> NativeGgufModel::kv_f64(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? rs_f64(kv_store_->primary.get(), key) : std::nullopt;
}

std::optional<bool> NativeGgufModel::kv_bool(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? rs_bool(kv_store_->primary.get(), key) : std::nullopt;
}

std::optional<std::vector<int64_t>> NativeGgufModel::kv_i64_array(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? rs_i64_arr(kv_store_->primary.get(), key) : std::nullopt;
}

std::optional<std::vector<float>> NativeGgufModel::kv_f32_array(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? rs_f32_arr(kv_store_->primary.get(), key) : std::nullopt;
}

std::optional<std::vector<std::string>> NativeGgufModel::kv_string_array(const std::string & key) const {
    return (kv_store_ && kv_store_->primary) ? rs_str_arr(kv_store_->primary.get(), key) : std::nullopt;
}

void NativeGgufModel::stream_tokenizer_kv(
        void (*sink)(void * user, const void * data, size_t len),
        void * user) const {
    if (!sink || !kv_store_ || !kv_store_->primary) { return; }
    StreamCtx ctx{sink, user};
    zwaan_ec_gguf_stream_tokenizer_kv(kv_store_->primary.get(), &sink_stream, &ctx);
}

} // namespace zwaan::native
