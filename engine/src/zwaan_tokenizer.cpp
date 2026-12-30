// Thin C++ RAII adapter delegating tokenizer, pre-tokenization, streaming UTF-8,
// and chat template rendering to canonical Rust `zwaan-engine-core` (R3a).

#include "zwaan_tokenizer.h"

#include "zwaan_internal_sampling_abi.h"
#include "zwaan_internal_tokenizer_abi.h"

#include <cstring>
#include <unordered_map>
#include <utility>

namespace zwaan::native {

namespace {

enum : uint32_t {
    kGgufU8 = 0, kGgufI8 = 1, kGgufU16 = 2, kGgufI16 = 3, kGgufU32 = 4, kGgufI32 = 5,
    kGgufF32 = 6, kGgufBool = 7, kGgufStr = 8, kGgufArr = 9, kGgufU64 = 10, kGgufI64 = 11, kGgufF64 = 12,
};

struct TokStreamBuf {
    std::vector<uint8_t> data;
    static void sink(void * user, const void * p, size_t n) {
        auto * self = static_cast<TokStreamBuf *>(user);
        const auto * b = static_cast<const uint8_t *>(p);
        self->data.insert(self->data.end(), b, b + n);
    }
};

struct ByteReader {
    const uint8_t * p = nullptr;
    size_t          n = 0;
    size_t          pos = 0;
    bool take(void * dst, size_t len) {
        if (len > n - pos) { return false; }
        std::memcpy(dst, p + pos, len);
        pos += len;
        return true;
    }
    bool u32(uint32_t & out) { return take(&out, sizeof(out)); }
    bool u64(uint64_t & out) { return take(&out, sizeof(out)); }
    bool str(std::string & out) {
        uint64_t len = 0;
        if (!u64(len) || len > n - pos) { return false; }
        out.assign(reinterpret_cast<const char *>(p + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }
    bool skip(uint64_t len) {
        if (len > n - pos) { return false; }
        pos += static_cast<size_t>(len);
        return true;
    }
};

size_t gguf_scalar_bytes(uint32_t t) {
    switch (t) {
        case kGgufU8: case kGgufI8: case kGgufBool: return 1u;
        case kGgufU16: case kGgufI16: return 2u;
        case kGgufU32: case kGgufI32: case kGgufF32: return 4u;
        case kGgufU64: case kGgufI64: case kGgufF64: return 8u;
        default: return 0u;
    }
}

// Temporary GGUF KV reader until R4a moves GGUF parsing to Rust.
struct RawTokKv {
    bool ok = true;
    std::string error;
    std::unordered_map<std::string, uint32_t> key_type;
    std::unordered_map<std::string, uint32_t> arr_type;
    std::vector<float>   scores;
    std::vector<int32_t> token_types;
    std::vector<uint8_t> precompiled_charsmap;
    bool has_scores   = false;
    bool has_ttypes   = false;
    bool has_charsmap = false;
};

RawTokKv extract_raw_tokenizer_kv(const NativeGgufModel & model) {
    TokStreamBuf buf;
    model.stream_tokenizer_kv(&TokStreamBuf::sink, &buf);
    RawTokKv out;
    ByteReader r{buf.data.data(), buf.data.size(), 0};
    uint64_t n_keys = 0;
    if (!r.u64(n_keys)) { return out; }

    for (uint64_t i = 0; i < n_keys; ++i) {
        std::string key;
        uint32_t kt = 0;
        if (!r.str(key) || !r.u32(kt)) { out.ok = false; out.error = "truncated tokenizer KV stream"; return out; }
        out.key_type[key] = kt;
        if (kt == kGgufStr) {
            std::string dummy;
            if (!r.str(dummy)) { out.ok = false; out.error = "truncated string KV for " + key; return out; }
        } else if (kt == kGgufArr) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!r.u32(et) || !r.u64(cnt)) { out.ok = false; out.error = "truncated array header for " + key; return out; }
            out.arr_type[key] = et;
            if (et == kGgufStr) {
                std::string dummy;
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!r.str(dummy)) { out.ok = false; out.error = "truncated string elem for " + key; return out; }
                }
            } else {
                const size_t eb = gguf_scalar_bytes(et);
                if (eb == 0 || (cnt > 0 && cnt > (r.n - r.pos) / eb)) {
                    out.ok = false; out.error = "invalid/truncated array payload for " + key; return out;
                }
                const uint8_t * raw = r.p + r.pos;
                if (key == "tokenizer.ggml.scores") {
                    out.has_scores = true;
                    if (et == kGgufF32 && cnt <= 2'000'000ULL) {
                        out.scores.resize(static_cast<size_t>(cnt));
                        if (cnt > 0) { std::memcpy(out.scores.data(), raw, static_cast<size_t>(cnt * 4)); }
                    } else if (et == kGgufI32 && cnt <= 2'000'000ULL) {
                        out.scores.resize(static_cast<size_t>(cnt));
                        for (size_t j = 0; j < cnt; ++j) {
                            int32_t v = 0;
                            std::memcpy(&v, raw + j * 4, 4);
                            out.scores[j] = static_cast<float>(v);
                        }
                    }
                } else if (key == "tokenizer.ggml.token_type") {
                    out.has_ttypes = true;
                    if (et == kGgufI32 && cnt <= 2'000'000ULL) {
                        out.token_types.resize(static_cast<size_t>(cnt));
                        if (cnt > 0) { std::memcpy(out.token_types.data(), raw, static_cast<size_t>(cnt * 4)); }
                    }
                } else if (key == "tokenizer.ggml.precompiled_charsmap") {
                    out.has_charsmap = true;
                    if ((et == kGgufU8 || et == kGgufI8) && cnt <= (16ULL << 20)) {
                        out.precompiled_charsmap.assign(raw, raw + cnt);
                    }
                }
                if (!r.skip(eb * cnt)) { out.ok = false; out.error = "truncated array skip for " + key; return out; }
            }
        } else {
            const size_t sb = gguf_scalar_bytes(kt);
            if (sb == 0 || !r.skip(sb)) { out.ok = false; out.error = "invalid/truncated scalar KV for " + key; return out; }
        }
    }
    return out;
}

void emit_to_string(void * ctx, const uint8_t * data, size_t len) {
    auto * s = static_cast<std::string *>(ctx);
    s->assign(reinterpret_cast<const char *>(data), len);
}

void emit_to_ids(void * ctx, const int32_t * data, size_t len) {
    auto * v = static_cast<std::vector<int32_t> *>(ctx);
    v->assign(data, data + len);
}

void emit_to_words(void * ctx, const uint8_t * data, size_t len) {
    auto * v = static_cast<std::vector<std::string> *>(ctx);
    v->emplace_back(reinterpret_cast<const char *>(data), len);
}

struct MetaCtx {
    std::string * model;
    std::string * pre;
    std::string * tmpl;
};

void emit_meta_model(void * ctx, const uint8_t * data, size_t len) {
    static_cast<MetaCtx *>(ctx)->model->assign(reinterpret_cast<const char *>(data), len);
}
void emit_meta_pre(void * ctx, const uint8_t * data, size_t len) {
    static_cast<MetaCtx *>(ctx)->pre->assign(reinterpret_cast<const char *>(data), len);
}
void emit_meta_tmpl(void * ctx, const uint8_t * data, size_t len) {
    static_cast<MetaCtx *>(ctx)->tmpl->assign(reinterpret_cast<const char *>(data), len);
}

inline uint8_t encode_tristate(const std::optional<bool> & opt) {
    if (!opt.has_value()) { return 0u; }
    return *opt ? 2u : 1u;
}

void pack_messages(
        const std::vector<ChatMessage> & messages,
        std::vector<const uint8_t *> &   roles,
        std::vector<size_t> &            role_lens,
        std::vector<const uint8_t *> &   contents,
        std::vector<size_t> &            content_lens) {
    roles.reserve(messages.size());
    role_lens.reserve(messages.size());
    contents.reserve(messages.size());
    content_lens.reserve(messages.size());
    for (const auto & m : messages) {
        roles.push_back(reinterpret_cast<const uint8_t *>(m.role.data()));
        role_lens.push_back(m.role.size());
        contents.push_back(reinterpret_cast<const uint8_t *>(m.content.data()));
        content_lens.push_back(m.content.size());
    }
}

} // namespace

/* ==================== StreamingUtf8Decoder ==================== */

StreamingUtf8Decoder::~StreamingUtf8Decoder() {
    if (filter_) { zwaan_internal_stream_filter_destroy(filter_); }
}

StreamingUtf8Decoder::StreamingUtf8Decoder(StreamingUtf8Decoder && other) noexcept
    : filter_(std::exchange(other.filter_, nullptr)) {}

StreamingUtf8Decoder & StreamingUtf8Decoder::operator=(StreamingUtf8Decoder && other) noexcept {
    if (this != &other) {
        if (filter_) { zwaan_internal_stream_filter_destroy(filter_); }
        filter_ = std::exchange(other.filter_, nullptr);
    }
    return *this;
}

zwaan_stream_filter * StreamingUtf8Decoder::ensure_filter() {
    if (!filter_) {
        filter_ = zwaan_internal_stream_filter_create(nullptr, nullptr, 0);
    }
    return filter_;
}

std::string StreamingUtf8Decoder::push(const std::string & raw_bytes) {
    zwaan_stream_filter * f = ensure_filter();
    if (!f) { return {}; }
    const uint8_t * out_ptr = nullptr;
    size_t out_len = 0;
    uint8_t stopped = 0;
    if (zwaan_internal_stream_filter_push(
            f, reinterpret_cast<const uint8_t *>(raw_bytes.data()), raw_bytes.size(),
            &out_ptr, &out_len, &stopped) != 0 || !out_ptr || out_len == 0) {
        return {};
    }
    return std::string(reinterpret_cast<const char *>(out_ptr), out_len);
}

std::string StreamingUtf8Decoder::flush() {
    if (!filter_) { return {}; }
    const uint8_t * out_ptr = nullptr;
    size_t out_len = 0;
    uint8_t stopped = 0;
    if (zwaan_internal_stream_filter_finish(filter_, &out_ptr, &out_len, &stopped) != 0 ||
        !out_ptr || out_len == 0) {
        return {};
    }
    return std::string(reinterpret_cast<const char *>(out_ptr), out_len);
}

void StreamingUtf8Decoder::reset() {
    if (filter_) { zwaan_internal_stream_filter_reset(filter_); }
}

bool StreamingUtf8Decoder::has_pending() const {
    return filter_ && zwaan_internal_stream_filter_has_pending(filter_) != 0;
}

/* ==================== detail adapters ==================== */

namespace detail {

bool resolve_bpe_pre_kind(
        const std::string & pre_name,
        PreKind &           out_pre,
        bool &              out_ignore_merges,
        bool &              out_add_bos,
        bool &              out_clean_spaces,
        bool &              out_escape_ws,
        bool &              out_raw_utf8,
        bool &              out_bos_null,
        MetaspacePrepend &  out_prepend) {
    zwaan_tok_resolved_pre_c_t rp{};
    if (zwaan_internal_tok_resolve_bpe_pre(
            reinterpret_cast<const uint8_t *>(pre_name.data()), pre_name.size(), &rp) == 0) {
        return false;
    }
    out_pre           = static_cast<PreKind>(rp.pre_kind);
    out_ignore_merges = rp.ignore_merges != 0;
    out_add_bos       = rp.add_bos != 0;
    out_clean_spaces  = rp.clean_spaces != 0;
    out_escape_ws     = rp.escape_ws != 0;
    out_raw_utf8      = rp.raw_utf8 != 0;
    out_bos_null      = rp.bos_null != 0;
    out_prepend       = static_cast<MetaspacePrepend>(rp.metaspace_prepend);
    return true;
}

void pretokenize_family(
        PreKind                    pre,
        const std::string &        text,
        bool                       add_space_prefix,
        std::vector<std::string> & out_words) {
    (void)zwaan_internal_tok_pretokenize_family(
        static_cast<uint8_t>(pre),
        reinterpret_cast<const uint8_t *>(text.data()),
        text.size(),
        add_space_prefix ? 1u : 0u,
        &emit_to_words,
        &out_words);
}

TokenizerResult render_chat_template(
        const std::string &              model_tmpl,
        const std::string &              tmpl_override,
        const std::string &              /*bos_str*/,
        const std::string &              eos_str,
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        std::string &                    out_prompt) {
    out_prompt.clear();
    std::vector<const uint8_t *> roles, contents;
    std::vector<size_t> role_lens, content_lens;
    pack_messages(messages, roles, role_lens, contents, content_lens);
    char err_buf[512] = {};
    const int32_t rc = zwaan_internal_chat_render(
        reinterpret_cast<const uint8_t *>(model_tmpl.data()), model_tmpl.size(),
        reinterpret_cast<const uint8_t *>(tmpl_override.data()), tmpl_override.size(),
        reinterpret_cast<const uint8_t *>(eos_str.data()), eos_str.size(),
        roles.empty() ? nullptr : roles.data(),
        role_lens.empty() ? nullptr : role_lens.data(),
        contents.empty() ? nullptr : contents.data(),
        content_lens.empty() ? nullptr : content_lens.data(),
        messages.size(),
        add_assistant ? 1u : 0u,
        &emit_to_string,
        &out_prompt,
        err_buf,
        sizeof(err_buf));
    if (rc != 0) { return {false, err_buf[0] ? err_buf : "chat template render failed"}; }
    return {true, {}};
}

} // namespace detail

/* ==================== ZwaanTokenizer ==================== */

ZwaanTokenizer::~ZwaanTokenizer() {
    if (handle_) { zwaan_internal_tok_destroy(handle_); }
}

ZwaanTokenizer::ZwaanTokenizer(ZwaanTokenizer && other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      vocab_size_(other.vocab_size_),
      bos_token_id_(other.bos_token_id_),
      eos_token_id_(other.eos_token_id_),
      unk_token_id_(other.unk_token_id_),
      eot_token_id_(other.eot_token_id_),
      eom_token_id_(other.eom_token_id_),
      pad_token_id_(other.pad_token_id_),
      add_bos_token_(other.add_bos_token_),
      add_eos_token_(other.add_eos_token_),
      tokenizer_model_(std::move(other.tokenizer_model_)),
      pre_type_(std::move(other.pre_type_)),
      chat_template_(std::move(other.chat_template_)) {}

ZwaanTokenizer & ZwaanTokenizer::operator=(ZwaanTokenizer && other) noexcept {
    if (this != &other) {
        if (handle_) { zwaan_internal_tok_destroy(handle_); }
        handle_          = std::exchange(other.handle_, nullptr);
        vocab_size_      = other.vocab_size_;
        bos_token_id_    = other.bos_token_id_;
        eos_token_id_    = other.eos_token_id_;
        unk_token_id_    = other.unk_token_id_;
        eot_token_id_    = other.eot_token_id_;
        eom_token_id_    = other.eom_token_id_;
        pad_token_id_    = other.pad_token_id_;
        add_bos_token_   = other.add_bos_token_;
        add_eos_token_   = other.add_eos_token_;
        tokenizer_model_ = std::move(other.tokenizer_model_);
        pre_type_        = std::move(other.pre_type_);
        chat_template_   = std::move(other.chat_template_);
    }
    return *this;
}

TokenizerResult ZwaanTokenizer::load(
        const NativeGgufModel &           model,
        std::unique_ptr<ZwaanTokenizer> & out_tok) {
    out_tok.reset();
    const RawTokKv raw = extract_raw_tokenizer_kv(model);
    if (!raw.ok) { return {false, raw.error}; }

    auto model_it = raw.key_type.find("tokenizer.ggml.model");
    if (model_it == raw.key_type.end() || model_it->second != kGgufStr) {
        return {false, "GGUF missing or non-string 'tokenizer.ggml.model'"};
    }
    const std::string tok_model = model.kv_string("tokenizer.ggml.model").value_or("");
    const std::string pre_hint  = model.kv_string("tokenizer.ggml.pre").value_or("");
    const std::string chat_tmpl = model.kv_string("tokenizer.chat_template").value_or("");
    const std::string & gname   = model.metadata().general_name;

    auto tokens_it = raw.key_type.find("tokenizer.ggml.tokens");
    if (tokens_it == raw.key_type.end() || tokens_it->second != kGgufArr ||
        raw.arr_type.at("tokenizer.ggml.tokens") != kGgufStr) {
        return {false, "GGUF missing or invalid 'tokenizer.ggml.tokens' string array"};
    }
    auto tokens_opt = model.kv_string_array("tokenizer.ggml.tokens");
    if (!tokens_opt || tokens_opt->empty()) { return {false, "GGUF 'tokenizer.ggml.tokens' array is empty"}; }

    std::vector<const uint8_t *> tok_ptrs;
    std::vector<size_t> tok_lens;
    tok_ptrs.reserve(tokens_opt->size());
    tok_lens.reserve(tokens_opt->size());
    for (const auto & s : *tokens_opt) {
        tok_ptrs.push_back(reinterpret_cast<const uint8_t *>(s.data()));
        tok_lens.push_back(s.size());
    }

    std::optional<std::vector<std::string>> merges_opt;
    std::vector<const uint8_t *> merge_ptrs;
    std::vector<size_t> merge_lens;
    bool has_merges = false;
    auto mit = raw.key_type.find("tokenizer.ggml.merges");
    if (mit != raw.key_type.end() && mit->second == kGgufArr &&
        raw.arr_type.at("tokenizer.ggml.merges") == kGgufStr) {
        merges_opt = model.kv_string_array("tokenizer.ggml.merges");
        if (!merges_opt) { return {false, "failed reading 'tokenizer.ggml.merges'"}; }
        has_merges = true;
        merge_ptrs.reserve(merges_opt->size());
        merge_lens.reserve(merges_opt->size());
        for (const auto & s : *merges_opt) {
            merge_ptrs.push_back(reinterpret_cast<const uint8_t *>(s.data()));
            merge_lens.push_back(s.size());
        }
    }

    const auto metaspace = model.kv_string("tokenizer.ggml.metaspace_prepend_scheme");
    const auto bos_opt = model.kv_i64("tokenizer.ggml.bos_token_id");
    const auto eos_opt = model.kv_i64("tokenizer.ggml.eos_token_id");
    const auto eot_opt = model.kv_i64("tokenizer.ggml.eot_token_id");
    const auto eom_opt = model.kv_i64("tokenizer.ggml.eom_token_id");
    const auto unk_opt = model.kv_i64("tokenizer.ggml.unknown_token_id");
    const auto pad_opt = model.kv_i64("tokenizer.ggml.padding_token_id");

    zwaan_tok_load_input_c_t inp{};
    inp.model             = reinterpret_cast<const uint8_t *>(tok_model.data());
    inp.model_len         = tok_model.size();
    inp.pre_hint          = reinterpret_cast<const uint8_t *>(pre_hint.data());
    inp.pre_hint_len      = pre_hint.size();
    inp.chat_template     = reinterpret_cast<const uint8_t *>(chat_tmpl.data());
    inp.chat_template_len = chat_tmpl.size();
    inp.general_name      = reinterpret_cast<const uint8_t *>(gname.data());
    inp.general_name_len  = gname.size();
    inp.tokens            = tok_ptrs.data();
    inp.token_lens        = tok_lens.data();
    inp.n_tokens          = tok_ptrs.size();
    inp.has_merges        = has_merges ? 1u : 0u;
    inp.merges            = merge_ptrs.empty() ? nullptr : merge_ptrs.data();
    inp.merge_lens        = merge_lens.empty() ? nullptr : merge_lens.data();
    inp.n_merges          = merge_ptrs.size();

    if (raw.has_scores) {
        inp.has_scores       = 1u;
        inp.scores_elem_type = raw.arr_type.at("tokenizer.ggml.scores");
        inp.scores           = raw.scores.empty() ? nullptr : raw.scores.data();
        inp.n_scores         = raw.scores.size();
    }
    if (raw.has_ttypes) {
        inp.has_token_types       = 1u;
        inp.token_types_elem_type = raw.arr_type.at("tokenizer.ggml.token_type");
        inp.token_types           = raw.token_types.empty() ? nullptr : raw.token_types.data();
        inp.n_token_types         = raw.token_types.size();
    }
    if (raw.has_charsmap) {
        inp.has_charsmap       = 1u;
        inp.charsmap_elem_type = raw.arr_type.at("tokenizer.ggml.precompiled_charsmap");
        inp.charsmap           = raw.precompiled_charsmap.empty() ? nullptr : raw.precompiled_charsmap.data();
        inp.charsmap_len       = raw.precompiled_charsmap.size();
    }

    inp.add_space_prefix         = encode_tristate(model.kv_bool("tokenizer.ggml.add_space_prefix"));
    inp.remove_extra_whitespaces = encode_tristate(model.kv_bool("tokenizer.ggml.remove_extra_whitespaces"));
    inp.clean_spaces             = encode_tristate(model.kv_bool("tokenizer.ggml.clean_spaces"));
    inp.escape_whitespaces       = encode_tristate(model.kv_bool("tokenizer.ggml.escape_whitespaces"));
    inp.treat_ws_as_suffix       = encode_tristate(model.kv_bool("tokenizer.ggml.treat_whitespace_as_suffix"));
    inp.add_bos_token            = encode_tristate(model.kv_bool("tokenizer.ggml.add_bos_token"));
    inp.add_eos_token            = encode_tristate(model.kv_bool("tokenizer.ggml.add_eos_token"));
    inp.normalizer_nfc           = encode_tristate(model.kv_bool("tokenizer.ggml.normalizer.nfc"));

    if (metaspace.has_value()) {
        inp.has_metaspace_prepend = 1u;
        inp.metaspace_prepend     = reinterpret_cast<const uint8_t *>(metaspace->data());
        inp.metaspace_prepend_len = metaspace->size();
    }
    if (bos_opt) { inp.has_bos = 1u; inp.bos_token_id = *bos_opt; }
    if (eos_opt) { inp.has_eos = 1u; inp.eos_token_id = *eos_opt; }
    if (eot_opt) { inp.has_eot = 1u; inp.eot_token_id = *eot_opt; }
    if (eom_opt) { inp.has_eom = 1u; inp.eom_token_id = *eom_opt; }
    if (unk_opt) { inp.has_unk = 1u; inp.unk_token_id = *unk_opt; }
    if (pad_opt) { inp.has_pad = 1u; inp.pad_token_id = *pad_opt; }

    auto tok = std::make_unique<ZwaanTokenizer>();
    char err_buf[512] = {};
    if (zwaan_internal_tok_create(&inp, &tok->handle_, err_buf, sizeof(err_buf)) != 0 || !tok->handle_) {
        return {false, err_buf[0] ? err_buf : "failed to create Rust tokenizer"};
    }

    zwaan_tok_info_c_t info{};
    if (zwaan_internal_tok_info(tok->handle_, &info) != 0) {
        return {false, "failed to read Rust tokenizer metadata"};
    }
    tok->vocab_size_    = info.vocab_size;
    tok->bos_token_id_  = info.bos_token;
    tok->eos_token_id_  = info.eos_token;
    tok->unk_token_id_  = info.unk_token;
    tok->eot_token_id_  = info.eot_token;
    tok->eom_token_id_  = info.eom_token;
    tok->pad_token_id_  = info.pad_token;
    tok->add_bos_token_ = info.add_bos_default != 0;
    tok->add_eos_token_ = info.add_eos_default != 0;

    MetaCtx mctx{&tok->tokenizer_model_, &tok->pre_type_, &tok->chat_template_};
    zwaan_internal_tok_get_meta_strings(tok->handle_, &emit_meta_model, &emit_meta_pre, &emit_meta_tmpl, &mctx);
    out_tok = std::move(tok);
    return {true, {}};
}

int32_t ZwaanTokenizer::find_token(const std::string & text) const {
    return handle_ ? zwaan_internal_tok_find_token(
        handle_, reinterpret_cast<const uint8_t *>(text.data()), text.size()) : -1;
}

bool ZwaanTokenizer::is_eog(int32_t token_id) const {
    return handle_ && (zwaan_internal_tok_token_flags(handle_, token_id) & ZWAAN_TOK_FLAG_EOG) != 0;
}
bool ZwaanTokenizer::is_control(int32_t token_id) const {
    return handle_ && (zwaan_internal_tok_token_flags(handle_, token_id) & ZWAAN_TOK_FLAG_CONTROL) != 0;
}
bool ZwaanTokenizer::is_special(int32_t token_id) const {
    return handle_ && (zwaan_internal_tok_token_flags(handle_, token_id) & ZWAAN_TOK_FLAG_SPECIAL) != 0;
}
bool ZwaanTokenizer::is_user_defined(int32_t token_id) const {
    return handle_ && (zwaan_internal_tok_token_flags(handle_, token_id) & ZWAAN_TOK_FLAG_USER_DEFINED) != 0;
}
bool ZwaanTokenizer::is_byte(int32_t token_id) const {
    return handle_ && (zwaan_internal_tok_token_flags(handle_, token_id) & ZWAAN_TOK_FLAG_BYTE) != 0;
}
bool ZwaanTokenizer::is_unused(int32_t token_id) const {
    return handle_ && (zwaan_internal_tok_token_flags(handle_, token_id) & ZWAAN_TOK_FLAG_UNUSED) != 0;
}

std::vector<int32_t> ZwaanTokenizer::encode(
        const std::string & text,
        bool                add_special,
        bool                parse_special) const {
    std::vector<int32_t> out;
    if (!handle_) { return out; }
    (void)zwaan_internal_tok_encode(
        handle_,
        reinterpret_cast<const uint8_t *>(text.data()),
        text.size(),
        add_special ? 1u : 0u,
        parse_special ? 1u : 0u,
        &emit_to_ids,
        &out);
    return out;
}

std::string ZwaanTokenizer::token_to_piece(int32_t token_id, bool special) const {
    std::string out;
    if (!handle_) { return out; }
    (void)zwaan_internal_tok_token_to_piece(
        handle_, token_id, special ? 1u : 0u, &emit_to_string, &out);
    return out;
}

std::string ZwaanTokenizer::decode(
        const int32_t * tokens,
        size_t          n_tokens,
        bool            remove_special,
        bool            unparse_special) const {
    std::string out;
    if (!handle_ || !tokens || n_tokens == 0) { return out; }
    (void)zwaan_internal_tok_decode(
        handle_, tokens, n_tokens,
        remove_special ? 1u : 0u,
        unparse_special ? 1u : 0u,
        &emit_to_string, &out);
    return out;
}

TokenizerResult ZwaanTokenizer::apply_chat_template(
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        const std::string &              tmpl_override,
        std::string &                    out_prompt) const {
    out_prompt.clear();
    if (!handle_) { return {false, "null tokenizer handle"}; }
    std::vector<const uint8_t *> roles, contents;
    std::vector<size_t> role_lens, content_lens;
    pack_messages(messages, roles, role_lens, contents, content_lens);
    char err_buf[512] = {};
    const int32_t rc = zwaan_internal_tok_apply_chat_template(
        handle_,
        roles.empty() ? nullptr : roles.data(),
        role_lens.empty() ? nullptr : role_lens.data(),
        contents.empty() ? nullptr : contents.data(),
        content_lens.empty() ? nullptr : content_lens.data(),
        messages.size(),
        add_assistant ? 1u : 0u,
        reinterpret_cast<const uint8_t *>(tmpl_override.data()),
        tmpl_override.size(),
        &emit_to_string,
        &out_prompt,
        err_buf,
        sizeof(err_buf));
    if (rc != 0) { return {false, err_buf[0] ? err_buf : "chat template render failed"}; }
    return {true, {}};
}

} // namespace zwaan::native
