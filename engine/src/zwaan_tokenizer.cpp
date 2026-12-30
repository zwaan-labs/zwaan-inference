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
    const void * kv = model.kv_store_raw();
    if (!kv) { return {false, "GGUF model has no loaded metadata store"}; }

    auto tok = std::make_unique<ZwaanTokenizer>();
    char err_buf[512] = {};
    if (zwaan_internal_tok_load_from_gguf(kv, &tok->handle_, err_buf, sizeof(err_buf)) != 0 || !tok->handle_) {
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
