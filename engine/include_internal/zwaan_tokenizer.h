#pragma once
// Zwaan Native Tokenizer & Family Chat Templates — Thin RAII Adapter over Rust `zwaan-engine-core`.
//
// Canonical tokenizer, Unicode pre-tokenizers, SPM/UGM/PLaMo2, and 22-family chat templates live
// in `rust/crates/zwaan-engine-core/src/{tokenizer,chat_template.rs}`.
// `StreamingUtf8Decoder` delegates directly to `zwaan_internal_stream_filter_*` (0 stops).

#include "zwaan_gguf_loader.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct zwaan_stream_filter;
struct zwaan_tokenizer_handle;

namespace zwaan::native {

enum class TokenAttr : uint8_t {
    Normal      = 1,
    Unknown     = 2,
    Control     = 3,
    UserDefined = 4,
    Unused      = 5,
    Byte        = 6,
};

struct ChatMessage {
    std::string role;
    std::string content;
};

struct TokenizerResult {
    bool        ok = false;
    std::string error;

    explicit operator bool() const { return ok; }
};

// Stateful incremental UTF-8 assembler backed by canonical Rust `StreamTextFilter` (0 stops).
class StreamingUtf8Decoder {
public:
    StreamingUtf8Decoder() = default;
    ~StreamingUtf8Decoder();

    StreamingUtf8Decoder(StreamingUtf8Decoder && other) noexcept;
    StreamingUtf8Decoder & operator=(StreamingUtf8Decoder && other) noexcept;
    StreamingUtf8Decoder(const StreamingUtf8Decoder &) = delete;
    StreamingUtf8Decoder & operator=(const StreamingUtf8Decoder &) = delete;

    std::string push(const std::string & raw_bytes);
    std::string flush();
    void reset();
    bool has_pending() const;

private:
    zwaan_stream_filter * ensure_filter();
    zwaan_stream_filter * filter_ = nullptr;
};

namespace detail {

enum class PreKind : uint8_t {
    Default = 0,
    Qwen2 = 1,
    Qwen35 = 2,
    Llama3 = 3,
    Smollm = 4,
    Olmo = 5,
    Gpt2 = 6,
    DeepseekLlm = 7,
    DeepseekCoder = 8,
    DeepseekV3 = 9,
    Tekken = 10,
    TekkenNum3 = 11,
    ChatGlm4 = 12,
    Gemma4 = 13,
    Bloom = 14,
    Gpt4o = 15,
    KimiK2 = 16,
};

enum class MetaspacePrepend : uint8_t {
    Never = 0,
    First = 1,
    Always = 2,
};

bool resolve_bpe_pre_kind(
    const std::string & pre_name,
    PreKind &           out_pre,
    bool &              out_ignore_merges,
    bool &              out_add_bos,
    bool &              out_clean_spaces,
    bool &              out_escape_ws,
    bool &              out_raw_utf8,
    bool &              out_bos_null,
    MetaspacePrepend &  out_prepend);

void pretokenize_family(
    PreKind                    pre,
    const std::string &        text,
    bool                       add_space_prefix,
    std::vector<std::string> & out_words);

TokenizerResult render_chat_template(
    const std::string &              model_tmpl,
    const std::string &              tmpl_override,
    const std::string &              bos_str,
    const std::string &              eos_str,
    const std::vector<ChatMessage> & messages,
    bool                             add_assistant,
    std::string &                    out_prompt);

} // namespace detail

class ZwaanTokenizer {
public:
    ZwaanTokenizer() = default;
    ~ZwaanTokenizer();

    ZwaanTokenizer(ZwaanTokenizer && other) noexcept;
    ZwaanTokenizer & operator=(ZwaanTokenizer && other) noexcept;
    ZwaanTokenizer(const ZwaanTokenizer &) = delete;
    ZwaanTokenizer & operator=(const ZwaanTokenizer &) = delete;

    static TokenizerResult load(
        const NativeGgufModel &           model,
        std::unique_ptr<ZwaanTokenizer> & out_tok);

    int32_t vocab_size() const { return vocab_size_; }
    int32_t bos_token()  const { return bos_token_id_; }
    int32_t eos_token()  const { return eos_token_id_; }
    int32_t unk_token()  const { return unk_token_id_; }
    int32_t eot_token()  const { return eot_token_id_; }
    int32_t eom_token()  const { return eom_token_id_; }
    int32_t pad_token()  const { return pad_token_id_; }
    bool    add_bos_default() const { return add_bos_token_; }
    bool    add_eos_default() const { return add_eos_token_; }
    bool    has_chat_template() const { return !chat_template_.empty(); }
    const std::string & tokenizer_model() const { return tokenizer_model_; }
    const std::string & pre_type()        const { return pre_type_; }
    const std::string & chat_template()   const { return chat_template_; }

    int32_t find_token(const std::string & text) const;
    bool    is_eog(int32_t token_id) const;
    bool    is_control(int32_t token_id) const;
    bool    is_special(int32_t token_id) const;
    bool    is_user_defined(int32_t token_id) const;
    bool    is_byte(int32_t token_id) const;
    bool    is_unused(int32_t token_id) const;

    std::vector<int32_t> encode(
        const std::string & text,
        bool                add_special   = false,
        bool                parse_special = false) const;

    std::string token_to_piece(int32_t token_id, bool special = false) const;

    std::string decode(
        const int32_t * tokens,
        size_t          n_tokens,
        bool            remove_special  = false,
        bool            unparse_special = false) const;

    TokenizerResult apply_chat_template(
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        const std::string &              tmpl_override,
        std::string &                    out_prompt) const;

private:
    zwaan_tokenizer_handle * handle_ = nullptr;
    int32_t     vocab_size_      = 0;
    int32_t     bos_token_id_    = -1;
    int32_t     eos_token_id_    = -1;
    int32_t     unk_token_id_    = -1;
    int32_t     eot_token_id_    = -1;
    int32_t     eom_token_id_    = -1;
    int32_t     pad_token_id_    = -1;
    bool        add_bos_token_   = false;
    bool        add_eos_token_   = false;
    std::string tokenizer_model_;
    std::string pre_type_;
    std::string chat_template_;
};

} // namespace zwaan::native
