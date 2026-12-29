#pragma once
// Zwaan Native Tokenizer & Family Chat Templates (G3.6 / Z8.3).
//
// Zero llama.cpp dependencies, zero external tokenizer runtime dependencies.
// Loads vocabulary, token types, scores, BPE merges, special/EOG IDs, and chat template
// strictly from NativeGgufModel metadata (`tokenizer.*`).
// Supports:
// - Byte-level BPE (`gpt2`) with family pre-tokenizers (Qwen2/Qwen3.5/Qwen4, Llama 3/SmolLM2,
//   Mistral Tekken, DeepSeek LLM/Coder/V3, OLMo/GPT-2, ChatGLM4/GLM4/GLM5, Default).
// - Raw UTF-8 SPM-style BPE (`gemma4`) with `<0xXX>` byte fallback.
// - SentencePiece BPE (`llama`) over `tokenizer.ggml.scores` + byte fallback.
// - SentencePiece Unigram (`t5`) Viterbi DP + XCDA precompiled charsmap.
// - Streaming partial UTF-8 detokenization and family chat template rendering.

#include "zwaan_gguf_loader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

// Stateful incremental UTF-8 assembler for streaming BPE/SPM detokenization
// (multi-byte characters like Turkish ğ/ş/ı, CJK, and 4-byte emoji can split across tokens).
class StreamingUtf8Decoder {
public:
    // Feed raw bytes produced by one or more tokens; returns all newly completed valid UTF-8 text.
    std::string push(const std::string & raw_bytes);

    // Flush any remaining incomplete bytes at end-of-stream (replacing broken tails with U+FFFD).
    std::string flush();

    void reset() { pending_.clear(); }
    bool has_pending() const { return !pending_.empty(); }

private:
    std::string pending_;
};

namespace detail {

enum class VocabKind : uint8_t {
    Bpe,
    RawSpmBpe,
    Spm,
    Ugm,
    Plamo2,
};

enum class PreKind : uint8_t {
    Default,
    Qwen2,
    Qwen35,
    Llama3,
    Smollm,
    Olmo,
    Gpt2,
    DeepseekLlm,
    DeepseekCoder,
    DeepseekV3,
    Tekken,
    TekkenNum3,
    ChatGlm4,
    Gemma4,
    Bloom,
    Gpt4o,
    KimiK2,
};

enum class MetaspacePrepend : uint8_t {
    Never,
    First,
    Always,
};

// Extra attribute bitflags layered atop base TokenAttr (matches llama-vocab.cpp overrides).
constexpr uint8_t kFlagControlOverride = 1u << 0;
constexpr uint8_t kFlagLstrip          = 1u << 1;
constexpr uint8_t kFlagRstrip          = 1u << 2;
constexpr uint8_t kFlagUnusedOverride  = 1u << 3;
constexpr uint8_t kFlagUserDefOverride = 1u << 4;
constexpr uint8_t kFlagNormalOverride  = 1u << 5;

inline constexpr const char * kEscapedSpace = "\xE2\x96\x81";

enum : uint32_t {
    kGgufU8 = 0, kGgufI8 = 1, kGgufU16 = 2, kGgufI16 = 3, kGgufU32 = 4, kGgufI32 = 5,
    kGgufF32 = 6, kGgufBool = 7, kGgufStr = 8, kGgufArr = 9, kGgufU64 = 10, kGgufI64 = 11, kGgufF64 = 12,
};

struct RawTokKv {
    bool ok = true;
    std::string error;
    std::unordered_map<std::string, uint32_t> key_type;
    std::unordered_map<std::string, uint32_t> arr_type;
    std::unordered_map<std::string, uint64_t> arr_len;
    std::vector<float>   scores;
    std::vector<int32_t> token_types;
    std::vector<uint8_t> precompiled_charsmap;
    bool has_scores   = false;
    bool has_ttypes   = false;
    bool has_charsmap = false;
};

struct UgmModel;
struct Plamo2Model;

struct UgmNormalizeOpts {
    bool add_space_prefix        = false;
    bool escape_whitespaces      = true;
    bool remove_extra_whitespaces = false;
    bool treat_ws_as_suffix      = false;
    bool nfc                     = false;
};

// Shared UTF-8 / string helpers (implemented in zwaan_tokenizer.cpp).
void        append_utf8(uint32_t cp, std::string & out);
void        decode_utf8_with_offsets(const std::string & s, std::vector<uint32_t> & cpts, std::vector<size_t> & offs);
size_t      utf8_char_len(char lead);
void        replace_all_inplace(std::string & s, const char * from, size_t from_len, const char * to, size_t to_len);
bool        parse_byte_hex_token(const std::string & s, uint8_t & out_byte);
std::string trim_ascii_ws(const std::string & s);

// Pre-tokenizer helpers (implemented in zwaan_tokenizer_pretok.cpp).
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

bool is_unicode_mark(uint32_t cp);
bool is_unicode_punct(uint32_t cp);
bool is_unicode_symbol(uint32_t cp);

// SentencePiece BPE, Unigram, and tokenizer KV stream reader (implemented in zwaan_tokenizer_spm.cpp).
RawTokKv extract_raw_tokenizer_kv(const NativeGgufModel & model);

void spm_encode_fragment(
    const std::string &                            text,
    const std::unordered_map<std::string, int32_t> & token_to_id,
    const std::vector<float> &                     scores,
    std::vector<int32_t> &                         out_ids);

TokenizerResult ugm_build_model(
    const std::vector<std::string> & id_to_token,
    const std::vector<uint8_t> &     token_types,
    const std::vector<uint8_t> &     token_flags,
    const std::vector<float> &       scores,
    std::vector<uint8_t>             precompiled_charsmap,
    std::shared_ptr<const UgmModel> & out_ugm);

TokenizerResult ugm_encode_fragment(
    const UgmModel &             ugm,
    const std::string &          text,
    int32_t                      unk_id,
    const std::vector<float> &   scores,
    const std::vector<uint8_t> & token_types,
    const std::vector<uint8_t> & token_flags,
    const UgmNormalizeOpts &     opts,
    std::vector<int32_t> &       out_ids);

// Family chat template renderer & text cleanup (implemented in zwaan_chat_template.cpp).
void apply_clean_spaces_inplace(std::string & out);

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

    // Load tokenizer strictly from NativeGgufModel GGUF metadata.
    // Fails closed on missing, malformed, or unsupported tokenizer metadata.
    static TokenizerResult load(
        const NativeGgufModel &          model,
        std::unique_ptr<ZwaanTokenizer> & out_tok);

    int32_t             vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }
    int32_t             bos_token() const { return bos_token_id_; }
    int32_t             eos_token() const { return eos_token_id_; }
    int32_t             unk_token() const { return unk_token_id_; }
    int32_t             eot_token() const { return eot_token_id_; }
    int32_t             eom_token() const { return eom_token_id_; }
    int32_t             pad_token() const { return pad_token_id_; }
    bool                add_bos_default() const { return add_bos_token_; }
    bool                add_eos_default() const { return add_eos_token_; }
    bool                clean_spaces_default() const { return clean_spaces_; }
    bool                has_chat_template() const { return !chat_template_.empty(); }
    const std::string & tokenizer_model() const { return tokenizer_model_; }
    const std::string & pre_type() const { return pre_type_; }

    int32_t find_token(const std::string & text) const;
    bool    is_eog(int32_t token_id) const;
    bool    is_control(int32_t token_id) const;
    bool    is_special(int32_t token_id) const;
    bool    is_user_defined(int32_t token_id) const;
    bool    is_byte(int32_t token_id) const;
    bool    is_unused(int32_t token_id) const;

    // Tokenize UTF-8 `text` into token IDs.
    // - add_special: honors GGUF `add_bos_token` / `add_eos_token` flags.
    // - parse_special: when true, parses CONTROL / UNKNOWN tokens as atomic token IDs;
    //   USER_DEFINED tokens (not overridden to CONTROL) are always partitioned first.
    std::vector<int32_t> encode(
        const std::string & text,
        bool                add_special   = false,
        bool                parse_special = false) const;

    // Raw bytes for a single token ID (may be partial UTF-8 for multi-byte pieces).
    // When `special == false`, CONTROL and UNKNOWN tokens return empty string.
    std::string token_to_piece(int32_t token_id, bool special = false) const;

    // Detokenize a sequence of token IDs into raw UTF-8 string.
    std::string decode(
        const int32_t * tokens,
        size_t          n_tokens,
        bool            remove_special  = false,
        bool            unparse_special = false) const;

    // Render supported family chat template (fails closed on unsupported custom Jinja overrides).
    TokenizerResult apply_chat_template(
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        const std::string &              tmpl_override,
        std::string &                    out_prompt) const;

private:
    void init_byte_tables();
    bool is_unknown(int32_t token_id) const;
    void bpe_encode_word(const std::string & raw_word, std::vector<int32_t> & out_ids) const;
    std::string token_to_piece_lstrip(int32_t token_id, int32_t lstrip, bool special) const;

    detail::VocabKind                        vocab_kind_       = detail::VocabKind::Bpe;
    detail::PreKind                          pre_kind_         = detail::PreKind::Qwen2;
    detail::MetaspacePrepend                 metaspace_prepend_ = detail::MetaspacePrepend::Never;

    std::string                              tokenizer_model_;
    std::string                              pre_type_;
    std::string                              chat_template_;
    std::vector<std::string>                 id_to_token_;
    std::vector<uint8_t>                     token_types_;
    std::vector<uint8_t>                     token_flags_;
    std::vector<float>                       scores_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;

    // Special / added tokens sorted longest-first for deterministic greedy partitioning.
    std::vector<int32_t>                     special_ids_sorted_;
    std::unordered_set<int32_t>              eog_ids_;
    std::shared_ptr<const detail::UgmModel>  ugm_;
    std::shared_ptr<const detail::Plamo2Model> plamo2_;

    int32_t                                  bos_token_id_  = -1;
    int32_t                                  eos_token_id_  = -1;
    int32_t                                  unk_token_id_  = -1;
    int32_t                                  eot_token_id_  = -1;
    int32_t                                  eom_token_id_  = -1;
    int32_t                                  pad_token_id_  = -1;
    bool                                     add_bos_token_            = false;
    bool                                     add_eos_token_            = false;
    bool                                     add_space_prefix_         = false;
    bool                                     escape_whitespaces_       = false;
    bool                                     remove_extra_whitespaces_ = false;
    bool                                     treat_ws_as_suffix_       = false;
    bool                                     ignore_merges_            = false;
    bool                                     clean_spaces_             = false;
    bool                                     raw_utf8_bpe_             = false;
    bool                                     normalizer_nfc_           = false;

    std::array<std::string, 256>             byte_to_gpt2_;
    std::array<int16_t, 512>                 gpt2_cp_to_byte_{};
};

} // namespace zwaan::native
