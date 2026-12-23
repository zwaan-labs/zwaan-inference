#pragma once
// Zwaan Native Byte-Level BPE Tokenizer & Minimal Qwen2.5 Chat Template (G3.6).
//
// Zero llama.cpp dependencies, zero external tokenizer runtime dependencies.
// Loads vocabulary, token types, BPE merges, special/EOG IDs, and chat template
// strictly from NativeGgufModel metadata (`tokenizer.ggml.*`).
// Supports Qwen2 Unicode pre-tokenization (Turkish, English, Chinese, Unicode, Emoji,
// code, math, whitespace/newlines), special/added tokens, streaming partial UTF-8
// detokenization, and Qwen2.5 ChatML chat template rendering.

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

// Stateful incremental UTF-8 assembler for streaming BPE detokenization
// (multi-byte characters like Turkish ğ/ş/ı, CJK, and 4-byte emoji can split across BPE tokens).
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

class ZwaanTokenizer {
public:
    ZwaanTokenizer() = default;

    // Load byte-level BPE tokenizer strictly from NativeGgufModel GGUF metadata.
    // Cleanly rejects unsupported tokenizer models (e.g. SentencePiece) with a clear error.
    static TokenizerResult load(
        const NativeGgufModel &          model,
        std::unique_ptr<ZwaanTokenizer> & out_tok);

    int32_t     vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }
    int32_t     bos_token() const { return bos_token_id_; }
    int32_t     eos_token() const { return eos_token_id_; }
    int32_t     pad_token() const { return pad_token_id_; }
    bool        add_bos_default() const { return add_bos_token_; }
    bool        has_chat_template() const { return !chat_template_.empty(); }
    const std::string & tokenizer_model() const { return tokenizer_model_; }
    const std::string & pre_type() const { return pre_type_; }

    bool is_eog(int32_t token_id) const;
    bool is_control(int32_t token_id) const;
    bool is_special(int32_t token_id) const;

    // Tokenize UTF-8 `text` into token IDs.
    // - add_special: honors GGUF `add_bos_token` / `add_eos_token` flags.
    // - parse_special: when true, parses CONTROL tokens (e.g. <|im_start|>, <|im_end|>)
    //   as atomic token IDs; USER_DEFINED tokens are always partitioned first.
    std::vector<int32_t> encode(
        const std::string & text,
        bool                add_special   = false,
        bool                parse_special = false) const;

    // Raw bytes for a single token ID (may be partial UTF-8 for multi-byte BPE pieces).
    // When `special == false`, CONTROL tokens return empty string.
    std::string token_to_piece(int32_t token_id, bool special = false) const;

    // Detokenize a sequence of token IDs into raw UTF-8 string.
    std::string decode(
        const int32_t * tokens,
        size_t          n_tokens,
        bool            remove_special  = false,
        bool            unparse_special = false) const;

    // Render Qwen2.5 ChatML template (minimal supported subset; rejects unknown custom Jinja overrides).
    TokenizerResult apply_chat_template(
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        const std::string &              tmpl_override,
        std::string &                    out_prompt) const;

private:
    void init_byte_tables();
    void pretokenize_qwen2(const std::string & text, std::vector<std::string> & out_words) const;
    void pretokenize_gpt2(const std::string & text, std::vector<std::string> & out_words) const;
    void pretokenize_gemma4(const std::string & text, std::vector<std::string> & out_words) const;
    void bpe_encode_word(const std::string & raw_word, std::vector<int32_t> & out_ids) const;

    std::string                              tokenizer_model_;
    std::string                              pre_type_;
    std::string                              chat_template_;
    std::vector<std::string>                 id_to_token_;
    std::vector<uint8_t>                     token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;

    // Special / added tokens sorted longest-first for deterministic greedy partitioning.
    std::vector<int32_t>                     special_ids_sorted_;
    std::unordered_set<int32_t>              eog_ids_;

    int32_t                                  bos_token_id_  = -1;
    int32_t                                  eos_token_id_  = -1;
    int32_t                                  pad_token_id_  = -1;
    bool                                     add_bos_token_   = false;
    bool                                     add_eos_token_   = false;
    bool                                     is_raw_spm_bpe_  = false;
    bool                                     add_space_prefix_ = false;

    std::array<std::string, 256>             byte_to_gpt2_;
    std::array<int16_t, 512>                 gpt2_cp_to_byte_{};
};

} // namespace zwaan::native
