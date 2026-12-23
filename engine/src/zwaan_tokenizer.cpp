// Zwaan Native Byte-Level BPE Tokenizer & Minimal Qwen2.5 Chat Template (G3.6).
// Zero llama.cpp dependencies, zero external runtime dependencies.

#include "zwaan_tokenizer.h"
#include "zwaan_unicode_tables.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <list>
#include <queue>
#include <utility>

namespace zwaan::native {

namespace {

// Encode a Unicode codepoint as UTF-8.
void append_utf8(uint32_t cp, std::string & out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Decode UTF-8 string into codepoints + byte start offsets (length = cpts.size() + 1).
void decode_utf8_with_offsets(
        const std::string &    s,
        std::vector<uint32_t> & cpts,
        std::vector<size_t> &   offs) {
    cpts.clear();
    offs.clear();
    cpts.reserve(s.size());
    offs.reserve(s.size() + 1);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        offs.push_back(i);
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            cpts.push_back(b0);
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n &&
                   (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u) {
            const uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            cpts.push_back(cp);
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n &&
                   (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(s[i + 2]) & 0xC0u) == 0x80u) {
            const uint32_t cp = ((b0 & 0x0Fu) << 12) |
                                ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                                (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            cpts.push_back(cp);
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n &&
                   (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(s[i + 2]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(s[i + 3]) & 0xC0u) == 0x80u) {
            const uint32_t cp = ((b0 & 0x07u) << 18) |
                                ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                                ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                                (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
            cpts.push_back(cp);
            i += 4;
        } else {
            // Invalid byte sequence: preserve single byte as replacement codepoint for pre-tokenization.
            cpts.push_back(0xFFFDu);
            i += 1;
        }
    }
    offs.push_back(n);
}

inline uint32_t ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (cp + ('a' - 'A')) : cp;
}

inline size_t match_en_contraction(const std::vector<uint32_t> & cpts, size_t i, bool case_insensitive = true) {
    const size_t n = cpts.size();
    if (i + 1 >= n || cpts[i] != '\'') { return 0; }
    const uint32_t c1 = case_insensitive ? ascii_lower(cpts[i + 1]) : cpts[i + 1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2;
    }
    if (i + 2 < n) {
        const uint32_t c2 = case_insensitive ? ascii_lower(cpts[i + 2]) : cpts[i + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

inline bool is_crlf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

size_t utf8_expected_len(uint8_t lead) {
    if (lead < 0x80u) { return 1; }
    if ((lead & 0xE0u) == 0xC0u) { return (lead >= 0xC2u) ? 2 : 0; }
    if ((lead & 0xF0u) == 0xE0u) { return 3; }
    if ((lead & 0xF8u) == 0xF0u) { return (lead <= 0xF4u) ? 4 : 0; }
    return 0; // invalid lead or stray continuation byte
}

bool utf8_valid_seq(const uint8_t * p, size_t len) {
    if (len == 1) { return p[0] < 0x80u; }
    for (size_t k = 1; k < len; ++k) {
        if ((p[k] & 0xC0u) != 0x80u) { return false; }
    }
    if (len == 2) { return p[0] >= 0xC2u; }
    if (len == 3) {
        if (p[0] == 0xE0u && p[1] < 0xA0u) { return false; } // overlong
        if (p[0] == 0xEDu && p[1] >= 0xA0u) { return false; } // UTF-16 surrogate
        return true;
    }
    if (len == 4) {
        if (p[0] == 0xF0u && p[1] < 0x90u) { return false; } // overlong
        if (p[0] == 0xF4u && p[1] > 0x8Fu) { return false; } // > U+10FFFF
        return true;
    }
    return false;
}

} // namespace

/* ==================== StreamingUtf8Decoder ==================== */

std::string StreamingUtf8Decoder::push(const std::string & raw_bytes) {
    pending_.append(raw_bytes);
    std::string out;
    out.reserve(pending_.size());
    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[i]);
        const size_t need = utf8_expected_len(b0);
        if (need == 0) {
            out.append("\xEF\xBF\xBD"); // U+FFFD
            ++i;
            continue;
        }
        if (i + need > n) {
            // Check whether available continuation bytes so far are valid; if broken, emit U+FFFD now.
            bool ok_prefix = true;
            for (size_t k = i + 1; k < n; ++k) {
                if ((static_cast<uint8_t>(pending_[k]) & 0xC0u) != 0x80u) {
                    ok_prefix = false;
                    break;
                }
            }
            if (ok_prefix) {
                break; // valid incomplete UTF-8 tail: keep buffered for next token!
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        const auto * p = reinterpret_cast<const uint8_t *>(pending_.data() + i);
        if (utf8_valid_seq(p, need)) {
            out.append(pending_, i, need);
            i += need;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
        }
    }
    pending_.erase(0, i);
    return out;
}

std::string StreamingUtf8Decoder::flush() {
    if (pending_.empty()) { return {}; }
    std::string out;
    // Any remaining bytes are incomplete at EOS -> emit U+FFFD once per sequence start.
    out.append("\xEF\xBF\xBD");
    pending_.clear();
    return out;
}

/* ==================== ZwaanTokenizer ==================== */

void ZwaanTokenizer::init_byte_tables() {
    gpt2_cp_to_byte_.fill(-1);
    std::array<bool, 256> direct{};
    for (int b = 0x21; b <= 0x7E; ++b) { direct[b] = true; }
    for (int b = 0xA1; b <= 0xAC; ++b) { direct[b] = true; }
    for (int b = 0xAE; b <= 0xFF; ++b) { direct[b] = true; }

    uint32_t extra = 0x100u;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
        byte_to_gpt2_[static_cast<size_t>(b)].clear();
        append_utf8(cp, byte_to_gpt2_[static_cast<size_t>(b)]);
        if (cp < gpt2_cp_to_byte_.size()) {
            gpt2_cp_to_byte_[cp] = static_cast<int16_t>(b);
        }
    }
}

TokenizerResult ZwaanTokenizer::load(
        const NativeGgufModel &           model,
        std::unique_ptr<ZwaanTokenizer> & out_tok) {
    out_tok.reset();
    const std::string tok_model = model.kv_string("tokenizer.ggml.model").value_or("");
    const std::string pre_hint  = model.kv_string("tokenizer.ggml.pre").value_or("");
    const bool raw_spm = (tok_model == "gemma4" || pre_hint == "gemma4");
    if (tok_model != "gpt2" && tok_model != "gemma4") {
        return {false, "unsupported tokenizer.ggml.model '" + tok_model +
                       "' (native tokenizer supports 'gpt2' BPE and 'gemma4' raw SPM-style BPE)"};
    }

    auto tokens_opt = model.kv_string_array("tokenizer.ggml.tokens");
    if (!tokens_opt || tokens_opt->empty()) {
        return {false, "GGUF missing required 'tokenizer.ggml.tokens' array"};
    }
    auto merges_opt = model.kv_string_array("tokenizer.ggml.merges");
    if (!merges_opt) {
        return {false, "GGUF missing required 'tokenizer.ggml.merges' array for byte-level BPE"};
    }

    auto tok = std::make_unique<ZwaanTokenizer>();
    tok->init_byte_tables();
    tok->tokenizer_model_  = tok_model;
    tok->pre_type_         = pre_hint.empty() ? (raw_spm ? "gemma4" : "qwen2") : pre_hint;
    tok->is_raw_spm_bpe_   = raw_spm;
    tok->add_space_prefix_ = model.kv_bool("tokenizer.ggml.add_space_prefix").value_or(false);
    tok->chat_template_    = model.kv_string("tokenizer.chat_template").value_or("");
    tok->id_to_token_     = std::move(*tokens_opt);

    const size_t n_vocab = tok->id_to_token_.size();
    tok->token_types_.assign(n_vocab, static_cast<uint8_t>(TokenAttr::Normal));
    if (auto ttypes_opt = model.kv_i64_array("tokenizer.ggml.token_type")) {
        const size_t m = std::min(n_vocab, ttypes_opt->size());
        for (size_t i = 0; i < m; ++i) {
            tok->token_types_[i] = static_cast<uint8_t>((*ttypes_opt)[i]);
        }
    }

    tok->token_to_id_.reserve(n_vocab * 2);
    for (size_t i = 0; i < n_vocab; ++i) {
        tok->token_to_id_.emplace(tok->id_to_token_[i], static_cast<int32_t>(i));
        uint8_t tt = tok->token_types_[i];
        // Match llama.cpp control-looking token override for Gemma 4 GGUFs where <eos>/<|tool_response>
        // were serialized with NORMAL type instead of CONTROL.
        if (tok->is_raw_spm_bpe_ && tt == static_cast<uint8_t>(TokenAttr::Normal)) {
            const std::string & s = tok->id_to_token_[i];
            if (s == "<eos>" || s == "<|tool_response>") {
                tt = static_cast<uint8_t>(TokenAttr::Control);
                tok->token_types_[i] = tt;
            }
        }
        if ((tt == static_cast<uint8_t>(TokenAttr::Control) ||
             tt == static_cast<uint8_t>(TokenAttr::UserDefined)) &&
            !tok->id_to_token_[i].empty()) {
            tok->special_ids_sorted_.push_back(static_cast<int32_t>(i));
        }
    }

    // Sort special/added tokens longest-first (matching reference greedy partition order).
    std::sort(tok->special_ids_sorted_.begin(), tok->special_ids_sorted_.end(),
              [&](int32_t a, int32_t b) {
                  const size_t la = tok->id_to_token_[static_cast<size_t>(a)].size();
                  const size_t lb = tok->id_to_token_[static_cast<size_t>(b)].size();
                  return (la != lb) ? (la > lb) : (a < b);
              });

    tok->merge_ranks_.reserve(merges_opt->size() * 2);
    for (size_t r = 0; r < merges_opt->size(); ++r) {
        tok->merge_ranks_.emplace((*merges_opt)[r], static_cast<uint32_t>(r));
    }

    tok->bos_token_id_  = static_cast<int32_t>(model.kv_i64("tokenizer.ggml.bos_token_id").value_or(-1));
    tok->eos_token_id_  = static_cast<int32_t>(model.kv_i64("tokenizer.ggml.eos_token_id").value_or(-1));
    tok->pad_token_id_  = static_cast<int32_t>(model.kv_i64("tokenizer.ggml.padding_token_id").value_or(-1));
    tok->add_bos_token_ = model.kv_bool("tokenizer.ggml.add_bos_token").value_or(false);
    // Match llama-vocab.cpp:3023 workaround for Gemma 4 GGUFs missing add_bos_token=true.
    if (tok->is_raw_spm_bpe_ && !tok->add_bos_token_) {
        tok->add_bos_token_ = true;
    }
    tok->add_eos_token_ = model.kv_bool("tokenizer.ggml.add_eos_token").value_or(false);

    // Populate EOG token set strictly from GGUF metadata + known ChatML/GPT-2 EOG control markers.
    auto add_eog = [&](int32_t id) {
        if (id >= 0 && static_cast<size_t>(id) < n_vocab) {
            tok->eog_ids_.insert(id);
        }
    };
    add_eog(tok->eos_token_id_);
    if (auto eot = model.kv_i64("tokenizer.ggml.eot_token_id")) { add_eog(static_cast<int32_t>(*eot)); }
    if (auto eom = model.kv_i64("tokenizer.ggml.eom_token_id")) { add_eog(static_cast<int32_t>(*eom)); }
    for (const char * marker : {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<end_of_turn>", "<eos>", "<|tool_response>"}) {
        auto it = tok->token_to_id_.find(marker);
        if (it != tok->token_to_id_.end() &&
            tok->token_types_[static_cast<size_t>(it->second)] == static_cast<uint8_t>(TokenAttr::Control)) {
            add_eog(it->second);
        }
    }

    out_tok = std::move(tok);
    return {true, {}};
}

bool ZwaanTokenizer::is_eog(int32_t token_id) const {
    return eog_ids_.find(token_id) != eog_ids_.end();
}

bool ZwaanTokenizer::is_control(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= token_types_.size()) { return false; }
    return token_types_[static_cast<size_t>(token_id)] == static_cast<uint8_t>(TokenAttr::Control);
}

bool ZwaanTokenizer::is_special(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= token_types_.size()) { return false; }
    const uint8_t tt = token_types_[static_cast<size_t>(token_id)];
    return tt == static_cast<uint8_t>(TokenAttr::Control)
        || tt == static_cast<uint8_t>(TokenAttr::Unknown)
        || tt == static_cast<uint8_t>(TokenAttr::Unused);
}

void ZwaanTokenizer::pretokenize_qwen2(
        const std::string &        text,
        std::vector<std::string> & out_words) const {
    // Implements exact Qwen2 Unicode pre-tokenizer:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    std::vector<uint32_t> cpts;
    std::vector<size_t>   offs;
    decode_utf8_with_offsets(text, cpts, offs);
    const size_t n = cpts.size();
    size_t i = 0;

    while (i < n) {
        size_t end = i;

        // Branch 1: English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (const size_t clen = match_en_contraction(cpts, i); clen > 0) {
            end = i + clen;
        }
        // Branch 2a: \p{L}+
        else if (unicode::is_letter(cpts[i])) {
            end = i + 1;
            while (end < n && unicode::is_letter(cpts[end])) { ++end; }
        }
        // Branch 2b: [^\r\n\p{L}\p{N}]\p{L}+
        else if (!is_crlf(cpts[i]) && !unicode::is_number(cpts[i]) &&
                 i + 1 < n && unicode::is_letter(cpts[i + 1])) {
            end = i + 2;
            while (end < n && unicode::is_letter(cpts[end])) { ++end; }
        }
        // Branch 3: \p{N} (single Unicode numeric character in Qwen2)
        else if (unicode::is_number(cpts[i])) {
            end = i + 1;
        }
        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        else if ((!unicode::is_whitespace(cpts[i]) && !unicode::is_letter(cpts[i]) && !unicode::is_number(cpts[i])) ||
                 (cpts[i] == ' ' && i + 1 < n &&
                  !unicode::is_whitespace(cpts[i + 1]) && !unicode::is_letter(cpts[i + 1]) && !unicode::is_number(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < n &&
                   !unicode::is_whitespace(cpts[end]) &&
                   !unicode::is_letter(cpts[end]) &&
                   !unicode::is_number(cpts[end])) {
                ++end;
            }
            while (end < n && is_crlf(cpts[end])) { ++end; }
        }
        // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        else if (unicode::is_whitespace(cpts[i])) {
            size_t j = i;
            size_t last_crlf = std::string::npos;
            while (j < n && unicode::is_whitespace(cpts[j])) {
                if (is_crlf(cpts[j])) { last_crlf = j; }
                ++j;
            }
            if (last_crlf != std::string::npos) {
                // Branch 5: \s*[\r\n]+
                end = last_crlf + 1;
            } else if (j == n) {
                // Branch 6 at EOS: \s+(?!\S)
                end = j;
            } else if (j - i > 1) {
                // Branch 6 before non-whitespace: leave last whitespace char for next word/punct!
                end = j - 1;
            } else {
                // Branch 7: single whitespace char
                end = i + 1;
            }
        } else {
            end = i + 1;
        }

        out_words.emplace_back(text.data() + offs[i], offs[end] - offs[i]);
        i = end;
    }
}

void ZwaanTokenizer::pretokenize_gpt2(
        const std::string &        text,
        std::vector<std::string> & out_words) const {
    // Matches llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_{GPT2,MPT,OLMO,JAIS,TRILLION,GRANITE_DOCLING}:
    // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
    std::vector<uint32_t> cpts;
    std::vector<size_t>   offs;
    decode_utf8_with_offsets(text, cpts, offs);
    const size_t n = cpts.size();
    size_t i = 0;

    auto is_punct_or_sym = [](uint32_t cp) {
        return !unicode::is_whitespace(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
    };

    while (i < n) {
        size_t end = i;

        if (const size_t clen = match_en_contraction(cpts, i, /*case_insensitive=*/false); clen > 0) {
            end = i + clen;
        } else if (unicode::is_letter(cpts[i]) ||
                   (cpts[i] == ' ' && i + 1 < n && unicode::is_letter(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < n && unicode::is_letter(cpts[end])) { ++end; }
        } else if (unicode::is_number(cpts[i]) ||
                   (cpts[i] == ' ' && i + 1 < n && unicode::is_number(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < n && unicode::is_number(cpts[end])) { ++end; }
        } else if (is_punct_or_sym(cpts[i]) ||
                   (cpts[i] == ' ' && i + 1 < n && is_punct_or_sym(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < n && is_punct_or_sym(cpts[end])) { ++end; }
        } else if (unicode::is_whitespace(cpts[i])) {
            size_t j = i;
            while (j < n && unicode::is_whitespace(cpts[j])) { ++j; }
            if (j == n) {
                end = j;
            } else if (j - i > 1) {
                end = j - 1;
            } else {
                end = i + 1;
            }
        } else {
            end = i + 1;
        }

        out_words.emplace_back(text.data() + offs[i], offs[end] - offs[i]);
        i = end;
    }
}

void ZwaanTokenizer::pretokenize_gemma4(
        const std::string &        text,
        std::vector<std::string> & out_words) const {
    // Matches llama-vocab.cpp:554-563: replace spaces with U+2581 ('▁'), split on [^\n]+|[\n]+.
    std::string norm;
    norm.reserve(text.size() + 8);
    if (add_space_prefix_ && !text.empty()) {
        norm.append("\xE2\x96\x81");
    }
    for (char ch : text) {
        if (ch == ' ') { norm.append("\xE2\x96\x81"); }
        else           { norm.push_back(ch); }
    }
    size_t i = 0;
    const size_t n = norm.size();
    while (i < n) {
        const bool nl = (norm[i] == '\n');
        size_t j = i + 1;
        while (j < n && (norm[j] == '\n') == nl) { ++j; }
        out_words.emplace_back(norm.data() + i, j - i);
        i = j;
    }
}

void ZwaanTokenizer::bpe_encode_word(
        const std::string &    raw_word,
        std::vector<int32_t> & out_ids) const {
    if (raw_word.empty()) { return; }

    // Gemma 4 newline-only fast path (matches llama-vocab.cpp:743-750).
    if (is_raw_spm_bpe_ && raw_word.find_first_not_of('\n') == std::string::npos) {
        auto it = token_to_id_.find(raw_word);
        if (it != token_to_id_.end()) {
            out_ids.push_back(it->second);
            return;
        }
    }

    // Build initial symbols: raw UTF-8 codepoints for gemma4, GPT-2 byte-unicode for gpt2.
    struct Sym {
        std::string text;
        int32_t     prev  = -1;
        int32_t     next  = -1;
        bool        alive = true;
    };
    std::vector<Sym> syms;
    if (is_raw_spm_bpe_) {
        std::vector<uint32_t> cpts;
        std::vector<size_t>   offs;
        decode_utf8_with_offsets(raw_word, cpts, offs);
        syms.reserve(cpts.size());
        for (size_t i = 0; i < cpts.size(); ++i) {
            Sym s{};
            s.text.assign(raw_word.data() + offs[i], offs[i + 1] - offs[i]);
            s.prev = static_cast<int32_t>(i) - 1;
            s.next = (i + 1 < cpts.size()) ? static_cast<int32_t>(i + 1) : -1;
            syms.push_back(std::move(s));
        }
    } else {
        syms.reserve(raw_word.size());
        for (size_t i = 0; i < raw_word.size(); ++i) {
            Sym s{};
            s.text = byte_to_gpt2_[static_cast<uint8_t>(raw_word[i])];
            s.prev = static_cast<int32_t>(i) - 1;
            s.next = (i + 1 < raw_word.size()) ? static_cast<int32_t>(i + 1) : -1;
            syms.push_back(std::move(s));
        }
    }

    if (syms.size() > 1) {
        struct Cand {
            uint32_t rank;
            int32_t  left;
            int32_t  right;
            size_t   left_len;
            size_t   right_len;
            bool operator>(const Cand & o) const {
                return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        std::string key_buf;

        auto try_push = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0 || !syms[l].alive || !syms[r].alive) { return; }
            key_buf.clear();
            key_buf.reserve(syms[l].text.size() + 1 + syms[r].text.size());
            key_buf.append(syms[l].text);
            key_buf.push_back(' ');
            key_buf.append(syms[r].text);
            auto it = merge_ranks_.find(key_buf);
            if (it != merge_ranks_.end()) {
                pq.push(Cand{it->second, l, r, syms[l].text.size(), syms[r].text.size()});
            }
        };

        for (int32_t i = 0; i + 1 < static_cast<int32_t>(syms.size()); ++i) {
            try_push(i, i + 1);
        }

        while (!pq.empty()) {
            const Cand c = pq.top();
            pq.pop();
            if (!syms[c.left].alive || !syms[c.right].alive) { continue; }
            if (syms[c.left].next != c.right) { continue; }
            if (syms[c.left].text.size() != c.left_len || syms[c.right].text.size() != c.right_len) {
                continue;
            }
            // Merge right into left
            syms[c.left].text.append(syms[c.right].text);
            syms[c.right].alive = false;
            const int32_t rn = syms[c.right].next;
            syms[c.left].next = rn;
            if (rn >= 0) {
                syms[rn].prev = c.left;
            }
            try_push(syms[c.left].prev, c.left);
            try_push(c.left, rn);
        }
    }

    for (const auto & s : syms) {
        if (!s.alive) { continue; }
        auto it = token_to_id_.find(s.text);
        if (it != token_to_id_.end()) {
            out_ids.push_back(it->second);
        } else if (is_raw_spm_bpe_) {
            // Byte fallback: emit <0xXX> token for each raw byte when UTF-8 piece is absent.
            for (unsigned char b : s.text) {
                char hex_tok[8];
                std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", static_cast<unsigned>(b));
                auto bit = token_to_id_.find(hex_tok);
                if (bit != token_to_id_.end()) {
                    out_ids.push_back(bit->second);
                }
            }
        } else {
            // Fallback: emit constituent GPT-2 single-byte tokens if a merged symbol wasn't in vocab.
            std::vector<uint32_t> cpts;
            std::vector<size_t> offs;
            decode_utf8_with_offsets(s.text, cpts, offs);
            for (size_t k = 0; k < cpts.size(); ++k) {
                std::string piece(s.text.data() + offs[k], offs[k + 1] - offs[k]);
                auto pit = token_to_id_.find(piece);
                if (pit != token_to_id_.end()) {
                    out_ids.push_back(pit->second);
                }
            }
        }
    }
}

std::vector<int32_t> ZwaanTokenizer::encode(
        const std::string & text,
        bool                add_special,
        bool                parse_special) const {
    std::vector<int32_t> out;
    if (add_special && add_bos_token_ && bos_token_id_ >= 0) {
        out.push_back(bos_token_id_);
    }
    if (text.empty()) {
        if (add_special && add_eos_token_ && eos_token_id_ >= 0) {
            out.push_back(eos_token_id_);
        }
        return out;
    }

    // Partition text by special/added tokens (longest-first greedy partition).
    struct Frag {
        bool        is_token = false;
        int32_t     token_id = -1;
        std::string text;
    };
    std::list<Frag> frags;
    frags.push_back(Frag{false, -1, text});

    for (const int32_t sid : special_ids_sorted_) {
        const uint8_t tt = token_types_[static_cast<size_t>(sid)];
        if (!parse_special && (tt == static_cast<uint8_t>(TokenAttr::Control) ||
                               tt == static_cast<uint8_t>(TokenAttr::Unknown))) {
            continue;
        }
        const std::string & needle = id_to_token_[static_cast<size_t>(sid)];
        if (needle.empty()) { continue; }

        for (auto it = frags.begin(); it != frags.end(); ++it) {
            if (it->is_token) { continue; }
            size_t pos = it->text.find(needle);
            if (pos == std::string::npos) { continue; }

            std::string src = std::move(it->text);
            auto cur = frags.erase(it);
            size_t start = 0;
            while (pos != std::string::npos) {
                if (pos > start) {
                    frags.insert(cur, Frag{false, -1, src.substr(start, pos - start)});
                }
                frags.insert(cur, Frag{true, sid, {}});
                start = pos + needle.size();
                pos = src.find(needle, start);
            }
            if (start < src.size()) {
                frags.insert(cur, Frag{false, -1, src.substr(start)});
            }
            it = std::prev(cur);
        }
    }

    std::vector<std::string> words;
    for (const auto & f : frags) {
        if (f.is_token) {
            out.push_back(f.token_id);
        } else {
            words.clear();
            if (is_raw_spm_bpe_) {
                pretokenize_gemma4(f.text, words);
            } else if (pre_type_ == "olmo" || pre_type_ == "gpt2" || pre_type_ == "mpt" ||
                       pre_type_ == "jais" || pre_type_ == "trillion" || pre_type_ == "granite-docling") {
                pretokenize_gpt2(f.text, words);
            } else {
                pretokenize_qwen2(f.text, words);
            }
            for (const auto & w : words) {
                bpe_encode_word(w, out);
            }
        }
    }

    if (add_special && add_eos_token_ && eos_token_id_ >= 0) {
        out.push_back(eos_token_id_);
    }
    return out;
}

std::string ZwaanTokenizer::token_to_piece(int32_t token_id, bool special) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_token_.size()) {
        return {};
    }
    const uint8_t tt = token_types_[static_cast<size_t>(token_id)];
    const std::string & raw = id_to_token_[static_cast<size_t>(token_id)];

    if (tt == static_cast<uint8_t>(TokenAttr::Control) ||
        tt == static_cast<uint8_t>(TokenAttr::Unknown)) {
        return special ? raw : std::string{};
    }
    if (tt == static_cast<uint8_t>(TokenAttr::Unused)) {
        return {};
    }
    if (tt == static_cast<uint8_t>(TokenAttr::UserDefined)) {
        return raw;
    }

    if (is_raw_spm_bpe_) {
        if (tt == static_cast<uint8_t>(TokenAttr::Byte) && raw.size() == 6 &&
            raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
            auto hex_val = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                return -1;
            };
            const int hi = hex_val(raw[3]);
            const int lo = hex_val(raw[4]);
            if (hi >= 0 && lo >= 0) {
                return std::string(1, static_cast<char>((hi << 4) | lo));
            }
        }
        std::string out;
        out.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ) {
            if (i + 3 <= raw.size() &&
                static_cast<uint8_t>(raw[i]) == 0xE2u &&
                static_cast<uint8_t>(raw[i + 1]) == 0x96u &&
                static_cast<uint8_t>(raw[i + 2]) == 0x81u) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(raw[i++]);
            }
        }
        return out;
    }

    // Normal GPT-2 byte-level BPE token: invert GPT-2 byte-unicode codepoints back to raw bytes.
    std::vector<uint32_t> cpts;
    std::vector<size_t>   offs;
    decode_utf8_with_offsets(raw, cpts, offs);
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < cpts.size(); ++i) {
        const uint32_t cp = cpts[i];
        if (cp < gpt2_cp_to_byte_.size() && gpt2_cp_to_byte_[cp] >= 0) {
            out.push_back(static_cast<char>(gpt2_cp_to_byte_[cp]));
        } else {
            out.append(raw, offs[i], offs[i + 1] - offs[i]);
        }
    }
    return out;
}

std::string ZwaanTokenizer::decode(
        const int32_t * tokens,
        size_t          n_tokens,
        bool            remove_special,
        bool            unparse_special) const {
    if (!tokens || n_tokens == 0) { return {}; }
    std::string out;
    out.reserve(n_tokens * 4);
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[i];
        if (remove_special && is_special(id)) { continue; }
        out.append(token_to_piece(id, unparse_special));
    }
    return out;
}

TokenizerResult ZwaanTokenizer::apply_chat_template(
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        const std::string &              tmpl_override,
        std::string &                    out_prompt) const {
    out_prompt.clear();
    // Minimal supported ChatML / Qwen2.5 template (explicitly reject unknown custom Jinja templates!).
    const std::string & active_tmpl = tmpl_override.empty() ? chat_template_ : tmpl_override;
    if (!tmpl_override.empty() &&
        tmpl_override != "chatml" &&
        tmpl_override != "qwen2" &&
        tmpl_override.find("<|im_start|>") == std::string::npos) {
        return {false, "unsupported custom chat template override in G3 native runtime (only Qwen2/ChatML supported)"};
    }
    if (active_tmpl.empty() && tmpl_override.empty()) {
        return {false, "model GGUF has no tokenizer.chat_template"};
    }

    const bool has_default_qwen_sys =
        (active_tmpl.find("You are Qwen, created by Alibaba Cloud.") != std::string::npos);

    size_t start_idx = 0;
    if (!messages.empty() && messages[0].role == "system") {
        out_prompt += "<|im_start|>system\n";
        out_prompt += messages[0].content;
        out_prompt += "<|im_end|>\n";
        start_idx = 1;
    } else if (has_default_qwen_sys) {
        out_prompt += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n";
    }

    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto & m = messages[i];
        if (m.role == "tool") {
            if (i == 0 || messages[i - 1].role != "tool") {
                out_prompt += "<|im_start|>user";
            }
            out_prompt += "\n<tool_response>\n";
            out_prompt += m.content;
            out_prompt += "\n</tool_response>";
            if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
                out_prompt += "<|im_end|>\n";
            }
        } else {
            out_prompt += "<|im_start|>";
            out_prompt += m.role;
            out_prompt += "\n";
            out_prompt += m.content;
            out_prompt += "<|im_end|>\n";
        }
    }

    if (add_assistant) {
        out_prompt += "<|im_start|>assistant\n";
    }
    return {true, {}};
}

} // namespace zwaan::native
