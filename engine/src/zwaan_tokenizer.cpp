// Zwaan Native Tokenizer Core (G3.6 / Z8.3).
// Zero llama.cpp dependencies, zero external runtime dependencies.
// Modularized: pre-tokenizers in zwaan_tokenizer_pretok.cpp, SPM/UGM + KV stream reader
// in zwaan_tokenizer_spm.cpp, chat templates + clean_spaces in zwaan_chat_template.cpp.

#include "zwaan_tokenizer.h"
#include "zwaan_tokenizer_plamo2.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <list>
#include <queue>
#include <string_view>
#include <utility>

namespace zwaan::native {

namespace {

size_t utf8_expected_len(uint8_t lead) {
    if (lead < 0x80u) { return 1; }
    if ((lead & 0xE0u) == 0xC0u) { return (lead >= 0xC2u) ? 2 : 0; }
    if ((lead & 0xF0u) == 0xE0u) { return 3; }
    if ((lead & 0xF8u) == 0xF0u) { return (lead <= 0xF4u) ? 4 : 0; }
    return 0;
}

bool utf8_valid_seq(const uint8_t * p, size_t len) {
    if (len == 1) { return p[0] < 0x80u; }
    for (size_t k = 1; k < len; ++k) {
        if ((p[k] & 0xC0u) != 0x80u) { return false; }
    }
    if (len == 2) { return p[0] >= 0xC2u; }
    if (len == 3) { return !(p[0] == 0xE0u && p[1] < 0xA0u) && !(p[0] == 0xEDu && p[1] >= 0xA0u); }
    if (len == 4) { return !(p[0] == 0xF0u && p[1] < 0x90u) && !(p[0] == 0xF4u && p[1] > 0x8Fu); }
    return false;
}

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') { return c - '0'; }
    if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
    if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
    return -1;
}

bool is_fim_control_marker(const std::string & s) {
    return s == "<|fim_prefix|>" || s == "<fim-prefix>" || s == "<fim_prefix>" ||
           s == "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "begin\xEF\xBD\x9C>" || s == "<PRE>" ||
           s == "\xE2\x96\x81<PRE>" || s == "<|code_prefix|>" || s == "<|prefix|>" || s == "<|plamo:fim_prefix|>" ||
           s == "<|fim_suffix|>" || s == "<fim-suffix>" || s == "<fim_suffix>" ||
           s == "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "hole\xEF\xBD\x9C>" || s == "<SUF>" ||
           s == "\xE2\x96\x81<SUF>" || s == "<|code_suffix|>" || s == "<|suffix|>" || s == "<|plamo:fim_suffix|>" ||
           s == "<|fim_middle|>" || s == "<fim-middle>" || s == "<fim_middle>" ||
           s == "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "end\xEF\xBD\x9C>" || s == "<MID>" ||
           s == "\xE2\x96\x81<MID>" || s == "<|code_middle|>" || s == "<|middle|>" || s == "<|plamo:fim_middle|>";
}

bool is_auto_eog_marker(const std::string & s) {
    return s == "<|eot_id|>" || s == "<|eot|>" || s == "<|im_end|>" || s == "<|end|>" ||
           s == "<|return|>" || s == "<|call|>" || s == "<|flush|>" || s == "<|calls|>" ||
           s == "<end_of_turn>" || s == "<|endoftext|>" || s == "</s>" || s == "<|eom_id|>" ||
           s == "<EOT>" || s == "_<EOT>" || s == "[EOT]" || s == "[EOS]" ||
           s == "<|end_of_text|>" || s == "<end_of_utterance>" || s == "<eos>" ||
           s == "<turn|>" || s == "<|tool_response>" ||
           s == "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>" ||
           s == "[e~[" || s == "<|ifm|im_end|>" ||
           s == "<|fim_pad|>" || s == "<fim-pad>" || s == "<fim_pad>" || s == "<PAD>" || s == "[PAD]" ||
           s == "<|fim_repo|>" || s == "<|repo_name|>" || s == "<fim-repo>" || s == "<REPO>" || s == "<reponame>" ||
           s == "<|file_sep|>" || s == "<|plamo:file_separator|>";
}

bool is_auto_eot_marker(const std::string & s) {
    return s == "<|eot_id|>" || s == "<|im_end|>" || s == "<|end|>" || s == "<end_of_turn>" ||
           s == "<|endoftext|>" || s == "<|end_of_text|>" || s == "<EOT>" || s == "_<EOT>" ||
           s == "[EOT]" || s == "<end_of_utterance>" ||
           s == "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
}

} // namespace

/* ==================== detail helpers ==================== */

namespace detail {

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

void decode_utf8_with_offsets(
        const std::string &     s,
        std::vector<uint32_t> & cpts,
        std::vector<size_t> &   offs) {
    cpts.clear(); offs.clear();
    cpts.reserve(s.size()); offs.reserve(s.size() + 1);
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        offs.push_back(i);
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            cpts.push_back(b0); i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n && (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u) {
            cpts.push_back(((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu)); i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n &&
                   (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(s[i + 2]) & 0xC0u) == 0x80u) {
            cpts.push_back(((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                           (static_cast<uint8_t>(s[i + 2]) & 0x3Fu)); i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n &&
                   (static_cast<uint8_t>(s[i + 1]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(s[i + 2]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(s[i + 3]) & 0xC0u) == 0x80u) {
            cpts.push_back(((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                           ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                           (static_cast<uint8_t>(s[i + 3]) & 0x3Fu)); i += 4;
        } else {
            cpts.push_back(0xFFFDu); i += 1;
        }
    }
    offs.push_back(n);
}

size_t utf8_char_len(char lead) {
    static constexpr size_t kLen[16] = {1,1,1,1,1,1,1,1,1,1,1,1,2,2,3,4};
    return kLen[static_cast<uint8_t>(lead) >> 4];
}

void replace_all_inplace(std::string & s, const char * from, size_t from_len, const char * to, size_t to_len) {
    if (from_len == 0) { return; }
    for (size_t pos = 0; (pos = s.find(from, pos, from_len)) != std::string::npos; pos += to_len) {
        s.replace(pos, from_len, to, to_len);
    }
}

bool parse_byte_hex_token(const std::string & s, uint8_t & out_byte) {
    if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') { return false; }
    const int hi = hex_nibble(s[3]), lo = hex_nibble(s[4]);
    if (hi < 0 || lo < 0) { return false; }
    out_byte = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

std::string trim_ascii_ws(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) { ++a; }
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) { --b; }
    return s.substr(a, b - a);
}

} // namespace detail

/* ==================== StreamingUtf8Decoder ==================== */

std::string StreamingUtf8Decoder::push(const std::string & raw_bytes) {
    pending_.append(raw_bytes);
    std::string out;
    out.reserve(pending_.size());
    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
        const size_t need = utf8_expected_len(static_cast<uint8_t>(pending_[i]));
        if (need == 0) { out.append("\xEF\xBF\xBD"); ++i; continue; }
        if (i + need > n) {
            bool ok_prefix = true;
            for (size_t k = i + 1; k < n; ++k) {
                if ((static_cast<uint8_t>(pending_[k]) & 0xC0u) != 0x80u) { ok_prefix = false; break; }
            }
            if (ok_prefix) { break; }
            out.append("\xEF\xBF\xBD"); ++i; continue;
        }
        const auto * p = reinterpret_cast<const uint8_t *>(pending_.data() + i);
        if (utf8_valid_seq(p, need)) { out.append(pending_, i, need); i += need; }
        else                         { out.append("\xEF\xBF\xBD"); ++i; }
    }
    pending_.erase(0, i);
    return out;
}

std::string StreamingUtf8Decoder::flush() {
    if (pending_.empty()) { return {}; }
    pending_.clear();
    return "\xEF\xBF\xBD";
}

/* ==================== ZwaanTokenizer ==================== */

void ZwaanTokenizer::init_byte_tables() {
    gpt2_cp_to_byte_.fill(-1);
    std::array<bool, 256> direct{};
    for (int b = 0x21; b <= 0x7E; ++b) { direct[static_cast<size_t>(b)] = true; }
    for (int b = 0xA1; b <= 0xAC; ++b) { direct[static_cast<size_t>(b)] = true; }
    for (int b = 0xAE; b <= 0xFF; ++b) { direct[static_cast<size_t>(b)] = true; }
    uint32_t extra = 0x100u;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : extra++;
        byte_to_gpt2_[static_cast<size_t>(b)].clear();
        detail::append_utf8(cp, byte_to_gpt2_[static_cast<size_t>(b)]);
        if (cp < gpt2_cp_to_byte_.size()) { gpt2_cp_to_byte_[cp] = static_cast<int16_t>(b); }
    }
}

TokenizerResult ZwaanTokenizer::load(
        const NativeGgufModel &           model,
        std::unique_ptr<ZwaanTokenizer> & out_tok) {
    out_tok.reset();
    const detail::RawTokKv raw = detail::extract_raw_tokenizer_kv(model);
    if (!raw.ok) { return {false, raw.error}; }

    auto model_it = raw.key_type.find("tokenizer.ggml.model");
    if (model_it == raw.key_type.end() || model_it->second != detail::kGgufStr) {
        return {false, "GGUF missing or non-string 'tokenizer.ggml.model'"};
    }
    const std::string tok_model = model.kv_string("tokenizer.ggml.model").value_or("");
    const std::string pre_hint  = model.kv_string("tokenizer.ggml.pre").value_or("");

    auto tok = std::make_unique<ZwaanTokenizer>();
    tok->init_byte_tables();
    tok->tokenizer_model_ = tok_model;
    tok->chat_template_   = model.kv_string("tokenizer.chat_template").value_or("");

    bool bos_null_override = false;
    if (tok_model == "gpt2" || tok_model == "gemma4") {
        const std::string effective_pre = (tok_model == "gemma4") ? std::string("gemma4") : pre_hint;
        tok->pre_type_ = effective_pre.empty() ? "default" : effective_pre;
        if (!detail::resolve_bpe_pre_kind(effective_pre, tok->pre_kind_, tok->ignore_merges_,
                                          tok->add_bos_token_, tok->clean_spaces_, tok->escape_whitespaces_,
                                          tok->raw_utf8_bpe_, bos_null_override, tok->metaspace_prepend_)) {
            return {false, "unsupported tokenizer.ggml.pre '" + effective_pre + "'"};
        }
        tok->vocab_kind_ = tok->raw_utf8_bpe_ ? detail::VocabKind::RawSpmBpe : detail::VocabKind::Bpe;
        tok->bos_token_id_ = (tok_model == "gemma4" || bos_null_override) ? -1 : 11;
        tok->eos_token_id_ = (tok_model == "gemma4") ? -1 : 11;
    } else if (tok_model == "llama") {
        tok->vocab_kind_ = detail::VocabKind::Spm;
        tok->pre_kind_ = detail::PreKind::Default;
        tok->pre_type_ = pre_hint.empty() ? "default" : pre_hint;
        tok->add_space_prefix_ = true; tok->escape_whitespaces_ = true;
        tok->clean_spaces_ = false; tok->add_bos_token_ = true;
        tok->bos_token_id_ = 1; tok->eos_token_id_ = 2; tok->unk_token_id_ = 0;
    } else if (tok_model == "t5") {
        tok->vocab_kind_ = detail::VocabKind::Ugm;
        tok->pre_kind_ = detail::PreKind::Default;
        tok->pre_type_ = pre_hint.empty() ? "default" : pre_hint;
        tok->escape_whitespaces_ = true; tok->add_eos_token_ = true;
        tok->bos_token_id_ = -1; tok->eos_token_id_ = 1; tok->unk_token_id_ = 2; tok->pad_token_id_ = 0;
    } else if (tok_model == "plamo2" || tok_model == "plamo3") {
        tok->vocab_kind_ = detail::VocabKind::Plamo2;
        tok->pre_kind_ = detail::PreKind::Default;
        tok->pre_type_ = pre_hint.empty() ? "default" : pre_hint;
        tok->add_space_prefix_ = false; tok->escape_whitespaces_ = false;
        tok->clean_spaces_ = false; tok->add_bos_token_ = false; tok->add_eos_token_ = false;
        tok->bos_token_id_ = -1; tok->eos_token_id_ = -1; tok->unk_token_id_ = -1;
    } else {
        return {false, "unsupported tokenizer.ggml.model '" + tok_model +
                       "' (supports 'gpt2', 'gemma4', 'llama' SPM, 't5' UGM, 'plamo2', 'plamo3')"};
    }

    auto tokens_it = raw.key_type.find("tokenizer.ggml.tokens");
    if (tokens_it == raw.key_type.end() || tokens_it->second != detail::kGgufArr ||
        raw.arr_type.at("tokenizer.ggml.tokens") != detail::kGgufStr) {
        return {false, "GGUF missing or invalid 'tokenizer.ggml.tokens' string array"};
    }
    auto tokens_opt = model.kv_string_array("tokenizer.ggml.tokens");
    if (!tokens_opt || tokens_opt->empty()) { return {false, "GGUF 'tokenizer.ggml.tokens' array is empty"}; }
    tok->id_to_token_ = std::move(*tokens_opt);
    const size_t n_vocab = tok->id_to_token_.size();

    if (tok->vocab_kind_ == detail::VocabKind::Bpe || tok->vocab_kind_ == detail::VocabKind::RawSpmBpe) {
        auto mit = raw.key_type.find("tokenizer.ggml.merges");
        const bool is_kimi_k2 = (tok->pre_kind_ == detail::PreKind::KimiK2);
        if (mit == raw.key_type.end() || mit->second != detail::kGgufArr ||
            raw.arr_type.at("tokenizer.ggml.merges") != detail::kGgufStr) {
            if (!is_kimi_k2) {
                return {false, "GGUF missing or invalid 'tokenizer.ggml.merges' string array for BPE"};
            }
        } else {
            auto merges_opt = model.kv_string_array("tokenizer.ggml.merges");
            if (!merges_opt) { return {false, "failed reading 'tokenizer.ggml.merges'"}; }
            tok->merge_ranks_.reserve(merges_opt->size() * 2 + 16);
            for (size_t r = 0; r < merges_opt->size(); ++r) {
                tok->merge_ranks_.emplace((*merges_opt)[r], static_cast<uint32_t>(r));
            }
        }
    }

    if (raw.has_ttypes) {
        if (raw.arr_type.at("tokenizer.ggml.token_type") != detail::kGgufI32 || raw.token_types.size() < n_vocab) {
            return {false, "invalid 'tokenizer.ggml.token_type' type or length < vocab_size"};
        }
        tok->token_types_.resize(n_vocab);
        for (size_t i = 0; i < n_vocab; ++i) { tok->token_types_[i] = static_cast<uint8_t>(raw.token_types[i]); }
    } else {
        tok->token_types_.assign(n_vocab, static_cast<uint8_t>(TokenAttr::Normal));
    }
    tok->token_flags_.assign(n_vocab, 0u);

    if (raw.has_scores) {
        const uint32_t st = raw.arr_type.at("tokenizer.ggml.scores");
        if ((st != detail::kGgufF32 && st != detail::kGgufI32) || raw.scores.size() < n_vocab) {
            return {false, "invalid 'tokenizer.ggml.scores' type or length < vocab_size"};
        }
        tok->scores_.assign(raw.scores.begin(), raw.scores.begin() + static_cast<ptrdiff_t>(n_vocab));
        for (float s : tok->scores_) {
            if (!std::isfinite(s)) { return {false, "non-finite value in 'tokenizer.ggml.scores'"}; }
        }
    } else if (tok->vocab_kind_ == detail::VocabKind::Spm || tok->vocab_kind_ == detail::VocabKind::Ugm ||
               tok->vocab_kind_ == detail::VocabKind::Plamo2) {
        return {false, "GGUF missing required 'tokenizer.ggml.scores' for SentencePiece/UGM/PLaMo2"};
    }
    if (tok->vocab_kind_ == detail::VocabKind::Ugm && raw.has_charsmap) {
        const uint32_t ct = raw.arr_type.at("tokenizer.ggml.precompiled_charsmap");
        if (ct != detail::kGgufU8 && ct != detail::kGgufI8) {
            return {false, "invalid type for 'tokenizer.ggml.precompiled_charsmap'"};
        }
    }

    tok->token_to_id_.reserve(n_vocab * 2 + 16);
    for (size_t i = 0; i < n_vocab; ++i) {
        if (tok->id_to_token_[i].empty()) { tok->id_to_token_[i] = "[EMPTY_" + std::to_string(i) + "]"; }
        if (!tok->token_to_id_.emplace(tok->id_to_token_[i], static_cast<int32_t>(i)).second) {
            return {false, "duplicate token in 'tokenizer.ggml.tokens': '" + tok->id_to_token_[i] + "'"};
        }
    }

    if (auto b = model.kv_bool("tokenizer.ggml.add_space_prefix"))          { tok->add_space_prefix_ = *b; }
    if (auto b = model.kv_bool("tokenizer.ggml.remove_extra_whitespaces"))  { tok->remove_extra_whitespaces_ = *b; }
    if (auto b = model.kv_bool("tokenizer.ggml.clean_spaces"))              { tok->clean_spaces_ = *b; }
    if (auto b = model.kv_bool("tokenizer.ggml.escape_whitespaces"))        { tok->escape_whitespaces_ = *b; }
    if (auto b = model.kv_bool("tokenizer.ggml.treat_whitespace_as_suffix")) { tok->treat_ws_as_suffix_ = *b; }
    if (auto b = model.kv_bool("tokenizer.ggml.add_bos_token"))             { tok->add_bos_token_ = *b; }
    if (auto b = model.kv_bool("tokenizer.ggml.add_eos_token"))             { tok->add_eos_token_ = *b; }
    if (auto b = model.kv_bool("tokenizer.ggml.normalizer.nfc"))            { tok->normalizer_nfc_ = *b; }
    if (tok->pre_kind_ == detail::PreKind::Gemma4 && !tok->add_bos_token_)  { tok->add_bos_token_ = true; }

    if (auto sp = model.kv_string("tokenizer.ggml.metaspace_prepend_scheme")) {
        if (*sp == "never")       { tok->metaspace_prepend_ = detail::MetaspacePrepend::Never; }
        else if (*sp == "first")  { tok->metaspace_prepend_ = detail::MetaspacePrepend::First; }
        else if (*sp == "always") { tok->metaspace_prepend_ = detail::MetaspacePrepend::Always; }
        else { return {false, "unknown tokenizer.ggml.metaspace_prepend_scheme '" + *sp + "'"}; }
    }

    auto read_special = [&](const char * key, int32_t & target) -> bool {
        if (target >= 0 && static_cast<size_t>(target) >= n_vocab) { target = -1; }
        auto v = model.kv_i64(key);
        if (!v) { return true; }
        if (*v < 0 || static_cast<uint64_t>(*v) >= n_vocab) { return false; }
        target = static_cast<int32_t>(*v);
        return true;
    };
    if (!read_special("tokenizer.ggml.bos_token_id",     tok->bos_token_id_) ||
        !read_special("tokenizer.ggml.eos_token_id",     tok->eos_token_id_) ||
        !read_special("tokenizer.ggml.eot_token_id",     tok->eot_token_id_) ||
        !read_special("tokenizer.ggml.eom_token_id",     tok->eom_token_id_) ||
        !read_special("tokenizer.ggml.unknown_token_id", tok->unk_token_id_) ||
        !read_special("tokenizer.ggml.padding_token_id", tok->pad_token_id_)) {
        return {false, "special token ID out of vocab bounds"};
    }

    auto mark_control = [&](int32_t id) {
        if (id >= 0 && static_cast<size_t>(id) < n_vocab &&
            tok->token_types_[static_cast<size_t>(id)] != static_cast<uint8_t>(TokenAttr::Control)) {
            tok->token_flags_[static_cast<size_t>(id)] |= detail::kFlagControlOverride;
        }
    };
    auto add_eog = [&](int32_t id) {
        if (id >= 0 && static_cast<size_t>(id) < n_vocab) { tok->eog_ids_.insert(id); }
    };

    for (const auto & [text, id] : tok->token_to_id_) {
        if (tok->eot_token_id_ < 0 && is_auto_eot_marker(text)) { tok->eot_token_id_ = id; mark_control(id); }
        if (tok->eom_token_id_ < 0 && text == "<|eom_id|>")     { tok->eom_token_id_ = id; mark_control(id); }
        if (is_fim_control_marker(text))                        { mark_control(id); }
        if (is_auto_eog_marker(text))                           { add_eog(id); mark_control(id); }
        if (text == "<|channel|>" || text == "<|message|>" || text == "<|start|>" || text == "<|constrain|>") {
            tok->token_flags_[static_cast<size_t>(id)] &= ~detail::kFlagControlOverride;
            tok->token_flags_[static_cast<size_t>(id)] |= detail::kFlagUserDefOverride;
        }
        if (tok->is_control(id) && text.find("unused") != std::string::npos) {
            tok->token_flags_[static_cast<size_t>(id)] |= detail::kFlagUnusedOverride;
        }
    }
    add_eog(tok->eos_token_id_);
    add_eog(tok->eot_token_id_);
    add_eog(tok->eom_token_id_);

    const int32_t end_id = tok->find_token("<|end|>");
    if (end_id >= 0 && ((tok->find_token("<|return|>") >= 0 && tok->find_token("<|call|>") >= 0) ||
                        (tok->find_token("<|calls|>") >= 0 && tok->find_token("<|flush|>") >= 0))) {
        tok->eog_ids_.erase(end_id);
        tok->token_flags_[static_cast<size_t>(end_id)] &= ~detail::kFlagControlOverride;
        tok->token_flags_[static_cast<size_t>(end_id)] |= detail::kFlagUserDefOverride;
    }
    const int32_t s_id = tok->find_token("</s>");
    if (s_id >= 0 && (tok->find_token("<|tool_response>") >= 0 || tok->find_token("<|plamo:eos|>") >= 0 ||
                      tok->find_token("<rfl:parameter name=\"") >= 0)) {
        tok->eog_ids_.erase(s_id);
        tok->token_flags_[static_cast<size_t>(s_id)] &= ~detail::kFlagControlOverride;
        tok->token_flags_[static_cast<size_t>(s_id)] |= detail::kFlagNormalOverride;
    }

    for (size_t i = 0; i < n_vocab; ++i) {
        const int32_t id = static_cast<int32_t>(i);
        if (tok->is_control(id) || tok->is_user_defined(id) || tok->is_unknown(id)) {
            tok->special_ids_sorted_.push_back(id);
        }
    }
    std::sort(tok->special_ids_sorted_.begin(), tok->special_ids_sorted_.end(), [&](int32_t a, int32_t b) {
        const size_t la = tok->id_to_token_[static_cast<size_t>(a)].size();
        const size_t lb = tok->id_to_token_[static_cast<size_t>(b)].size();
        return (la != lb) ? (la > lb) : (a < b);
    });

    std::string gname = model.metadata().general_name;
    std::transform(gname.begin(), gname.end(), gname.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (gname.find("phi-3") != std::string::npos || gname.find("phi3") != std::string::npos) {
        for (int32_t sid : tok->special_ids_sorted_) { tok->token_flags_[static_cast<size_t>(sid)] |= detail::kFlagRstrip; }
        if (const int32_t id = tok->find_token("</s>"); id >= 0) { tok->token_flags_[static_cast<size_t>(id)] |= detail::kFlagRstrip; }
        for (const char * keep : {"<unk>", "<s>", "<|endoftext|>"}) {
            if (const int32_t id = tok->find_token(keep); id >= 0) { tok->token_flags_[static_cast<size_t>(id)] &= ~detail::kFlagRstrip; }
        }
    }

    if (tok->vocab_kind_ == detail::VocabKind::Ugm) {
        if (tok->normalizer_nfc_) { return {false, "UGM NFC normalization is not yet supported in native tokenizer"}; }
        auto ures = detail::ugm_build_model(tok->id_to_token_, tok->token_types_, tok->token_flags_,
                                            tok->scores_, raw.precompiled_charsmap, tok->ugm_);
        if (!ures.ok) { return ures; }
    } else if (tok->vocab_kind_ == detail::VocabKind::Plamo2) {
        const bool pre_seg = (tok->tokenizer_model_ == "plamo3");
        auto pres = detail::plamo2_build_model(tok->id_to_token_, tok->token_types_, tok->scores_, pre_seg, tok->plamo2_);
        if (!pres.ok) { return pres; }
    }
    out_tok = std::move(tok);
    return {true, {}};
}

int32_t ZwaanTokenizer::find_token(const std::string & text) const {
    auto it = token_to_id_.find(text);
    return (it != token_to_id_.end()) ? it->second : -1;
}

bool ZwaanTokenizer::is_eog(int32_t token_id) const { return eog_ids_.find(token_id) != eog_ids_.end(); }

bool ZwaanTokenizer::is_control(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= token_types_.size()) { return false; }
    const size_t i = static_cast<size_t>(token_id);
    if ((token_flags_[i] & (detail::kFlagNormalOverride | detail::kFlagUserDefOverride)) != 0) { return false; }
    return token_types_[i] == static_cast<uint8_t>(TokenAttr::Control) || (token_flags_[i] & detail::kFlagControlOverride) != 0;
}

bool ZwaanTokenizer::is_unknown(int32_t token_id) const {
    return token_id >= 0 && static_cast<size_t>(token_id) < token_types_.size() &&
           token_types_[static_cast<size_t>(token_id)] == static_cast<uint8_t>(TokenAttr::Unknown);
}

bool ZwaanTokenizer::is_user_defined(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= token_types_.size()) { return false; }
    const size_t i = static_cast<size_t>(token_id);
    if (token_flags_[i] & detail::kFlagUserDefOverride) { return true; }
    if (token_flags_[i] & detail::kFlagNormalOverride)  { return false; }
    return token_types_[i] == static_cast<uint8_t>(TokenAttr::UserDefined);
}

bool ZwaanTokenizer::is_byte(int32_t token_id) const {
    return token_id >= 0 && static_cast<size_t>(token_id) < token_types_.size() &&
           token_types_[static_cast<size_t>(token_id)] == static_cast<uint8_t>(TokenAttr::Byte);
}

bool ZwaanTokenizer::is_unused(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= token_types_.size()) { return false; }
    const size_t i = static_cast<size_t>(token_id);
    return token_types_[i] == static_cast<uint8_t>(TokenAttr::Unused) || (token_flags_[i] & detail::kFlagUnusedOverride) != 0;
}

bool ZwaanTokenizer::is_special(int32_t token_id) const {
    return is_control(token_id) || is_unknown(token_id) || is_unused(token_id);
}

void ZwaanTokenizer::bpe_encode_word(const std::string & raw_word, std::vector<int32_t> & out_ids) const {
    if (raw_word.empty()) { return; }
    std::string encoded_word;
    if (!raw_utf8_bpe_) {
        encoded_word.reserve(raw_word.size() * 2);
        for (unsigned char b : raw_word) { encoded_word.append(byte_to_gpt2_[b]); }
    }
    const std::string & word = raw_utf8_bpe_ ? raw_word : encoded_word;

    if (ignore_merges_) {
        if (auto it = token_to_id_.find(word); it != token_to_id_.end()) { out_ids.push_back(it->second); return; }
    }
    if (pre_kind_ == detail::PreKind::Gemma4 && word.find_first_not_of('\n') == std::string::npos) {
        if (auto it = token_to_id_.find(word); it != token_to_id_.end()) { out_ids.push_back(it->second); return; }
    }

    struct Sym { size_t off, len; int32_t prev, next; };
    std::vector<Sym> syms;
    syms.reserve(word.size());
    for (size_t offs = 0; offs < word.size(); ) {
        const size_t clen = std::min(detail::utf8_char_len(word[offs]), word.size() - offs);
        const int32_t idx = static_cast<int32_t>(syms.size());
        syms.push_back(Sym{offs, clen, idx - 1, (offs + clen == word.size()) ? -1 : (idx + 1)});
        offs += clen;
    }

    if (syms.size() > 1) {
        struct Cand {
            uint32_t rank; int32_t left, right; size_t size;
            bool operator>(const Cand & o) const { return (rank != o.rank) ? (rank > o.rank) : (left > o.left); }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        std::string key_buf;
        auto try_push = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) { return; }
            const auto & ls = syms[static_cast<size_t>(l)];
            const auto & rs = syms[static_cast<size_t>(r)];
            if (ls.len == 0 || rs.len == 0) { return; }
            key_buf.clear(); key_buf.reserve(ls.len + 1 + rs.len);
            key_buf.append(word, ls.off, ls.len); key_buf.push_back(' '); key_buf.append(word, rs.off, rs.len);
            if (auto it = merge_ranks_.find(key_buf); it != merge_ranks_.end()) { pq.push(Cand{it->second, l, r, ls.len + rs.len}); }
        };
        for (int32_t i = 1; i < static_cast<int32_t>(syms.size()); ++i) { try_push(i - 1, i); }
        while (!pq.empty()) {
            const Cand c = pq.top(); pq.pop();
            auto & ls = syms[static_cast<size_t>(c.left)];
            auto & rs = syms[static_cast<size_t>(c.right)];
            if (ls.len == 0 || rs.len == 0 || ls.len + rs.len != c.size) { continue; }
            ls.len += rs.len; rs.len = 0; ls.next = rs.next;
            if (rs.next >= 0) { syms[static_cast<size_t>(rs.next)].prev = c.left; }
            try_push(ls.prev, c.left); try_push(c.left, ls.next);
        }
    }

    std::string piece;
    for (int32_t i = 0; i != -1; i = syms[static_cast<size_t>(i)].next) {
        const auto & s = syms[static_cast<size_t>(i)];
        if (s.len == 0) { continue; }
        piece.assign(word, s.off, s.len);
        if (auto it = token_to_id_.find(piece); it != token_to_id_.end()) {
            out_ids.push_back(it->second);
        } else if (raw_utf8_bpe_) {
            for (unsigned char b : piece) {
                char hex_tok[8];
                std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", static_cast<unsigned>(b));
                if (auto bit = token_to_id_.find(hex_tok); bit != token_to_id_.end()) { out_ids.push_back(bit->second); }
            }
        } else {
            for (size_t k = 0; k < piece.size(); ) {
                const size_t clen = std::min(detail::utf8_char_len(piece[k]), piece.size() - k);
                if (auto pit = token_to_id_.find(piece.substr(k, clen)); pit != token_to_id_.end()) { out_ids.push_back(pit->second); }
                k += clen;
            }
        }
    }
}

std::vector<int32_t> ZwaanTokenizer::encode(const std::string & text, bool add_special, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_special && add_bos_token_ && bos_token_id_ >= 0) { out.push_back(bos_token_id_); }
    if (text.empty()) {
        if (add_special && add_eos_token_ && eos_token_id_ >= 0) { out.push_back(eos_token_id_); }
        return out;
    }

    struct Frag { bool is_token; int32_t id; size_t off, len; };
    std::list<Frag> frags = {Frag{false, -1, 0, text.size()}};
    for (const int32_t sid : special_ids_sorted_) {
        if (!parse_special && (is_control(sid) || is_unknown(sid))) { continue; }
        const std::string & needle = id_to_token_[static_cast<size_t>(sid)];
        if (needle.empty()) { continue; }
        const uint8_t flags = token_flags_[static_cast<size_t>(sid)];
        for (auto it = frags.begin(); it != frags.end(); ++it) {
            if (it->is_token) { continue; }
            size_t off = it->off, len = it->len;
            size_t match = std::string_view(text.data(), off + len).find(needle, off);
            if (match == std::string_view::npos) { continue; }
            auto cur = frags.erase(it);
            while (match != std::string_view::npos) {
                if (match > off) {
                    size_t llen = match - off;
                    if (flags & detail::kFlagLstrip) {
                        while (llen > 0 && std::isspace(static_cast<unsigned char>(text[off + llen - 1]))) { --llen; }
                    }
                    if (llen > 0) { frags.insert(cur, Frag{false, -1, off, llen}); }
                }
                frags.insert(cur, Frag{true, sid, 0, 0});
                const size_t next_off = match + needle.size();
                if (next_off >= off + len) { len = 0; break; }
                size_t rlen = (off + len) - next_off, roff = next_off;
                if (flags & detail::kFlagRstrip) {
                    while (rlen > 0 && std::isspace(static_cast<unsigned char>(text[roff]))) { ++roff; --rlen; }
                }
                off = roff; len = rlen;
                match = std::string_view(text.data(), off + len).find(needle, off);
            }
            if (len > 0) { frags.insert(cur, Frag{false, -1, off, len}); }
            it = std::prev(cur);
        }
    }

    const bool prepend_first  = (metaspace_prepend_ == detail::MetaspacePrepend::First);
    const bool prepend_always = (metaspace_prepend_ == detail::MetaspacePrepend::Always);
    bool spm_prepend = add_space_prefix_;
    std::vector<std::string> words;

    for (auto fit = frags.begin(); fit != frags.end(); ++fit) {
        if (fit->is_token) {
            out.push_back(fit->id);
            if (vocab_kind_ == detail::VocabKind::Spm) { spm_prepend = add_space_prefix_ && !prepend_first; }
            continue;
        }
        std::string frag = text.substr(fit->off, fit->len);
        if (vocab_kind_ == detail::VocabKind::Spm) {
            if (escape_whitespaces_) { detail::replace_all_inplace(frag, " ", 1, detail::kEscapedSpace, 3); }
            if (spm_prepend && (!prepend_first || frag.rfind(detail::kEscapedSpace, 0) != 0)) { frag.insert(0, detail::kEscapedSpace); }
            detail::spm_encode_fragment(frag, token_to_id_, scores_, out);
            spm_prepend = false;
        } else if (vocab_kind_ == detail::VocabKind::Ugm && ugm_) {
            detail::UgmNormalizeOpts opts{add_space_prefix_, escape_whitespaces_, remove_extra_whitespaces_, treat_ws_as_suffix_, normalizer_nfc_};
            (void)detail::ugm_encode_fragment(*ugm_, frag, unk_token_id_, scores_, token_types_, token_flags_, opts, out);
        } else if (vocab_kind_ == detail::VocabKind::Plamo2 && plamo2_) {
            detail::plamo2_encode_fragment(*plamo2_, frag, out);
        } else {
            if (escape_whitespaces_) { detail::replace_all_inplace(frag, " ", 1, detail::kEscapedSpace, 3); }
            if (prepend_first && fit == frags.begin() && frag.rfind(detail::kEscapedSpace, 0) != 0) { frag.insert(0, detail::kEscapedSpace); }
            words.clear();
            detail::pretokenize_family(pre_kind_, frag, false, words);
            if (prepend_always) {
                std::vector<std::string> split_ws;
                for (auto & w : words) {
                    if (w.find_first_not_of('\n') == std::string::npos) { split_ws.push_back(std::move(w)); continue; }
                    if (w.rfind(detail::kEscapedSpace, 0) != 0) { w.insert(0, detail::kEscapedSpace); }
                    for (size_t st = 0; st < w.size(); ) {
                        size_t en = w.find(detail::kEscapedSpace, st + 3);
                        if (en == std::string::npos) { en = w.size(); }
                        split_ws.push_back(w.substr(st, en - st));
                        st = en;
                    }
                }
                words = std::move(split_ws);
            }
            for (const auto & w : words) { bpe_encode_word(w, out); }
        }
    }

    if (add_special && add_eos_token_ && eos_token_id_ >= 0) { out.push_back(eos_token_id_); }
    return out;
}

std::string ZwaanTokenizer::token_to_piece_lstrip(int32_t token_id, int32_t lstrip, bool special) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_token_.size()) { return {}; }
    if (!special && (is_control(token_id) || is_unknown(token_id))) { return {}; }
    if (is_unused(token_id)) { return {}; }
    const std::string & raw = id_to_token_[static_cast<size_t>(token_id)];
    std::string out;
    if (is_control(token_id) || is_unknown(token_id) || is_user_defined(token_id)) {
        out = raw;
    } else if (is_byte(token_id)) {
        uint8_t b = 0;
        if (detail::parse_byte_hex_token(raw, b)) { out.assign(1, static_cast<char>(b)); }
    } else if (vocab_kind_ == detail::VocabKind::Plamo2) {
        out = raw;
    } else if (vocab_kind_ == detail::VocabKind::Spm || vocab_kind_ == detail::VocabKind::Ugm || escape_whitespaces_) {
        out = raw;
        detail::replace_all_inplace(out, detail::kEscapedSpace, 3, " ", 1);
    } else {
        std::vector<uint32_t> cpts; std::vector<size_t> offs;
        detail::decode_utf8_with_offsets(raw, cpts, offs);
        out.reserve(raw.size());
        for (size_t i = 0; i < cpts.size(); ++i) {
            const uint32_t cp = cpts[i];
            if (cp < gpt2_cp_to_byte_.size() && gpt2_cp_to_byte_[cp] >= 0) { out.push_back(static_cast<char>(gpt2_cp_to_byte_[cp])); }
            else { out.append(raw, offs[i], offs[i + 1] - offs[i]); }
        }
    }
    int32_t skip = 0;
    while (skip < lstrip && static_cast<size_t>(skip) < out.size() && out[static_cast<size_t>(skip)] == ' ') { ++skip; }
    if (skip > 0) { out.erase(0, static_cast<size_t>(skip)); }
    return out;
}

std::string ZwaanTokenizer::token_to_piece(int32_t token_id, bool special) const {
    return token_to_piece_lstrip(token_id, 0, special);
}

std::string ZwaanTokenizer::decode(const int32_t * tokens, size_t n_tokens, bool remove_special, bool unparse_special) const {
    if (!tokens || n_tokens == 0) { return {}; }
    bool remove_space = add_space_prefix_;
    size_t start = 0, end = n_tokens;
    if (remove_special && add_bos_token_ && start < end && tokens[start] == bos_token_id_) { remove_space = false; ++start; }
    if (remove_special && add_eos_token_ && start < end && tokens[end - 1] == eos_token_id_) { --end; }
    bool remove_first_space =
        (vocab_kind_ == detail::VocabKind::Bpe || vocab_kind_ == detail::VocabKind::RawSpmBpe ||
         vocab_kind_ == detail::VocabKind::Spm) && metaspace_prepend_ == detail::MetaspacePrepend::First;
    std::string out;
    out.reserve((end - start) * 4);
    for (size_t i = start; i < end; ++i) {
        const int32_t id = tokens[i];
        out.append(token_to_piece_lstrip(id, (remove_space || remove_first_space) ? 1 : 0, unparse_special));
        remove_space = false;
        if (unparse_special || !(is_control(id) || is_unknown(id))) { remove_first_space = false; }
    }
    if (clean_spaces_) { detail::apply_clean_spaces_inplace(out); }
    return out;
}

TokenizerResult ZwaanTokenizer::apply_chat_template(
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        const std::string &              tmpl_override,
        std::string &                    out_prompt) const {
    const std::string bos_s = (bos_token_id_ >= 0 && static_cast<size_t>(bos_token_id_) < id_to_token_.size())
        ? id_to_token_[static_cast<size_t>(bos_token_id_)] : std::string{};
    const std::string eos_s = (eos_token_id_ >= 0 && static_cast<size_t>(eos_token_id_) < id_to_token_.size())
        ? id_to_token_[static_cast<size_t>(eos_token_id_)] : std::string{};
    return detail::render_chat_template(chat_template_, tmpl_override, bos_s, eos_s, messages, add_assistant, out_prompt);
}

} // namespace zwaan::native
