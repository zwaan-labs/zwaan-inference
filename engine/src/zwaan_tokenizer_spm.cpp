// Zwaan Native SentencePiece BPE (`llama`) and Unigram (`t5`) Tokenizers (Z8.3).
// Matches llama.cpp (1579b02) src/llama-vocab.cpp llm_tokenizer_spm_session & llm_tokenizer_ugm.
// Zero llama.cpp dependencies, zero external runtime dependencies.

#include "zwaan_tokenizer.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <queue>
#include <unordered_map>
#include <utility>

namespace zwaan::native::detail {

namespace {

inline int32_t lookup_token(
        const std::unordered_map<std::string, int32_t> & token_to_id,
        const std::string &                              text) {
    auto it = token_to_id.find(text);
    return (it != token_to_id.end()) ? it->second : -1;
}

inline int32_t spm_byte_to_token(
        const std::unordered_map<std::string, int32_t> & token_to_id,
        uint8_t                                          b) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    const char buf[7] = {'<', '0', 'x', kHex[b >> 4], kHex[b & 15], '>', '\0'};
    auto it = token_to_id.find(buf);
    if (it != token_to_id.end()) { return it->second; }
    const char single[2] = {static_cast<char>(b), '\0'};
    auto sit = token_to_id.find(single);
    return (sit != token_to_id.end()) ? sit->second : -1;
}

struct NaiveTrie {
    bool                       has_value = false;
    int32_t                    value     = 0;
    std::map<char, NaiveTrie>  children;

    void insert(const char * key, size_t len, int32_t val = 0) {
        NaiveTrie * node = this;
        for (size_t i = 0; i < len; ++i) {
            node = &node->children[key[i]];
        }
        node->has_value = true;
        node->value = val;
    }

    size_t longest_prefix_len(const char * key, size_t len) const {
        const NaiveTrie * node = this;
        size_t offset = 0;
        while (offset < len) {
            auto it = node->children.find(key[offset]);
            if (it == node->children.end()) { break; }
            node = &it->second;
            ++offset;
        }
        return offset;
    }

    const NaiveTrie * traverse(char c) const {
        auto it = children.find(c);
        return (it != children.end()) ? &it->second : nullptr;
    }
};

inline bool is_effective_type(uint8_t tt, uint8_t fl, TokenAttr target) {
    if (target == TokenAttr::Control) {
        return tt == static_cast<uint8_t>(TokenAttr::Control) || (fl & kFlagControlOverride);
    }
    if (target == TokenAttr::UserDefined) {
        if (fl & kFlagUserDefOverride) { return true; }
        if (fl & kFlagNormalOverride)  { return false; }
        return tt == static_cast<uint8_t>(TokenAttr::UserDefined);
    }
    if (target == TokenAttr::Unused) {
        return tt == static_cast<uint8_t>(TokenAttr::Unused) || (fl & kFlagUnusedOverride);
    }
    if (target == TokenAttr::Normal) {
        if (fl & kFlagNormalOverride)  { return true; }
        if (fl & kFlagUserDefOverride) { return false; }
        return tt == static_cast<uint8_t>(TokenAttr::Normal);
    }
    return tt == static_cast<uint8_t>(target);
}

inline uint32_t read_le_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

struct XcdaView {
    const uint8_t * base       = nullptr;
    size_t          entry_count = 0;

    bool node(size_t idx, uint32_t & out) const {
        if (idx >= entry_count) { return false; }
        out = read_le_u32(base + idx * sizeof(uint32_t));
        return true;
    }
    bool get_base(size_t idx, uint32_t & out) const {
        uint32_t p = 0;
        if (!node(idx, p)) { return false; }
        out = (p >> 10) << ((p & (1u << 9)) >> 6);
        return true;
    }
    bool get_lcheck(size_t idx, uint32_t & out) const {
        uint32_t p = 0;
        if (!node(idx, p)) { return false; }
        out = p & ((1u << 31) | 0xFFu);
        return true;
    }
    bool get_leaf(size_t idx, bool & out) const {
        uint32_t p = 0;
        if (!node(idx, p)) { return false; }
        out = ((p >> 8) & 1u) != 0;
        return true;
    }
    bool get_value(size_t idx, uint32_t & out) const {
        uint32_t p = 0;
        if (!node(idx, p)) { return false; }
        out = p & ((1u << 31) - 1u);
        return true;
    }
};

} // namespace

struct UgmModel {
    std::vector<uint8_t> charsmap_buf;
    const uint8_t *      xcda_bytes          = nullptr;
    size_t               xcda_entry_count    = 0;
    const char *         prefix_replacements = nullptr;
    size_t               prefix_repl_size    = 0;
    NaiveTrie            token_matcher;
    NaiveTrie            user_defined_matcher;
    float                min_score           = FLT_MAX;
    float                unknown_token_score = -10.0f;
};

namespace {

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

} // namespace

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
            out.arr_len[key] = cnt;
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

// SentencePiece BPE (`tokenizer.ggml.model == "llama"`), matching llama-vocab.cpp:114-245.
void spm_encode_fragment(
        const std::string &                              text,
        const std::unordered_map<std::string, int32_t> & token_to_id,
        const std::vector<float> &                       scores,
        std::vector<int32_t> &                           out_ids) {
    if (text.empty()) { return; }

    struct Sym {
        int32_t      prev = -1;
        int32_t      next = -1;
        const char * ptr  = nullptr;
        size_t       len  = 0;
    };
    struct Bigram {
        int32_t left  = -1;
        int32_t right = -1;
        float   score = 0.0f;
        size_t  size  = 0;
        bool operator<(const Bigram & o) const {
            return (score < o.score) || (score == o.score && left > o.left);
        }
    };

    std::vector<Sym> symbols;
    symbols.reserve(text.size());
    size_t offs = 0;
    int32_t idx = 0;
    while (offs < text.size()) {
        const size_t clen = std::min(utf8_char_len(text[offs]), text.size() - offs);
        Sym s{};
        s.ptr  = text.data() + offs;
        s.len  = clen;
        offs  += clen;
        s.prev = idx - 1;
        s.next = (offs == text.size()) ? -1 : (idx + 1);
        ++idx;
        symbols.push_back(s);
    }

    std::priority_queue<Bigram> pq;
    std::unordered_map<std::string, std::pair<int32_t, int32_t>> rev_merge;
    std::string scratch;

    auto try_add = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) { return; }
        scratch.assign(symbols[static_cast<size_t>(l)].ptr,
                       symbols[static_cast<size_t>(l)].len + symbols[static_cast<size_t>(r)].len);
        const int32_t tid = lookup_token(token_to_id, scratch);
        if (tid < 0 || static_cast<size_t>(tid) >= scores.size()) { return; }
        pq.push(Bigram{l, r, scores[static_cast<size_t>(tid)], scratch.size()});
        rev_merge[scratch] = {l, r};
    };

    for (int32_t i = 1; i < static_cast<int32_t>(symbols.size()); ++i) {
        try_add(i - 1, i);
    }

    while (!pq.empty()) {
        const Bigram b = pq.top();
        pq.pop();
        auto & ls = symbols[static_cast<size_t>(b.left)];
        auto & rs = symbols[static_cast<size_t>(b.right)];
        if (ls.len == 0 || rs.len == 0 || ls.len + rs.len != b.size) { continue; }
        ls.len += rs.len;
        rs.len  = 0;
        ls.next = rs.next;
        if (rs.next >= 0) { symbols[static_cast<size_t>(rs.next)].prev = b.left; }
        try_add(ls.prev, b.left);
        try_add(b.left, ls.next);
    }

    std::vector<const Sym *> stack;
    for (int32_t i = 0; i != -1; i = symbols[static_cast<size_t>(i)].next) {
        stack.push_back(&symbols[static_cast<size_t>(i)]);
        while (!stack.empty()) {
            const Sym & cur = *stack.back();
            stack.pop_back();
            scratch.assign(cur.ptr, cur.len);
            const int32_t tid = lookup_token(token_to_id, scratch);
            if (tid >= 0) {
                out_ids.push_back(tid);
                continue;
            }
            auto mit = rev_merge.find(scratch);
            if (mit == rev_merge.end()) {
                for (size_t j = 0; j < cur.len; ++j) {
                    const int32_t bid = spm_byte_to_token(token_to_id, static_cast<uint8_t>(cur.ptr[j]));
                    if (bid >= 0) { out_ids.push_back(bid); }
                }
                continue;
            }
            stack.push_back(&symbols[static_cast<size_t>(mit->second.second)]);
            stack.push_back(&symbols[static_cast<size_t>(mit->second.first)]);
        }
    }
}

TokenizerResult ugm_build_model(
        const std::vector<std::string> &  id_to_token,
        const std::vector<uint8_t> &      token_types,
        const std::vector<uint8_t> &      token_flags,
        const std::vector<float> &        scores,
        std::vector<uint8_t>              precompiled_charsmap,
        std::shared_ptr<const UgmModel> & out_ugm) {
    out_ugm.reset();
    auto ugm = std::make_shared<UgmModel>();
    if (!precompiled_charsmap.empty()) {
        if (precompiled_charsmap.size() < sizeof(uint32_t)) {
            return {false, "UGM precompiled_charsmap too small for XCDA header"};
        }
        const uint32_t xcda_bytes = read_le_u32(precompiled_charsmap.data());
        if (xcda_bytes % sizeof(uint32_t) != 0 ||
            static_cast<uint64_t>(xcda_bytes) + sizeof(uint32_t) >= precompiled_charsmap.size()) {
            return {false, "UGM precompiled_charsmap XCDA size out of bounds"};
        }
        ugm->charsmap_buf        = std::move(precompiled_charsmap);
        ugm->xcda_bytes          = ugm->charsmap_buf.data() + sizeof(uint32_t);
        ugm->xcda_entry_count    = xcda_bytes / sizeof(uint32_t);
        const size_t repl_off    = sizeof(uint32_t) + xcda_bytes;
        ugm->prefix_replacements = reinterpret_cast<const char *>(ugm->charsmap_buf.data() + repl_off);
        ugm->prefix_repl_size    = ugm->charsmap_buf.size() - repl_off;
    }

    for (size_t id = 0; id < id_to_token.size(); ++id) {
        const uint8_t tt = token_types[id];
        const uint8_t fl = token_flags[id];
        if (is_effective_type(tt, fl, TokenAttr::Normal)) {
            ugm->min_score = std::min(ugm->min_score, scores[id]);
        }
        if (is_effective_type(tt, fl, TokenAttr::Normal) ||
            is_effective_type(tt, fl, TokenAttr::UserDefined) ||
            is_effective_type(tt, fl, TokenAttr::Unused)) {
            ugm->token_matcher.insert(id_to_token[id].data(), id_to_token[id].size(), static_cast<int32_t>(id));
        }
        if (is_effective_type(tt, fl, TokenAttr::UserDefined)) {
            ugm->user_defined_matcher.insert(id_to_token[id].data(), id_to_token[id].size(), static_cast<int32_t>(id));
        }
    }
    if (ugm->min_score == FLT_MAX) { ugm->min_score = 0.0f; }
    ugm->unknown_token_score = ugm->min_score - 10.0f;
    out_ugm = std::move(ugm);
    return {true, {}};
}

TokenizerResult ugm_encode_fragment(
        const UgmModel &             ugm,
        const std::string &          text,
        int32_t                      unk_id,
        const std::vector<float> &   scores,
        const std::vector<uint8_t> & token_types,
        const std::vector<uint8_t> & token_flags,
        const UgmNormalizeOpts &     opts,
        std::vector<int32_t> &       out_ids) {
    if (text.empty()) { return {true, {}}; }
    if (opts.nfc) {
        return {false, "UGM NFC normalization is not supported in native tokenizer"};
    }

    auto norm_prefix = [&](size_t off, const char * & out_ptr, size_t & out_len, size_t & consumed) -> TokenizerResult {
        if (off >= text.size()) { out_ptr = text.data() + off; out_len = 0; consumed = 0; return {true, {}}; }
        const size_t ud_len = ugm.user_defined_matcher.longest_prefix_len(text.data() + off, text.size() - off);
        if (ud_len > 0) {
            out_ptr = text.data() + off;
            out_len = ud_len;
            consumed = ud_len;
            return {true, {}};
        }
        size_t best_len = 0;
        size_t best_off = 0;
        if (ugm.xcda_entry_count > 0) {
            const XcdaView view{ugm.xcda_bytes, ugm.xcda_entry_count};
            uint32_t node = 0;
            if (!view.get_base(0, node)) { return {false, "UGM XCDA root out of bounds"}; }
            for (size_t p = off; p < text.size(); ++p) {
                const uint8_t c = static_cast<uint8_t>(text[p]);
                if (c == 0) { break; }
                node ^= c;
                uint32_t lcheck = 0;
                if (!view.get_lcheck(node, lcheck)) { break; }
                if (lcheck != c) { break; }
                bool leaf = false;
                uint32_t base = 0;
                if (!view.get_leaf(node, leaf) || !view.get_base(node, base)) {
                    return {false, "UGM XCDA node out of bounds"};
                }
                node ^= base;
                if (leaf) {
                    uint32_t val = 0;
                    if (!view.get_value(node, val)) { return {false, "UGM XCDA leaf value out of bounds"}; }
                    best_len = p - off + 1;
                    best_off = val;
                }
            }
        }
        if (best_len > 0) {
            if (best_off >= ugm.prefix_repl_size) {
                return {false, "UGM charsmap replacement offset out of bounds"};
            }
            const char * repl = ugm.prefix_replacements + best_off;
            const size_t max_len = ugm.prefix_repl_size - best_off;
            const void * nul = std::memchr(repl, '\0', max_len);
            if (!nul) { return {false, "UGM charsmap replacement string unterminated"}; }
            out_ptr = repl;
            out_len = static_cast<size_t>(static_cast<const char *>(nul) - repl);
            consumed = best_len;
            return {true, {}};
        }
        const size_t clen = utf8_char_len(text[off]);
        if (off + clen > text.size()) {
            out_ptr = "\xEF\xBF\xBD";
            out_len = 3;
            consumed = 1;
            return {true, {}};
        }
        // Validate multi-byte UTF-8 prefix strictly, matching llama-vocab.cpp:1352.
        const auto * p = reinterpret_cast<const uint8_t *>(text.data() + off);
        bool valid = (clen == 1 && p[0] < 0x80u);
        if (clen == 2) { valid = (p[0] >= 0xC2u && (p[1] & 0xC0u) == 0x80u); }
        else if (clen == 3) {
            valid = ((p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u &&
                     !(p[0] == 0xE0u && p[1] < 0xA0u) && !(p[0] == 0xEDu && p[1] >= 0xA0u));
        } else if (clen == 4) {
            valid = ((p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u && (p[3] & 0xC0u) == 0x80u &&
                     !(p[0] == 0xF0u && p[1] < 0x90u) && !(p[0] == 0xF4u && p[1] > 0x8Fu));
        }
        if (valid) { out_ptr = text.data() + off; out_len = clen; consumed = clen; }
        else       { out_ptr = "\xEF\xBF\xBD"; out_len = 3; consumed = 1; }
        return {true, {}};
    };

    const char * space = opts.escape_whitespaces ? kEscapedSpace : " ";
    const size_t space_len = std::strlen(space);
    const bool prepend_sp = !opts.treat_ws_as_suffix && opts.add_space_prefix;
    const bool append_sp  =  opts.treat_ws_as_suffix && opts.add_space_prefix;
    const bool merge_sp   =  opts.remove_extra_whitespaces;

    std::string norm;
    norm.reserve(text.size() * 3 + 4);
    bool space_prepended = false;
    bool in_non_ws = false;
    for (size_t off = 0; off < text.size(); ) {
        const char * ptr = nullptr;
        size_t len = 0, consumed = 0;
        if (auto r = norm_prefix(off, ptr, len, consumed); !r.ok) { return r; }
        for (size_t i = 0; i < len; ++i) {
            if (ptr[i] != ' ') {
                if (!in_non_ws) {
                    in_non_ws = true;
                    if ((prepend_sp && !space_prepended) || merge_sp) {
                        norm.append(space, space_len);
                        space_prepended = true;
                    }
                }
                norm.push_back(ptr[i]);
            } else {
                in_non_ws = false;
                if (!merge_sp) { norm.append(space, space_len); }
            }
        }
        off += (consumed > 0 ? consumed : 1);
    }
    if (append_sp) { norm.append(space, space_len); }
    if (norm.empty()) { return {true, {}}; }

    struct Best { int32_t token_id; size_t prev_off; double score_sum; };
    const size_t n = norm.size();
    std::vector<Best> dp(n + 1, Best{unk_id, 0, -std::numeric_limits<double>::max()});
    dp[0] = Best{unk_id, 0, 0.0};

    for (size_t i = 0; i < n; ) {
        const size_t clen = std::min(utf8_char_len(norm[i]), n - i);
        bool single_cp_found = false;
        const double cur_score = dp[i].score_sum;
        size_t p = i;
        const NaiveTrie * node = ugm.token_matcher.traverse(norm[p++]);
        while (p <= n && node != nullptr) {
            if (node->has_value) {
                if (p - i == clen) { single_cp_found = true; }
                const int32_t tid = node->value;
                const bool is_ud = is_effective_type(token_types[static_cast<size_t>(tid)],
                                                     token_flags[static_cast<size_t>(tid)],
                                                     TokenAttr::UserDefined);
                const double tscore = is_ud ? 0.0 : static_cast<double>(scores[static_cast<size_t>(tid)]);
                const double cand = cur_score + tscore;
                if (cand > dp[p].score_sum) { dp[p] = Best{tid, i, cand}; }
            }
            if (p >= n) { break; }
            node = node->traverse(norm[p++]);
        }
        if (!single_cp_found) {
            const double cand = cur_score + static_cast<double>(ugm.unknown_token_score);
            if (cand > dp[i + clen].score_sum) { dp[i + clen] = Best{unk_id, i, cand}; }
        }
        i += clen;
    }

    const size_t start_sz = out_ids.size();
    bool prev_unk = false;
    size_t pos = n;
    while (true) {
        const Best & b = dp[pos];
        const bool is_unk = (b.token_id == unk_id);
        if (!(prev_unk && is_unk) && b.token_id >= 0) {
            out_ids.push_back(b.token_id);
        }
        if (b.prev_off == 0) { break; }
        pos = b.prev_off;
        prev_unk = is_unk;
    }
    std::reverse(out_ids.begin() + static_cast<ptrdiff_t>(start_sz), out_ids.end());
    return {true, {}};
}

} // namespace zwaan::native::detail
