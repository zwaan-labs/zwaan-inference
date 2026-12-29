// Zwaan PLaMo-2 / PLaMo-3 Native Tokenizer (matches llama.cpp-v240/src/llama-vocab.cpp:1477-1821).
// Zero llama.cpp dependencies.

#include "zwaan_tokenizer_plamo2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace zwaan::native::detail {

namespace {

bool is_plamo_ws(uint32_t cp) {
    return (cp >= 0x09u && cp <= 0x0Du) || cp == 0x20u || (cp >= 0x1Cu && cp <= 0x1Fu) ||
           cp == 0x85u || cp == 0xA0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
           cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

size_t next_cpt_off(std::string_view s, size_t off) {
    if (off >= s.size()) { return s.size(); }
    return off + std::min(s.size() - off, utf8_char_len(s[off]));
}

uint32_t first_cpt_of(std::string_view s) {
    std::vector<uint32_t> cpts;
    std::vector<size_t> offs;
    decode_utf8_with_offsets(std::string(s), cpts, offs);
    return cpts.empty() ? 0u : cpts[0];
}

void encode_cpts(const Plamo2Model & m, const std::vector<uint32_t> & cpts, std::vector<int32_t> & out) {
    if (cpts.empty()) { return; }
    const size_t n = cpts.size();
    std::vector<int64_t> dp(n + 1, static_cast<int64_t>(1) << 60);
    dp[n] = 0;
    std::vector<std::array<int32_t, 3>> path(n + 1, {0, 0, 0});

    int32_t suffix_id = 0;
    for (int64_t i = static_cast<int64_t>(n) - 1; i >= 0; --i) {
        const uint32_t c = cpts[static_cast<size_t>(i)];
        for (size_t p = static_cast<size_t>(suffix_id); p < m.table.size(); ++p) {
            const int64_t key = (static_cast<int64_t>(c) << 32) | static_cast<uint32_t>(m.table[p][Plamo2Model::kTablePieceId]);
            auto it = m.to_suffix_id.find(key);
            suffix_id = (it != m.to_suffix_id.end()) ? it->second : 0;
            if (suffix_id > 0 || m.table[p][Plamo2Model::kTableScore] == Plamo2Model::kUnknownScore) { break; }
        }
        for (size_t p = static_cast<size_t>(suffix_id); p < m.table.size(); ++p) {
            const int32_t sc = m.table[p][Plamo2Model::kTableScore];
            if (sc > Plamo2Model::kInvalidScore) {
                const int32_t plen = m.table[p][Plamo2Model::kTablePieceLen];
                const int64_t cand = dp[static_cast<size_t>(i + plen)] - sc;
                if (cand < dp[static_cast<size_t>(i)]) {
                    dp[static_cast<size_t>(i)] = cand;
                    path[static_cast<size_t>(i)][0] = plen;
                    path[static_cast<size_t>(i)][1] = m.table[p][Plamo2Model::kTableTokenId];
                    path[static_cast<size_t>(i)][2] = path[static_cast<size_t>(i + plen)][2] + 1;
                    if (sc == Plamo2Model::kUnknownScore) {
                        path[static_cast<size_t>(i)][2] += (c >= 0x80u) + (c >= 0x800u) + (c >= 0x10000u);
                    }
                }
            }
            if (sc == Plamo2Model::kUnknownScore) { break; }
        }
    }

    size_t pos = 0;
    while (pos < n) {
        const int32_t tid = path[pos][1];
        if (tid >= 0) {
            out.push_back(tid);
        } else {
            const uint32_t c = cpts[pos];
            const int s = 1 + (c >= 0x80u) + (c >= 0x800u) + (c >= 0x10000u);
            for (int k = 0; k < s; ++k) {
                uint8_t b = 0u;
                if (s == 1) {
                    b = static_cast<uint8_t>(c);
                } else if (k == 0) {
                    b = static_cast<uint8_t>((0xF00u >> s) & 0xFFu);
                } else {
                    b = 0x80u;
                }
                const uint8_t val = static_cast<uint8_t>(b | ((c >> ((s - k - 1) * 6)) & 0x3Fu));
                out.push_back(m.bytes[val]);
            }
        }
        const int32_t step = path[pos][0];
        if (step <= 0) { break; }
        pos += static_cast<size_t>(step);
    }
}

} // namespace

TokenizerResult plamo2_build_model(
        const std::vector<std::string> &     id_to_token,
        const std::vector<uint8_t> &         token_types,
        const std::vector<float> &           scores,
        bool                                 pre_segment,
        std::shared_ptr<const Plamo2Model> & out_model) {
    out_model.reset();
    if (id_to_token.empty() || scores.size() < id_to_token.size()) {
        return {false, "plamo2 tokenizer requires non-empty tokens and matching scores array"};
    }
    auto model = std::make_shared<Plamo2Model>();
    model->pre_segment = pre_segment;
    model->bytes.fill(-1);

    std::unordered_map<std::string_view, float> suffix_to_score;
    std::unordered_map<std::string_view, int32_t> token_to_id;
    suffix_to_score.reserve(id_to_token.size() * 4);
    token_to_id.reserve(id_to_token.size());

    for (size_t id = 0; id < id_to_token.size(); ++id) {
        const std::string_view sv = id_to_token[id];
        token_to_id.emplace(sv, static_cast<int32_t>(id));
        const bool is_byte_tok = (id < token_types.size() &&
                                  token_types[id] == static_cast<uint8_t>(TokenAttr::Byte));
        uint8_t bval = 0u;
        if (is_byte_tok && parse_byte_hex_token(id_to_token[id], bval)) {
            model->bytes[bval] = static_cast<int32_t>(id);
            continue;
        }
        suffix_to_score[sv] = scores[id];
        for (size_t off = sv.empty() ? 0 : next_cpt_off(sv, 0); off < sv.size(); off = next_cpt_off(sv, off)) {
            suffix_to_score.try_emplace(sv.substr(off), std::numeric_limits<float>::quiet_NaN());
        }
    }
    for (int i = 0; i < 256; ++i) {
        if (model->bytes[static_cast<size_t>(i)] < 0) {
            return {false, "plamo2 tokenizer missing byte fallback token for byte " + std::to_string(i)};
        }
    }

    std::vector<std::string_view> suffixes;
    suffixes.reserve(suffix_to_score.size() + 1);
    for (const auto & kv : suffix_to_score) { suffixes.push_back(kv.first); }
    suffixes.push_back("");
    std::sort(suffixes.begin(), suffixes.end(), [](std::string_view a, std::string_view b) {
        return std::lexicographical_compare(a.rbegin(), a.rend(), b.rbegin(), b.rend(),
            [](char x, char y) { return static_cast<unsigned char>(x) < static_cast<unsigned char>(y); });
    });

    std::vector<size_t> ends;
    auto collect_ends = [&](std::string_view s) {
        ends.clear();
        for (size_t off = 0; off < s.size(); ) {
            off = next_cpt_off(s, off);
            ends.push_back(off);
        }
    };

    std::unordered_map<std::string_view, int32_t> suffix_to_id;
    suffix_to_id.reserve(suffixes.size());
    int32_t n_rows = 0;
    for (const std::string_view sfx : suffixes) {
        suffix_to_id[sfx] = n_rows;
        if (!sfx.empty()) {
            collect_ends(sfx);
            const uint32_t first_cp = first_cpt_of(sfx.substr(0, ends[0]));
            const int64_t key = (static_cast<int64_t>(first_cp) << 32) |
                                static_cast<uint32_t>(suffix_to_id[sfx.substr(ends[0])]);
            model->to_suffix_id[key] = n_rows;
            int32_t count = 1;
            for (size_t e : ends) {
                if (suffix_to_score.find(sfx.substr(0, e)) != suffix_to_score.end()) { ++count; }
            }
            n_rows += count;
        } else {
            ++n_rows;
        }
    }

    model->table.resize(static_cast<size_t>(n_rows), {0, 0, 0, 0});
    size_t idx = 0;
    for (const std::string_view sfx : suffixes) {
        collect_ends(sfx);
        for (int32_t plen = static_cast<int32_t>(ends.size()); plen > 0; --plen) {
            const std::string_view piece = sfx.substr(0, ends[static_cast<size_t>(plen - 1)]);
            auto sit = suffix_to_score.find(piece);
            if (sit == suffix_to_score.end()) { continue; }
            auto tit = token_to_id.find(piece);
            const float sc = sit->second;
            model->table[idx][Plamo2Model::kTablePieceLen] = plen;
            model->table[idx][Plamo2Model::kTableTokenId]  = (tit != token_to_id.end()) ? tit->second : -1;
            model->table[idx][Plamo2Model::kTableScore]    = std::isfinite(sc)
                ? static_cast<int32_t>(std::llround(static_cast<double>(sc) * 1e4))
                : Plamo2Model::kInvalidScore;
            model->table[idx][Plamo2Model::kTablePieceId]  = suffix_to_id[piece];
            ++idx;
        }
        model->table[idx][Plamo2Model::kTablePieceLen] = 1;
        model->table[idx][Plamo2Model::kTableTokenId]  = -1;
        model->table[idx][Plamo2Model::kTableScore]    = Plamo2Model::kUnknownScore;
        model->table[idx][Plamo2Model::kTablePieceId]  = 0;
        ++idx;
    }

    out_model = std::move(model);
    return {true, {}};
}

void plamo2_encode_fragment(
        const Plamo2Model &    model,
        const std::string &    text,
        std::vector<int32_t> & out_ids) {
    if (text.empty()) { return; }
    std::vector<uint32_t> cpts;
    std::vector<size_t> offs;
    decode_utf8_with_offsets(text, cpts, offs);
    if (!model.pre_segment) {
        if (!cpts.empty() && cpts[0] == 0xFEFFu) { cpts.erase(cpts.begin()); }
        encode_cpts(model, cpts, out_ids);
        return;
    }
    const size_t n = cpts.size();
    std::vector<uint8_t> cut(n + 1, 0u);
    static constexpr uint32_t kPrefix[8] = {'<', '|', 'p', 'l', 'a', 'm', 'o', ':'};
    for (size_t i = 0; i + 8 <= n; ) {
        bool match = true;
        for (size_t k = 0; k < 8; ++k) { if (cpts[i + k] != kPrefix[k]) { match = false; break; } }
        if (!match) { ++i; continue; }
        size_t j = i + 8;
        while (j < n && (j - (i + 8)) < 64 && cpts[j] != '|' && !is_plamo_ws(cpts[j])) { ++j; }
        if (j + 1 < n && cpts[j] == '|' && cpts[j + 1] == '>') {
            cut[i] = 1u;
            cut[j + 2] = 1u;
            i = j + 2;
        } else {
            ++i;
        }
    }
    for (size_t i = 0; i < n; ) {
        const uint32_t c = cpts[i];
        size_t run = 1;
        while (i + run < n && cpts[i + run] == c && !cut[i + run]) { ++run; }
        if ((c != '\n' && run >= 4) || (c == ' ' && run >= 2)) {
            cut[i] = 1u;
            cut[i + run] = 1u;
        }
        i += run;
    }
    size_t seg_start = 0;
    std::vector<uint32_t> seg;
    for (size_t seg_end = 0; seg_end <= n; ++seg_end) {
        const bool is_bound = (seg_end < n && cpts[seg_end] == 0xEE00u);
        if (seg_end == n || cut[seg_end] || is_bound) {
            if (seg_start < seg_end) {
                seg.assign(cpts.begin() + static_cast<ptrdiff_t>(seg_start), cpts.begin() + static_cast<ptrdiff_t>(seg_end));
                encode_cpts(model, seg, out_ids);
            }
            seg_start = seg_end + (is_bound ? 1u : 0u);
        }
    }
}

} // namespace zwaan::native::detail
