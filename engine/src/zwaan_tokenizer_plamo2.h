// Zwaan PLaMo-2 / PLaMo-3 Native Tokenizer (matches llama.cpp-v240 llm_tokenizer_plamo2).
// Zero llama.cpp dependencies.
#pragma once

#include "zwaan_tokenizer.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native::detail {

struct Plamo2Model {
    static constexpr int32_t kTablePieceLen = 0;
    static constexpr int32_t kTableTokenId  = 1;
    static constexpr int32_t kTableScore    = 2;
    static constexpr int32_t kTablePieceId  = 3;
    static constexpr int32_t kInvalidScore  = -20000000;
    static constexpr int32_t kUnknownScore  = -10000000;

    bool                                 pre_segment = false;
    std::array<int32_t, 256>             bytes{};
    std::unordered_map<int64_t, int32_t> to_suffix_id;
    std::vector<std::array<int32_t, 4>>  table;
};

TokenizerResult plamo2_build_model(
    const std::vector<std::string> & id_to_token,
    const std::vector<uint8_t> &     token_types,
    const std::vector<float> &       scores,
    bool                             pre_segment,
    std::shared_ptr<const Plamo2Model> & out_model);

void plamo2_encode_fragment(
    const Plamo2Model &    model,
    const std::string &    text,
    std::vector<int32_t> & out_ids);

} // namespace zwaan::native::detail
