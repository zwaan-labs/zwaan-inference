#pragma once
// Raw GGUF v2/v3 header scanner & lossless BitNet I2_S (type 36) -> TQ2_0 (type 35) rewriter.
// Allows unmodified libggml-base (1579b02, where enum 36 collides with removed IQ4_NL_4_4) to
// validate and load real BitNet I2_S GGUFs without patching GGML.

#include "zwaan_gguf_loader.h"
#include "zwaan_platform.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native::i2s {

struct RewriteResult {
    bool     has_i2s          = false;
    uint64_t orig_data_offset = 0;
    std::vector<uint8_t> patched_header;
    std::vector<uint64_t> orig_rel_offsets; // indexed by GGUF tensor index [0..n_tensors-1]
    std::unordered_map<std::string, std::vector<uint8_t>> transcoded_tq2;
};

// Scans `mapping` up to `options.max_header_bytes` (read-only via pread_exact).
// - If zero tensors use raw type 36 (I2_S), sets `out.has_i2s = false` and returns Ok immediately.
// - If any tensor uses type 36, validates all original offsets/bounds, losslessly transcodes each
//   I2_S tensor to GGML_TYPE_TQ2_0 via zwaan_bitnet_i2s, and constructs `out.patched_header` for
//   libggml-base `gguf_init_from_callback`.
LoaderError rewrite_shard_header_if_i2s(
    const platform::FileMapping & mapping,
    uint64_t                      file_size,
    const std::string &           path,
    const LoaderOptions &         options,
    RewriteResult &               out);

} // namespace zwaan::native::i2s
