#pragma once
// Deterministic FIPS 180-4 SHA-256 and GGUF model/tokenizer identity digests.
// Zero external dependencies (links only libggml-base via NativeGgufModel).

#include "zwaan_gguf_loader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace zwaan::native {

class Sha256 {
public:
    Sha256();
    void update(const void * data, size_t len);
    void update_u8(uint8_t v) { update(&v, 1); }
    void update_le32(uint32_t v);
    void update_le64(uint64_t v);
    void update_str_lp(const std::string & s);
    std::array<uint8_t, 32> finalize();
    std::string finalize_hex();

private:
    void transform(const uint8_t block[64]);

    uint32_t h_[8];
    uint64_t total_bytes_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_     = 0;
};

// Computes deterministic SHA-256 digests over:
//   - out_tokenizer_sha256: sorted GGUF "tokenizer.*" KV metadata (keys, types, values, arrays).
//   - out_model_sha256: all shard headers [0..data_offset) (magic, version, KV, tensor descriptors),
//     shard metadata, tokenizer digest, and deterministic weight digest (full tensor bytes when
//     total_tensor_bytes <= 64 MiB or tensor <= 4 MiB; 64 evenly-spaced 64 KiB windows otherwise).
LoaderError compute_gguf_identity_digests(
    const NativeGgufModel & model,
    std::string &           out_model_sha256,
    std::string &           out_tokenizer_sha256);

} // namespace zwaan::native
