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
    ~Sha256();
    Sha256(const Sha256 &) = delete;
    Sha256 & operator=(const Sha256 &) = delete;
    Sha256(Sha256 && other) noexcept;
    Sha256 & operator=(Sha256 && other) noexcept;

    void update(const void * data, size_t len);
    void update_u8(uint8_t v) { update(&v, 1); }
    void update_le32(uint32_t v);
    void update_le64(uint64_t v);
    void update_str_lp(const std::string & s);
    std::array<uint8_t, 32> finalize();
    std::string finalize_hex();

private:
    void * state_ = nullptr;
};

enum class ModelIdentityKind : uint8_t {
    VerifiedFullSha256 = 0,
    SampledFingerprint = 1,
};

struct GgufIdentityDigests {
    ModelIdentityKind kind                   = ModelIdentityKind::SampledFingerprint;
    // Plain 64-hex SHA-256 ONLY when 100% of shard headers and tensor bytes were hashed
    // and no shard was replaced on disk. Empty on sampled or shard-replaced paths.
    std::string       verified_model_sha256;
    // "sampled-fp-v1:<64-hex>" when bounded sampling ran or a shard diverged on disk.
    std::string       sampled_fingerprint;
    // Full-content 64-hex SHA-256 over sorted GGUF "tokenizer.*" KV metadata.
    std::string       tokenizer_sha256;
    // Per-instance scoped id ("instance-scoped:<pid>:<seq>-g<gen>:<stat_sig>:<fp>")
    // used to keep intra-context sharing isolated when identity is not fully verified.
    std::string       instance_scoped_id;
    bool              shard_replaced_on_disk = false;
};

inline constexpr uint64_t kGgufFullDigestThresholdBytes = 64ULL << 20;

// Computes deterministic GGUF identity digests via no-RSS positional reads and caches them
// on NativeGgufModel with per-call (dev, ino, size, mtime) validation against both stat(path)
// and fstat(fd):
//   - total_tensor_bytes <= full_model_threshold_bytes (and shards unreplaced): VerifiedFullSha256.
//   - Otherwise: bounded 4x4 KiB sampled windows -> SampledFingerprint (verified_model_sha256 == "").
LoaderError compute_gguf_identity_digests(
    const NativeGgufModel & model,
    GgufIdentityDigests &   out_digests,
    uint64_t                full_model_threshold_bytes = kGgufFullDigestThresholdBytes);

// Explicitly computes full 100%-content SHA-256 over all shard headers and tensor bytes
// via read_*_slice_no_rss (64 KiB scratch buffer, zero mmap RssFile faults).
LoaderError compute_gguf_full_sha256(
    const NativeGgufModel & model,
    GgufIdentityDigests &   out_digests);

} // namespace zwaan::native
