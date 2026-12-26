// Deterministic FIPS 180-4 SHA-256 and GGUF model/tokenizer identity digests.
// Zero external dependencies (zero libllama, zero OpenMP, zero GGML patches).

#include "zwaan_gguf_digest.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

namespace zwaan::native {

namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_be32(const uint8_t * p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           static_cast<uint32_t>(p[3]);
}

inline void store_be32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8)  & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void store_be64(uint8_t * p, uint64_t v) {
    store_be32(p, static_cast<uint32_t>(v >> 32));
    store_be32(p + 4, static_cast<uint32_t>(v & 0xFFFFFFFFu));
}

void hash_sink(void * user, const void * data, size_t len) {
    static_cast<Sha256 *>(user)->update(data, len);
}

constexpr uint64_t kFullModelThresholdBytes = 64ULL << 20;
constexpr uint64_t kFullTensorThresholdBytes = 4ULL << 20;
constexpr uint64_t kSampleWindowBytes = 64ULL << 10;
constexpr uint64_t kSampleWindows = 64ULL;

} // namespace

Sha256::Sha256() {
    h_[0] = 0x6a09e667u;
    h_[1] = 0xbb67ae85u;
    h_[2] = 0x3c6ef372u;
    h_[3] = 0xa54ff53au;
    h_[4] = 0x510e527fu;
    h_[5] = 0x9b05688cu;
    h_[6] = 0x1f83d9abu;
    h_[7] = 0x5be0cd19u;
}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = load_be32(block + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
}

void Sha256::update(const void * data, size_t len) {
    if (!data || len == 0) { return; }
    const auto * p = static_cast<const uint8_t *>(data);
    total_bytes_ += static_cast<uint64_t>(len);
    size_t off = 0;
    if (buf_len_ > 0) {
        const size_t take = std::min(64u - buf_len_, len);
        std::memcpy(buf_ + buf_len_, p, take);
        buf_len_ += take;
        off += take;
        if (buf_len_ == 64u) {
            transform(buf_);
            buf_len_ = 0;
        }
    }
    while (off + 64u <= len) {
        transform(p + off);
        off += 64u;
    }
    if (off < len) {
        buf_len_ = len - off;
        std::memcpy(buf_, p + off, buf_len_);
    }
}

void Sha256::update_le32(uint32_t v) {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    update(b, sizeof(b));
}

void Sha256::update_le64(uint64_t v) {
    const uint8_t b[8] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
        static_cast<uint8_t>((v >> 32) & 0xFFu),
        static_cast<uint8_t>((v >> 40) & 0xFFu),
        static_cast<uint8_t>((v >> 48) & 0xFFu),
        static_cast<uint8_t>((v >> 56) & 0xFFu),
    };
    update(b, sizeof(b));
}

void Sha256::update_str_lp(const std::string & s) {
    update_le64(static_cast<uint64_t>(s.size()));
    if (!s.empty()) { update(s.data(), s.size()); }
}

std::array<uint8_t, 32> Sha256::finalize() {
    const uint64_t bit_len = total_bytes_ * 8ULL;
    const uint8_t pad0x80 = 0x80u;
    update(&pad0x80, 1);
    static const uint8_t kZeros[64]{};
    if (buf_len_ > 56u) {
        update(kZeros, 64u - buf_len_);
    }
    if (buf_len_ < 56u) {
        update(kZeros, 56u - buf_len_);
    }
    uint8_t len_be[8];
    store_be64(len_be, bit_len);
    update(len_be, 8);
    // Flush final block if update happened to stop at 64.
    std::array<uint8_t, 32> digest{};
    for (int i = 0; i < 8; ++i) {
        store_be32(digest.data() + i * 4, h_[i]);
    }
    return digest;
}

std::string Sha256::finalize_hex() {
    static constexpr char kHex[] = "0123456789abcdef";
    const auto d = finalize();
    std::string out;
    out.resize(64);
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2]     = kHex[(d[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[d[i] & 0xFu];
    }
    return out;
}

LoaderError compute_gguf_identity_digests(
        const NativeGgufModel & model,
        std::string &           out_model_sha256,
        std::string &           out_tokenizer_sha256) {
    out_model_sha256.clear();
    out_tokenizer_sha256.clear();

    // 1. Canonical tokenizer metadata SHA-256 (sorted "tokenizer.*" KV entries).
    Sha256 tok_h;
    const std::string tok_domain = "zwaan-gguf-tok-v1";
    tok_h.update_str_lp(tok_domain);
    model.stream_tokenizer_kv(&hash_sink, &tok_h);
    out_tokenizer_sha256 = tok_h.finalize_hex();

    // 2. Canonical model SHA-256 over all shard headers, metadata, tensor descriptors & weights.
    Sha256 mod_h;
    const std::string mod_domain = "zwaan-gguf-model-v1";
    mod_h.update_str_lp(mod_domain);
    mod_h.update_str_lp(out_tokenizer_sha256);
    const auto & shards = model.shards();
    mod_h.update_le64(static_cast<uint64_t>(shards.size()));
    mod_h.update_le64(model.total_tensor_bytes());

    std::vector<uint8_t> scratch(1ULL << 20);
    for (size_t si = 0; si < shards.size(); ++si) {
        const auto & sh = shards[si];
        mod_h.update_le32(sh.split_no);
        mod_h.update_le32(sh.version);
        mod_h.update_le64(sh.file_size);
        mod_h.update_le64(sh.alignment);
        mod_h.update_le64(sh.data_offset);
        mod_h.update_le64(sh.tensor_count);
        mod_h.update_le64(sh.tensor_bytes);

        uint64_t off = 0;
        while (off < sh.data_offset) {
            const size_t chunk = static_cast<size_t>(
                std::min<uint64_t>(sh.data_offset - off, scratch.size()));
            LoaderError err = model.read_shard_slice(static_cast<uint32_t>(si), off, chunk, scratch.data());
            if (!err.ok()) {
                return err;
            }
            mod_h.update(scratch.data(), chunk);
            off += chunk;
        }
    }

    const auto & tensors = model.tensors();
    std::vector<size_t> order(tensors.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return tensors[a].name < tensors[b].name;
    });

    const bool full_model = (model.total_tensor_bytes() <= kFullModelThresholdBytes);
    mod_h.update_le64(static_cast<uint64_t>(tensors.size()));
    for (size_t idx : order) {
        const auto & td = tensors[idx];
        mod_h.update_str_lp(td.name);
        mod_h.update_le32(td.shard_index);
        mod_h.update_le32(td.n_dims);
        for (int d = 0; d < 4; ++d) {
            mod_h.update_le64(static_cast<uint64_t>(td.ne[static_cast<size_t>(d)]));
        }
        mod_h.update_le32(static_cast<uint32_t>(td.quant.type_id));
        mod_h.update_le64(td.relative_offset);
        mod_h.update_le64(td.nbytes);

        if (td.nbytes == 0) { continue; }
        const bool hash_full = full_model || (td.nbytes <= kFullTensorThresholdBytes);
        mod_h.update_u8(hash_full ? 1u : 2u);
        if (hash_full) {
            uint64_t off = 0;
            while (off < td.nbytes) {
                const size_t chunk = static_cast<size_t>(
                    std::min<uint64_t>(td.nbytes - off, scratch.size()));
                LoaderError err = model.read_tensor_slice(td, off, chunk, scratch.data());
                if (!err.ok()) {
                    return err;
                }
                mod_h.update(scratch.data(), chunk);
                off += chunk;
            }
        } else {
            const uint64_t max_off = td.nbytes - kSampleWindowBytes;
            for (uint64_t w = 0; w < kSampleWindows; ++w) {
                const uint64_t off = (w + 1u == kSampleWindows)
                    ? max_off
                    : (max_off / (kSampleWindows - 1u)) * w;
                LoaderError err = model.read_tensor_slice(td, off, kSampleWindowBytes, scratch.data());
                if (!err.ok()) {
                    return err;
                }
                mod_h.update_le64(off);
                mod_h.update(scratch.data(), static_cast<size_t>(kSampleWindowBytes));
            }
        }
    }

    out_model_sha256 = mod_h.finalize_hex();
    return {};
}

} // namespace zwaan::native
