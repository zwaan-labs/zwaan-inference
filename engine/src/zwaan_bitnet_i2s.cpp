// Zwaan BitNet Native I2_S (type 36) & Lossless Ternary->Q8_0 GPU Upload (Z10-Final D-SUB-4g).
// Zero llama.cpp dependencies (reuses libggml-base type traits + exact bit packing).

#include "zwaan_bitnet_i2s.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace zwaan::native::bitnet {

namespace {

constexpr int64_t kQ8Block = 32;
constexpr int64_t kTqBlock = 256;

struct ZwaanQ8_0Block {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(ZwaanQ8_0Block) == 34, "Q8_0 block must be 34 bytes");

struct ZwaanTq2_0Block {
    uint8_t  qs[64];
    uint16_t d;
};
static_assert(sizeof(ZwaanTq2_0Block) == 66, "TQ2_0 block must be 66 bytes");

void set_err(std::string * out, const std::string & msg) {
    if (out) { *out = msg; }
}

bool pack_f32_to_q8_0_exact(
        const float *          src,
        int64_t                n_elements,
        std::vector<uint8_t> & out_q8,
        std::string *          err_out) {
    if (!src || n_elements <= 0 || (n_elements % kQ8Block) != 0) {
        set_err(err_out, "ternary->Q8_0 requires positive n_elements divisible by 32");
        return false;
    }
    const int64_t nb = n_elements / kQ8Block;
    out_q8.assign(static_cast<size_t>(nb) * sizeof(ZwaanQ8_0Block), 0u);
    auto * dst = reinterpret_cast<ZwaanQ8_0Block *>(out_q8.data());
    for (int64_t b = 0; b < nb; ++b) {
        const float * x = src + b * kQ8Block;
        float amax = 0.0f;
        for (int i = 0; i < kQ8Block; ++i) {
            if (!std::isfinite(x[i])) {
                set_err(err_out, "non-finite ternary weight encountered");
                return false;
            }
            amax = std::max(amax, std::fabs(x[i]));
        }
        if (amax == 0.0f) {
            dst[b].d = 0u;
            std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
            continue;
        }
        // Check if values are exact {-amax, 0, +amax} ternary: store qs in {-1, 0, +1} with d = fp16(amax)
        // to avoid rounding error on the ternary levels; fall back to full [-127, 127] Q8_0 scaling otherwise.
        bool exact_ternary = true;
        for (int i = 0; i < kQ8Block; ++i) {
            const float ax = std::fabs(x[i]);
            if (ax > 1e-12f && std::fabs(ax - amax) > 1e-5f * amax) {
                exact_ternary = false;
                break;
            }
        }
        if (exact_ternary) {
            const ggml_fp16_t dh = ggml_fp32_to_fp16(amax);
            dst[b].d = static_cast<uint16_t>(dh);
            for (int i = 0; i < kQ8Block; ++i) {
                const float ax = std::fabs(x[i]);
                dst[b].qs[i] = (ax <= 1e-12f) ? 0 : (x[i] > 0.0f ? 1 : -1);
            }
        } else {
            const float scale = amax / 127.0f;
            const float inv = 1.0f / scale;
            const ggml_fp16_t dh = ggml_fp32_to_fp16(scale);
            dst[b].d = static_cast<uint16_t>(dh);
            for (int i = 0; i < kQ8Block; ++i) {
                const int32_t q = static_cast<int32_t>(std::lrint(x[i] * inv));
                dst[b].qs[i] = static_cast<int8_t>(std::clamp<int32_t>(q, -127, 127));
            }
        }
    }
    return true;
}

} // namespace

uint64_t i2s_payload_bytes(int64_t n_elements) {
    if (n_elements <= 0 || (n_elements % kI2SBlockSize) != 0) { return 0; }
    return static_cast<uint64_t>(n_elements / 4) + sizeof(float);
}

uint64_t q8_0_payload_bytes(int64_t n_elements) {
    if (n_elements <= 0) { return 0; }
    const int64_t nb = (n_elements + kQ8Block - 1) / kQ8Block;
    return static_cast<uint64_t>(nb) * sizeof(ZwaanQ8_0Block);
}

bool encode_i2s_from_f32(
        const float *          src,
        int64_t                n_elements,
        float                  scale,
        std::vector<uint8_t> & out_bytes,
        std::string *          err_out) {
    if (!src || n_elements <= 0 || (n_elements % kI2SBlockSize) != 0 || !std::isfinite(scale) || scale <= 0.0f) {
        set_err(err_out, "I2_S encode requires finite positive scale and n_elements divisible by 128");
        return false;
    }
    const uint64_t total = i2s_payload_bytes(n_elements);
    out_bytes.assign(static_cast<size_t>(total), 0u);
    const int64_t nb = n_elements / kI2SBlockSize;
    for (int64_t b = 0; b < nb; ++b) {
        const float * x = src + b * kI2SBlockSize;
        uint8_t * dst = out_bytes.data() + static_cast<size_t>(b * 32);
        for (int m = 0; m < 32; ++m) {
            uint8_t packed = 0u;
            for (int l = 0; l < 4; ++l) {
                const float v = x[l * 32 + m] / scale;
                const uint8_t code = (v > 0.5f) ? 2u : (v < -0.5f ? 0u : 1u);
                packed |= static_cast<uint8_t>(code << (6 - 2 * l));
            }
            dst[m] = packed;
        }
    }
    std::memcpy(out_bytes.data() + static_cast<size_t>(n_elements / 4), &scale, sizeof(float));
    return true;
}

bool decode_i2s_to_f32(
        const uint8_t *      src,
        size_t               src_bytes,
        int64_t              n_elements,
        std::vector<float> & out_f32,
        std::string *        err_out) {
    const uint64_t need = i2s_payload_bytes(n_elements);
    if (!src || need == 0 || src_bytes < need) {
        set_err(err_out, "I2_S decode: invalid buffer or n_elements not divisible by 128");
        return false;
    }
    float scale = 0.0f;
    std::memcpy(&scale, src + static_cast<size_t>(n_elements / 4), sizeof(float));
    if (!std::isfinite(scale)) {
        set_err(err_out, "I2_S decode: non-finite tensor scale");
        return false;
    }
    out_f32.resize(static_cast<size_t>(n_elements));
    const int64_t nb = n_elements / kI2SBlockSize;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * p = src + static_cast<size_t>(b * 32);
        float * y = out_f32.data() + static_cast<size_t>(b * kI2SBlockSize);
        for (int m = 0; m < 32; ++m) {
            const uint8_t packed = p[m];
            for (int l = 0; l < 4; ++l) {
                const int8_t code = static_cast<int8_t>((packed >> (6 - 2 * l)) & 3u);
                if (code == 3) {
                    set_err(err_out, "I2_S decode: invalid ternary code 3");
                    return false;
                }
                y[l * 32 + m] = static_cast<float>(code - 1) * scale;
            }
        }
    }
    return true;
}

bool convert_i2s_to_tq2_0(
        const uint8_t *        src,
        size_t                 src_bytes,
        int64_t                n_elements,
        std::vector<uint8_t> & out_tq2,
        std::string *          err_out) {
    if ((n_elements % kTqBlock) != 0) {
        set_err(err_out, "I2_S->TQ2_0 requires n_elements divisible by 256");
        return false;
    }
    const uint64_t need = i2s_payload_bytes(n_elements);
    if (!src || need == 0 || src_bytes < need) {
        set_err(err_out, "I2_S->TQ2_0: truncated payload");
        return false;
    }
    float scale = 0.0f;
    std::memcpy(&scale, src + static_cast<size_t>(n_elements / 4), sizeof(float));
    if (!std::isfinite(scale)) {
        set_err(err_out, "I2_S->TQ2_0: non-finite tensor scale");
        return false;
    }
    const uint16_t d_f16 = static_cast<uint16_t>(ggml_fp32_to_fp16(scale));
    const int64_t nb_tq = n_elements / kTqBlock;
    out_tq2.assign(static_cast<size_t>(nb_tq) * sizeof(ZwaanTq2_0Block), 0u);
    auto * dst = reinterpret_cast<ZwaanTq2_0Block *>(out_tq2.data());
    for (int64_t b = 0; b < nb_tq; ++b) {
        dst[b].d = d_f16;
        // Two 128-element I2_S blocks map to j=0 and j=32 inside one 256-element TQ2_0 block.
        for (int half = 0; half < 2; ++half) {
            const uint8_t * p = src + static_cast<size_t>((b * 2 + half) * 32);
            const size_t j = static_cast<size_t>(half * 32);
            for (int m = 0; m < 32; ++m) {
                const uint8_t inb = p[m];
                uint8_t outb = 0u;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t code = static_cast<uint8_t>((inb >> (6 - 2 * l)) & 3u);
                    if (code == 3u) {
                        set_err(err_out, "I2_S->TQ2_0: invalid ternary code 3");
                        return false;
                    }
                    outb |= static_cast<uint8_t>(code << (2 * l));
                }
                dst[b].qs[j + static_cast<size_t>(m)] = outb;
            }
        }
    }
    return true;
}

bool convert_ternary_to_q8_0(
        int32_t                src_type,
        const uint8_t *        src,
        size_t                 src_bytes,
        int64_t                n_elements,
        std::vector<uint8_t> & out_q8,
        std::string *          err_out) {
    if (!src || n_elements <= 0) {
        set_err(err_out, "convert_ternary_to_q8_0: invalid input");
        return false;
    }
    std::vector<float> tmp;
    if (src_type == kGgufTypeI2S) {
        if (!decode_i2s_to_f32(src, src_bytes, n_elements, tmp, err_out)) { return false; }
    } else if (src_type == static_cast<int32_t>(GGML_TYPE_TQ1_0) ||
               src_type == static_cast<int32_t>(GGML_TYPE_TQ2_0)) {
        const auto gt = static_cast<ggml_type>(src_type);
        if ((n_elements % kTqBlock) != 0) {
            set_err(err_out, "TQ1_0/TQ2_0->Q8_0 requires n_elements divisible by 256");
            return false;
        }
        const size_t need = ggml_row_size(gt, n_elements);
        if (src_bytes < need) {
            set_err(err_out, "TQ1_0/TQ2_0->Q8_0: truncated payload");
            return false;
        }
        const auto * traits = ggml_get_type_traits(gt);
        if (!traits || !traits->to_float) {
            set_err(err_out, "TQ1_0/TQ2_0->Q8_0: missing to_float trait in libggml-base");
            return false;
        }
        tmp.resize(static_cast<size_t>(n_elements));
        traits->to_float(src, tmp.data(), n_elements);
    } else {
        set_err(err_out, "convert_ternary_to_q8_0: unsupported source dtype");
        return false;
    }
    return pack_f32_to_q8_0_exact(tmp.data(), n_elements, out_q8, err_out);
}

uint64_t estimate_bitnet_gpu_q8_0_bytes(int64_t n_elements) {
    return q8_0_payload_bytes(n_elements);
}

} // namespace zwaan::native::bitnet
