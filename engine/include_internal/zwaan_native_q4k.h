#pragma once
// Zwaan-Owned Native Q4_K Repacked Tensor Layout & SIMD CPU Compute Path (D-04 / Z10-Final).
//
// Zero GGML patches, zero libllama, zero libgomp.
// Links strictly against UNMODIFIED libggml / libggml-base (executes across GGML's
// persistent thread pool via GGML_OP_CUSTOM `(ith, nth)` when invoked inside a graph).
//
// Layout advantage:
//   - Compact 1184 B per 8x256 tile vs 1152 B raw (1.028x payload; +32B/tile to store
//     pre-decoded transposed 6-bit sc[8][8] and mn[8][8] for 1-op SIMD scale loads).
//   - 4-byte row-interleaved unsigned [0..15] nibbles match 256-bit AVX2 / 512-bit AVX-512
//     lanes 1:1 (zero shuffles, zero blends, zero XOR, zero per-step heap scratch).
//   - Activation super-block ZwaanBlockQ8_K precomputes 8 sub-block int32 sums `bsums[8]`
//     once per input row for direct `dmin * min * bsums[s]` bias subtraction.

#include "zwaan_native_q40.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace zwaan::native::q4k {

inline constexpr int kQ4KBlockSize   = 256;  // QK_K
inline constexpr int kQ4KScaleBytes  = 12;   // K_SCALE_SIZE
inline constexpr int kQ4KRawBytes    = 144;  // 2B d + 2B dmin + 12B scales + 128B qs
inline constexpr int kQ4KTileRows    = 8;
inline constexpr int kQ4KTileBytes   = 1184; // 16B d + 16B dmin + 64B sc + 64B mn + 1024B qs (1.028x raw)
inline constexpr int kQ4KSubBlocks   = 8;    // 8 sub-blocks of 32 weights each

struct alignas(2) RawBlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[kQ4KScaleBytes];
    uint8_t  qs[kQ4KBlockSize / 2];
};
static_assert(sizeof(RawBlockQ4_K) == kQ4KRawBytes, "RawBlockQ4_K must be 144 bytes");

// Zwaan-owned 8-row interleaved Q4_K tile (1184B = 1.028x raw; zero struct padding).
// sc[s][r] and mn[s][r] store pre-decoded 6-bit [0..63] scale/min transposed by sub-block
// so SIMD loops load 8 contiguous row scales in one instruction.
// qs layout: qs[pair * 256 + g * 32 + r * 4 + j] = raw_row[r].qs[pair * 32 + g * 4 + j]
// for pair in 0..3 (2 sub-blocks per pair: lo=2*pair, hi=2*pair+1), g in 0..7, r in 0..7, j in 0..3.
struct alignas(32) ZwaanBlockQ4_Kx8 {
    uint16_t d[kQ4KTileRows];
    uint16_t dmin[kQ4KTileRows];
    uint8_t  sc[kQ4KSubBlocks][kQ4KTileRows];
    uint8_t  mn[kQ4KSubBlocks][kQ4KTileRows];
    uint8_t  qs[kQ4KTileRows * (kQ4KBlockSize / 2)];
};
static_assert(sizeof(ZwaanBlockQ4_Kx8) == kQ4KTileBytes, "ZwaanBlockQ4_Kx8 must be 1184 bytes");

inline size_t q4k_packed_bytes(int64_t k, int64_t m, int64_t experts = 1) {
    if (k <= 0 || m <= 0 || experts <= 0 || (k % kQ4KBlockSize) != 0 || (m % kQ4KTileRows) != 0) {
        return 0;
    }
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    const size_t e_sz  = static_cast<size_t>(experts);
    const size_t tm_sz = static_cast<size_t>(m / kQ4KTileRows);
    const size_t nb_sz = static_cast<size_t>(k / kQ4KBlockSize);
    if (e_sz > kMaxSz / tm_sz) { return 0; }
    const size_t et = e_sz * tm_sz;
    if (et > kMaxSz / nb_sz) { return 0; }
    const size_t tiles = et * nb_sz;
    if (tiles > kMaxSz / sizeof(ZwaanBlockQ4_Kx8)) { return 0; }
    return tiles * sizeof(ZwaanBlockQ4_Kx8);
}

struct alignas(16) ZwaanBlockQ8_K {
    float   d;
    int32_t bsums[kQ4KSubBlocks];
    int8_t  qs[kQ4KBlockSize];
};

// Reuse verified ISA selector enum and runtime CPU probe from q40.
using Q4KSimdBackend = q40::Q40SimdBackend;
inline const char * q4k_simd_backend_name(Q4KSimdBackend b) { return q40::q40_simd_backend_name(b); }
inline Q4KSimdBackend select_q4k_simd_backend() { return q40::select_q40_simd_backend(); }

// Decode 6-bit scale and min for sub-block j in 0..7 (matches GGML get_scale_min_k4).
inline void decode_scale_min_k4(int j, const uint8_t * scales, uint8_t & sc, uint8_t & mn) {
    if (j < 4) {
        sc = static_cast<uint8_t>(scales[j] & 63u);
        mn = static_cast<uint8_t>(scales[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

// Exact bijective inverse of decode_scale_min_k4 (re-encodes 8 6-bit scale/min pairs into 12B).
inline void encode_scale_min_k4(const uint8_t sc[kQ4KSubBlocks], const uint8_t mn[kQ4KSubBlocks], uint8_t scales[kQ4KScaleBytes]) {
    for (int j = 0; j < 4; ++j) {
        scales[j]     = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        scales[j + 4] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
        scales[j + 8] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
    }
}

// Lossless pack/unpack helpers (require k % 256 == 0 and m % 8 == 0).
void pack_q4_k_to_zwaan_8x8(
    const void *       src_raw_q4_k,
    ZwaanBlockQ4_Kx8 * dst_tiles,
    int64_t            k,
    int64_t            m);

void unpack_zwaan_8x8_to_q4_k(
    const ZwaanBlockQ4_Kx8 * src_tiles,
    void *                   dst_raw_q4_k,
    int64_t                  k,
    int64_t                  m);

// Quantize FP32 [n_rows, k] -> ZwaanBlockQ8_K [n_rows, k/256] with per-sub-block bsums.
void quantize_f32_to_zwaan_q8_k_isa(
    const float *    src,
    ZwaanBlockQ8_K * dst,
    int64_t          k,
    int64_t          n_rows,
    Q4KSimdBackend   backend);

inline void quantize_f32_to_zwaan_q8_k(
        const float *    src,
        ZwaanBlockQ8_K * dst,
        int64_t          k,
        int64_t          n_rows) {
    quantize_f32_to_zwaan_q8_k_isa(src, dst, k, n_rows, select_q4k_simd_backend());
}

// FP32 reference oracle for parity tests.
void matmul_q4_k_ref_f32(
    const void *  src_raw_q4_k,
    const float * x_f32,
    float *       y_f32,
    int64_t       k,
    int64_t       m,
    int64_t       n_tokens);

// Lock-free row-tile sliced matmul y[n_tokens, m] = W[m, k] * x[n_tokens, k]^T.
void matmul_zwaan_q4_kx8_q8_k_slice(
    const ZwaanBlockQ4_Kx8 * w_tiles,
    const ZwaanBlockQ8_K *   x_q8,
    float *                  y_f32,
    int64_t                  k,
    int64_t                  m,
    int64_t                  n_tokens,
    int64_t                  row_tile_begin,
    int64_t                  row_tile_end,
    Q4KSimdBackend           backend);

// Internal per-ISA implementations (defined in zwaan_native_q4k_simd.cpp).
void quantize_zwaan_q8_k_scalar(const float * src, ZwaanBlockQ8_K * dst, int64_t k, int64_t n_rows);
void quantize_zwaan_q8_k_avx2(const float * src, ZwaanBlockQ8_K * dst, int64_t k, int64_t n_rows);
void quantize_zwaan_q8_k_avx512(const float * src, ZwaanBlockQ8_K * dst, int64_t k, int64_t n_rows);
void matmul_zwaan_q4k_scalar(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y,
                             int64_t k, int64_t m, int64_t n_tokens, int64_t tb, int64_t te);
void matmul_zwaan_q4k_avx2(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y,
                           int64_t k, int64_t m, int64_t n_tokens, int64_t tb, int64_t te);
void matmul_zwaan_q4k_avx512(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y,
                             int64_t k, int64_t m, int64_t n_tokens, int64_t tb, int64_t te);
void matmul_zwaan_q4k_avx512_vnni(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y,
                                  int64_t k, int64_t m, int64_t n_tokens, int64_t tb, int64_t te);

// Owned repacked Q4_K weight tensor (1D/2D dense or 3D MoE experts).
struct OwnedQ4KTensor {
    int64_t                       k         = 0;
    int64_t                       m         = 0;
    int64_t                       n_experts = 0;
    std::vector<ZwaanBlockQ4_Kx8, q40::AlignedAllocator<ZwaanBlockQ4_Kx8, 64>> tiles;

    bool pack_from_raw(const void * raw_q4_k, int64_t k_dim, int64_t m_dim, int64_t experts = 1);
    size_t nbytes() const { return tiles.size() * sizeof(ZwaanBlockQ4_Kx8); }
    const ZwaanBlockQ4_Kx8 * expert_tiles(int64_t eid) const {
        return tiles.data() + eid * (m / kQ4KTileRows) * (k / kQ4KBlockSize);
    }
};

struct CustomQ4KMatMulCtx {
    const OwnedQ4KTensor * weight  = nullptr;
    Q4KSimdBackend         backend = Q4KSimdBackend::Scalar;
};

ggml_tensor * build_zwaan_q4k_custom_mul_mat(
    ggml_context *       ctx,
    ggml_tensor *        x_f32,
    CustomQ4KMatMulCtx * op_ctx);

ggml_tensor * build_zwaan_q4k_custom_mul_mat_id(
    ggml_context *       ctx,
    ggml_tensor *        x_f32,
    ggml_tensor *        ids_i32,
    CustomQ4KMatMulCtx * op_ctx,
    ggml_tensor *        scale_as = nullptr);

uint64_t z4k_mul_mat_calls();
uint64_t z4k_mul_mat_id_calls();
void reset_z4k_kernel_counters();

} // namespace zwaan::native::q4k
