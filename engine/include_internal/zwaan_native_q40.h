#pragma once
// Zwaan-Owned Native Q4_0 Repacked Tensor Layout & SIMD CPU Compute Path (D-04 / Z10B-40).
//
// Zero GGML patches, zero libllama, zero libgomp.
// Links strictly against UNMODIFIED libggml / libggml-base (executes across GGML's
// persistent thread pool via GGML_OP_CUSTOM `(ith, nth)` when invoked inside a graph).
//
// Layout advantage over retired interim upstream PR #33386:
//   - Same compact 144 B per 8x32 tile as 8 raw block_q4_0 blocks (1.000x payload).
//   - Packs UN-XORED unsigned [0..15] nibbles natively -> zero XOR 0x08 in hot loop
//     (and provides explicit `^0x08` conversion when ingesting GGML's pre-XORed Q4_0x8).
//   - 4-byte row-interleaved layout matches 256-bit/512-bit lanes 1:1 -> zero shuffles,
//     zero blends, zero scale-rearrange masks, and zero final permutes in inner loops.
//   - Activation quantizer precomputes `asum8 = 8 * sum(q8_qs)` once -> zero separate
//     asum pass and zero stack/heap temporary buffers inside GEMV/GEMM.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace zwaan::native::q40 {

inline constexpr int kQ40BlockSize   = 32;
inline constexpr int kQ40RawBytes    = 18;  // 2B fp16 d + 16B packed nibbles
inline constexpr int kQ40TileRows    = 8;
inline constexpr int kQ40TileBytes   = 144; // 8 * 2B fp16 d + 8 * 16B = 1.000x raw size

struct alignas(2) RawBlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(RawBlockQ4_0) == kQ40RawBytes, "RawBlockQ4_0 must be 18 bytes");

// Zwaan-owned 8-row interleaved Q4_0 tile with unsigned [0..15] nibbles (no pre-XOR).
// Layout: qs[g * 32 + r * 4 + j] = raw_row[r].qs[g * 4 + j] for g in 0..3, r in 0..7, j in 0..3.
struct alignas(16) ZwaanBlockQ4_0x8 {
    uint16_t d[8];
    uint8_t  qs[128];
};
static_assert(sizeof(ZwaanBlockQ4_0x8) == kQ40TileBytes, "ZwaanBlockQ4_0x8 must be 144 bytes");

// Activation block storing precomputed `asum8 = 8 * sum(qs)` for single-sub correction.
struct alignas(16) ZwaanBlockQ8_0 {
    float   d;
    int32_t asum8;
    int8_t  qs[32];
};

enum class Q40SimdBackend : uint8_t {
    Scalar     = 0,
    Avx2       = 1,
    Avx512     = 2,
    Avx512Vnni = 3,
};

const char * q40_simd_backend_name(Q40SimdBackend b);

// Runtime-dispatched backend selection using execution-verified CPU ISA probe.
Q40SimdBackend select_q40_simd_backend();

// Pack/unpack helpers (strictly lossless, read-only source pointers).
// Requires k % 32 == 0 and m % 8 == 0.
void pack_q4_0_to_zwaan_8x8(
    const void *       src_raw_q4_0,
    ZwaanBlockQ4_0x8 * dst_tiles,
    int64_t            k,
    int64_t            m);

// Converts a single GGML pre-XORed block_q4_0x8 (repack.cpp:3128-3150, 8B interleave, ^0x88)
// into Zwaan's un-XORed 4B-interleaved unsigned tile (explicit ^0x08 nibble inversion).
void convert_ggml_xored_q4_0x8_to_zwaan(
    const uint8_t *    src_ggml_144b,
    ZwaanBlockQ4_0x8 * dst_tile);

// Lossless inverse back to raw row-major GGML block_q4_0 layout for parity tests.
void unpack_zwaan_8x8_to_q4_0(
    const ZwaanBlockQ4_0x8 * src_tiles,
    void *                   dst_raw_q4_0,
    int64_t                  k,
    int64_t                  m);

// Quantize FP32 row [n_rows, k] -> ZwaanBlockQ8_0 [n_rows, k/32] with precomputed asum8.
void quantize_f32_to_zwaan_q8_0(
    const float *    src,
    ZwaanBlockQ8_0 * dst,
    int64_t          k,
    int64_t          n_rows);

void quantize_f32_to_zwaan_q8_0_isa(
    const float *    src,
    ZwaanBlockQ8_0 * dst,
    int64_t          k,
    int64_t          n_rows,
    Q40SimdBackend   backend);

// Full FP32 reference matrix-vector/matrix-matrix multiply (oracle for parity tests).
void matmul_q4_0_ref_f32(
    const void *  src_raw_q4_0,
    const float * x_f32,
    float *       y_f32,
    int64_t       k,
    int64_t       m,
    int64_t       n_tokens);

// Compute y[n_tokens, m] = W[m, k] * x[n_tokens, k]^T using ZwaanBlockQ4_0x8 tiles.
// Thread-range `[row_tile_begin, row_tile_end)` over `m / 8` enables lock-free parallel
// execution across GGML's persistent thread pool `(ith, nth)`.
void matmul_zwaan_q4_0x8_q8_0_slice(
    const ZwaanBlockQ4_0x8 * w_tiles,
    const ZwaanBlockQ8_0 *   x_q8,
    float *                  y_f32,
    int64_t                  k,
    int64_t                  m,
    int64_t                  n_tokens,
    int64_t                  row_tile_begin,
    int64_t                  row_tile_end,
    Q40SimdBackend           backend);

// Internal per-ISA implementations (defined in zwaan_native_q40_simd.cpp).
void quantize_zwaan_q8_0_scalar(
    const float * src, ZwaanBlockQ8_0 * dst, int64_t k, int64_t n_rows);
void quantize_zwaan_q8_0_avx2(
    const float * src, ZwaanBlockQ8_0 * dst, int64_t k, int64_t n_rows);
void quantize_zwaan_q8_0_avx512(
    const float * src, ZwaanBlockQ8_0 * dst, int64_t k, int64_t n_rows);
void matmul_zwaan_q40_scalar(
    const ZwaanBlockQ4_0x8 * w_tiles, const ZwaanBlockQ8_0 * x_q8, float * y_f32,
    int64_t k, int64_t m, int64_t n_tokens, int64_t tile_beg, int64_t tile_end);
void matmul_zwaan_q40_avx2(
    const ZwaanBlockQ4_0x8 * w_tiles, const ZwaanBlockQ8_0 * x_q8, float * y_f32,
    int64_t k, int64_t m, int64_t n_tokens, int64_t tile_beg, int64_t tile_end);
void matmul_zwaan_q40_avx512(
    const ZwaanBlockQ4_0x8 * w_tiles, const ZwaanBlockQ8_0 * x_q8, float * y_f32,
    int64_t k, int64_t m, int64_t n_tokens, int64_t tile_beg, int64_t tile_end);
void matmul_zwaan_q40_avx512_vnni(
    const ZwaanBlockQ4_0x8 * w_tiles, const ZwaanBlockQ8_0 * x_q8, float * y_f32,
    int64_t k, int64_t m, int64_t n_tokens, int64_t tile_beg, int64_t tile_end);

// Standard C++17 64-byte aligned allocator so tile bases satisfy GGML TENSOR_ALIGNMENT (32B)
// and AVX-512 cache-line alignment while keeping sizeof(ZwaanBlockQ4_0x8) == 144 (1.000x payload).
template <typename T, size_t Align = 64>
struct AlignedAllocator {
    using value_type = T;
    template <typename U> struct rebind { using other = AlignedAllocator<U, Align>; };
    AlignedAllocator() noexcept = default;
    template <typename U> AlignedAllocator(const AlignedAllocator<U, Align> &) noexcept {}
    T * allocate(size_t n) {
        if (n == 0) { return nullptr; }
        return static_cast<T *>(::operator new(n * sizeof(T), std::align_val_t{Align}));
    }
    void deallocate(T * p, size_t) noexcept {
        ::operator delete(p, std::align_val_t{Align});
    }
    template <typename U> bool operator==(const AlignedAllocator<U, Align> &) const noexcept { return true; }
    template <typename U> bool operator!=(const AlignedAllocator<U, Align> &) const noexcept { return false; }
};

// Owned aligned weight tensor for a 2D [m, k] or 3D [n_experts, m, k] Q4_0 weight matrix.
struct OwnedQ40Tensor {
    int64_t                                          k          = 0;
    int64_t                                          m          = 0;
    int64_t                                          n_experts  = 1;
    std::vector<ZwaanBlockQ4_0x8, AlignedAllocator<ZwaanBlockQ4_0x8, 64>> tiles;

    bool pack_from_raw(const void * raw_q4_0, int64_t k_dim, int64_t m_dim, int64_t experts = 1);
    size_t nbytes() const { return tiles.size() * sizeof(ZwaanBlockQ4_0x8); }
    const ZwaanBlockQ4_0x8 * expert_tiles(int64_t eid) const {
        return tiles.data() + eid * (m / kQ40TileRows) * (k / kQ40BlockSize);
    }
};

// Userdata payload for unmodified GGML `GGML_OP_CUSTOM` execution bridge.
struct CustomQ40MatMulCtx {
    const OwnedQ40Tensor * weight  = nullptr;
    Q40SimdBackend         backend = Q40SimdBackend::Scalar;
    // Caller-owned pre-allocated activation quant scratch (sized >= n_tokens * k/32; zero heap alloc in eval!).
    ZwaanBlockQ8_0 *       x_q8_scratch = nullptr;
    size_t                 x_q8_cap     = 0;
};

// Builds a `GGML_OP_CUSTOM` node computing dst = weight * x^T on unmodified GGML CPU backend
// using GGML's persistent thread pool `(ith, nth)` with zero GGML patches and zero libgomp!
struct ggml_tensor * build_zwaan_q40_custom_mul_mat(
    struct ggml_context * ctx,
    struct ggml_tensor *  x_f32,
    CustomQ40MatMulCtx *  op_ctx);

// Builds a `GGML_OP_CUSTOM` node for routed MoE Q4_0 `mul_mat_id` on unmodified GGML CPU backend.
// x_f32: [k, n_tokens] (or [k, n_used, n_tokens] broadcast); ids_i32: [n_used, n_tokens].
// Optional scale_as: F32/F16 [1], [n_experts], or [m, n_experts] per-expert output scale.
// Output: [m, n_used, n_tokens].
struct ggml_tensor * build_zwaan_q40_custom_mul_mat_id(
    struct ggml_context * ctx,
    struct ggml_tensor *  x_f32,
    struct ggml_tensor *  ids_i32,
    CustomQ40MatMulCtx *  op_ctx,
    struct ggml_tensor *  scale_as = nullptr);

// Direct portable FP16->FP32 helper (matching IEEE 754 binary16 exactly).
float fp16_bits_to_f32(uint16_t h);

} // namespace zwaan::native::q40
