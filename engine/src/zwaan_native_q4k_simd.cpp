// Zwaan-Owned Native Q4_K_8x8 SIMD Kernels (D-04 / Z10-Final).
// Compiled WITHOUT global -mavx2/-mavx512f flags: per-function GCC/Clang target
// attributes allow runtime ISA dispatch via probe_cpu_isa_verified() in any portable binary.
// Zero GGML patches, zero XOR, zero heap allocations inside hot loops.

#include "zwaan_native_q4k.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ZWAAN_Q4K_X86_TARGETS 1
#else
#define ZWAAN_Q4K_X86_TARGETS 0
#endif

namespace zwaan::native::q4k {

void quantize_zwaan_q8_k_scalar(
        const float *    src,
        ZwaanBlockQ8_K * dst,
        int64_t          k,
        int64_t          n_rows) {
    if (!src || !dst || k <= 0 || n_rows <= 0 || (k % kQ4KBlockSize) != 0) { return; }
    const int64_t nb = k / kQ4KBlockSize;
    for (int64_t row = 0; row < n_rows; ++row) {
        const float * rp = src + row * k;
        ZwaanBlockQ8_K * dp = dst + row * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const float * x = rp + b * kQ4KBlockSize;
            float amax = 0.0f;
            for (int i = 0; i < kQ4KBlockSize; ++i) {
                amax = std::max(amax, std::fabs(x[i]));
            }
            const float d  = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            dp[b].d = d;
            for (int s = 0; s < kQ4KSubBlocks; ++s) {
                int32_t sum = 0;
                const int base = s * 32;
                for (int i = 0; i < 32; ++i) {
                    const int32_t q = std::clamp<int32_t>(
                        static_cast<int32_t>(std::lrintf(x[base + i] * id)), -127, 127);
                    dp[b].qs[base + i] = static_cast<int8_t>(q);
                    sum += q;
                }
                dp[b].bsums[s] = sum;
            }
        }
    }
}

void matmul_zwaan_q4k_scalar(
        const ZwaanBlockQ4_Kx8 * w_tiles,
        const ZwaanBlockQ8_K *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  tile_beg,
        int64_t                  tile_end) {
    const int64_t nb = k / kQ4KBlockSize;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const ZwaanBlockQ8_K * ap = x_q8 + t * nb;
        float * yp = y_f32 + t * m;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_Kx8 * bp = w_tiles + tm * nb;
            float acc[8]{};
            for (int64_t b = 0; b < nb; ++b) {
                const float ad = ap[b].d;
                float dw[8], mw[8];
                for (int r = 0; r < 8; ++r) {
                    dw[r] = q40::fp16_bits_to_f32(bp[b].d[r]) * ad;
                    mw[r] = q40::fp16_bits_to_f32(bp[b].dmin[r]) * ad;
                }
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq = bp[b].qs + pair * 256;
                    const int8_t * a0 = ap[b].qs + pair * 64;
                    const int8_t * a1 = a0 + 32;
                    const int32_t bs0 = ap[b].bsums[pair * 2 + 0];
                    const int32_t bs1 = ap[b].bsums[pair * 2 + 1];
                    for (int r = 0; r < 8; ++r) {
                        int32_t d0 = 0, d1 = 0;
                        for (int g = 0; g < 8; ++g) {
                            const uint8_t * w4 = pq + g * 32 + r * 4;
                            for (int j = 0; j < 4; ++j) {
                                d0 += static_cast<int32_t>(w4[j] & 0x0Fu) * static_cast<int32_t>(a0[g * 4 + j]);
                                d1 += static_cast<int32_t>(w4[j] >> 4)    * static_cast<int32_t>(a1[g * 4 + j]);
                            }
                        }
                        const int32_t sc0 = bp[b].sc[pair * 2 + 0][r];
                        const int32_t mn0 = bp[b].mn[pair * 2 + 0][r];
                        const int32_t sc1 = bp[b].sc[pair * 2 + 1][r];
                        const int32_t mn1 = bp[b].mn[pair * 2 + 1][r];
                        acc[r] += dw[r] * static_cast<float>(sc0 * d0 + sc1 * d1)
                                - mw[r] * static_cast<float>(mn0 * bs0 + mn1 * bs1);
                    }
                }
            }
            for (int r = 0; r < 8; ++r) {
                yp[tm * 8 + r] = acc[r];
            }
        }
    }
}

#if ZWAAN_Q4K_X86_TARGETS

__attribute__((target("avx2,fma")))
void quantize_zwaan_q8_k_avx2(
        const float *    src,
        ZwaanBlockQ8_K * dst,
        int64_t          k,
        int64_t          n_rows) {
    if (!src || !dst || k <= 0 || n_rows <= 0 || (k % kQ4KBlockSize) != 0) { return; }
    const int64_t nb = k / kQ4KBlockSize;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i v_lo = _mm256_set1_epi32(-127);
    const __m256i v_hi = _mm256_set1_epi32(127);
    for (int64_t row = 0; row < n_rows; ++row) {
        const float * rp = src + row * k;
        ZwaanBlockQ8_K * dp = dst + row * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const float * x = rp + b * kQ4KBlockSize;
            __m256 mv = _mm256_setzero_ps();
            for (int i = 0; i < kQ4KBlockSize; i += 8) {
                mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(x + i), abs_mask));
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const float d  = _mm_cvtss_f32(m128) / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const __m256 vid = _mm256_set1_ps(id);
            dp[b].d = d;
            for (int s = 0; s < kQ4KSubBlocks; ++s) {
                const float * xs = x + s * 32;
                const __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 0),  vid)), v_lo), v_hi);
                const __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 8),  vid)), v_lo), v_hi);
                const __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 16), vid)), v_lo), v_hi);
                const __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 24), vid)), v_lo), v_hi);
                const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
                const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
                const __m256i p8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dp[b].qs + s * 32), p8);
                const __m256i s8 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(0, 0, 0, 1)));
                dp[b].bsums[s] = _mm_cvtsi128_si32(s4);
            }
        }
    }
}

__attribute__((target("avx512f")))
void quantize_zwaan_q8_k_avx512(
        const float *    src,
        ZwaanBlockQ8_K * dst,
        int64_t          k,
        int64_t          n_rows) {
    if (!src || !dst || k <= 0 || n_rows <= 0 || (k % kQ4KBlockSize) != 0) { return; }
    const int64_t nb = k / kQ4KBlockSize;
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    for (int64_t row = 0; row < n_rows; ++row) {
        const float * rp = src + row * k;
        ZwaanBlockQ8_K * dp = dst + row * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const float * x = rp + b * kQ4KBlockSize;
            __m512 mv = _mm512_setzero_ps();
            for (int i = 0; i < kQ4KBlockSize; i += 16) {
                const __m512 v = _mm512_loadu_ps(x + i);
                mv = _mm512_max_ps(mv, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask)));
            }
            const float d  = _mm512_reduce_max_ps(mv) / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const __m512 vid = _mm512_set1_ps(id);
            dp[b].d = d;
            for (int s = 0; s < kQ4KSubBlocks; ++s) {
                const float * xs = x + s * 32;
                const __m512i q0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xs + 0),  vid)), v_lo), v_hi);
                const __m512i q1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xs + 16), vid)), v_lo), v_hi);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dp[b].qs + s * 32 + 0),  _mm512_cvtsepi32_epi8(q0));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dp[b].qs + s * 32 + 16), _mm512_cvtsepi32_epi8(q1));
                dp[b].bsums[s] = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
            }
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline __m256 load_f16x8_avx2(const uint16_t * p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}

__attribute__((target("avx2,fma,f16c")))
static inline __m256i load_u8x8_to_i32x8(const uint8_t * p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)));
}

__attribute__((target("avx512f")))
static inline __m512i load_u8x16_pair_to_i32x16(const uint8_t * p0, const uint8_t * p1) {
    int64_t lo = 0, hi = 0;
    std::memcpy(&lo, p0, 8);
    std::memcpy(&hi, p1, 8);
    return _mm512_cvtepu8_epi32(_mm_set_epi64x(hi, lo));
}

#define ZWAAN_Q4K_LOAD_PAIR_256(P0_, P1_)                                                        \
    _mm512_inserti64x4(                                                                          \
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(P0_))),      \
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(P1_)), 1)

__attribute__((target("avx2,fma,f16c")))
void matmul_zwaan_q4k_avx2(
        const ZwaanBlockQ4_Kx8 * w_tiles,
        const ZwaanBlockQ8_K *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  tile_beg,
        int64_t                  tile_end) {
    const int64_t nb   = k / kQ4KBlockSize;
    const __m256i m4   = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    // Prefill path: unroll 4 tokens per weight tile load to amortize dequant/scale loads.
    int64_t t = 0;
    for (; t + 3 < n_tokens; t += 4) {
        const ZwaanBlockQ8_K * a0 = x_q8 + (t + 0) * nb;
        const ZwaanBlockQ8_K * a1 = x_q8 + (t + 1) * nb;
        const ZwaanBlockQ8_K * a2 = x_q8 + (t + 2) * nb;
        const ZwaanBlockQ8_K * a3 = x_q8 + (t + 3) * nb;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_Kx8 * bp = w_tiles + tm * nb;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp + b + 1), _MM_HINT_T0);
                }
                const __m256 wd = load_f16x8_avx2(bp[b].d);
                const __m256 wm = load_f16x8_avx2(bp[b].dmin);
                const __m256 vdw0 = _mm256_mul_ps(wd, _mm256_set1_ps(a0[b].d));
                const __m256 vmw0 = _mm256_mul_ps(wm, _mm256_set1_ps(a0[b].d));
                const __m256 vdw1 = _mm256_mul_ps(wd, _mm256_set1_ps(a1[b].d));
                const __m256 vmw1 = _mm256_mul_ps(wm, _mm256_set1_ps(a1[b].d));
                const __m256 vdw2 = _mm256_mul_ps(wd, _mm256_set1_ps(a2[b].d));
                const __m256 vmw2 = _mm256_mul_ps(wm, _mm256_set1_ps(a2[b].d));
                const __m256 vdw3 = _mm256_mul_ps(wd, _mm256_set1_ps(a3[b].d));
                const __m256 vmw3 = _mm256_mul_ps(wm, _mm256_set1_ps(a3[b].d));
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq = bp[b].qs + pair * 256;
                    const __m256i vsc0 = load_u8x8_to_i32x8(bp[b].sc[pair * 2 + 0]);
                    const __m256i vsc1 = load_u8x8_to_i32x8(bp[b].sc[pair * 2 + 1]);
                    const __m256i vmn0 = load_u8x8_to_i32x8(bp[b].mn[pair * 2 + 0]);
                    const __m256i vmn1 = load_u8x8_to_i32x8(bp[b].mn[pair * 2 + 1]);
                    // Max |int16 lane| = 8 * 2 * 15 * 127 = 30480 < 32767 -> exact signed int16 sum.
                    __m256i s0_0 = _mm256_setzero_si256(), s1_0 = _mm256_setzero_si256();
                    __m256i s0_1 = _mm256_setzero_si256(), s1_1 = _mm256_setzero_si256();
                    __m256i s0_2 = _mm256_setzero_si256(), s1_2 = _mm256_setzero_si256();
                    __m256i s0_3 = _mm256_setzero_si256(), s1_3 = _mm256_setzero_si256();
                    int32_t x00[8], x01[8], x10[8], x11[8], x20[8], x21[8], x30[8], x31[8];
                    std::memcpy(x00, a0[b].qs + pair * 64, 32); std::memcpy(x01, a0[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x10, a1[b].qs + pair * 64, 32); std::memcpy(x11, a1[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x20, a2[b].qs + pair * 64, 32); std::memcpy(x21, a2[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x30, a3[b].qs + pair * 64, 32); std::memcpy(x31, a3[b].qs + pair * 64 + 32, 32);
                    for (int g = 0; g < 8; ++g) {
                        const __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pq + g * 32));
                        const __m256i wl = _mm256_and_si256(wb, m4);
                        const __m256i wh = _mm256_and_si256(_mm256_srli_epi16(wb, 4), m4);
                        s0_0 = _mm256_add_epi16(s0_0, _mm256_maddubs_epi16(wl, _mm256_set1_epi32(x00[g])));
                        s1_0 = _mm256_add_epi16(s1_0, _mm256_maddubs_epi16(wh, _mm256_set1_epi32(x01[g])));
                        s0_1 = _mm256_add_epi16(s0_1, _mm256_maddubs_epi16(wl, _mm256_set1_epi32(x10[g])));
                        s1_1 = _mm256_add_epi16(s1_1, _mm256_maddubs_epi16(wh, _mm256_set1_epi32(x11[g])));
                        s0_2 = _mm256_add_epi16(s0_2, _mm256_maddubs_epi16(wl, _mm256_set1_epi32(x20[g])));
                        s1_2 = _mm256_add_epi16(s1_2, _mm256_maddubs_epi16(wh, _mm256_set1_epi32(x21[g])));
                        s0_3 = _mm256_add_epi16(s0_3, _mm256_maddubs_epi16(wl, _mm256_set1_epi32(x30[g])));
                        s1_3 = _mm256_add_epi16(s1_3, _mm256_maddubs_epi16(wh, _mm256_set1_epi32(x31[g])));
                    }
#define ZWAAN_Q4K_AVX2_FINISH(S0_, S1_, AB_, VDW_, VMW_, ACC_)                                   \
                    do {                                                                         \
                        const __m256i d0 = _mm256_madd_epi16((S0_), ones);                       \
                        const __m256i d1 = _mm256_madd_epi16((S1_), ones);                       \
                        const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(vsc0, d0),       \
                                                             _mm256_mullo_epi32(vsc1, d1));      \
                        const __m256i neg = _mm256_add_epi32(                                    \
                            _mm256_mullo_epi32(vmn0, _mm256_set1_epi32((AB_).bsums[pair * 2])),  \
                            _mm256_mullo_epi32(vmn1, _mm256_set1_epi32((AB_).bsums[pair * 2 + 1]))); \
                        (ACC_) = _mm256_fmadd_ps((VDW_), _mm256_cvtepi32_ps(pos), (ACC_));       \
                        (ACC_) = _mm256_fnmadd_ps((VMW_), _mm256_cvtepi32_ps(neg), (ACC_));      \
                    } while (0)
                    ZWAAN_Q4K_AVX2_FINISH(s0_0, s1_0, a0[b], vdw0, vmw0, acc0);
                    ZWAAN_Q4K_AVX2_FINISH(s0_1, s1_1, a1[b], vdw1, vmw1, acc1);
                    ZWAAN_Q4K_AVX2_FINISH(s0_2, s1_2, a2[b], vdw2, vmw2, acc2);
                    ZWAAN_Q4K_AVX2_FINISH(s0_3, s1_3, a3[b], vdw3, vmw3, acc3);
#undef ZWAAN_Q4K_AVX2_FINISH
                }
            }
            _mm256_storeu_ps(y_f32 + (t + 0) * m + tm * 8, acc0);
            _mm256_storeu_ps(y_f32 + (t + 1) * m + tm * 8, acc1);
            _mm256_storeu_ps(y_f32 + (t + 2) * m + tm * 8, acc2);
            _mm256_storeu_ps(y_f32 + (t + 3) * m + tm * 8, acc3);
        }
    }

    // Single-token GEMV tail (decode hot path).
    for (; t < n_tokens; ++t) {
        const ZwaanBlockQ8_K * ap = x_q8 + t * nb;
        float * yp = y_f32 + t * m;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_Kx8 * bp = w_tiles + tm * nb;
            __m256 acc = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp + b + 1), _MM_HINT_T0);
                }
                const __m256 vad = _mm256_set1_ps(ap[b].d);
                const __m256 vdw = _mm256_mul_ps(load_f16x8_avx2(bp[b].d), vad);
                const __m256 vmw = _mm256_mul_ps(load_f16x8_avx2(bp[b].dmin), vad);
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq = bp[b].qs + pair * 256;
                    int32_t x0[8], x1[8];
                    std::memcpy(x0, ap[b].qs + pair * 64, 32);
                    std::memcpy(x1, ap[b].qs + pair * 64 + 32, 32);
                    __m256i s0 = _mm256_setzero_si256();
                    __m256i s1 = _mm256_setzero_si256();
                    for (int g = 0; g < 8; ++g) {
                        const __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pq + g * 32));
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_and_si256(wb, m4), _mm256_set1_epi32(x0[g])));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb, 4), m4), _mm256_set1_epi32(x1[g])));
                    }
                    const __m256i dot0 = _mm256_madd_epi16(s0, ones);
                    const __m256i dot1 = _mm256_madd_epi16(s1, ones);
                    const __m256i pos  = _mm256_add_epi32(
                        _mm256_mullo_epi32(load_u8x8_to_i32x8(bp[b].sc[pair * 2 + 0]), dot0),
                        _mm256_mullo_epi32(load_u8x8_to_i32x8(bp[b].sc[pair * 2 + 1]), dot1));
                    const __m256i neg  = _mm256_add_epi32(
                        _mm256_mullo_epi32(load_u8x8_to_i32x8(bp[b].mn[pair * 2 + 0]), _mm256_set1_epi32(ap[b].bsums[pair * 2 + 0])),
                        _mm256_mullo_epi32(load_u8x8_to_i32x8(bp[b].mn[pair * 2 + 1]), _mm256_set1_epi32(ap[b].bsums[pair * 2 + 1])));
                    acc = _mm256_fmadd_ps(vdw, _mm256_cvtepi32_ps(pos), acc);
                    acc = _mm256_fnmadd_ps(vmw, _mm256_cvtepi32_ps(neg), acc);
                }
            }
            _mm256_storeu_ps(yp + tm * 8, acc);
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void matmul_zwaan_q4k_avx512(
        const ZwaanBlockQ4_Kx8 * w_tiles,
        const ZwaanBlockQ8_K *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  tile_beg,
        int64_t                  tile_end) {
    // True 512-bit 2-tile (16 rows at once) with lifted madd_epi16, prefetch, and t+=4 unroll.
    const int64_t nb   = k / kQ4KBlockSize;
    const __m512i m4   = _mm512_set1_epi8(0x0F);
    const __m512i ones = _mm512_set1_epi16(1);

    int64_t tm = tile_beg;
    for (; tm + 1 < tile_end; tm += 2) {
        const ZwaanBlockQ4_Kx8 * bp0 = w_tiles + (tm + 0) * nb;
        const ZwaanBlockQ4_Kx8 * bp1 = w_tiles + (tm + 1) * nb;
        int64_t t = 0;
        for (; t + 3 < n_tokens; t += 4) {
            const ZwaanBlockQ8_K * a0 = x_q8 + (t + 0) * nb;
            const ZwaanBlockQ8_K * a1 = x_q8 + (t + 1) * nb;
            const ZwaanBlockQ8_K * a2 = x_q8 + (t + 2) * nb;
            const ZwaanBlockQ8_K * a3 = x_q8 + (t + 3) * nb;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 1), _MM_HINT_T0);
                }
                const __m512 wd = _mm512_cvtph_ps(_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d))));
                const __m512 wm = _mm512_cvtph_ps(_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].dmin)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].dmin))));
                const __m512 vdw0 = _mm512_mul_ps(wd, _mm512_set1_ps(a0[b].d));
                const __m512 vmw0 = _mm512_mul_ps(wm, _mm512_set1_ps(a0[b].d));
                const __m512 vdw1 = _mm512_mul_ps(wd, _mm512_set1_ps(a1[b].d));
                const __m512 vmw1 = _mm512_mul_ps(wm, _mm512_set1_ps(a1[b].d));
                const __m512 vdw2 = _mm512_mul_ps(wd, _mm512_set1_ps(a2[b].d));
                const __m512 vmw2 = _mm512_mul_ps(wm, _mm512_set1_ps(a2[b].d));
                const __m512 vdw3 = _mm512_mul_ps(wd, _mm512_set1_ps(a3[b].d));
                const __m512 vmw3 = _mm512_mul_ps(wm, _mm512_set1_ps(a3[b].d));
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq0 = bp0[b].qs + pair * 256;
                    const uint8_t * pq1 = bp1[b].qs + pair * 256;
                    const __m512i vsc0 = load_u8x16_pair_to_i32x16(bp0[b].sc[pair * 2 + 0], bp1[b].sc[pair * 2 + 0]);
                    const __m512i vsc1 = load_u8x16_pair_to_i32x16(bp0[b].sc[pair * 2 + 1], bp1[b].sc[pair * 2 + 1]);
                    const __m512i vmn0 = load_u8x16_pair_to_i32x16(bp0[b].mn[pair * 2 + 0], bp1[b].mn[pair * 2 + 0]);
                    const __m512i vmn1 = load_u8x16_pair_to_i32x16(bp0[b].mn[pair * 2 + 1], bp1[b].mn[pair * 2 + 1]);
                    __m512i s0_0 = _mm512_setzero_si512(), s1_0 = _mm512_setzero_si512();
                    __m512i s0_1 = _mm512_setzero_si512(), s1_1 = _mm512_setzero_si512();
                    __m512i s0_2 = _mm512_setzero_si512(), s1_2 = _mm512_setzero_si512();
                    __m512i s0_3 = _mm512_setzero_si512(), s1_3 = _mm512_setzero_si512();
                    int32_t x00[8], x01[8], x10[8], x11[8], x20[8], x21[8], x30[8], x31[8];
                    std::memcpy(x00, a0[b].qs + pair * 64, 32); std::memcpy(x01, a0[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x10, a1[b].qs + pair * 64, 32); std::memcpy(x11, a1[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x20, a2[b].qs + pair * 64, 32); std::memcpy(x21, a2[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x30, a3[b].qs + pair * 64, 32); std::memcpy(x31, a3[b].qs + pair * 64 + 32, 32);
                    for (int g = 0; g < 8; ++g) {
                        const __m512i wb = ZWAAN_Q4K_LOAD_PAIR_256(pq0 + g * 32, pq1 + g * 32);
                        const __m512i wl = _mm512_and_si512(wb, m4);
                        const __m512i wh = _mm512_and_si512(_mm512_srli_epi16(wb, 4), m4);
                        s0_0 = _mm512_add_epi16(s0_0, _mm512_maddubs_epi16(wl, _mm512_set1_epi32(x00[g])));
                        s1_0 = _mm512_add_epi16(s1_0, _mm512_maddubs_epi16(wh, _mm512_set1_epi32(x01[g])));
                        s0_1 = _mm512_add_epi16(s0_1, _mm512_maddubs_epi16(wl, _mm512_set1_epi32(x10[g])));
                        s1_1 = _mm512_add_epi16(s1_1, _mm512_maddubs_epi16(wh, _mm512_set1_epi32(x11[g])));
                        s0_2 = _mm512_add_epi16(s0_2, _mm512_maddubs_epi16(wl, _mm512_set1_epi32(x20[g])));
                        s1_2 = _mm512_add_epi16(s1_2, _mm512_maddubs_epi16(wh, _mm512_set1_epi32(x21[g])));
                        s0_3 = _mm512_add_epi16(s0_3, _mm512_maddubs_epi16(wl, _mm512_set1_epi32(x30[g])));
                        s1_3 = _mm512_add_epi16(s1_3, _mm512_maddubs_epi16(wh, _mm512_set1_epi32(x31[g])));
                    }
#define ZWAAN_Q4K_AVX512_FINISH(S0_, S1_, AB_, VDW_, VMW_, ACC_)                                 \
                    do {                                                                         \
                        const __m512i d0 = _mm512_madd_epi16((S0_), ones);                       \
                        const __m512i d1 = _mm512_madd_epi16((S1_), ones);                       \
                        const __m512i pos = _mm512_add_epi32(_mm512_mullo_epi32(vsc0, d0),       \
                                                             _mm512_mullo_epi32(vsc1, d1));      \
                        const __m512i neg = _mm512_add_epi32(                                    \
                            _mm512_mullo_epi32(vmn0, _mm512_set1_epi32((AB_).bsums[pair * 2])),  \
                            _mm512_mullo_epi32(vmn1, _mm512_set1_epi32((AB_).bsums[pair * 2 + 1]))); \
                        (ACC_) = _mm512_fmadd_ps((VDW_), _mm512_cvtepi32_ps(pos), (ACC_));       \
                        (ACC_) = _mm512_fnmadd_ps((VMW_), _mm512_cvtepi32_ps(neg), (ACC_));      \
                    } while (0)
                    ZWAAN_Q4K_AVX512_FINISH(s0_0, s1_0, a0[b], vdw0, vmw0, acc0);
                    ZWAAN_Q4K_AVX512_FINISH(s0_1, s1_1, a1[b], vdw1, vmw1, acc1);
                    ZWAAN_Q4K_AVX512_FINISH(s0_2, s1_2, a2[b], vdw2, vmw2, acc2);
                    ZWAAN_Q4K_AVX512_FINISH(s0_3, s1_3, a3[b], vdw3, vmw3, acc3);
#undef ZWAAN_Q4K_AVX512_FINISH
                }
            }
            _mm512_storeu_ps(y_f32 + (t + 0) * m + tm * 8, acc0);
            _mm512_storeu_ps(y_f32 + (t + 1) * m + tm * 8, acc1);
            _mm512_storeu_ps(y_f32 + (t + 2) * m + tm * 8, acc2);
            _mm512_storeu_ps(y_f32 + (t + 3) * m + tm * 8, acc3);
        }
        for (; t < n_tokens; ++t) {
            const ZwaanBlockQ8_K * ap = x_q8 + t * nb;
            __m512 acc = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 1), _MM_HINT_T0);
                }
                const __m512 vad = _mm512_set1_ps(ap[b].d);
                const __m512 vdw = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d)))), vad);
                const __m512 vmw = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].dmin)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].dmin)))), vad);
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq0 = bp0[b].qs + pair * 256;
                    const uint8_t * pq1 = bp1[b].qs + pair * 256;
                    int32_t x0[8], x1[8];
                    std::memcpy(x0, ap[b].qs + pair * 64, 32);
                    std::memcpy(x1, ap[b].qs + pair * 64 + 32, 32);
                    __m512i s0 = _mm512_setzero_si512();
                    __m512i s1 = _mm512_setzero_si512();
                    for (int g = 0; g < 8; ++g) {
                        const __m512i wb = ZWAAN_Q4K_LOAD_PAIR_256(pq0 + g * 32, pq1 + g * 32);
                        s0 = _mm512_add_epi16(s0, _mm512_maddubs_epi16(_mm512_and_si512(wb, m4), _mm512_set1_epi32(x0[g])));
                        s1 = _mm512_add_epi16(s1, _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(wb, 4), m4), _mm512_set1_epi32(x1[g])));
                    }
                    const __m512i dot0 = _mm512_madd_epi16(s0, ones);
                    const __m512i dot1 = _mm512_madd_epi16(s1, ones);
                    const __m512i pos  = _mm512_add_epi32(
                        _mm512_mullo_epi32(load_u8x16_pair_to_i32x16(bp0[b].sc[pair * 2 + 0], bp1[b].sc[pair * 2 + 0]), dot0),
                        _mm512_mullo_epi32(load_u8x16_pair_to_i32x16(bp0[b].sc[pair * 2 + 1], bp1[b].sc[pair * 2 + 1]), dot1));
                    const __m512i neg  = _mm512_add_epi32(
                        _mm512_mullo_epi32(load_u8x16_pair_to_i32x16(bp0[b].mn[pair * 2 + 0], bp1[b].mn[pair * 2 + 0]), _mm512_set1_epi32(ap[b].bsums[pair * 2 + 0])),
                        _mm512_mullo_epi32(load_u8x16_pair_to_i32x16(bp0[b].mn[pair * 2 + 1], bp1[b].mn[pair * 2 + 1]), _mm512_set1_epi32(ap[b].bsums[pair * 2 + 1])));
                    acc = _mm512_fmadd_ps(vdw, _mm512_cvtepi32_ps(pos), acc);
                    acc = _mm512_fnmadd_ps(vmw, _mm512_cvtepi32_ps(neg), acc);
                }
            }
            _mm512_storeu_ps(y_f32 + t * m + tm * 8, acc);
        }
    }
    if (tm < tile_end) {
        matmul_zwaan_q4k_avx2(w_tiles, x_q8, y_f32, k, m, n_tokens, tm, tile_end);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void matmul_zwaan_q4k_avx512_vnni(
        const ZwaanBlockQ4_Kx8 * w_tiles,
        const ZwaanBlockQ8_K *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  tile_beg,
        int64_t                  tile_end) {
    const int64_t nb = k / kQ4KBlockSize;
    const __m512i m4 = _mm512_set1_epi8(0x0F);

    int64_t tm = tile_beg;
    for (; tm + 1 < tile_end; tm += 2) {
        const ZwaanBlockQ4_Kx8 * bp0 = w_tiles + (tm + 0) * nb;
        const ZwaanBlockQ4_Kx8 * bp1 = w_tiles + (tm + 1) * nb;
        int64_t t = 0;
        for (; t + 3 < n_tokens; t += 4) {
            const ZwaanBlockQ8_K * a0 = x_q8 + (t + 0) * nb;
            const ZwaanBlockQ8_K * a1 = x_q8 + (t + 1) * nb;
            const ZwaanBlockQ8_K * a2 = x_q8 + (t + 2) * nb;
            const ZwaanBlockQ8_K * a3 = x_q8 + (t + 3) * nb;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 1), _MM_HINT_T0);
                }
                const __m512 wd = _mm512_cvtph_ps(_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d))));
                const __m512 wm = _mm512_cvtph_ps(_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].dmin)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].dmin))));
                const __m512 vdw0 = _mm512_mul_ps(wd, _mm512_set1_ps(a0[b].d));
                const __m512 vmw0 = _mm512_mul_ps(wm, _mm512_set1_ps(a0[b].d));
                const __m512 vdw1 = _mm512_mul_ps(wd, _mm512_set1_ps(a1[b].d));
                const __m512 vmw1 = _mm512_mul_ps(wm, _mm512_set1_ps(a1[b].d));
                const __m512 vdw2 = _mm512_mul_ps(wd, _mm512_set1_ps(a2[b].d));
                const __m512 vmw2 = _mm512_mul_ps(wm, _mm512_set1_ps(a2[b].d));
                const __m512 vdw3 = _mm512_mul_ps(wd, _mm512_set1_ps(a3[b].d));
                const __m512 vmw3 = _mm512_mul_ps(wm, _mm512_set1_ps(a3[b].d));
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq0 = bp0[b].qs + pair * 256;
                    const uint8_t * pq1 = bp1[b].qs + pair * 256;
                    const __m512i vsc0 = load_u8x16_pair_to_i32x16(bp0[b].sc[pair * 2 + 0], bp1[b].sc[pair * 2 + 0]);
                    const __m512i vsc1 = load_u8x16_pair_to_i32x16(bp0[b].sc[pair * 2 + 1], bp1[b].sc[pair * 2 + 1]);
                    const __m512i vmn0 = load_u8x16_pair_to_i32x16(bp0[b].mn[pair * 2 + 0], bp1[b].mn[pair * 2 + 0]);
                    const __m512i vmn1 = load_u8x16_pair_to_i32x16(bp0[b].mn[pair * 2 + 1], bp1[b].mn[pair * 2 + 1]);
                    __m512i d0_0 = _mm512_setzero_si512(), d1_0 = _mm512_setzero_si512();
                    __m512i d0_1 = _mm512_setzero_si512(), d1_1 = _mm512_setzero_si512();
                    __m512i d0_2 = _mm512_setzero_si512(), d1_2 = _mm512_setzero_si512();
                    __m512i d0_3 = _mm512_setzero_si512(), d1_3 = _mm512_setzero_si512();
                    int32_t x00[8], x01[8], x10[8], x11[8], x20[8], x21[8], x30[8], x31[8];
                    std::memcpy(x00, a0[b].qs + pair * 64, 32); std::memcpy(x01, a0[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x10, a1[b].qs + pair * 64, 32); std::memcpy(x11, a1[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x20, a2[b].qs + pair * 64, 32); std::memcpy(x21, a2[b].qs + pair * 64 + 32, 32);
                    std::memcpy(x30, a3[b].qs + pair * 64, 32); std::memcpy(x31, a3[b].qs + pair * 64 + 32, 32);
                    for (int g = 0; g < 8; ++g) {
                        const __m512i wb = ZWAAN_Q4K_LOAD_PAIR_256(pq0 + g * 32, pq1 + g * 32);
                        const __m512i wl = _mm512_and_si512(wb, m4);
                        const __m512i wh = _mm512_and_si512(_mm512_srli_epi16(wb, 4), m4);
                        d0_0 = _mm512_dpbusd_epi32(d0_0, wl, _mm512_set1_epi32(x00[g]));
                        d1_0 = _mm512_dpbusd_epi32(d1_0, wh, _mm512_set1_epi32(x01[g]));
                        d0_1 = _mm512_dpbusd_epi32(d0_1, wl, _mm512_set1_epi32(x10[g]));
                        d1_1 = _mm512_dpbusd_epi32(d1_1, wh, _mm512_set1_epi32(x11[g]));
                        d0_2 = _mm512_dpbusd_epi32(d0_2, wl, _mm512_set1_epi32(x20[g]));
                        d1_2 = _mm512_dpbusd_epi32(d1_2, wh, _mm512_set1_epi32(x21[g]));
                        d0_3 = _mm512_dpbusd_epi32(d0_3, wl, _mm512_set1_epi32(x30[g]));
                        d1_3 = _mm512_dpbusd_epi32(d1_3, wh, _mm512_set1_epi32(x31[g]));
                    }
#define ZWAAN_Q4K_VNNI_FINISH(D0_, D1_, AB_, VDW_, VMW_, ACC_)                                   \
                    do {                                                                         \
                        const __m512i pos = _mm512_add_epi32(_mm512_mullo_epi32(vsc0, (D0_)),    \
                                                             _mm512_mullo_epi32(vsc1, (D1_)));   \
                        const __m512i neg = _mm512_add_epi32(                                    \
                            _mm512_mullo_epi32(vmn0, _mm512_set1_epi32((AB_).bsums[pair * 2])),  \
                            _mm512_mullo_epi32(vmn1, _mm512_set1_epi32((AB_).bsums[pair * 2 + 1]))); \
                        (ACC_) = _mm512_fmadd_ps((VDW_), _mm512_cvtepi32_ps(pos), (ACC_));       \
                        (ACC_) = _mm512_fnmadd_ps((VMW_), _mm512_cvtepi32_ps(neg), (ACC_));      \
                    } while (0)
                    ZWAAN_Q4K_VNNI_FINISH(d0_0, d1_0, a0[b], vdw0, vmw0, acc0);
                    ZWAAN_Q4K_VNNI_FINISH(d0_1, d1_1, a1[b], vdw1, vmw1, acc1);
                    ZWAAN_Q4K_VNNI_FINISH(d0_2, d1_2, a2[b], vdw2, vmw2, acc2);
                    ZWAAN_Q4K_VNNI_FINISH(d0_3, d1_3, a3[b], vdw3, vmw3, acc3);
#undef ZWAAN_Q4K_VNNI_FINISH
                }
            }
            _mm512_storeu_ps(y_f32 + (t + 0) * m + tm * 8, acc0);
            _mm512_storeu_ps(y_f32 + (t + 1) * m + tm * 8, acc1);
            _mm512_storeu_ps(y_f32 + (t + 2) * m + tm * 8, acc2);
            _mm512_storeu_ps(y_f32 + (t + 3) * m + tm * 8, acc3);
        }
        for (; t < n_tokens; ++t) {
            const ZwaanBlockQ8_K * ap = x_q8 + t * nb;
            __m512 acc = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 1 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 1), _MM_HINT_T0);
                }
                const __m512 vad = _mm512_set1_ps(ap[b].d);
                const __m512 vdw = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d)))), vad);
                const __m512 vmw = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_set_m128i(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].dmin)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].dmin)))), vad);
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq0 = bp0[b].qs + pair * 256;
                    const uint8_t * pq1 = bp1[b].qs + pair * 256;
                    int32_t x0[8], x1[8];
                    std::memcpy(x0, ap[b].qs + pair * 64, 32);
                    std::memcpy(x1, ap[b].qs + pair * 64 + 32, 32);
                    __m512i dot0 = _mm512_setzero_si512();
                    __m512i dot1 = _mm512_setzero_si512();
                    for (int g = 0; g < 8; ++g) {
                        const __m512i wb = ZWAAN_Q4K_LOAD_PAIR_256(pq0 + g * 32, pq1 + g * 32);
                        dot0 = _mm512_dpbusd_epi32(dot0, _mm512_and_si512(wb, m4), _mm512_set1_epi32(x0[g]));
                        dot1 = _mm512_dpbusd_epi32(dot1, _mm512_and_si512(_mm512_srli_epi16(wb, 4), m4), _mm512_set1_epi32(x1[g]));
                    }
                    const __m512i pos = _mm512_add_epi32(
                        _mm512_mullo_epi32(load_u8x16_pair_to_i32x16(bp0[b].sc[pair * 2 + 0], bp1[b].sc[pair * 2 + 0]), dot0),
                        _mm512_mullo_epi32(load_u8x16_pair_to_i32x16(bp0[b].sc[pair * 2 + 1], bp1[b].sc[pair * 2 + 1]), dot1));
                    const __m512i neg = _mm512_add_epi32(
                        _mm512_mullo_epi32(load_u8x16_pair_to_i32x16(bp0[b].mn[pair * 2 + 0], bp1[b].mn[pair * 2 + 0]), _mm512_set1_epi32(ap[b].bsums[pair * 2 + 0])),
                        _mm512_mullo_epi32(load_u8x16_pair_to_i32x16(bp0[b].mn[pair * 2 + 1], bp1[b].mn[pair * 2 + 1]), _mm512_set1_epi32(ap[b].bsums[pair * 2 + 1])));
                    acc = _mm512_fmadd_ps(vdw, _mm512_cvtepi32_ps(pos), acc);
                    acc = _mm512_fnmadd_ps(vmw, _mm512_cvtepi32_ps(neg), acc);
                }
            }
            _mm512_storeu_ps(y_f32 + t * m + tm * 8, acc);
        }
    }
    if (tm < tile_end) {
        matmul_zwaan_q4k_avx2(w_tiles, x_q8, y_f32, k, m, n_tokens, tm, tile_end);
    }
}
#undef ZWAAN_Q4K_LOAD_PAIR_256

#else

void quantize_zwaan_q8_k_avx2(const float * s, ZwaanBlockQ8_K * d, int64_t k, int64_t n) { quantize_zwaan_q8_k_scalar(s, d, k, n); }
void quantize_zwaan_q8_k_avx512(const float * s, ZwaanBlockQ8_K * d, int64_t k, int64_t n) { quantize_zwaan_q8_k_scalar(s, d, k, n); }
void matmul_zwaan_q4k_avx2(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y, int64_t k, int64_t m, int64_t n, int64_t tb, int64_t te) { matmul_zwaan_q4k_scalar(w, x, y, k, m, n, tb, te); }
void matmul_zwaan_q4k_avx512(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y, int64_t k, int64_t m, int64_t n, int64_t tb, int64_t te) { matmul_zwaan_q4k_scalar(w, x, y, k, m, n, tb, te); }
void matmul_zwaan_q4k_avx512_vnni(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y, int64_t k, int64_t m, int64_t n, int64_t tb, int64_t te) { matmul_zwaan_q4k_scalar(w, x, y, k, m, n, tb, te); }

#endif

} // namespace zwaan::native::q4k
