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
                        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                        decode_scale_min_k4(pair * 2 + 0, bp[b].scales[r], sc0, mn0);
                        decode_scale_min_k4(pair * 2 + 1, bp[b].scales[r], sc1, mn1);
                        acc[r] += dw[r] * static_cast<float>(static_cast<int32_t>(sc0) * d0 + static_cast<int32_t>(sc1) * d1)
                                - mw[r] * static_cast<float>(static_cast<int32_t>(mn0) * bs0 + static_cast<int32_t>(mn1) * bs1);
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

static inline void unpack_pair_scales_8rows(
        const ZwaanBlockQ4_Kx8 & blk, int pair,
        int32_t sc0[8], int32_t mn0[8], int32_t sc1[8], int32_t mn1[8]) {
    for (int r = 0; r < 8; ++r) {
        uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
        decode_scale_min_k4(pair * 2 + 0, blk.scales[r], s0, m0);
        decode_scale_min_k4(pair * 2 + 1, blk.scales[r], s1, m1);
        sc0[r] = s0; mn0[r] = m0;
        sc1[r] = s1; mn1[r] = m1;
    }
}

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
    const int64_t nb = k / kQ4KBlockSize;
    const __m256i m4   = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const ZwaanBlockQ8_K * ap = x_q8 + t * nb;
        float * yp = y_f32 + t * m;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_Kx8 * bp = w_tiles + tm * nb;
            __m256 acc = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const __m256 vad = _mm256_set1_ps(ap[b].d);
                const __m256 vdw = _mm256_mul_ps(load_f16x8_avx2(bp[b].d), vad);
                const __m256 vmw = _mm256_mul_ps(load_f16x8_avx2(bp[b].dmin), vad);
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq = bp[b].qs + pair * 256;
                    const int8_t * a0 = ap[b].qs + pair * 64;
                    const int8_t * a1 = a0 + 32;
                    __m256i dot0 = _mm256_setzero_si256();
                    __m256i dot1 = _mm256_setzero_si256();
                    for (int g = 0; g < 8; ++g) {
                        const __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pq + g * 32));
                        const __m256i wl = _mm256_and_si256(wb, m4);
                        const __m256i wh = _mm256_and_si256(_mm256_srli_epi16(wb, 4), m4);
                        int32_t ax0 = 0, ax1 = 0;
                        std::memcpy(&ax0, a0 + g * 4, 4);
                        std::memcpy(&ax1, a1 + g * 4, 4);
                        dot0 = _mm256_add_epi32(dot0, _mm256_madd_epi16(_mm256_maddubs_epi16(wl, _mm256_set1_epi32(ax0)), ones));
                        dot1 = _mm256_add_epi32(dot1, _mm256_madd_epi16(_mm256_maddubs_epi16(wh, _mm256_set1_epi32(ax1)), ones));
                    }
                    alignas(32) int32_t sc0[8], mn0[8], sc1[8], mn1[8];
                    unpack_pair_scales_8rows(bp[b], pair, sc0, mn0, sc1, mn1);
                    const __m256i vsc0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(sc0));
                    const __m256i vsc1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(sc1));
                    const __m256i vmn0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(mn0));
                    const __m256i vmn1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(mn1));
                    const __m256i pos  = _mm256_add_epi32(_mm256_mullo_epi32(vsc0, dot0), _mm256_mullo_epi32(vsc1, dot1));
                    const __m256i neg  = _mm256_add_epi32(
                        _mm256_mullo_epi32(vmn0, _mm256_set1_epi32(ap[b].bsums[pair * 2 + 0])),
                        _mm256_mullo_epi32(vmn1, _mm256_set1_epi32(ap[b].bsums[pair * 2 + 1])));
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
    // Reuse 256-bit lane layout directly (zero cross-lane permutes) with AVX-512F/BW/VL encoding.
    const int64_t nb = k / kQ4KBlockSize;
    const __m256i m4   = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const ZwaanBlockQ8_K * ap = x_q8 + t * nb;
        float * yp = y_f32 + t * m;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_Kx8 * bp = w_tiles + tm * nb;
            __m256 acc = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const __m256 vad = _mm256_set1_ps(ap[b].d);
                const __m256 vdw = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bp[b].d))), vad);
                const __m256 vmw = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bp[b].dmin))), vad);
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq = bp[b].qs + pair * 256;
                    const int8_t * a0 = ap[b].qs + pair * 64;
                    const int8_t * a1 = a0 + 32;
                    __m256i dot0 = _mm256_setzero_si256();
                    __m256i dot1 = _mm256_setzero_si256();
                    for (int g = 0; g < 8; ++g) {
                        const __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pq + g * 32));
                        const __m256i wl = _mm256_and_si256(wb, m4);
                        const __m256i wh = _mm256_and_si256(_mm256_srli_epi16(wb, 4), m4);
                        int32_t ax0 = 0, ax1 = 0;
                        std::memcpy(&ax0, a0 + g * 4, 4);
                        std::memcpy(&ax1, a1 + g * 4, 4);
                        dot0 = _mm256_add_epi32(dot0, _mm256_madd_epi16(_mm256_maddubs_epi16(wl, _mm256_set1_epi32(ax0)), ones));
                        dot1 = _mm256_add_epi32(dot1, _mm256_madd_epi16(_mm256_maddubs_epi16(wh, _mm256_set1_epi32(ax1)), ones));
                    }
                    alignas(32) int32_t sc0[8], mn0[8], sc1[8], mn1[8];
                    unpack_pair_scales_8rows(bp[b], pair, sc0, mn0, sc1, mn1);
                    const __m256i pos = _mm256_add_epi32(
                        _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(sc0)), dot0),
                        _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(sc1)), dot1));
                    const __m256i neg = _mm256_add_epi32(
                        _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(mn0)), _mm256_set1_epi32(ap[b].bsums[pair * 2 + 0])),
                        _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(mn1)), _mm256_set1_epi32(ap[b].bsums[pair * 2 + 1])));
                    acc = _mm256_fmadd_ps(vdw, _mm256_cvtepi32_ps(pos), acc);
                    acc = _mm256_fnmadd_ps(vmw, _mm256_cvtepi32_ps(neg), acc);
                }
            }
            _mm256_storeu_ps(yp + tm * 8, acc);
        }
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
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const ZwaanBlockQ8_K * ap = x_q8 + t * nb;
        float * yp = y_f32 + t * m;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_Kx8 * bp = w_tiles + tm * nb;
            __m256 acc = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const __m256 vad = _mm256_set1_ps(ap[b].d);
                const __m256 vdw = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bp[b].d))), vad);
                const __m256 vmw = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bp[b].dmin))), vad);
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * pq = bp[b].qs + pair * 256;
                    const int8_t * a0 = ap[b].qs + pair * 64;
                    const int8_t * a1 = a0 + 32;
                    __m256i dot0 = _mm256_setzero_si256();
                    __m256i dot1 = _mm256_setzero_si256();
                    for (int g = 0; g < 8; ++g) {
                        const __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pq + g * 32));
                        const __m256i wl = _mm256_and_si256(wb, m4);
                        const __m256i wh = _mm256_and_si256(_mm256_srli_epi16(wb, 4), m4);
                        int32_t ax0 = 0, ax1 = 0;
                        std::memcpy(&ax0, a0 + g * 4, 4);
                        std::memcpy(&ax1, a1 + g * 4, 4);
                        dot0 = _mm256_dpbusd_epi32(dot0, wl, _mm256_set1_epi32(ax0));
                        dot1 = _mm256_dpbusd_epi32(dot1, wh, _mm256_set1_epi32(ax1));
                    }
                    alignas(32) int32_t sc0[8], mn0[8], sc1[8], mn1[8];
                    unpack_pair_scales_8rows(bp[b], pair, sc0, mn0, sc1, mn1);
                    const __m256i pos = _mm256_add_epi32(
                        _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(sc0)), dot0),
                        _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(sc1)), dot1));
                    const __m256i neg = _mm256_add_epi32(
                        _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(mn0)), _mm256_set1_epi32(ap[b].bsums[pair * 2 + 0])),
                        _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(mn1)), _mm256_set1_epi32(ap[b].bsums[pair * 2 + 1])));
                    acc = _mm256_fmadd_ps(vdw, _mm256_cvtepi32_ps(pos), acc);
                    acc = _mm256_fnmadd_ps(vmw, _mm256_cvtepi32_ps(neg), acc);
                }
            }
            _mm256_storeu_ps(yp + tm * 8, acc);
        }
    }
}

#else

void quantize_zwaan_q8_k_avx2(const float * s, ZwaanBlockQ8_K * d, int64_t k, int64_t n) { quantize_zwaan_q8_k_scalar(s, d, k, n); }
void quantize_zwaan_q8_k_avx512(const float * s, ZwaanBlockQ8_K * d, int64_t k, int64_t n) { quantize_zwaan_q8_k_scalar(s, d, k, n); }
void matmul_zwaan_q4k_avx2(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y, int64_t k, int64_t m, int64_t n, int64_t tb, int64_t te) { matmul_zwaan_q4k_scalar(w, x, y, k, m, n, tb, te); }
void matmul_zwaan_q4k_avx512(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y, int64_t k, int64_t m, int64_t n, int64_t tb, int64_t te) { matmul_zwaan_q4k_scalar(w, x, y, k, m, n, tb, te); }
void matmul_zwaan_q4k_avx512_vnni(const ZwaanBlockQ4_Kx8 * w, const ZwaanBlockQ8_K * x, float * y, int64_t k, int64_t m, int64_t n, int64_t tb, int64_t te) { matmul_zwaan_q4k_scalar(w, x, y, k, m, n, tb, te); }

#endif

} // namespace zwaan::native::q4k
