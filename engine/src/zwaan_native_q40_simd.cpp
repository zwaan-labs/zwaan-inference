// Zwaan-Owned Native Q4_0_8x8 SIMD Kernels (D-04 / Z10B-40).
// Compiled WITHOUT global -mavx2/-mavx512f flags: per-function GCC/Clang target
// attributes allow runtime ISA dispatch via probe_cpu_isa_verified() in any portable binary.
// Zero GGML patches, zero LUT shuffles, zero XOR 0x08 in hot loop, zero heap allocations.

#include "zwaan_native_q40.h"

#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ZWAAN_HAVE_X86_TARGETS 1
#else
#define ZWAAN_HAVE_X86_TARGETS 0
#endif

namespace zwaan::native::q40 {

void matmul_zwaan_q40_scalar(
        const ZwaanBlockQ4_0x8 * w_tiles,
        const ZwaanBlockQ8_0 *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  tile_beg,
        int64_t                  tile_end) {
    const int64_t nb = k / kQ40BlockSize;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const ZwaanBlockQ8_0 * ap = x_q8 + t * nb;
        float * yp = y_f32 + t * m;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_0x8 * bp = w_tiles + tm * nb;
            float acc[8]{};
            for (int64_t b = 0; b < nb; ++b) {
                const float ad = ap[b].d;
                const int32_t asum8 = ap[b].asum8;
                const int8_t * aqs = ap[b].qs;
                for (int r = 0; r < 8; ++r) {
                    int32_t dot = 0;
                    for (int g = 0; g < 4; ++g) {
                        const uint8_t * w4 = bp[b].qs + g * 32 + r * 4;
                        for (int j = 0; j < 4; ++j) {
                            const int32_t u0 = static_cast<int32_t>(w4[j] & 0x0Fu);
                            const int32_t u1 = static_cast<int32_t>(w4[j] >> 4);
                            dot += u0 * static_cast<int32_t>(aqs[g * 4 + j]);
                            dot += u1 * static_cast<int32_t>(aqs[16 + g * 4 + j]);
                        }
                    }
                    const float wd = fp16_bits_to_f32(bp[b].d[r]);
                    acc[r] += static_cast<float>(dot - asum8) * (wd * ad);
                }
            }
            for (int r = 0; r < 8; ++r) {
                yp[tm * 8 + r] = acc[r];
            }
        }
    }
}

#if ZWAAN_HAVE_X86_TARGETS

__attribute__((target("avx2,fma,f16c")))
void matmul_zwaan_q40_avx2(
        const ZwaanBlockQ4_0x8 * w_tiles,
        const ZwaanBlockQ8_0 *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  tile_beg,
        int64_t                  tile_end) {
    const int64_t nb = k / kQ40BlockSize;
    const __m256i m4b    = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    // 4-token batched GEMM amortizes weight loads & nibble unpack across 4 activation rows.
    int64_t t = 0;
    for (; t + 3 < n_tokens; t += 4) {
        const ZwaanBlockQ8_0 * a0 = x_q8 + (t + 0) * nb;
        const ZwaanBlockQ8_0 * a1 = x_q8 + (t + 1) * nb;
        const ZwaanBlockQ8_0 * a2 = x_q8 + (t + 2) * nb;
        const ZwaanBlockQ8_0 * a3 = x_q8 + (t + 3) * nb;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_0x8 * bp = w_tiles + tm * nb;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp + b + 4), _MM_HINT_T0);
                }
                const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp[b].qs + 0));
                const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp[b].qs + 32));
                const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp[b].qs + 64));
                const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp[b].qs + 96));

                const __m256i lo0 = _mm256_and_si256(raw0, m4b);
                const __m256i lo1 = _mm256_and_si256(raw1, m4b);
                const __m256i lo2 = _mm256_and_si256(raw2, m4b);
                const __m256i lo3 = _mm256_and_si256(raw3, m4b);
                const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), m4b);
                const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), m4b);
                const __m256i hi2 = _mm256_and_si256(_mm256_srli_epi16(raw2, 4), m4b);
                const __m256i hi3 = _mm256_and_si256(_mm256_srli_epi16(raw3, 4), m4b);

                const __m256 wd = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bp[b].d)));

#define ZWAAN_Q40_AVX2_ACCUM(AB_, ACC_)                                                          \
                do {                                                                             \
                    int32_t a32[8];                                                              \
                    std::memcpy(a32, (AB_).qs, 32);                                              \
                    const __m256i s_lo = _mm256_add_epi16(                                       \
                        _mm256_add_epi16(_mm256_maddubs_epi16(lo0, _mm256_set1_epi32(a32[0])),   \
                                         _mm256_maddubs_epi16(lo1, _mm256_set1_epi32(a32[1]))),  \
                        _mm256_add_epi16(_mm256_maddubs_epi16(lo2, _mm256_set1_epi32(a32[2])),   \
                                         _mm256_maddubs_epi16(lo3, _mm256_set1_epi32(a32[3])))); \
                    const __m256i s_hi = _mm256_add_epi16(                                       \
                        _mm256_add_epi16(_mm256_maddubs_epi16(hi0, _mm256_set1_epi32(a32[4])),   \
                                         _mm256_maddubs_epi16(hi1, _mm256_set1_epi32(a32[5]))),  \
                        _mm256_add_epi16(_mm256_maddubs_epi16(hi2, _mm256_set1_epi32(a32[6])),   \
                                         _mm256_maddubs_epi16(hi3, _mm256_set1_epi32(a32[7])))); \
                    __m256i iacc = _mm256_madd_epi16(_mm256_add_epi16(s_lo, s_hi), ones16);      \
                    iacc = _mm256_sub_epi32(iacc, _mm256_set1_epi32((AB_).asum8));               \
                    (ACC_) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc),                           \
                                             _mm256_mul_ps(wd, _mm256_set1_ps((AB_).d)), (ACC_));\
                } while (0)
                // Max magnitude 8 * 2 * 15 * 128 = 30720 < 32767 -> exact signed int16 sum.
                ZWAAN_Q40_AVX2_ACCUM(a0[b], acc0);
                ZWAAN_Q40_AVX2_ACCUM(a1[b], acc1);
                ZWAAN_Q40_AVX2_ACCUM(a2[b], acc2);
                ZWAAN_Q40_AVX2_ACCUM(a3[b], acc3);
#undef ZWAAN_Q40_AVX2_ACCUM
            }
            _mm256_storeu_ps(y_f32 + (t + 0) * m + tm * 8, acc0);
            _mm256_storeu_ps(y_f32 + (t + 1) * m + tm * 8, acc1);
            _mm256_storeu_ps(y_f32 + (t + 2) * m + tm * 8, acc2);
            _mm256_storeu_ps(y_f32 + (t + 3) * m + tm * 8, acc3);
        }
    }

    // Single-token GEMV tail (decode hot path: zero shuffles, zero blends, zero permutes).
    for (; t < n_tokens; ++t) {
        const ZwaanBlockQ8_0 * ap = x_q8 + t * nb;
        float * yp = y_f32 + t * m;
        for (int64_t tm = tile_beg; tm < tile_end; ++tm) {
            const ZwaanBlockQ4_0x8 * bp = w_tiles + tm * nb;
            __m256 acc = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp + b + 4), _MM_HINT_T0);
                }
                const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp[b].qs + 0));
                const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp[b].qs + 32));
                const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp[b].qs + 64));
                const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bp[b].qs + 96));

                int32_t a32[8];
                std::memcpy(a32, ap[b].qs, 32);
                const __m256i s_lo = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw0, m4b), _mm256_set1_epi32(a32[0])),
                                     _mm256_maddubs_epi16(_mm256_and_si256(raw1, m4b), _mm256_set1_epi32(a32[1]))),
                    _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(raw2, m4b), _mm256_set1_epi32(a32[2])),
                                     _mm256_maddubs_epi16(_mm256_and_si256(raw3, m4b), _mm256_set1_epi32(a32[3]))));
                const __m256i s_hi = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), m4b), _mm256_set1_epi32(a32[4])),
                                     _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), m4b), _mm256_set1_epi32(a32[5]))),
                    _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), m4b), _mm256_set1_epi32(a32[6])),
                                     _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), m4b), _mm256_set1_epi32(a32[7]))));
                __m256i iacc = _mm256_madd_epi16(_mm256_add_epi16(s_lo, s_hi), ones16);
                iacc = _mm256_sub_epi32(iacc, _mm256_set1_epi32(ap[b].asum8));
                const __m256 wd = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bp[b].d)));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc),
                                      _mm256_mul_ps(wd, _mm256_set1_ps(ap[b].d)), acc);
            }
            _mm256_storeu_ps(yp + tm * 8, acc);
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void matmul_zwaan_q40_avx512(
        const ZwaanBlockQ4_0x8 * w_tiles,
        const ZwaanBlockQ8_0 *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  tile_beg,
        int64_t                  tile_end) {
    const int64_t nb = k / kQ40BlockSize;
    const __m512i m4b    = _mm512_set1_epi8(0x0F);
    const __m512i ones16 = _mm512_set1_epi16(1);

#define ZWAAN_LOAD_PAIR_256(P0_, P1_)                                                            \
    _mm512_inserti64x4(                                                                          \
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(P0_))),      \
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(P1_)), 1)

    // Process 16 output rows (2 tiles) at once when available; tail falls back to AVX2.
    int64_t tm = tile_beg;
    for (; tm + 1 < tile_end; tm += 2) {
        const ZwaanBlockQ4_0x8 * bp0 = w_tiles + (tm + 0) * nb;
        const ZwaanBlockQ4_0x8 * bp1 = w_tiles + (tm + 1) * nb;
        int64_t t = 0;
        for (; t + 3 < n_tokens; t += 4) {
            const ZwaanBlockQ8_0 * a0 = x_q8 + (t + 0) * nb;
            const ZwaanBlockQ8_0 * a1 = x_q8 + (t + 1) * nb;
            const ZwaanBlockQ8_0 * a2 = x_q8 + (t + 2) * nb;
            const ZwaanBlockQ8_0 * a3 = x_q8 + (t + 3) * nb;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 4), _MM_HINT_T0);
                }
                const __m512i raw0 = ZWAAN_LOAD_PAIR_256(bp0[b].qs + 0,  bp1[b].qs + 0);
                const __m512i raw1 = ZWAAN_LOAD_PAIR_256(bp0[b].qs + 32, bp1[b].qs + 32);
                const __m512i raw2 = ZWAAN_LOAD_PAIR_256(bp0[b].qs + 64, bp1[b].qs + 64);
                const __m512i raw3 = ZWAAN_LOAD_PAIR_256(bp0[b].qs + 96, bp1[b].qs + 96);

                const __m512i lo0 = _mm512_and_si512(raw0, m4b);
                const __m512i lo1 = _mm512_and_si512(raw1, m4b);
                const __m512i lo2 = _mm512_and_si512(raw2, m4b);
                const __m512i lo3 = _mm512_and_si512(raw3, m4b);
                const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(raw0, 4), m4b);
                const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(raw1, 4), m4b);
                const __m512i hi2 = _mm512_and_si512(_mm512_srli_epi16(raw2, 4), m4b);
                const __m512i hi3 = _mm512_and_si512(_mm512_srli_epi16(raw3, 4), m4b);

                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d));
                const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d));
                const __m512 wd  = _mm512_cvtph_ps(_mm256_set_m128i(d1, d0));

#define ZWAAN_Q40_AVX512_ACCUM(AB_, ACC_)                                                        \
                do {                                                                             \
                    int32_t a32[8];                                                              \
                    std::memcpy(a32, (AB_).qs, 32);                                              \
                    const __m512i s_lo = _mm512_add_epi16(                                       \
                        _mm512_add_epi16(_mm512_maddubs_epi16(lo0, _mm512_set1_epi32(a32[0])),   \
                                         _mm512_maddubs_epi16(lo1, _mm512_set1_epi32(a32[1]))),  \
                        _mm512_add_epi16(_mm512_maddubs_epi16(lo2, _mm512_set1_epi32(a32[2])),   \
                                         _mm512_maddubs_epi16(lo3, _mm512_set1_epi32(a32[3])))); \
                    const __m512i s_hi = _mm512_add_epi16(                                       \
                        _mm512_add_epi16(_mm512_maddubs_epi16(hi0, _mm512_set1_epi32(a32[4])),   \
                                         _mm512_maddubs_epi16(hi1, _mm512_set1_epi32(a32[5]))),  \
                        _mm512_add_epi16(_mm512_maddubs_epi16(hi2, _mm512_set1_epi32(a32[6])),   \
                                         _mm512_maddubs_epi16(hi3, _mm512_set1_epi32(a32[7])))); \
                    __m512i iacc = _mm512_madd_epi16(_mm512_add_epi16(s_lo, s_hi), ones16);      \
                    iacc = _mm512_sub_epi32(iacc, _mm512_set1_epi32((AB_).asum8));               \
                    (ACC_) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc),                           \
                                             _mm512_mul_ps(wd, _mm512_set1_ps((AB_).d)), (ACC_));\
                } while (0)
                ZWAAN_Q40_AVX512_ACCUM(a0[b], acc0);
                ZWAAN_Q40_AVX512_ACCUM(a1[b], acc1);
                ZWAAN_Q40_AVX512_ACCUM(a2[b], acc2);
                ZWAAN_Q40_AVX512_ACCUM(a3[b], acc3);
#undef ZWAAN_Q40_AVX512_ACCUM
            }
            _mm512_storeu_ps(y_f32 + (t + 0) * m + tm * 8, acc0);
            _mm512_storeu_ps(y_f32 + (t + 1) * m + tm * 8, acc1);
            _mm512_storeu_ps(y_f32 + (t + 2) * m + tm * 8, acc2);
            _mm512_storeu_ps(y_f32 + (t + 3) * m + tm * 8, acc3);
        }
        for (; t < n_tokens; ++t) {
            const ZwaanBlockQ8_0 * ap = x_q8 + t * nb;
            __m512 acc = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 4), _MM_HINT_T0);
                }
                const __m512i raw0 = ZWAAN_LOAD_PAIR_256(bp0[b].qs + 0,  bp1[b].qs + 0);
                const __m512i raw1 = ZWAAN_LOAD_PAIR_256(bp0[b].qs + 32, bp1[b].qs + 32);
                const __m512i raw2 = ZWAAN_LOAD_PAIR_256(bp0[b].qs + 64, bp1[b].qs + 64);
                const __m512i raw3 = ZWAAN_LOAD_PAIR_256(bp0[b].qs + 96, bp1[b].qs + 96);

                int32_t a32[8];
                std::memcpy(a32, ap[b].qs, 32);
                const __m512i s_lo = _mm512_add_epi16(
                    _mm512_add_epi16(_mm512_maddubs_epi16(_mm512_and_si512(raw0, m4b), _mm512_set1_epi32(a32[0])),
                                     _mm512_maddubs_epi16(_mm512_and_si512(raw1, m4b), _mm512_set1_epi32(a32[1]))),
                    _mm512_add_epi16(_mm512_maddubs_epi16(_mm512_and_si512(raw2, m4b), _mm512_set1_epi32(a32[2])),
                                     _mm512_maddubs_epi16(_mm512_and_si512(raw3, m4b), _mm512_set1_epi32(a32[3]))));
                const __m512i s_hi = _mm512_add_epi16(
                    _mm512_add_epi16(_mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(raw0, 4), m4b), _mm512_set1_epi32(a32[4])),
                                     _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(raw1, 4), m4b), _mm512_set1_epi32(a32[5]))),
                    _mm512_add_epi16(_mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(raw2, 4), m4b), _mm512_set1_epi32(a32[6])),
                                     _mm512_maddubs_epi16(_mm512_and_si512(_mm512_srli_epi16(raw3, 4), m4b), _mm512_set1_epi32(a32[7]))));
                __m512i iacc = _mm512_madd_epi16(_mm512_add_epi16(s_lo, s_hi), ones16);
                iacc = _mm512_sub_epi32(iacc, _mm512_set1_epi32(ap[b].asum8));
                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d));
                const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d));
                const __m512 wd  = _mm512_cvtph_ps(_mm256_set_m128i(d1, d0));
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc),
                                      _mm512_mul_ps(wd, _mm512_set1_ps(ap[b].d)), acc);
            }
            _mm512_storeu_ps(y_f32 + t * m + tm * 8, acc);
        }
    }
#undef ZWAAN_LOAD_PAIR_256
    if (tm < tile_end) {
        matmul_zwaan_q40_avx2(w_tiles, x_q8, y_f32, k, m, n_tokens, tm, tile_end);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void matmul_zwaan_q40_avx512_vnni(
        const ZwaanBlockQ4_0x8 * w_tiles,
        const ZwaanBlockQ8_0 *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  tile_beg,
        int64_t                  tile_end) {
    const int64_t nb = k / kQ40BlockSize;
    const __m512i m4b = _mm512_set1_epi8(0x0F);

#define ZWAAN_LOAD_PAIR_256_V(P0_, P1_)                                                          \
    _mm512_inserti64x4(                                                                          \
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(P0_))),      \
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(P1_)), 1)

#define ZWAAN_Q40_VNNI_ACCUM(AB_, ACC_)                                                          \
    do {                                                                                         \
        int32_t a32[8];                                                                          \
        std::memcpy(a32, (AB_).qs, 32);                                                          \
        __m512i iacc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo0, _mm512_set1_epi32(a32[0])); \
        iacc = _mm512_dpbusd_epi32(iacc, lo1, _mm512_set1_epi32(a32[1]));                        \
        iacc = _mm512_dpbusd_epi32(iacc, lo2, _mm512_set1_epi32(a32[2]));                        \
        iacc = _mm512_dpbusd_epi32(iacc, lo3, _mm512_set1_epi32(a32[3]));                        \
        iacc = _mm512_dpbusd_epi32(iacc, hi0, _mm512_set1_epi32(a32[4]));                        \
        iacc = _mm512_dpbusd_epi32(iacc, hi1, _mm512_set1_epi32(a32[5]));                        \
        iacc = _mm512_dpbusd_epi32(iacc, hi2, _mm512_set1_epi32(a32[6]));                        \
        iacc = _mm512_dpbusd_epi32(iacc, hi3, _mm512_set1_epi32(a32[7]));                        \
        iacc = _mm512_sub_epi32(iacc, _mm512_set1_epi32((AB_).asum8));                           \
        (ACC_) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc),                                       \
                                 _mm512_mul_ps(wd, _mm512_set1_ps((AB_).d)), (ACC_));            \
    } while (0)

    // Process 16 output rows (2 tiles) at once, with 8-token -> 4-token -> 1-token tiling
    // so weights are loaded and unpacked once per 8 tokens (zero XOR/LUT/shuffle).
    int64_t tm = tile_beg;
    for (; tm + 1 < tile_end; tm += 2) {
        const ZwaanBlockQ4_0x8 * bp0 = w_tiles + (tm + 0) * nb;
        const ZwaanBlockQ4_0x8 * bp1 = w_tiles + (tm + 1) * nb;
        int64_t t = 0;
        for (; t + 7 < n_tokens; t += 8) {
            const ZwaanBlockQ8_0 * a0 = x_q8 + (t + 0) * nb;
            const ZwaanBlockQ8_0 * a1 = x_q8 + (t + 1) * nb;
            const ZwaanBlockQ8_0 * a2 = x_q8 + (t + 2) * nb;
            const ZwaanBlockQ8_0 * a3 = x_q8 + (t + 3) * nb;
            const ZwaanBlockQ8_0 * a4 = x_q8 + (t + 4) * nb;
            const ZwaanBlockQ8_0 * a5 = x_q8 + (t + 5) * nb;
            const ZwaanBlockQ8_0 * a6 = x_q8 + (t + 6) * nb;
            const ZwaanBlockQ8_0 * a7 = x_q8 + (t + 7) * nb;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
            __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 4), _MM_HINT_T0);
                }
                const __m512i raw0 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 0,  bp1[b].qs + 0);
                const __m512i raw1 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 32, bp1[b].qs + 32);
                const __m512i raw2 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 64, bp1[b].qs + 64);
                const __m512i raw3 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 96, bp1[b].qs + 96);
                const __m512i lo0 = _mm512_and_si512(raw0, m4b);
                const __m512i lo1 = _mm512_and_si512(raw1, m4b);
                const __m512i lo2 = _mm512_and_si512(raw2, m4b);
                const __m512i lo3 = _mm512_and_si512(raw3, m4b);
                const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(raw0, 4), m4b);
                const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(raw1, 4), m4b);
                const __m512i hi2 = _mm512_and_si512(_mm512_srli_epi16(raw2, 4), m4b);
                const __m512i hi3 = _mm512_and_si512(_mm512_srli_epi16(raw3, 4), m4b);
                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d));
                const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d));
                const __m512 wd  = _mm512_cvtph_ps(_mm256_set_m128i(d1, d0));
                ZWAAN_Q40_VNNI_ACCUM(a0[b], acc0);
                ZWAAN_Q40_VNNI_ACCUM(a1[b], acc1);
                ZWAAN_Q40_VNNI_ACCUM(a2[b], acc2);
                ZWAAN_Q40_VNNI_ACCUM(a3[b], acc3);
                ZWAAN_Q40_VNNI_ACCUM(a4[b], acc4);
                ZWAAN_Q40_VNNI_ACCUM(a5[b], acc5);
                ZWAAN_Q40_VNNI_ACCUM(a6[b], acc6);
                ZWAAN_Q40_VNNI_ACCUM(a7[b], acc7);
            }
            _mm512_storeu_ps(y_f32 + (t + 0) * m + tm * 8, acc0);
            _mm512_storeu_ps(y_f32 + (t + 1) * m + tm * 8, acc1);
            _mm512_storeu_ps(y_f32 + (t + 2) * m + tm * 8, acc2);
            _mm512_storeu_ps(y_f32 + (t + 3) * m + tm * 8, acc3);
            _mm512_storeu_ps(y_f32 + (t + 4) * m + tm * 8, acc4);
            _mm512_storeu_ps(y_f32 + (t + 5) * m + tm * 8, acc5);
            _mm512_storeu_ps(y_f32 + (t + 6) * m + tm * 8, acc6);
            _mm512_storeu_ps(y_f32 + (t + 7) * m + tm * 8, acc7);
        }
        for (; t + 3 < n_tokens; t += 4) {
            const ZwaanBlockQ8_0 * a0 = x_q8 + (t + 0) * nb;
            const ZwaanBlockQ8_0 * a1 = x_q8 + (t + 1) * nb;
            const ZwaanBlockQ8_0 * a2 = x_q8 + (t + 2) * nb;
            const ZwaanBlockQ8_0 * a3 = x_q8 + (t + 3) * nb;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 4), _MM_HINT_T0);
                }
                const __m512i raw0 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 0,  bp1[b].qs + 0);
                const __m512i raw1 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 32, bp1[b].qs + 32);
                const __m512i raw2 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 64, bp1[b].qs + 64);
                const __m512i raw3 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 96, bp1[b].qs + 96);
                const __m512i lo0 = _mm512_and_si512(raw0, m4b);
                const __m512i lo1 = _mm512_and_si512(raw1, m4b);
                const __m512i lo2 = _mm512_and_si512(raw2, m4b);
                const __m512i lo3 = _mm512_and_si512(raw3, m4b);
                const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(raw0, 4), m4b);
                const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(raw1, 4), m4b);
                const __m512i hi2 = _mm512_and_si512(_mm512_srli_epi16(raw2, 4), m4b);
                const __m512i hi3 = _mm512_and_si512(_mm512_srli_epi16(raw3, 4), m4b);
                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d));
                const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d));
                const __m512 wd  = _mm512_cvtph_ps(_mm256_set_m128i(d1, d0));
                ZWAAN_Q40_VNNI_ACCUM(a0[b], acc0);
                ZWAAN_Q40_VNNI_ACCUM(a1[b], acc1);
                ZWAAN_Q40_VNNI_ACCUM(a2[b], acc2);
                ZWAAN_Q40_VNNI_ACCUM(a3[b], acc3);
            }
            _mm512_storeu_ps(y_f32 + (t + 0) * m + tm * 8, acc0);
            _mm512_storeu_ps(y_f32 + (t + 1) * m + tm * 8, acc1);
            _mm512_storeu_ps(y_f32 + (t + 2) * m + tm * 8, acc2);
            _mm512_storeu_ps(y_f32 + (t + 3) * m + tm * 8, acc3);
        }
        for (; t < n_tokens; ++t) {
            const ZwaanBlockQ8_0 * ap = x_q8 + t * nb;
            __m512 acc = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char *>(bp0 + b + 4), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(bp1 + b + 4), _MM_HINT_T0);
                }
                const __m512i raw0 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 0,  bp1[b].qs + 0);
                const __m512i raw1 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 32, bp1[b].qs + 32);
                const __m512i raw2 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 64, bp1[b].qs + 64);
                const __m512i raw3 = ZWAAN_LOAD_PAIR_256_V(bp0[b].qs + 96, bp1[b].qs + 96);
                const __m512i lo0 = _mm512_and_si512(raw0, m4b);
                const __m512i lo1 = _mm512_and_si512(raw1, m4b);
                const __m512i lo2 = _mm512_and_si512(raw2, m4b);
                const __m512i lo3 = _mm512_and_si512(raw3, m4b);
                const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(raw0, 4), m4b);
                const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(raw1, 4), m4b);
                const __m512i hi2 = _mm512_and_si512(_mm512_srli_epi16(raw2, 4), m4b);
                const __m512i hi3 = _mm512_and_si512(_mm512_srli_epi16(raw3, 4), m4b);
                const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp0[b].d));
                const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bp1[b].d));
                const __m512 wd  = _mm512_cvtph_ps(_mm256_set_m128i(d1, d0));
                ZWAAN_Q40_VNNI_ACCUM(ap[b], acc);
            }
            _mm512_storeu_ps(y_f32 + t * m + tm * 8, acc);
        }
    }
#undef ZWAAN_Q40_VNNI_ACCUM
#undef ZWAAN_LOAD_PAIR_256_V
    if (tm < tile_end) {
        matmul_zwaan_q40_avx2(w_tiles, x_q8, y_f32, k, m, n_tokens, tm, tile_end);
    }
}

#else

void matmul_zwaan_q40_avx2(
        const ZwaanBlockQ4_0x8 * w_tiles, const ZwaanBlockQ8_0 * x_q8, float * y_f32,
        int64_t k, int64_t m, int64_t n_tokens, int64_t tile_beg, int64_t tile_end) {
    matmul_zwaan_q40_scalar(w_tiles, x_q8, y_f32, k, m, n_tokens, tile_beg, tile_end);
}

void matmul_zwaan_q40_avx512(
        const ZwaanBlockQ4_0x8 * w_tiles, const ZwaanBlockQ8_0 * x_q8, float * y_f32,
        int64_t k, int64_t m, int64_t n_tokens, int64_t tile_beg, int64_t tile_end) {
    matmul_zwaan_q40_scalar(w_tiles, x_q8, y_f32, k, m, n_tokens, tile_beg, tile_end);
}

void matmul_zwaan_q40_avx512_vnni(
        const ZwaanBlockQ4_0x8 * w_tiles, const ZwaanBlockQ8_0 * x_q8, float * y_f32,
        int64_t k, int64_t m, int64_t n_tokens, int64_t tile_beg, int64_t tile_end) {
    matmul_zwaan_q40_scalar(w_tiles, x_q8, y_f32, k, m, n_tokens, tile_beg, tile_end);
}

#endif

} // namespace zwaan::native::q40
