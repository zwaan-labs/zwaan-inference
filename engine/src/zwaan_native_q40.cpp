// Zwaan-Owned Native Q4_0 Repacked Tensor Layout & GGML Custom-Op Bridge (D-04 / Z10B-40).
// Zero GGML patches, zero libllama, zero libgomp.

#include "zwaan_native_q40.h"
#include "zwaan_cpu_isa.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace zwaan::native::q40 {

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

const char * q40_simd_backend_name(Q40SimdBackend b) {
    switch (b) {
        case Q40SimdBackend::Scalar: return "scalar";
        case Q40SimdBackend::Avx2:   return "avx2_fma_f16c";
        case Q40SimdBackend::Avx512:     return "avx512_bw_dq_vl";
        case Q40SimdBackend::Avx512Vnni: return "avx512_vnni";
    }
    return "unknown";
}

Q40SimdBackend select_q40_simd_backend() {
#if defined(__x86_64__) || defined(_M_X64)
    const CpuIsaProbeResult & isa = probe_cpu_isa_verified();
    // Prefer execution-verified AVX-512 VNNI (vpdpbusd) when available.
    if (isa.avx512f && isa.avx512bw && isa.avx512vl && isa.avx512vnni && isa.fma && isa.f16c) {
        return Q40SimdBackend::Avx512Vnni;
    }
    if (isa.avx512f && isa.avx512bw && isa.avx512vl && isa.fma && isa.f16c) {
        return Q40SimdBackend::Avx512;
    }
    if (isa.avx2 && isa.fma && isa.f16c) {
        return Q40SimdBackend::Avx2;
    }
#endif
    return Q40SimdBackend::Scalar;
}

void pack_q4_0_to_zwaan_8x8(
        const void *       src_raw_q4_0,
        ZwaanBlockQ4_0x8 * dst_tiles,
        int64_t            k,
        int64_t            m) {
    if (!src_raw_q4_0 || !dst_tiles || k <= 0 || m <= 0 || (k % kQ40BlockSize) != 0 || (m % kQ40TileRows) != 0) {
        return;
    }
    const int64_t nb = k / kQ40BlockSize;
    const int64_t n_tiles_m = m / kQ40TileRows;
    const auto * src = static_cast<const RawBlockQ4_0 *>(src_raw_q4_0);

    for (int64_t tm = 0; tm < n_tiles_m; ++tm) {
        const RawBlockQ4_0 * row_base = src + (tm * kQ40TileRows) * nb;
        ZwaanBlockQ4_0x8 * tile_base  = dst_tiles + tm * nb;
        for (int64_t b = 0; b < nb; ++b) {
            ZwaanBlockQ4_0x8 & dst = tile_base[b];
            for (int r = 0; r < kQ40TileRows; ++r) {
                const RawBlockQ4_0 & sb = row_base[r * nb + b];
                dst.d[r] = sb.d;
                // 4-byte group interleave: qs[g*32 + r*4 + 0..3] = sb.qs[g*4 + 0..3] (NO XOR!)
                for (int g = 0; g < 4; ++g) {
                    std::memcpy(dst.qs + g * 32 + r * 4, sb.qs + g * 4, 4);
                }
            }
        }
    }
}

void convert_ggml_xored_q4_0x8_to_zwaan(
        const uint8_t *    src_ggml_144b,
        ZwaanBlockQ4_0x8 * dst_tile) {
    if (!src_ggml_144b || !dst_tile) { return; }
    // GGML block_q4_0x8: 16B d[8], then 128B qs interleaved in 8-byte chunks per row,
    // pre-XORed with 0x88 per byte (make_block_q4_0x8, ggml-cpu/repack.cpp:3128-3150).
    std::memcpy(dst_tile->d, src_ggml_144b, 16);
    const uint8_t * sqs = src_ggml_144b + 16;
    for (int r = 0; r < kQ40TileRows; ++r) {
        uint8_t raw16[16]{};
        // i = 0..15; src_id = i % 8; src_offset = (i / 8) * 8; dst_offset = i * 8
        for (int half = 0; half < 2; ++half) {
            const uint8_t * chunk = sqs + (half * 8 + r) * 8;
            for (int j = 0; j < 8; ++j) {
                raw16[half * 8 + j] = static_cast<uint8_t>(chunk[j] ^ 0x88u);
            }
        }
        for (int g = 0; g < 4; ++g) {
            std::memcpy(dst_tile->qs + g * 32 + r * 4, raw16 + g * 4, 4);
        }
    }
}

void unpack_zwaan_8x8_to_q4_0(
        const ZwaanBlockQ4_0x8 * src_tiles,
        void *                   dst_raw_q4_0,
        int64_t                  k,
        int64_t                  m) {
    if (!src_tiles || !dst_raw_q4_0 || k <= 0 || m <= 0 || (k % kQ40BlockSize) != 0 || (m % kQ40TileRows) != 0) {
        return;
    }
    const int64_t nb = k / kQ40BlockSize;
    const int64_t n_tiles_m = m / kQ40TileRows;
    auto * dst = static_cast<RawBlockQ4_0 *>(dst_raw_q4_0);

    for (int64_t tm = 0; tm < n_tiles_m; ++tm) {
        RawBlockQ4_0 * row_base = dst + (tm * kQ40TileRows) * nb;
        const ZwaanBlockQ4_0x8 * tile_base = src_tiles + tm * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const ZwaanBlockQ4_0x8 & src = tile_base[b];
            for (int r = 0; r < kQ40TileRows; ++r) {
                RawBlockQ4_0 & db = row_base[r * nb + b];
                db.d = src.d[r];
                for (int g = 0; g < 4; ++g) {
                    std::memcpy(db.qs + g * 4, src.qs + g * 32 + r * 4, 4);
                }
            }
        }
    }
}

void quantize_f32_to_zwaan_q8_0_isa(
        const float *    src,
        ZwaanBlockQ8_0 * dst,
        int64_t          k,
        int64_t          n_rows,
        Q40SimdBackend   backend) {
    switch (backend) {
        case Q40SimdBackend::Avx512Vnni:
        case Q40SimdBackend::Avx512:
            quantize_zwaan_q8_0_avx512(src, dst, k, n_rows);
            break;
        case Q40SimdBackend::Avx2:
            quantize_zwaan_q8_0_avx2(src, dst, k, n_rows);
            break;
        case Q40SimdBackend::Scalar:
            quantize_zwaan_q8_0_scalar(src, dst, k, n_rows);
            break;
    }
}

void quantize_f32_to_zwaan_q8_0(
        const float *    src,
        ZwaanBlockQ8_0 * dst,
        int64_t          k,
        int64_t          n_rows) {
    quantize_f32_to_zwaan_q8_0_isa(src, dst, k, n_rows, select_q40_simd_backend());
}

void matmul_q4_0_ref_f32(
        const void *  src_raw_q4_0,
        const float * x_f32,
        float *       y_f32,
        int64_t       k,
        int64_t       m,
        int64_t       n_tokens) {
    if (!src_raw_q4_0 || !x_f32 || !y_f32 || k <= 0 || m <= 0 || n_tokens <= 0) { return; }
    const int64_t nb = k / kQ40BlockSize;
    const auto * w = static_cast<const RawBlockQ4_0 *>(src_raw_q4_0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xt = x_f32 + t * k;
        float * yt = y_f32 + t * m;
        for (int64_t r = 0; r < m; ++r) {
            const RawBlockQ4_0 * wr = w + r * nb;
            float acc = 0.0f;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_f32(wr[b].d);
                const float * xb = xt + b * kQ40BlockSize;
                float bsum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int q0 = static_cast<int>(wr[b].qs[j] & 0x0Fu) - 8;
                    const int q1 = static_cast<int>(wr[b].qs[j] >> 4) - 8;
                    bsum += static_cast<float>(q0) * xb[j] + static_cast<float>(q1) * xb[j + 16];
                }
                acc += d * bsum;
            }
            yt[r] = acc;
        }
    }
}

void matmul_zwaan_q4_0x8_q8_0_slice(
        const ZwaanBlockQ4_0x8 * w_tiles,
        const ZwaanBlockQ8_0 *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  row_tile_begin,
        int64_t                  row_tile_end,
        Q40SimdBackend           backend) {
    if (!w_tiles || !x_q8 || !y_f32 || row_tile_begin >= row_tile_end) { return; }
    switch (backend) {
        case Q40SimdBackend::Avx512Vnni:
            matmul_zwaan_q40_avx512_vnni(w_tiles, x_q8, y_f32, k, m, n_tokens, row_tile_begin, row_tile_end);
            break;
        case Q40SimdBackend::Avx512:
            matmul_zwaan_q40_avx512(w_tiles, x_q8, y_f32, k, m, n_tokens, row_tile_begin, row_tile_end);
            break;
        case Q40SimdBackend::Avx2:
            matmul_zwaan_q40_avx2(w_tiles, x_q8, y_f32, k, m, n_tokens, row_tile_begin, row_tile_end);
            break;
        case Q40SimdBackend::Scalar:
            matmul_zwaan_q40_scalar(w_tiles, x_q8, y_f32, k, m, n_tokens, row_tile_begin, row_tile_end);
            break;
    }
}

bool OwnedQ40Tensor::pack_from_raw(const void * raw_q4_0, int64_t k_dim, int64_t m_dim, int64_t experts) {
    if (!raw_q4_0 || k_dim <= 0 || m_dim <= 0 || experts <= 0 ||
        (k_dim % kQ40BlockSize) != 0 || (m_dim % kQ40TileRows) != 0) {
        return false;
    }
    const int64_t nb = k_dim / kQ40BlockSize;
    const int64_t tm = m_dim / kQ40TileRows;
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    const size_t experts_sz = static_cast<size_t>(experts);
    const size_t tm_sz = static_cast<size_t>(tm);
    const size_t nb_sz = static_cast<size_t>(nb);
    const size_t m_sz = static_cast<size_t>(m_dim);
    if (nb_sz == 0 || tm_sz == 0 ||
        experts_sz > kMaxSz / tm_sz ||
        (experts_sz * tm_sz) > kMaxSz / nb_sz ||
        (experts_sz * tm_sz * nb_sz) > kMaxSz / sizeof(ZwaanBlockQ4_0x8) ||
        m_sz > kMaxSz / nb_sz ||
        (m_sz * nb_sz) > kMaxSz / static_cast<size_t>(kQ40RawBytes) ||
        experts_sz > kMaxSz / (m_sz * nb_sz * static_cast<size_t>(kQ40RawBytes))) {
        return false;
    }
    k = k_dim;
    m = m_dim;
    n_experts = experts;
    tiles.resize(experts_sz * tm_sz * nb_sz);
    const size_t raw_exp_bytes = m_sz * nb_sz * static_cast<size_t>(kQ40RawBytes);
    const auto * src = static_cast<const uint8_t *>(raw_q4_0);
    for (int64_t e = 0; e < experts; ++e) {
        pack_q4_0_to_zwaan_8x8(
            src + static_cast<size_t>(e) * raw_exp_bytes,
            tiles.data() + static_cast<size_t>(e) * (tm_sz * nb_sz),
            k_dim, m_dim);
    }
    return true;
}

namespace {

void custom_q40_mul_mat_fn(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<CustomQ40MatMulCtx *>(userdata);
    const ggml_tensor * a = dst ? dst->src[0] : nullptr;
    if (!ctx || !ctx->weight || !a || !dst || a->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return;
    }
    const int64_t k = ctx->weight->k;
    const int64_t m = ctx->weight->m;
    const int64_t n_tokens = a->ne[1];
    const int64_t nb = k / kQ40BlockSize;
    const int64_t n_tiles = m / kQ40TileRows;
    if (nth <= 0 || ith < 0 || ith >= nth || n_tokens <= 0) {
        return;
    }
    // Zero mid-op barrier in GGML_OP_CUSTOM: stack buffer fast path avoids heap alloc on decode
    // and keeps every worker completely race-free across GGML's persistent thread pool.
    constexpr int64_t kStackBlocks = 512;
    ZwaanBlockQ8_0 stack_q8[kStackBlocks];
    std::vector<ZwaanBlockQ8_0> heap_q8;
    ZwaanBlockQ8_0 * q8_ptr = stack_q8;
    const int64_t need = n_tokens * nb;
    if (need > kStackBlocks) {
        heap_q8.resize(static_cast<size_t>(need));
        q8_ptr = heap_q8.data();
    }
    quantize_f32_to_zwaan_q8_0_isa(static_cast<const float *>(a->data), q8_ptr, k, n_tokens, ctx->backend);

    const int64_t per_t = (n_tiles + nth - 1) / nth;
    const int64_t beg   = std::min<int64_t>(n_tiles, ith * per_t);
    const int64_t end   = std::min<int64_t>(n_tiles, beg + per_t);
    if (beg < end) {
        matmul_zwaan_q4_0x8_q8_0_slice(
            ctx->weight->tiles.data(), q8_ptr, static_cast<float *>(dst->data),
            k, m, n_tokens, beg, end, ctx->backend);
    }
}

void apply_scale_slice(
        const ggml_tensor * scale_as,
        float *             y_job,
        int32_t             eid,
        int64_t             m,
        int64_t             n_exp,
        int64_t             row_beg,
        int64_t             row_end) {
    if (!scale_as || !scale_as->data || eid < 0 || eid >= n_exp || row_beg >= row_end) {
        return;
    }
    auto read_scale = [&](int64_t idx) -> float {
        if (scale_as->type == GGML_TYPE_F32) {
            return static_cast<const float *>(scale_as->data)[idx];
        }
        if (scale_as->type == GGML_TYPE_F16) {
            return fp16_bits_to_f32(static_cast<const uint16_t *>(scale_as->data)[idx]);
        }
        return 1.0f;
    };
    if (scale_as->ne[0] == 1 && scale_as->ne[1] == 1) {
        const float s = read_scale(0);
        for (int64_t r = row_beg; r < row_end; ++r) { y_job[r] *= s; }
    } else if ((scale_as->ne[0] == n_exp && scale_as->ne[1] == 1) ||
               (scale_as->ne[0] == 1 && scale_as->ne[1] == n_exp)) {
        const float s = read_scale(eid);
        for (int64_t r = row_beg; r < row_end; ++r) { y_job[r] *= s; }
    } else if (scale_as->ne[0] == m && scale_as->ne[1] == n_exp) {
        const int64_t base = static_cast<int64_t>(eid) * m;
        for (int64_t r = row_beg; r < row_end; ++r) { y_job[r] *= read_scale(base + r); }
    }
}

void custom_q40_mul_mat_id_fn(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<CustomQ40MatMulCtx *>(userdata);
    const ggml_tensor * x        = dst ? dst->src[0] : nullptr;
    const ggml_tensor * ids      = dst ? dst->src[1] : nullptr;
    const ggml_tensor * scale_as = dst ? dst->src[2] : nullptr;
    if (!ctx || !ctx->weight || !x || !ids || !dst ||
        x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) {
        return;
    }
    if (scale_as && scale_as->type != GGML_TYPE_F32 && scale_as->type != GGML_TYPE_F16) {
        return;
    }
    const int64_t k = ctx->weight->k;
    const int64_t m = ctx->weight->m;
    const int64_t n_exp = ctx->weight->n_experts;
    const int64_t nb = k / kQ40BlockSize;
    const int64_t n_tiles = m / kQ40TileRows;
    const int64_t n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t total_jobs = n_tokens * n_used;
    if (nth <= 0 || ith < 0 || ith >= nth || total_jobs <= 0) { return; }

    constexpr int64_t kStackBlocks = 512;
    ZwaanBlockQ8_0 stack_q8[kStackBlocks];
    std::vector<ZwaanBlockQ8_0> heap_q8;
    ZwaanBlockQ8_0 * q8_ptr = stack_q8;
    if (nb > kStackBlocks) {
        heap_q8.resize(static_cast<size_t>(nb));
        q8_ptr = heap_q8.data();
    }

    const int32_t * ids_p = static_cast<const int32_t *>(ids->data);
    const float * x_base = static_cast<const float *>(x->data);
    float * y_base = static_cast<float *>(dst->data);
    const bool x_has_slot_dim = (x->ne[1] == n_used && x->ne[2] == n_tokens);

    if (total_jobs < nth) {
        // Small-job decode fast path: split row tiles across threads (zero barrier, zero idle threads).
        const int64_t per_t = (n_tiles + nth - 1) / nth;
        const int64_t beg   = std::min<int64_t>(n_tiles, ith * per_t);
        const int64_t end   = std::min<int64_t>(n_tiles, beg + per_t);
        if (beg >= end) { return; }
        const int64_t row_beg = beg * kQ40TileRows;
        const int64_t row_end = end * kQ40TileRows;
        for (int64_t job = 0; job < total_jobs; ++job) {
            const int64_t tok  = job / n_used;
            const int64_t slot = job % n_used;
            const int32_t eid  = ids_p[tok * n_used + slot];
            float * y_job = y_base + job * m;
            if (eid < 0 || eid >= n_exp) {
                std::memset(y_job + row_beg, 0, static_cast<size_t>(row_end - row_beg) * sizeof(float));
                continue;
            }
            const float * x_row = x_has_slot_dim ? (x_base + job * k) : (x_base + tok * k);
            quantize_f32_to_zwaan_q8_0_isa(x_row, q8_ptr, k, 1, ctx->backend);
            matmul_zwaan_q4_0x8_q8_0_slice(
                ctx->weight->expert_tiles(eid), q8_ptr, y_job,
                k, m, 1, beg, end, ctx->backend);
            apply_scale_slice(scale_as, y_job, eid, m, n_exp, row_beg, row_end);
        }
        return;
    }

    for (int64_t job = ith; job < total_jobs; job += nth) {
        const int64_t tok  = job / n_used;
        const int64_t slot = job % n_used;
        const int32_t eid  = ids_p[tok * n_used + slot];
        float * y_job = y_base + job * m;
        if (eid < 0 || eid >= n_exp) {
            std::memset(y_job, 0, static_cast<size_t>(m) * sizeof(float));
            continue;
        }
        const float * x_row = x_has_slot_dim ? (x_base + job * k) : (x_base + tok * k);
        quantize_f32_to_zwaan_q8_0_isa(x_row, q8_ptr, k, 1, ctx->backend);
        matmul_zwaan_q4_0x8_q8_0_slice(
            ctx->weight->expert_tiles(eid), q8_ptr, y_job,
            k, m, 1, 0, n_tiles, ctx->backend);
        apply_scale_slice(scale_as, y_job, eid, m, n_exp, 0, m);
    }
}

} // namespace

ggml_tensor * build_zwaan_q40_custom_mul_mat(
        ggml_context *       ctx,
        ggml_tensor *        x_f32,
        CustomQ40MatMulCtx * op_ctx) {
    if (!ctx || !x_f32 || !op_ctx || !op_ctx->weight || x_f32->type != GGML_TYPE_F32 ||
        x_f32->ne[2] != 1 || x_f32->ne[3] != 1) {
        return nullptr;
    }
    if (!ggml_is_contiguous(x_f32)) {
        x_f32 = ggml_cont(ctx, x_f32);
    }
    ggml_tensor * args[1] = { x_f32 };
    return ggml_custom_4d(
        ctx, GGML_TYPE_F32,
        op_ctx->weight->m, x_f32->ne[1], 1, 1,
        args, 1, &custom_q40_mul_mat_fn, GGML_N_TASKS_MAX, op_ctx);
}

ggml_tensor * build_zwaan_q40_custom_mul_mat_id(
        ggml_context *       ctx,
        ggml_tensor *        x_f32,
        ggml_tensor *        ids_i32,
        CustomQ40MatMulCtx * op_ctx,
        ggml_tensor *        scale_as) {
    if (!ctx || !x_f32 || !ids_i32 || !op_ctx || !op_ctx->weight ||
        x_f32->type != GGML_TYPE_F32 || ids_i32->type != GGML_TYPE_I32) {
        return nullptr;
    }
    if (scale_as && scale_as->type != GGML_TYPE_F32 && scale_as->type != GGML_TYPE_F16) {
        return nullptr;
    }
    if (!ggml_is_contiguous(x_f32)) {
        x_f32 = ggml_cont(ctx, x_f32);
    }
    if (!ggml_is_contiguous(ids_i32)) {
        ids_i32 = ggml_cont(ctx, ids_i32);
    }
    if (scale_as) {
        if (!ggml_is_contiguous(scale_as)) {
            scale_as = ggml_cont(ctx, scale_as);
        }
        ggml_tensor * args[3] = { x_f32, ids_i32, scale_as };
        return ggml_custom_4d(
            ctx, GGML_TYPE_F32,
            op_ctx->weight->m, ids_i32->ne[0], ids_i32->ne[1], 1,
            args, 3, &custom_q40_mul_mat_id_fn, GGML_N_TASKS_MAX, op_ctx);
    }
    ggml_tensor * args[2] = { x_f32, ids_i32 };
    return ggml_custom_4d(
        ctx, GGML_TYPE_F32,
        op_ctx->weight->m, ids_i32->ne[0], ids_i32->ne[1], 1,
        args, 2, &custom_q40_mul_mat_id_fn, GGML_N_TASKS_MAX, op_ctx);
}

} // namespace zwaan::native::q40
