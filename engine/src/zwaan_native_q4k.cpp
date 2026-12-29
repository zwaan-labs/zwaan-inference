// Zwaan-Owned Native Q4_K Repacked Tensor Layout & GGML Custom-Op Bridge (D-04 / Z10-Final).
// Zero GGML patches, zero libllama, zero libgomp.

#include "zwaan_native_q4k.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>

namespace zwaan::native::q4k {

namespace {
std::atomic<uint64_t> g_z4k_mul_mat_calls{0};
std::atomic<uint64_t> g_z4k_mul_mat_id_calls{0};
} // namespace

uint64_t z4k_mul_mat_calls() { return g_z4k_mul_mat_calls.load(std::memory_order_relaxed); }
uint64_t z4k_mul_mat_id_calls() { return g_z4k_mul_mat_id_calls.load(std::memory_order_relaxed); }
void reset_z4k_kernel_counters() {
    g_z4k_mul_mat_calls.store(0, std::memory_order_relaxed);
    g_z4k_mul_mat_id_calls.store(0, std::memory_order_relaxed);
}

void pack_q4_k_to_zwaan_8x8(
        const void *       src_raw_q4_k,
        ZwaanBlockQ4_Kx8 * dst_tiles,
        int64_t            k,
        int64_t            m) {
    if (!src_raw_q4_k || !dst_tiles || k <= 0 || m <= 0 ||
        (k % kQ4KBlockSize) != 0 || (m % kQ4KTileRows) != 0) {
        return;
    }
    const int64_t nb = k / kQ4KBlockSize;
    const int64_t n_tiles_m = m / kQ4KTileRows;
    const auto * src = static_cast<const RawBlockQ4_K *>(src_raw_q4_k);

    for (int64_t tm = 0; tm < n_tiles_m; ++tm) {
        const RawBlockQ4_K * row_base = src + (tm * kQ4KTileRows) * nb;
        ZwaanBlockQ4_Kx8 * tile_base  = dst_tiles + tm * nb;
        for (int64_t b = 0; b < nb; ++b) {
            ZwaanBlockQ4_Kx8 & dst = tile_base[b];
            for (int r = 0; r < kQ4KTileRows; ++r) {
                const RawBlockQ4_K & sb = row_base[r * nb + b];
                dst.d[r]    = sb.d;
                dst.dmin[r] = sb.dmin;
                for (int s = 0; s < kQ4KSubBlocks; ++s) {
                    uint8_t sc_s = 0, mn_s = 0;
                    decode_scale_min_k4(s, sb.scales, sc_s, mn_s);
                    dst.sc[s][r] = sc_s;
                    dst.mn[s][r] = mn_s;
                }
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * sqs = sb.qs + pair * 32;
                    uint8_t * dqs = dst.qs + pair * 256;
                    for (int g = 0; g < 8; ++g) {
                        std::memcpy(dqs + g * 32 + r * 4, sqs + g * 4, 4);
                    }
                }
            }
        }
    }
}

void unpack_zwaan_8x8_to_q4_k(
        const ZwaanBlockQ4_Kx8 * src_tiles,
        void *                   dst_raw_q4_k,
        int64_t                  k,
        int64_t                  m) {
    if (!src_tiles || !dst_raw_q4_k || k <= 0 || m <= 0 ||
        (k % kQ4KBlockSize) != 0 || (m % kQ4KTileRows) != 0) {
        return;
    }
    const int64_t nb = k / kQ4KBlockSize;
    const int64_t n_tiles_m = m / kQ4KTileRows;
    auto * dst = static_cast<RawBlockQ4_K *>(dst_raw_q4_k);

    for (int64_t tm = 0; tm < n_tiles_m; ++tm) {
        RawBlockQ4_K * row_base = dst + (tm * kQ4KTileRows) * nb;
        const ZwaanBlockQ4_Kx8 * tile_base = src_tiles + tm * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const ZwaanBlockQ4_Kx8 & src = tile_base[b];
            for (int r = 0; r < kQ4KTileRows; ++r) {
                RawBlockQ4_K & db = row_base[r * nb + b];
                db.d    = src.d[r];
                db.dmin = src.dmin[r];
                uint8_t sc_r[kQ4KSubBlocks], mn_r[kQ4KSubBlocks];
                for (int s = 0; s < kQ4KSubBlocks; ++s) {
                    sc_r[s] = src.sc[s][r];
                    mn_r[s] = src.mn[s][r];
                }
                encode_scale_min_k4(sc_r, mn_r, db.scales);
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * sqs = src.qs + pair * 256;
                    uint8_t * dqs = db.qs + pair * 32;
                    for (int g = 0; g < 8; ++g) {
                        std::memcpy(dqs + g * 4, sqs + g * 32 + r * 4, 4);
                    }
                }
            }
        }
    }
}

void quantize_f32_to_zwaan_q8_k_isa(
        const float *    src,
        ZwaanBlockQ8_K * dst,
        int64_t          k,
        int64_t          n_rows,
        Q4KSimdBackend   backend) {
    switch (backend) {
        case Q4KSimdBackend::Avx512Vnni:
        case Q4KSimdBackend::Avx512:
            quantize_zwaan_q8_k_avx512(src, dst, k, n_rows);
            break;
        case Q4KSimdBackend::Avx2:
            quantize_zwaan_q8_k_avx2(src, dst, k, n_rows);
            break;
        case Q4KSimdBackend::Scalar:
            quantize_zwaan_q8_k_scalar(src, dst, k, n_rows);
            break;
    }
}

void matmul_q4_k_ref_f32(
        const void *  src_raw_q4_k,
        const float * x_f32,
        float *       y_f32,
        int64_t       k,
        int64_t       m,
        int64_t       n_tokens) {
    if (!src_raw_q4_k || !x_f32 || !y_f32 || k <= 0 || m <= 0 || n_tokens <= 0 ||
        (k % kQ4KBlockSize) != 0) {
        return;
    }
    const int64_t nb = k / kQ4KBlockSize;
    const auto * w = static_cast<const RawBlockQ4_K *>(src_raw_q4_k);
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xt = x_f32 + t * k;
        float * yt = y_f32 + t * m;
        for (int64_t r = 0; r < m; ++r) {
            const RawBlockQ4_K * wr = w + r * nb;
            float acc = 0.0f;
            for (int64_t b = 0; b < nb; ++b) {
                const float d    = q40::fp16_bits_to_f32(wr[b].d);
                const float dmin = q40::fp16_bits_to_f32(wr[b].dmin);
                const float * xb = xt + b * kQ4KBlockSize;
                for (int pair = 0; pair < 4; ++pair) {
                    uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                    decode_scale_min_k4(pair * 2 + 0, wr[b].scales, sc0, mn0);
                    decode_scale_min_k4(pair * 2 + 1, wr[b].scales, sc1, mn1);
                    const float d0 = d * static_cast<float>(sc0);
                    const float m0 = dmin * static_cast<float>(mn0);
                    const float d1 = d * static_cast<float>(sc1);
                    const float m1 = dmin * static_cast<float>(mn1);
                    const uint8_t * qs = wr[b].qs + pair * 32;
                    const float * x0 = xb + pair * 64;
                    const float * x1 = x0 + 32;
                    for (int i = 0; i < 32; ++i) {
                        acc += (d0 * static_cast<float>(qs[i] & 0x0Fu) - m0) * x0[i];
                        acc += (d1 * static_cast<float>(qs[i] >> 4)    - m1) * x1[i];
                    }
                }
            }
            yt[r] = acc;
        }
    }
}

void matmul_zwaan_q4_kx8_q8_k_slice(
        const ZwaanBlockQ4_Kx8 * w_tiles,
        const ZwaanBlockQ8_K *   x_q8,
        float *                  y_f32,
        int64_t                  k,
        int64_t                  m,
        int64_t                  n_tokens,
        int64_t                  row_tile_begin,
        int64_t                  row_tile_end,
        Q4KSimdBackend           backend) {
    if (!w_tiles || !x_q8 || !y_f32 || row_tile_begin >= row_tile_end || n_tokens <= 0) {
        return;
    }
    switch (backend) {
        case Q4KSimdBackend::Avx512Vnni:
            matmul_zwaan_q4k_avx512_vnni(w_tiles, x_q8, y_f32, k, m, n_tokens, row_tile_begin, row_tile_end);
            break;
        case Q4KSimdBackend::Avx512:
            matmul_zwaan_q4k_avx512(w_tiles, x_q8, y_f32, k, m, n_tokens, row_tile_begin, row_tile_end);
            break;
        case Q4KSimdBackend::Avx2:
            matmul_zwaan_q4k_avx2(w_tiles, x_q8, y_f32, k, m, n_tokens, row_tile_begin, row_tile_end);
            break;
        case Q4KSimdBackend::Scalar:
            matmul_zwaan_q4k_scalar(w_tiles, x_q8, y_f32, k, m, n_tokens, row_tile_begin, row_tile_end);
            break;
    }
}

bool OwnedQ4KTensor::pack_from_raw(const void * raw_q4_k, int64_t k_dim, int64_t m_dim, int64_t experts) {
    if (!raw_q4_k || k_dim <= 0 || m_dim <= 0 || experts <= 0 ||
        (k_dim % kQ4KBlockSize) != 0 || (m_dim % kQ4KTileRows) != 0) {
        return false;
    }
    const int64_t nb = k_dim / kQ4KBlockSize;
    const int64_t tm = m_dim / kQ4KTileRows;
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    const size_t experts_sz = static_cast<size_t>(experts);
    const size_t tm_sz = static_cast<size_t>(tm);
    const size_t nb_sz = static_cast<size_t>(nb);
    const size_t m_sz = static_cast<size_t>(m_dim);
    if (nb_sz == 0 || tm_sz == 0 ||
        experts_sz > kMaxSz / tm_sz ||
        (experts_sz * tm_sz) > kMaxSz / nb_sz ||
        (experts_sz * tm_sz * nb_sz) > kMaxSz / sizeof(ZwaanBlockQ4_Kx8) ||
        m_sz > kMaxSz / nb_sz ||
        (m_sz * nb_sz) > kMaxSz / static_cast<size_t>(kQ4KRawBytes) ||
        experts_sz > kMaxSz / (m_sz * nb_sz * static_cast<size_t>(kQ4KRawBytes))) {
        return false;
    }
    k = k_dim;
    m = m_dim;
    n_experts = experts;
    tiles.resize(experts_sz * tm_sz * nb_sz);
    const size_t raw_exp_bytes = m_sz * nb_sz * static_cast<size_t>(kQ4KRawBytes);
    const auto * src = static_cast<const uint8_t *>(raw_q4_k);
    for (int64_t e = 0; e < experts; ++e) {
        pack_q4_k_to_zwaan_8x8(
            src + static_cast<size_t>(e) * raw_exp_bytes,
            tiles.data() + static_cast<size_t>(e) * (tm_sz * nb_sz),
            k_dim, m_dim);
    }
    return true;
}

namespace {

void custom_q4k_mul_mat_fn(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<CustomQ4KMatMulCtx *>(userdata);
    const ggml_tensor * a = dst ? dst->src[0] : nullptr;
    if (!ctx || !ctx->weight || !a || !dst || a->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return;
    }
    const int64_t k = ctx->weight->k;
    const int64_t m = ctx->weight->m;
    const int64_t n_tokens = a->ne[1];
    const int64_t nb = k / kQ4KBlockSize;
    const int64_t n_tiles = m / kQ4KTileRows;
    if (nth <= 0 || ith < 0 || ith >= nth || n_tokens <= 0) {
        return;
    }
    if (ith == 0) { g_z4k_mul_mat_calls.fetch_add(1, std::memory_order_relaxed); }
    constexpr int64_t kStackBlocks = 64;
    ZwaanBlockQ8_K stack_q8[kStackBlocks];
    std::vector<ZwaanBlockQ8_K> heap_q8;
    ZwaanBlockQ8_K * q8_ptr = stack_q8;
    const int64_t need = n_tokens * nb;
    if (need > kStackBlocks) {
        heap_q8.resize(static_cast<size_t>(need));
        q8_ptr = heap_q8.data();
    }
    quantize_f32_to_zwaan_q8_k_isa(static_cast<const float *>(a->data), q8_ptr, k, n_tokens, ctx->backend);

    const int64_t per_t = (n_tiles + nth - 1) / nth;
    const int64_t beg   = std::min<int64_t>(n_tiles, ith * per_t);
    const int64_t end   = std::min<int64_t>(n_tiles, beg + per_t);
    if (beg < end) {
        matmul_zwaan_q4_kx8_q8_k_slice(
            ctx->weight->tiles.data(), q8_ptr, static_cast<float *>(dst->data),
            k, m, n_tokens, beg, end, ctx->backend);
    }
}

void apply_scale_slice_k(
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
            return q40::fp16_bits_to_f32(static_cast<const uint16_t *>(scale_as->data)[idx]);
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

void custom_q4k_mul_mat_id_fn(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<CustomQ4KMatMulCtx *>(userdata);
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
    const int64_t nb = k / kQ4KBlockSize;
    const int64_t n_tiles = m / kQ4KTileRows;
    const int64_t n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t total_jobs = n_tokens * n_used;
    if (nth <= 0 || ith < 0 || ith >= nth || total_jobs <= 0) { return; }
    if (ith == 0) { g_z4k_mul_mat_id_calls.fetch_add(1, std::memory_order_relaxed); }

    constexpr int64_t kStackBlocks = 64;
    ZwaanBlockQ8_K stack_q8[kStackBlocks];
    std::vector<ZwaanBlockQ8_K> heap_q8;
    ZwaanBlockQ8_K * q8_ptr = stack_q8;
    if (nb > kStackBlocks) {
        heap_q8.resize(static_cast<size_t>(nb));
        q8_ptr = heap_q8.data();
    }

    const int32_t * ids_p = static_cast<const int32_t *>(ids->data);
    const float * x_base = static_cast<const float *>(x->data);
    float * y_base = static_cast<float *>(dst->data);
    const bool x_has_slot_dim = (x->ne[1] == n_used && x->ne[2] == n_tokens);

    if (total_jobs < nth) {
        const int64_t per_t = (n_tiles + nth - 1) / nth;
        const int64_t beg   = std::min<int64_t>(n_tiles, ith * per_t);
        const int64_t end   = std::min<int64_t>(n_tiles, beg + per_t);
        if (beg >= end) { return; }
        const int64_t row_beg = beg * kQ4KTileRows;
        const int64_t row_end = end * kQ4KTileRows;
        int64_t last_tok = -1;
        for (int64_t job = 0; job < total_jobs; ++job) {
            const int64_t tok  = job / n_used;
            const int64_t slot = job % n_used;
            const int32_t eid  = ids_p[tok * n_used + slot];
            float * y_job = y_base + job * m;
            if (eid < 0 || eid >= n_exp) {
                std::memset(y_job + row_beg, 0, static_cast<size_t>(row_end - row_beg) * sizeof(float));
                continue;
            }
            if (x_has_slot_dim || tok != last_tok) {
                const float * x_row = x_has_slot_dim ? (x_base + job * k) : (x_base + tok * k);
                quantize_f32_to_zwaan_q8_k_isa(x_row, q8_ptr, k, 1, ctx->backend);
                last_tok = tok;
            }
            matmul_zwaan_q4_kx8_q8_k_slice(
                ctx->weight->expert_tiles(eid), q8_ptr, y_job,
                k, m, 1, beg, end, ctx->backend);
            apply_scale_slice_k(scale_as, y_job, eid, m, n_exp, row_beg, row_end);
        }
        return;
    }

    int64_t last_tok = -1;
    for (int64_t job = ith; job < total_jobs; job += nth) {
        const int64_t tok  = job / n_used;
        const int64_t slot = job % n_used;
        const int32_t eid  = ids_p[tok * n_used + slot];
        float * y_job = y_base + job * m;
        if (eid < 0 || eid >= n_exp) {
            std::memset(y_job, 0, static_cast<size_t>(m) * sizeof(float));
            continue;
        }
        if (x_has_slot_dim || tok != last_tok) {
            const float * x_row = x_has_slot_dim ? (x_base + job * k) : (x_base + tok * k);
            quantize_f32_to_zwaan_q8_k_isa(x_row, q8_ptr, k, 1, ctx->backend);
            last_tok = tok;
        }
        matmul_zwaan_q4_kx8_q8_k_slice(
            ctx->weight->expert_tiles(eid), q8_ptr, y_job,
            k, m, 1, 0, n_tiles, ctx->backend);
        apply_scale_slice_k(scale_as, y_job, eid, m, n_exp, 0, m);
    }
}

} // namespace

ggml_tensor * build_zwaan_q4k_custom_mul_mat(
        ggml_context *       ctx,
        ggml_tensor *        x_f32,
        CustomQ4KMatMulCtx * op_ctx) {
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
        args, 1, &custom_q4k_mul_mat_fn, GGML_N_TASKS_MAX, op_ctx);
}

ggml_tensor * build_zwaan_q4k_custom_mul_mat_id(
        ggml_context *       ctx,
        ggml_tensor *        x_f32,
        ggml_tensor *        ids_i32,
        CustomQ4KMatMulCtx * op_ctx,
        ggml_tensor *        scale_as) {
    if (!ctx || !x_f32 || !ids_i32 || !op_ctx || !op_ctx->weight ||
        x_f32->type != GGML_TYPE_F32 || ids_i32->type != GGML_TYPE_I32) {
        return nullptr;
    }
    if (scale_as && scale_as->type != GGML_TYPE_F32 && scale_as->type != GGML_TYPE_F16) {
        return nullptr;
    }
    if (!ggml_is_contiguous(x_f32)) { x_f32 = ggml_cont(ctx, x_f32); }
    if (!ggml_is_contiguous(ids_i32)) { ids_i32 = ggml_cont(ctx, ids_i32); }
    if (scale_as) {
        if (!ggml_is_contiguous(scale_as)) { scale_as = ggml_cont(ctx, scale_as); }
        ggml_tensor * args[3] = { x_f32, ids_i32, scale_as };
        return ggml_custom_4d(
            ctx, GGML_TYPE_F32,
            op_ctx->weight->m, ids_i32->ne[0], ids_i32->ne[1], 1,
            args, 3, &custom_q4k_mul_mat_id_fn, GGML_N_TASKS_MAX, op_ctx);
    }
    ggml_tensor * args[2] = { x_f32, ids_i32 };
    return ggml_custom_4d(
        ctx, GGML_TYPE_F32,
        op_ctx->weight->m, ids_i32->ne[0], ids_i32->ne[1], 1,
        args, 2, &custom_q4k_mul_mat_id_fn, GGML_N_TASKS_MAX, op_ctx);
}

} // namespace zwaan::native::q4k
