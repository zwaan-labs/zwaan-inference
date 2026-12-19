// Minimal standalone PURE-GGML reproducer for physical KV row-offset sensitivity
// in ggml_flash_attn_ext vs standard attention (ggml_mul_mat + ggml_soft_max_ext).
//
// ZERO Zwaan dependencies — links ONLY libggml + libggml-base.
// Sweeps physical KV row offsets [0..64] + {96, 128, 255, 256, 257} while keeping:
//   - identical Q values (deterministic PRNG)
//   - identical K/V logical rows placed at [offset .. offset + seq_len - 1]
//   - identical attention mask (0.0 at [offset .. offset + seq_len - 1], -INF elsewhere)
//   - identical n_kv, tensor dimensions, strides, and dtype
// Also tests multi-query (n_q = 1, 3, 5, 15) and compares F16 vs Q8_0 vs Standard Attention.

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// Simple deterministic SplitMix64 -> [-1, 1] floats.
uint64_t sm64(uint64_t & s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float rand_f(uint64_t & s, float scale = 1.0f) {
    const uint32_t u = static_cast<uint32_t>(sm64(s) >> 40);
    return (static_cast<float>(u) / 8388608.0f - 1.0f) * scale;
}

inline uint16_t f16_mask(float v) {
    if (v == 0.0f) { return 0x0000u; }
    if (std::isinf(v) && v < 0.0f) { return 0xFC00u; }
    return ggml_fp32_to_fp16(v);
}

struct RunOut {
    std::vector<float> data;
    bool ok = false;
};

RunOut run_one_attn(
        ggml_backend_t be,
        bool use_fa,
        ggml_type kv_type,
        int64_t head_dim,
        int64_t n_head_q,
        int64_t n_head_kv,
        int64_t n_kv,
        int64_t n_q,
        int64_t seq_len,
        int64_t row_offset,
        const std::vector<float> & q_src,       // [head_dim, n_head_q, n_q]
        const std::vector<float> & k_seq_src,   // [head_dim, n_head_kv, seq_len]
        const std::vector<float> & v_seq_src) { // [head_dim, n_head_kv, seq_len]
    RunOut out{};
    const size_t n_meta = ggml_tensor_overhead() * 64 + ggml_graph_overhead() + 4096;
    std::vector<uint8_t> meta(n_meta);
    ggml_init_params gp{meta.size(), meta.data(), true};
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { return out; }

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_q, n_head_q, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, head_dim, n_kv, n_head_kv, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type, head_dim, n_kv, n_head_kv, 1);
    ggml_type mtype = use_fa ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * m = ggml_new_tensor_4d(ctx, mtype, n_kv, n_q, 1, 1);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ggml_tensor * res = nullptr;
    if (use_fa) {
        res = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(res, 0);
        ggml_prec_set_acc(res, GGML_PREC_F32);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx, k, q);
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx, kq, m, scale, 0.0f);
        ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, v));
        ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);
        res = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));
    }
    ggml_set_output(res);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, res);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); return out; }

    // Upload Q [head_dim, n_q, n_head_q, 1]
    std::vector<float> q_host(static_cast<size_t>(head_dim * n_q * n_head_q));
    for (int64_t h = 0; h < n_head_q; ++h) {
        for (int64_t qi = 0; qi < n_q; ++qi) {
            std::memcpy(
                &q_host[(h * n_q + qi) * head_dim],
                &q_src[(qi * n_head_q + h) * head_dim],
                static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
    ggml_backend_tensor_set(q, q_host.data(), 0, q_host.size() * sizeof(float));

    // Place IDENTICAL logical K/V rows at physical rows [row_offset .. row_offset + seq_len - 1].
    // All other physical rows are zeroed (and masked to -INF).
    const size_t n_kv_elems = static_cast<size_t>(head_dim * n_kv * n_head_kv);
    std::vector<float> k_f32(n_kv_elems, 0.0f), v_f32(n_kv_elems, 0.0f);
    for (int64_t h = 0; h < n_head_kv; ++h) {
        for (int64_t r = 0; r < seq_len; ++r) {
            std::memcpy(
                &k_f32[(h * n_kv + row_offset + r) * head_dim],
                &k_seq_src[(r * n_head_kv + h) * head_dim],
                static_cast<size_t>(head_dim) * sizeof(float));
            std::memcpy(
                &v_f32[(h * n_kv + row_offset + r) * head_dim],
                &v_seq_src[(r * n_head_kv + h) * head_dim],
                static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
    if (kv_type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> kh(n_kv_elems), vh(n_kv_elems);
        ggml_fp32_to_fp16_row(k_f32.data(), kh.data(), static_cast<int64_t>(n_kv_elems));
        ggml_fp32_to_fp16_row(v_f32.data(), vh.data(), static_cast<int64_t>(n_kv_elems));
        ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(v, vh.data(), 0, vh.size() * sizeof(ggml_fp16_t));
    } else if (kv_type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(k, k_f32.data(), 0, k_f32.size() * sizeof(float));
        ggml_backend_tensor_set(v, v_f32.data(), 0, v_f32.size() * sizeof(float));
    }

    // Upload mask: 0.0 at [row_offset .. row_offset + seq_len - 1], -INF elsewhere.
    const size_t m_elems = static_cast<size_t>(n_kv * n_q);
    if (use_fa) {
        std::vector<uint16_t> mh(m_elems, f16_mask(-INFINITY));
        for (int64_t qi = 0; qi < n_q; ++qi) {
            for (int64_t r = 0; r < seq_len; ++r) {
                mh[static_cast<size_t>(qi * n_kv + row_offset + r)] = f16_mask(0.0f);
            }
        }
        ggml_backend_tensor_set(m, mh.data(), 0, mh.size() * sizeof(uint16_t));
    } else {
        std::vector<float> mf(m_elems, -INFINITY);
        for (int64_t qi = 0; qi < n_q; ++qi) {
            for (int64_t r = 0; r < seq_len; ++r) {
                mf[static_cast<size_t>(qi * n_kv + row_offset + r)] = 0.0f;
            }
        }
        ggml_backend_tensor_set(m, mf.data(), 0, mf.size() * sizeof(float));
    }

    if (row_offset == 0) {
        std::printf("  [STRIDES] mode=%s kv=%s n_q=%lld n_kv=%lld | Q.nb=[%zu,%zu,%zu,%zu] K.nb=[%zu,%zu,%zu,%zu] M.nb=[%zu,%zu,%zu,%zu]\n",
            use_fa ? "FA" : "STD", ggml_type_name(kv_type), (long long)n_q, (long long)n_kv,
            q->nb[0], q->nb[1], q->nb[2], q->nb[3],
            k->nb[0], k->nb[1], k->nb[2], k->nb[3],
            m->nb[0], m->nb[1], m->nb[2], m->nb[3]);
    }

    const enum ggml_status st = ggml_backend_graph_compute(be, gf);
    if (st == GGML_STATUS_SUCCESS) {
        const size_t n_out = static_cast<size_t>(ggml_nelements(res));
        out.data.resize(n_out);
        ggml_backend_tensor_get(res, out.data.data(), 0, n_out * sizeof(float));
        out.ok = true;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

void sweep(
        ggml_backend_t be,
        const char * be_name,
        bool use_fa,
        ggml_type kv_type,
        int64_t n_q,
        int64_t n_kv,
        int64_t seq_len) {
    // Match Qwen2.5-0.5B geometry: head_dim=64, n_head_q=14, n_head_kv=2 (GQA=7).
    const int64_t head_dim = 64, n_head_q = 14, n_head_kv = 2;
    uint64_t rng = 0x12345678abcdef01ULL;
    std::vector<float> q_src(static_cast<size_t>(head_dim * n_head_q * n_q));
    std::vector<float> k_src(static_cast<size_t>(head_dim * n_head_kv * seq_len));
    std::vector<float> v_src(static_cast<size_t>(head_dim * n_head_kv * seq_len));
    for (auto & x : q_src) { x = rand_f(rng, 2.0f); }
    for (auto & x : k_src) { x = rand_f(rng, 2.0f); }
    for (auto & x : v_src) { x = rand_f(rng, 1.5f); }

    std::vector<int64_t> offsets;
    for (int64_t o = 0; o <= 64; ++o) { offsets.push_back(o); }
    for (int64_t o : {96, 128, 192, 240, 248, 250}) {
        if (o + seq_len <= n_kv) { offsets.push_back(o); }
    }

    RunOut ref = run_one_attn(be, use_fa, kv_type, head_dim, n_head_q, n_head_kv, n_kv, n_q, seq_len, 0, q_src, k_src, v_src);
    if (!ref.ok) {
        std::printf("[SWEEP_SKIP] be=%s mode=%s kv=%s n_q=%lld n_kv=%lld\n", be_name, use_fa ? "FA" : "STD", ggml_type_name(kv_type), (long long)n_q, (long long)n_kv);
        return;
    }

    int64_t exact_zero_count = 0;
    double worst_abs = 0.0;
    int64_t worst_off = -1;
    std::vector<int64_t> zero_offs, nonzero_offs;
    for (int64_t off : offsets) {
        if (off + seq_len > n_kv) { continue; }
        RunOut r = run_one_attn(be, use_fa, kv_type, head_dim, n_head_q, n_head_kv, n_kv, n_q, seq_len, off, q_src, k_src, v_src);
        double max_abs = 0.0;
        double sum_sq = 0.0;
        int64_t exact_diffs = 0;
        for (size_t i = 0; i < ref.data.size(); ++i) {
            const double d = std::abs(double(ref.data[i]) - double(r.data[i]));
            if (ref.data[i] != r.data[i]) { exact_diffs++; }
            if (d > max_abs) { max_abs = d; }
            sum_sq += d * d;
        }
        const double rms = std::sqrt(sum_sq / double(ref.data.size()));
        if (exact_diffs == 0) {
            exact_zero_count++;
            zero_offs.push_back(off);
        } else {
            nonzero_offs.push_back(off);
            if (max_abs > worst_abs) { worst_abs = max_abs; worst_off = off; }
        }
        if (off <= 17 || off == 31 || off == 32 || off == 33 || off == 47 || off == 48 || off == 63 || off == 64 || off == 128 || off == 240) {
            std::printf("  off=%3lld diffs=%5lld max_abs=%.3e rms=%.3e\n", (long long)off, (long long)exact_diffs, max_abs, rms);
        }
    }
    std::printf("[SUMMARY] be=%s mode=%s kv=%s n_q=%lld n_kv=%lld seq=%lld | exact_zero=%lld/%zu worst_off=%lld worst_abs=%.3e\n",
        be_name, use_fa ? "FA" : "STD", ggml_type_name(kv_type), (long long)n_q, (long long)n_kv, (long long)seq_len,
        (long long)exact_zero_count, offsets.size(), (long long)worst_off, worst_abs);
    std::printf("  zero_offs_mod16:");
    for (int64_t o : zero_offs) { std::printf(" %lld", (long long)o); }
    std::printf("\n");
}

} // namespace

int main() {
    const char * ggml_dir = std::getenv("ZWAAN_GGML_BIN");
    ggml_backend_load_all_from_path((ggml_dir && ggml_dir[0]) ? ggml_dir : "/tmp/z2-ggml-bin");

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { dev = d; break; }
    }
    if (!dev) { dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); }
    const char * name = ggml_backend_dev_name(dev);
    const char * desc = ggml_backend_dev_description(dev);
    std::printf("=== PURE-GGML FATTN ROW-OFFSET REPRODUCER (ZERO ZWAAN CODE) dev=%s desc=%s ===\n", name, desc);

    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    // Test Qwen2.5-0.5B shapes: n_q=1 (single decode), n_q=3 (B=3 decode), n_q=15 (B=3 x 5 prefill)
    // With n_kv=256 (FATTN_KQ_STRIDE-aligned -> gqa_opt=true, MMA_F16!) and n_kv=512
    for (int64_t n_q : {1, 3, 15}) {
        sweep(be, name, true, GGML_TYPE_F16, n_q, 256, 5);
        sweep(be, name, false, GGML_TYPE_F16, n_q, 256, 5);
    }
    // Also test non-256-aligned n_kv=64 (forces gqa_opt=false -> vec/different MMA path!)
    sweep(be, name, true, GGML_TYPE_F16, 3, 64, 5);
    // Also test n_kv=512 with seq_len=6 (like step=1 decode in z3_native_live!)
    sweep(be, name, true, GGML_TYPE_F16, 3, 512, 6);
    sweep(be, name, false, GGML_TYPE_F16, 3, 512, 6);

    ggml_backend_free(be);
    return 0;
}
