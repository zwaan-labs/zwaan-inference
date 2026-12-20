// Controlled Research Experiment: Tile-Aligned Contiguous KV vs Unaligned vs Paged KV
// Addresses Benny Labs feedback (Hugging Face topic 194039, post #17, 2026-12-20).
//
// Zero Zwaan runtime dependencies (pure GGML standalone reproducer).
// Does NOT modify production GGML kernels.
//
// Measures:
//   - max_abs error vs offset=0 baseline for every physical row offset in [0..64]
//   - Exact-zero counts for tile alignments {1 (unaligned), 8, 16, 32, 64, 128, 256}
//   - Simulated memory padding overhead % for a batch of realistic sequence lengths
//   - Mean kernel execution time (us) over repeated runs (separating FA vs STD)

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

float det_val(int64_t idx, float scale) {
    uint64_t x = static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    const double u = static_cast<double>(x & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
    return static_cast<float>((u * 2.0 - 1.0) * scale);
}

int32_t align_up(int32_t v, int32_t a) {
    return (a <= 1) ? v : (((v + a - 1) / a) * a);
}

double padding_overhead_pct(const std::vector<int32_t> & lens, int32_t tile) {
    int64_t raw = 0, padded = 0;
    for (int32_t l : lens) {
        raw += l;
        padded += align_up(l, tile);
    }
    return raw > 0 ? (100.0 * static_cast<double>(padded - raw) / static_cast<double>(raw)) : 0.0;
}

struct SweepResult {
    int32_t exact_zeros_all = 0;
    int32_t total_offsets   = 0;
    float   worst_unaligned = 0.0f;
    int32_t worst_off       = -1;
    float   worst_align[7]  = {}; // for {1, 8, 16, 32, 64, 128, 256}
    int32_t exact_align[7]  = {};
    int32_t count_align[7]  = {};
    double  mean_us         = 0.0;
};

SweepResult run_sweep(
        ggml_backend_t be,
        bool           use_fa,
        int32_t        head_dim,
        int32_t        n_head,
        int32_t        n_head_kv,
        int32_t        n_q,
        int32_t        n_kv,
        int32_t        seq_len,
        bool           paged_b16_scatter) {
    SweepResult sr{};
    const int32_t aligns[7] = {1, 8, 16, 32, 64, 128, 256};

    std::vector<float> q_data(static_cast<size_t>(head_dim * n_q * n_head));
    for (size_t i = 0; i < q_data.size(); ++i) { q_data[i] = det_val(static_cast<int64_t>(i + 1), 0.5f); }

    std::vector<ggml_fp16_t> k_seq(static_cast<size_t>(head_dim * seq_len * n_head_kv));
    std::vector<ggml_fp16_t> v_seq(static_cast<size_t>(head_dim * seq_len * n_head_kv));
    for (size_t i = 0; i < k_seq.size(); ++i) {
        k_seq[i] = ggml_fp32_to_fp16(det_val(static_cast<int64_t>(i + 100001), 0.5f));
        v_seq[i] = ggml_fp32_to_fp16(det_val(static_cast<int64_t>(i + 200001), 0.5f));
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int32_t max_off = std::min<int32_t>(64, n_kv - seq_len);
    std::vector<int32_t> offsets;
    for (int32_t o = 0; o <= max_off; ++o) { offsets.push_back(o); }
    for (int32_t extra : {96, 128, 192, 240, 248, 256}) {
        if (extra + seq_len <= n_kv && extra > max_off) { offsets.push_back(extra); }
    }

    std::vector<float> base_out;
    double total_us = 0.0;
    int32_t timed_iters = 0;

    // Build reusable graph per offset
    for (int32_t off : offsets) {
        const int32_t phys_off = paged_b16_scatter ? align_up(off, 16) : off;
        if (phys_off + seq_len > n_kv) { continue; }
        ggml_init_params gp{ggml_tensor_overhead() * 64 + ggml_graph_overhead() + 8192, nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(ctx);

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_q, n_head, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv, n_head_kv, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head_dim, n_kv, n_head_kv, 1);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, use_fa ? GGML_TYPE_F16 : GGML_TYPE_F32, n_kv, n_q, 1, 1);

        ggml_tensor * out = nullptr;
        if (use_fa) {
            out = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
        } else {
            ggml_tensor * kq = ggml_mul_mat(ctx, k, q);
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, m, scale, 0.0f);
            ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, v));
            out = ggml_mul_mat(ctx, vt, kq);
        }
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));

        // Zero entire K/V then scatter identical logical sequence starting at `phys_off`
        std::vector<ggml_fp16_t> k_buf(static_cast<size_t>(head_dim * n_kv * n_head_kv), ggml_fp32_to_fp16(0.0f));
        std::vector<ggml_fp16_t> v_buf(static_cast<size_t>(head_dim * n_kv * n_head_kv), ggml_fp32_to_fp16(0.0f));
        for (int32_t h = 0; h < n_head_kv; ++h) {
            for (int32_t r = 0; r < seq_len; ++r) {
                const size_t src_i = static_cast<size_t>((h * seq_len + r) * head_dim);
                const size_t dst_i = static_cast<size_t>((h * n_kv + phys_off + r) * head_dim);
                std::memcpy(k_buf.data() + dst_i, k_seq.data() + src_i, static_cast<size_t>(head_dim) * sizeof(ggml_fp16_t));
                std::memcpy(v_buf.data() + dst_i, v_seq.data() + src_i, static_cast<size_t>(head_dim) * sizeof(ggml_fp16_t));
            }
        }
        ggml_backend_tensor_set(k, k_buf.data(), 0, k_buf.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(v, v_buf.data(), 0, v_buf.size() * sizeof(ggml_fp16_t));

        const ggml_fp16_t h_zero = 0x0000u;
        const ggml_fp16_t h_ninf = 0xFC00u;
        if (use_fa) {
            std::vector<ggml_fp16_t> m_buf(static_cast<size_t>(n_kv * n_q), h_ninf);
            for (int32_t qi = 0; qi < n_q; ++qi) {
                for (int32_t r = 0; r < seq_len; ++r) {
                    m_buf[static_cast<size_t>(qi * n_kv + phys_off + r)] = h_zero;
                }
            }
            ggml_backend_tensor_set(m, m_buf.data(), 0, m_buf.size() * sizeof(ggml_fp16_t));
        } else {
            std::vector<float> m_buf(static_cast<size_t>(n_kv * n_q), -INFINITY);
            for (int32_t qi = 0; qi < n_q; ++qi) {
                for (int32_t r = 0; r < seq_len; ++r) {
                    m_buf[static_cast<size_t>(qi * n_kv + phys_off + r)] = 0.0f;
                }
            }
            ggml_backend_tensor_set(m, m_buf.data(), 0, m_buf.size() * sizeof(float));
        }

        // Warmup + timed compute
        ggml_backend_graph_compute(be, gf);
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        total_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        timed_iters++;

        std::vector<float> out_buf(static_cast<size_t>(ggml_nelements(out)));
        ggml_backend_tensor_get(out, out_buf.data(), 0, out_buf.size() * sizeof(float));
        if (base_out.empty()) {
            base_out = std::move(out_buf);
        } else {
            float mx = 0.0f;
            for (size_t i = 0; i < base_out.size(); ++i) {
                mx = std::max(mx, std::fabs(out_buf[i] - base_out[i]));
            }
            sr.total_offsets++;
            if (mx == 0.0f) { sr.exact_zeros_all++; }
            if (mx > sr.worst_unaligned) { sr.worst_unaligned = mx; sr.worst_off = off; }
            for (int a = 0; a < 7; ++a) {
                if ((off % aligns[a]) == 0) {
                    sr.count_align[a]++;
                    if (mx == 0.0f) { sr.exact_align[a]++; }
                    sr.worst_align[a] = std::max(sr.worst_align[a], mx);
                }
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    sr.mean_us = timed_iters > 0 ? (total_us / timed_iters) : 0.0;
    return sr;
}

} // namespace

int main() {
    if (const char * d = std::getenv("ZWAAN_GGML_BIN"); d && d[0]) {
        ggml_backend_load_all_from_path(d);
    } else {
        ggml_backend_load_all();
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    const char * label = "GPU";
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        label = "CPU";
    }
    if (!dev) { std::fprintf(stderr, "no backend\n"); return 1; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    std::printf("# Tile-Aligned Contiguous KV Experiment (%s: %s)\n", label, ggml_backend_dev_name(dev));

    const std::vector<int32_t> batch_lens = {5, 13, 37, 64, 129, 200, 311, 505};
    std::printf("# Padding overhead by realistic sequence-length distribution:\n");
    auto make_dist = [](int kind, int n) {
        std::vector<int32_t> v;
        v.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const float u = (det_val(static_cast<int64_t>(kind * 10000 + i + 1), 1.0f) + 1.0f) * 0.5f;
            if (kind == 0) { v.push_back(8 + static_cast<int32_t>(u * 56.0f)); } // Short chat U[8,64]
            else if (kind == 1) { v.push_back((i & 1) ? (384 + static_cast<int32_t>(u * 384.0f)) : (16 + static_cast<int32_t>(u * 32.0f))); } // Bimodal RAG
            else if (kind == 2) { v.push_back(std::max<int32_t>(4, static_cast<int32_t>(4.0f * std::pow(256.0f, u)))); } // Log-uniform / long-tail [4,1024]
            else { v.push_back(1 + static_cast<int32_t>(u * 1023.0f)); } // Uniform [1,1024]
        }
        return v;
    };
    const char * dist_names[5] = {"canary_8", "short_chat_64", "bimodal_rag_64", "longtail_64", "uniform_1k_64"};
    std::printf("\n| Distribution | t=8 | t=16 | t=32 | t=64 | t=128 | t=256 |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|\n");
    for (int d = 0; d < 5; ++d) {
        const auto lens = (d == 0) ? batch_lens : make_dist(d - 1, 64);
        std::printf("| %s | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% |\n",
                    dist_names[d],
                    padding_overhead_pct(lens, 8), padding_overhead_pct(lens, 16),
                    padding_overhead_pct(lens, 32), padding_overhead_pct(lens, 64),
                    padding_overhead_pct(lens, 128), padding_overhead_pct(lens, 256));
    }

    struct Shape { int32_t hd, nh, nkv_h, nq, nkv, seq; };
    const Shape shapes[] = {
        {64,  14, 2, 1,  256, 5},
        {64,  14, 2, 3,  256, 5},
        {64,  14, 2, 15, 256, 5},
        {64,  14, 2, 3,  512, 6},
        {128, 16, 8, 3,  512, 6},
        {128, 8,  2, 3,  512, 6},
        {256, 4,  1, 3,  512, 6},
    };
    const int32_t aligns[7] = {1, 8, 16, 32, 64, 128, 256};

    std::printf("\n| Mode | hd | nh/nkv | n_q | n_kv | seq | exact/tot | worst_unalign | a=8 | a=16 | a=32 | a=64 | a=256 | mean_us |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (const auto & sh : shapes) {
        for (int mode = 0; mode < 3; ++mode) {
            const bool use_fa = (mode != 1);
            const bool paged16 = (mode == 2);
            const char * mname = (mode == 0) ? "FA_contig" : (mode == 1 ? "STD_contig" : "FA_align16");
            auto sr = run_sweep(be, use_fa, sh.hd, sh.nh, sh.nkv_h, sh.nq, sh.nkv, sh.seq, paged16);
            std::printf("| %s | %d | %d/%d | %d | %d | %d | %d/%d | %.3e (o=%d) | %.3e | %.3e | %.3e | %.3e | %.3e | %.1f |\n",
                        mname, sh.hd, sh.nh, sh.nkv_h, sh.nq, sh.nkv, sh.seq,
                        sr.exact_zeros_all, sr.total_offsets,
                        sr.worst_unaligned, sr.worst_off,
                        sr.worst_align[1], sr.worst_align[2], sr.worst_align[3],
                        sr.worst_align[4], sr.worst_align[6], sr.mean_us);
            (void)aligns;
        }
    }

    // Batch-permutation check: 4 sequences {13, 37, 7, 25} placed in reversed order at tile boundaries {1, 8, 16, 32}.
    std::printf("\n# Batch permutation max_abs (FA, hd=64, 14/2, n_q=1, n_kv=256, seqs={13,37,7,25} vs reversed):\n");
    for (int32_t tile : {1, 8, 16, 32}) {
        const int32_t fwd[4] = {13, 37, 7, 25};
        const int32_t rev[4] = {25, 7, 37, 13};
        const int32_t n_kv = 256, hd = 64, nh = 14, nkv_h = 2;
        auto eval_target = [&](const int32_t order[4], int target_len) -> std::vector<float> {
            int32_t off = 0, target_off = 0;
            for (int k = 0; k < 4; ++k) {
                if (order[k] == target_len) { target_off = off; }
                off += align_up(order[k], tile);
            }
            ggml_init_params gp{ggml_tensor_overhead() * 32 + ggml_graph_overhead() + 4096, nullptr, true};
            ggml_context * ctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, 1, nh, 1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, n_kv, nkv_h, 1);
            ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, n_kv, nkv_h, 1);
            ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt(static_cast<float>(hd)), 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            std::vector<float> qd(static_cast<size_t>(hd * nh));
            for (size_t i = 0; i < qd.size(); ++i) qd[i] = det_val(static_cast<int64_t>(i + 77), 0.5f);
            ggml_backend_tensor_set(q, qd.data(), 0, qd.size() * sizeof(float));
            std::vector<ggml_fp16_t> kb(static_cast<size_t>(hd * n_kv * nkv_h), 0);
            std::vector<ggml_fp16_t> vb(static_cast<size_t>(hd * n_kv * nkv_h), 0);
            for (int h = 0; h < nkv_h; ++h) {
                for (int r = 0; r < target_len; ++r) {
                    for (int c = 0; c < hd; ++c) {
                        const size_t di = static_cast<size_t>((h * n_kv + target_off + r) * hd + c);
                        kb[di] = ggml_fp32_to_fp16(det_val(static_cast<int64_t>(h * 10000 + r * hd + c + 1), 0.5f));
                        vb[di] = ggml_fp32_to_fp16(det_val(static_cast<int64_t>(h * 10000 + r * hd + c + 50001), 0.5f));
                    }
                }
            }
            ggml_backend_tensor_set(k, kb.data(), 0, kb.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(v, vb.data(), 0, vb.size() * sizeof(ggml_fp16_t));
            std::vector<ggml_fp16_t> mb(static_cast<size_t>(n_kv), 0xFC00u);
            for (int r = 0; r < target_len; ++r) mb[static_cast<size_t>(target_off + r)] = 0x0000u;
            ggml_backend_tensor_set(m, mb.data(), 0, mb.size() * sizeof(ggml_fp16_t));
            ggml_backend_graph_compute(be, gf);
            std::vector<float> res(static_cast<size_t>(ggml_nelements(out)));
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };
        float worst = 0.0f;
        for (int tlen : {13, 37, 7, 25}) {
            auto a = eval_target(fwd, tlen);
            auto b = eval_target(rev, tlen);
            for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
        }
        std::printf("#   perm_tile=%2d: worst_max_abs=%.6e\n", tile, worst);
    }
    ggml_backend_free(be);
    return 0;
}
