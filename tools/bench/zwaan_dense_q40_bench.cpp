// Standalone 2D dense Q4_0 matmul microbenchmark for Wave B Colab pr33386 vs native A/B.
// Compares: (i) unpacked GGML_TYPE_Q4_0, (ii) ZwaanBlockQ4_0x8 custom op, (iii) GGML CPU_REPACK.
// Zero GGML patches, zero libllama, zero libgomp; emits one JSON summary per run.

#include "zwaan_backend_loader.h"
#include "zwaan_native_q40.h"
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

using zwaan::native::ensure_ggml_backends_loaded;
using namespace zwaan::native::q40;

ggml_backend_buffer_type_t find_cpu_repack_buft() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
    auto get_extra = cpu_reg
        ? reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts"))
        : nullptr;
    if (!get_extra) { return nullptr; }
    for (ggml_backend_buffer_type_t * it = get_extra(cpu_dev); it && *it; ++it) {
        const char * bname = ggml_backend_buft_name(*it);
        if (bname && std::strcmp(bname, "CPU_REPACK") == 0) {
            return *it;
        }
    }
    return nullptr;
}

double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return den > 0.0 ? (dot / den) : 0.0;
}

double max_abs_diff(const float * a, const float * b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

double time_graph_ms(ggml_backend_t be, ggml_cgraph * gf, int iters) {
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        return -1.0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            return -1.0;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, iters);
}

struct ShapeCase { int64_t k, m; };

bool bench_one(ggml_backend_t cpu_be, ggml_backend_buffer_type_t repack_buft,
               int64_t k, int64_t m, int64_t n, int iters,
               Q40SimdBackend simd, bool first_entry) {
    std::vector<float> w_f32(static_cast<size_t>(m * k));
    std::vector<float> x_f32(static_cast<size_t>(n * k));
    uint64_t seed = 0x5EED1234ULL ^ static_cast<uint64_t>(k * 131 + m * 17 + n);
    auto rnd = [&]() -> float {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    };
    for (float & v : w_f32) { v = rnd(); }
    for (float & v : x_f32) { v = rnd(); }

    const size_t raw_bytes = ggml_row_size(GGML_TYPE_Q4_0, k) * static_cast<size_t>(m);
    std::vector<uint8_t> raw_q40(raw_bytes);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, w_f32.data(), raw_q40.data(), 0, m, k, nullptr);

    OwnedQ40Tensor owned;
    if (!owned.pack_from_raw(raw_q40.data(), k, m, 1)) { return false; }
    std::vector<ZwaanBlockQ8_0> q8_scratch(static_cast<size_t>(n * (k / kQ40BlockSize)));
    CustomQ40MatMulCtx op_ctx{&owned, simd, q8_scratch.data(), q8_scratch.size()};

    const size_t out_n = static_cast<size_t>(n * m);
    const double flops = 2.0 * static_cast<double>(k) * static_cast<double>(m) * static_cast<double>(n);

    // 1. Unpacked GGML_TYPE_Q4_0 baseline.
    ggml_context * ctx_raw = ggml_init({ggml_tensor_overhead() * 8u, nullptr, true});
    ggml_tensor * w_raw = ggml_new_tensor_2d(ctx_raw, GGML_TYPE_Q4_0, k, m);
    ggml_tensor * x_raw = ggml_new_tensor_2d(ctx_raw, GGML_TYPE_F32, k, n);
    ggml_tensor * y_raw = ggml_mul_mat(ctx_raw, w_raw, x_raw);
    ggml_backend_buffer_t b_raw = ggml_backend_alloc_ctx_tensors(ctx_raw, cpu_be);
    ggml_backend_tensor_set(w_raw, raw_q40.data(), 0, raw_bytes);
    ggml_backend_tensor_set(x_raw, x_f32.data(), 0, x_f32.size() * sizeof(float));
    ggml_context * gctx_raw = ggml_init({ggml_tensor_overhead() * 4u + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph * gf_raw = ggml_new_graph(gctx_raw);
    ggml_build_forward_expand(gf_raw, y_raw);
    const double ms_raw = time_graph_ms(cpu_be, gf_raw, iters);
    std::vector<float> ref_out(out_n);
    ggml_backend_tensor_get(y_raw, ref_out.data(), 0, out_n * sizeof(float));
    ggml_free(gctx_raw);
    ggml_backend_buffer_free(b_raw);
    ggml_free(ctx_raw);

    // 2. ZwaanBlockQ4_0x8 custom op.
    ggml_context * ctx_zw = ggml_init({ggml_tensor_overhead() * 8u, nullptr, true});
    ggml_tensor * x_zw = ggml_new_tensor_2d(ctx_zw, GGML_TYPE_F32, k, n);
    ggml_tensor * y_zw = build_zwaan_q40_custom_mul_mat(ctx_zw, x_zw, &op_ctx);
    ggml_backend_buffer_t b_zw = ggml_backend_alloc_ctx_tensors(ctx_zw, cpu_be);
    ggml_backend_tensor_set(x_zw, x_f32.data(), 0, x_f32.size() * sizeof(float));
    ggml_context * gctx_zw = ggml_init({ggml_tensor_overhead() * 4u + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph * gf_zw = ggml_new_graph(gctx_zw);
    ggml_build_forward_expand(gf_zw, y_zw);
    const double ms_zw = time_graph_ms(cpu_be, gf_zw, iters);
    std::vector<float> zw_out(out_n);
    ggml_backend_tensor_get(y_zw, zw_out.data(), 0, out_n * sizeof(float));
    ggml_free(gctx_zw);
    ggml_backend_buffer_free(b_zw);
    ggml_free(ctx_zw);

    // 3. Unmodified GGML CPU_REPACK (when supported by LD_LIBRARY_PATH backend).
    double ms_rp = -1.0, cos_rp = 0.0, mad_rp = 0.0;
    bool has_rp = false;
    if (repack_buft) {
        ggml_context * ctx_rp = ggml_init({ggml_tensor_overhead() * 8u, nullptr, true});
        ggml_tensor * w_rp = ggml_new_tensor_2d(ctx_rp, GGML_TYPE_Q4_0, k, m);
        ggml_tensor * x_rp = ggml_new_tensor_2d(ctx_rp, GGML_TYPE_F32, k, n);
        ggml_tensor * y_rp = ggml_mul_mat(ctx_rp, w_rp, x_rp);
        ggml_backend_buffer_t bw_rp = ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, w_rp));
        ggml_backend_buffer_t ba_rp = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(cpu_be),
            (x_f32.size() + out_n + 64u) * sizeof(float));
        if (bw_rp && ba_rp &&
            ggml_backend_tensor_alloc(bw_rp, w_rp, ggml_backend_buffer_get_base(bw_rp)) == GGML_STATUS_SUCCESS) {
            uint8_t * ab = static_cast<uint8_t *>(ggml_backend_buffer_get_base(ba_rp));
            ggml_backend_tensor_alloc(ba_rp, x_rp, ab);
            const size_t y_off = ((x_f32.size() * sizeof(float)) + 63u) & ~size_t{63};
            ggml_backend_tensor_alloc(ba_rp, y_rp, ab + y_off);
            ggml_backend_tensor_set(w_rp, raw_q40.data(), 0, raw_bytes);
            ggml_backend_tensor_set(x_rp, x_f32.data(), 0, x_f32.size() * sizeof(float));
            ggml_context * gctx_rp = ggml_init({ggml_tensor_overhead() * 4u + ggml_graph_overhead(), nullptr, true});
            ggml_cgraph * gf_rp = ggml_new_graph(gctx_rp);
            ggml_build_forward_expand(gf_rp, y_rp);
            ms_rp = time_graph_ms(cpu_be, gf_rp, iters);
            std::vector<float> rp_out(out_n);
            ggml_backend_tensor_get(y_rp, rp_out.data(), 0, out_n * sizeof(float));
            cos_rp = cosine_sim(ref_out.data(), rp_out.data(), out_n);
            mad_rp = max_abs_diff(ref_out.data(), rp_out.data(), out_n);
            has_rp = (ms_rp > 0.0);
            ggml_free(gctx_rp);
        }
        if (ba_rp) { ggml_backend_buffer_free(ba_rp); }
        if (bw_rp) { ggml_backend_buffer_free(bw_rp); }
        ggml_free(ctx_rp);
    }

    auto gflops = [&](double ms) { return (ms > 0.0) ? (flops / (ms * 1e6)) : 0.0; };
    std::printf("%s{\"k\":%lld,\"m\":%lld,\"n\":%lld,"
                "\"raw\":{\"ms\":%.4f,\"gflops\":%.2f},"
                "\"zwaan_q40x8\":{\"ms\":%.4f,\"gflops\":%.2f,\"cos\":%.8f,\"mad\":%.6e},"
                "\"ggml_repack\":{\"available\":%s,\"ms\":%.4f,\"gflops\":%.2f,\"cos\":%.8f,\"mad\":%.6e}}",
                first_entry ? "" : ",",
                static_cast<long long>(k), static_cast<long long>(m), static_cast<long long>(n),
                ms_raw, gflops(ms_raw),
                ms_zw, gflops(ms_zw), cosine_sim(ref_out.data(), zw_out.data(), out_n), max_abs_diff(ref_out.data(), zw_out.data(), out_n),
                has_rp ? "true" : "false", has_rp ? ms_rp : 0.0, has_rp ? gflops(ms_rp) : 0.0, cos_rp, mad_rp);
    return ms_raw > 0.0 && ms_zw > 0.0;
}

} // namespace

int main(int argc, char ** argv) {
    bool smoke = false;
    int threads = 2;
    int iters = 15;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke") == 0) { smoke = true; }
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) { threads = std::max(1, std::atoi(argv[++i])); }
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) { iters = std::max(1, std::atoi(argv[++i])); }
    }
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    if (!cpu_be) {
        std::fprintf(stderr, "failed to initialize GGML CPU backend\n");
        return 1;
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto set_nt = cpu_reg
        ? reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads"))
        : nullptr;
    if (set_nt) {
        set_nt(cpu_be, threads);
    }
    ggml_backend_buffer_type_t repack_buft = find_cpu_repack_buft();
    const Q40SimdBackend simd = select_q40_simd_backend();

    const std::vector<ShapeCase> shapes = smoke
        ? std::vector<ShapeCase>{{256, 256}}
        : std::vector<ShapeCase>{{896, 896}, {2048, 2048}, {4096, 4864}};
    const std::vector<int64_t> ns = smoke
        ? std::vector<int64_t>{1, 8}
        : std::vector<int64_t>{1, 8, 32};

    const int eff_iters = smoke ? 3 : iters;
    std::printf("{\"bench\":\"dense_q40\",\"threads\":%d,\"iters\":%d,\"zwaan_simd\":\"%s\",\"repack_available\":%s,\"results\":[",
                threads, eff_iters, q40_simd_backend_name(simd), repack_buft ? "true" : "false");
    bool ok = true;
    bool first = true;
    for (const auto & sc : shapes) {
        for (int64_t n : ns) {
            ok = bench_one(cpu_be, repack_buft, sc.k, sc.m, n, eff_iters, simd, first) && ok;
            first = false;
        }
    }
    std::printf("]}\n");
    ggml_backend_free(cpu_be);
    return ok ? 0 : 1;
}
