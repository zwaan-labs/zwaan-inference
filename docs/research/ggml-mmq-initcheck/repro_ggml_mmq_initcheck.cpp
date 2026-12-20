// Standalone pure-GGML reproducer for mmq.cu src1_q8_1_padding initcheck reads.
// Zero Zwaan dependencies. Compiles against any GGML 1579b02+ backend-DL build.
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-alloc.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t hash_f32_bits(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ULL;
    for (float x : v) {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        h ^= u;
        h *= 1099511628211ULL;
    }
    return h;
}

static bool run_case(ggml_backend_t dev, int K, int N, int B, bool dump_hash, int iters) {
    ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return false;

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, B);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    // Deterministic Q4_0 weights + F32 activations
    std::vector<float> wf((size_t)K * N);
    for (size_t i = 0; i < wf.size(); ++i) {
        wf[i] = 0.02f * std::sin(float((i * 1315423911u) & 0xFFFF) * 0.0001f);
    }
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_Q4_0);
    std::vector<uint8_t> wq(ggml_nbytes(w));
    tr->from_float_ref(wf.data(), wq.data(), (int64_t)K * N);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());

    std::vector<float> xf((size_t)K * B);
    for (size_t i = 0; i < xf.size(); ++i) {
        xf[i] = 0.5f * std::cos(float((i * 2654435761u) & 0xFFFF) * 0.0002f);
    }
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    // Warmup once
    ggml_backend_graph_compute(dev, gf);
    ggml_backend_synchronize(dev);

    // Timed loop if requested
    if (iters > 1) {
        for (int it = 0; it < iters; ++it) {
            ggml_backend_graph_compute(dev, gf);
        }
        ggml_backend_synchronize(dev);
    }

    std::vector<float> out((size_t)N * B);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    int nonfinite = 0;
    for (float v : out) if (!std::isfinite(v)) ++nonfinite;
    if (dump_hash) {
        std::printf("K=%d N=%d B=%d nonfinite=%d fnv64=%016llx y0=%.8f ylast=%.8f\n",
                    K, N, B, nonfinite, (unsigned long long)hash_f32_bits(out),
                    out.front(), out.back());
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return nonfinite == 0;
}

int main(int argc, char ** argv) {
    const char * bdir = std::getenv("ZWAAN_GGML_BIN");
    if (!bdir || !*bdir) bdir = "/tmp/z2-ggml-bin";
    ggml_backend_load_all_from_path(bdir);
    ggml_backend_t dev = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!dev) {
        std::fprintf(stderr, "No GPU backend loaded from %s\n", bdir);
        return 2;
    }
    int only_b = (argc > 1) ? std::atoi(argv[1]) : -1;
    int iters  = (argc > 2) ? std::atoi(argv[2]) : 1;
    // Include Qwen2.5-0.5B shapes (896x896, 896x4864) and Stream-K shapes.
    const std::vector<int> bs = (only_b > 0) ? std::vector<int>{only_b}
                                             : std::vector<int>{1, 5, 15, 16, 17, 31, 32, 33};
    bool ok = true;
    for (int B : bs) {
        ok &= run_case(dev, 896, 896, B, true, iters);
        ok &= run_case(dev, 896, 4864, B, true, iters);
    }
    ggml_backend_free(dev);
    return ok ? 0 : 1;
}
