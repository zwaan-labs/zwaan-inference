// Unit & allocation tests for Z6.4 geometry-driven mixed per-layer KV dtype.
// CPU-only (no GPU lock required).

#include "zwaan_kv_cache.h"
#include "zwaan_kv_policy.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_resolve_policy() {
    // Gemma-4-26B-like: 30 layers, 25 SWA (hd=256), 5 global (hd=512).
    const int64_t n = 30;
    std::vector<int64_t> hdk(n, 256), hdv(n, 256);
    std::vector<int32_t> src(n, -1);
    for (int64_t il = 5; il < n; il += 6) {
        hdk[static_cast<size_t>(il)] = 512;
        hdv[static_cast<size_t>(il)] = 512;
    }
    std::vector<ggml_type> tk, tv;

    uint32_t p = resolve_mixed_kv_dtypes(
        n, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, hdk, hdv, src,
        /*on_gpu=*/true, /*flash_attn=*/true, /*enable_mixed=*/true, tk, tv);
    check(p == 5u, "Gemma-4-26B geometry promotes exactly 5 global layers");
    for (int64_t il = 0; il < n; ++il) {
        const bool global = (il % 6 == 5);
        check(tk[static_cast<size_t>(il)] == (global ? GGML_TYPE_F16 : GGML_TYPE_Q8_0), "per-layer K dtype");
        check(tv[static_cast<size_t>(il)] == (global ? GGML_TYPE_F16 : GGML_TYPE_Q8_0), "per-layer V dtype");
    }

    // Q4_0 promoted on hd>256.
    p = resolve_mixed_kv_dtypes(
        n, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 256, 256, hdk, hdv, src,
        true, true, true, tk, tv);
    check(p == 5u && tk[5] == GGML_TYPE_F16 && tk[0] == GGML_TYPE_Q4_0, "Q4_0 promotes hd=512 only");

    // Disabled when on CPU, FA off, or flag off.
    check(resolve_mixed_kv_dtypes(n, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, hdk, hdv, src,
                                  false, true, true, tk, tv) == 0u, "no promotion on CPU");
    check(resolve_mixed_kv_dtypes(n, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, hdk, hdv, src,
                                  true, false, true, tk, tv) == 0u, "no promotion without FA");
    check(resolve_mixed_kv_dtypes(n, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, hdk, hdv, src,
                                  true, true, false, tk, tv) == 0u, "no promotion when disabled");

    // Asymmetric hd_k=512, hd_v=256 promotes both K and V.
    std::vector<int64_t> ahdk = {256, 512}, ahdv = {256, 256};
    std::vector<int32_t> asrc = {-1, -1};
    p = resolve_mixed_kv_dtypes(2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, ahdk, ahdv, asrc,
                                true, true, true, tk, tv);
    check(p == 1u && tk[1] == GGML_TYPE_F16 && tv[1] == GGML_TYPE_F16 && tk[0] == GGML_TYPE_Q8_0,
          "asymmetric hd_k=512 promotes both K and V");

    // Shared layer inherits source dtype; recurrent layer skipped.
    std::vector<int64_t> shdk = {256, 512, 256, 512, 128};
    std::vector<int64_t> shdv = {256, 512, 256, 512, 128};
    std::vector<int32_t> ssrc = {-1, -1, 0, 1, -2};
    p = resolve_mixed_kv_dtypes(5, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, shdk, shdv, ssrc,
                                true, true, true, tk, tv);
    check(p == 1u, "only owning hd=512 layer counted as promoted");
    check(tk[2] == GGML_TYPE_Q8_0 && tv[2] == GGML_TYPE_Q8_0, "shared SWA inherits Q8_0");
    check(tk[3] == GGML_TYPE_F16 && tv[3] == GGML_TYPE_F16, "shared global inherits F16");
    check(tk[4] == GGML_TYPE_Q8_0 && tv[4] == GGML_TYPE_Q8_0, "recurrent layer untouched");
}

void test_validation() {
    std::string err;
    KvCacheConfig cfg{};
    cfg.n_layers = 4;
    cfg.n_head_kv = 2;
    cfg.head_dim_k = 256;
    cfg.head_dim_v = 256;
    cfg.n_ctx = 512;
    cfg.type_k = GGML_TYPE_Q8_0;
    cfg.type_v = GGML_TYPE_Q8_0;
    cfg.flash_attn = true;
    cfg.head_dim_k_per_layer = {256, 512, 256, 512};
    cfg.head_dim_v_per_layer = {256, 512, 256, 512};
    cfg.kv_source_layer = {-1, -1, 0, 1};
    cfg.type_k_per_layer = {GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F16};
    cfg.type_v_per_layer = {GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F16};
    check(validate_kv_config(cfg, &err), "valid mixed Q8_0+F16 config accepted");

    auto bad_share = cfg;
    bad_share.type_k_per_layer[3] = GGML_TYPE_Q8_0;
    check(!validate_kv_config(bad_share, &err), "shared-layer dtype mismatch rejected");

    auto bad_sz = cfg;
    bad_sz.type_k_per_layer.pop_back();
    check(!validate_kv_config(bad_sz, &err), "type_k_per_layer size mismatch rejected");

    auto bad_f32 = cfg;
    bad_f32.type_k_per_layer[1] = GGML_TYPE_F32;
    check(!validate_kv_config(bad_f32, &err), "F32 per-layer KV with FA rejected");
}

void test_allocate_and_views() {
    ZwaanBufferPool pool;
    NativeKvCache kv;
    std::string err;

    KvCacheConfig cfg{};
    cfg.n_layers = 4;
    cfg.n_head_kv = 2;
    cfg.head_dim_k = 256;
    cfg.head_dim_v = 256;
    cfg.n_ctx = 256;
    cfg.n_seq_max = 1;
    cfg.type_k = GGML_TYPE_Q8_0;
    cfg.type_v = GGML_TYPE_Q8_0;
    cfg.kv_offload = false;
    cfg.flash_attn = true;
    cfg.enable_kv_rotation = true;
    // Use hd=300 on the F16 layer (not divisible by 64) to prove compute_common_rot skips F16 layers.
    cfg.head_dim_k_per_layer = {256, 300, 256, 300};
    cfg.head_dim_v_per_layer = {256, 300, 256, 300};
    cfg.kv_source_layer = {-1, -1, 0, 1};
    cfg.type_k_per_layer = {GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F16};
    cfg.type_v_per_layer = {GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F16};

    const bool ok = kv.allocate(pool, nullptr, cfg, &err);
    check(ok, "mixed KV allocate succeeded");
    if (!ok) {
        std::fprintf(stderr, "allocate err: %s\n", err.c_str());
        return;
    }

    check(kv.k_layer(0)->type == GGML_TYPE_Q8_0 && kv.v_layer(0)->type == GGML_TYPE_Q8_0, "L0 tensor is Q8_0");
    check(kv.k_layer(1)->type == GGML_TYPE_F16 && kv.v_layer(1)->type == GGML_TYPE_F16, "L1 tensor is F16");
    check(kv.type_k_at(2) == GGML_TYPE_Q8_0 && kv.type_k_at(3) == GGML_TYPE_F16, "shared layer type_k_at exact");
    check(kv.n_rot_k() >= 64 && kv.n_rot_v() == 64, "rotation active for Q8_0 despite F16 hd=300");
    check(kv.k_rot_at(0) != nullptr && kv.v_rot_at(0) != nullptr, "L0 Q8_0 uses rotation");
    check(kv.k_rot_at(1) == nullptr && kv.v_rot_at(1) == nullptr, "L1 F16 skips rotation");
    check(kv.k_rot_at(2) != nullptr && kv.k_rot_at(3) == nullptr, "shared layers match source rotation");

    std::vector<uint8_t> tmp(ggml_tensor_overhead() * 16 + 4096);
    ggml_init_params gp{tmp.size(), tmp.data(), true};
    ggml_context * ctx = ggml_init(gp);
    check(ctx != nullptr, "view ctx created");
    if (ctx) {
        ggml_tensor * k0 = kv.build_k_read_view(ctx, 0, 128);
        ggml_tensor * k1 = kv.build_k_read_view(ctx, 1, 128);
        ggml_tensor * k2 = kv.build_k_read_view(ctx, 2, 128);
        ggml_tensor * k3 = kv.build_k_read_view(ctx, 3, 128);
        ggml_tensor * v1 = kv.build_v_read_view(ctx, 1, 128);
        check(k0->type == GGML_TYPE_Q8_0 && k0->nb[1] == ggml_row_size(GGML_TYPE_Q8_0, 256), "L0 view stride exact");
        check(k1->type == GGML_TYPE_F16 && k1->nb[1] == ggml_row_size(GGML_TYPE_F16, 300), "L1 view stride exact");
        check(v1->type == GGML_TYPE_F16 && v1->nb[2] == ggml_row_size(GGML_TYPE_F16, 600), "L1 V view stride exact");
        check(k2->type == GGML_TYPE_Q8_0 && k2->nb[1] == k0->nb[1], "L2 shared Q8_0 view exact");
        check(k3->type == GGML_TYPE_F16 && k3->nb[1] == k1->nb[1], "L3 shared F16 view exact");
        ggml_free(ctx);
    }

    kv.destroy();
}

} // namespace

int main() {
    test_resolve_policy();
    test_validation();
    test_allocate_and_views();
    std::printf("RESULT test_zwaan_mixed_kv_dtype: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
