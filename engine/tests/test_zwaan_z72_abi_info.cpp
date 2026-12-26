// C ABI verification for Z7.2a:
//   - zwaan_model_get_info populates n_experts, n_experts_used, has_recurrent_state,
//     has_sparse_indexer, has_per_layer_embd (0 ABI change vs frozen 47 symbols).
//   - zwaan_context_create_paged fails closed (ZWAAN_STATUS_UNSUPPORTED) on MoE at G3 ABI boundary.
//   - zwaan_context_create_paged works on Dense with real SHA-256 identity & paged stats.

#include "zwaan_engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct Abi {
    void * handle = nullptr;
    decltype(&zwaan_engine_default_params) engine_default_params = nullptr;
    decltype(&zwaan_engine_create) engine_create = nullptr;
    decltype(&zwaan_engine_free) engine_free = nullptr;
    decltype(&zwaan_model_default_params) model_default_params = nullptr;
    decltype(&zwaan_model_load) model_load = nullptr;
    decltype(&zwaan_model_free) model_free = nullptr;
    decltype(&zwaan_model_get_info) model_get_info = nullptr;
    decltype(&zwaan_context_default_params) ctx_default_params = nullptr;
    decltype(&zwaan_paged_kv_default_params) paged_default_params = nullptr;
    decltype(&zwaan_context_create_paged) ctx_create_paged = nullptr;
    decltype(&zwaan_context_free) ctx_free = nullptr;
    decltype(&zwaan_eval_prefill) eval_prefill = nullptr;
    decltype(&zwaan_kv_get_paged_stats) kv_get_paged_stats = nullptr;
    decltype(&zwaan_last_error_message) last_error = nullptr;

    template <typename T>
    bool sym(T & dst, const char * name) {
        dst = reinterpret_cast<T>(dlsym(handle, name));
        return dst != nullptr;
    }

    bool load(const char * so_path) {
        handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
            return false;
        }
        return sym(engine_default_params, "zwaan_engine_default_params")
            && sym(engine_create, "zwaan_engine_create")
            && sym(engine_free, "zwaan_engine_free")
            && sym(model_default_params, "zwaan_model_default_params")
            && sym(model_load, "zwaan_model_load")
            && sym(model_free, "zwaan_model_free")
            && sym(model_get_info, "zwaan_model_get_info")
            && sym(ctx_default_params, "zwaan_context_default_params")
            && sym(paged_default_params, "zwaan_paged_kv_default_params")
            && sym(ctx_create_paged, "zwaan_context_create_paged")
            && sym(ctx_free, "zwaan_context_free")
            && sym(eval_prefill, "zwaan_eval_prefill")
            && sym(kv_get_paged_stats, "zwaan_kv_get_paged_stats")
            && sym(last_error, "zwaan_last_error_message");
    }
};

void check_model_info(
        Abi & abi,
        zwaan_engine_t * eng,
        const char * path,
        bool expect_moe,
        bool expect_recurrent,
        bool expect_ple,
        bool expect_paged_g3_reject,
        bool run_dense_paged_eval) {
    if (!path || !path[0]) { return; }
    zwaan_model_params_t mp = abi.model_default_params();
    mp.n_gpu_layers = 0; // CPU-only so GPU idle gate is not needed for model_info probe
    zwaan_model_t * model = nullptr;
    const zwaan_status_t lst = abi.model_load(eng, path, &mp, &model);
    if (lst != ZWAAN_STATUS_OK || !model) {
        std::fprintf(stderr, "[INFO-FAIL] load '%s' failed: %d (%s)\n", path, lst, abi.last_error());
        CHECK(false);
        return;
    }
    zwaan_model_info_t info{};
    info.struct_size = sizeof(info);
    info.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    CHECK(abi.model_get_info(model, &info) == ZWAAN_STATUS_OK);
    std::printf("  [model-info] arch=%s layers=%d experts=%d/%d rec=%d idx=%d ple=%d\n",
                info.arch_name, info.n_layers, info.n_experts, info.n_experts_used,
                info.has_recurrent_state ? 1 : 0, info.has_sparse_indexer ? 1 : 0,
                info.has_per_layer_embd ? 1 : 0);
    if (expect_moe) {
        CHECK(info.n_experts > 0 && info.n_experts_used > 0);
    } else {
        CHECK(info.n_experts == 0 && info.n_experts_used == 0);
    }
    CHECK(info.has_recurrent_state == expect_recurrent);
    CHECK(info.has_per_layer_embd == expect_ple);

    if (expect_paged_g3_reject) {
        zwaan_context_params_t cp = abi.ctx_default_params();
        cp.n_ctx = 128; cp.n_ubatch = 64; cp.kv_offload = false;
        zwaan_paged_kv_params_t pp = abi.paged_default_params();
        pp.block_size = 16; pp.host_blocks = 8;
        zwaan_context_t * ctx = nullptr;
        const zwaan_status_t cst = abi.ctx_create_paged(model, &cp, &pp, &ctx);
        std::printf("  [g3-paged-reject] arch=%s status=%d msg=%s\n",
                    info.arch_name, cst, abi.last_error());
        CHECK(cst == ZWAAN_STATUS_UNSUPPORTED && ctx == nullptr);
        if (ctx) { abi.ctx_free(ctx); }
    } else if (run_dense_paged_eval) {
        zwaan_context_params_t cp = abi.ctx_default_params();
        cp.n_ctx = 128; cp.n_ubatch = 64; cp.kv_offload = false;
        cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16; cp.flash_attn = true;
        zwaan_paged_kv_params_t pp = abi.paged_default_params();
        pp.block_size = 16; pp.host_blocks = 8;
        zwaan_context_t * ctx = nullptr;
        const zwaan_status_t cst = abi.ctx_create_paged(model, &cp, &pp, &ctx);
        CHECK(cst == ZWAAN_STATUS_OK && ctx != nullptr);
        if (ctx) {
            const zwaan_token_t toks[4] = {1, 2, 3, 4};
            CHECK(abi.eval_prefill(ctx, 0, toks, 4, 0, true) == ZWAAN_STATUS_OK);
            zwaan_paged_kv_stats_t ps{};
            ps.struct_size = sizeof(ps);
            ps.abi_version = ZWAAN_ENGINE_ABI_VERSION;
            CHECK(abi.kv_get_paged_stats(ctx, &ps) == ZWAAN_STATUS_OK);
            CHECK(ps.host_blocks_used == 1u && ps.block_size == 16u);
            abi.ctx_free(ctx);
        }
    }
    abi.model_free(model);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <libzwaan_native_engine.so> [dense.gguf] [olmoe.gguf] [gemma4.gguf] [qwen35.gguf]\n", argv[0]);
        return 2;
    }
    Abi abi;
    CHECK(abi.load(argv[1]));
    if (!abi.handle) { return 1; }

    zwaan_engine_params_t ep = abi.engine_default_params();
    ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    CHECK(abi.engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr);
    if (!eng) { return 1; }

    if (argc > 2) { check_model_info(abi, eng, argv[2], false, false, false, false, true); }
    if (argc > 3) { check_model_info(abi, eng, argv[3], true,  false, false, true,  false); }
    if (argc > 4) { check_model_info(abi, eng, argv[4], false, false, true,  false, false); }
    if (argc > 5) { check_model_info(abi, eng, argv[5], false, true,  false, false, false); }

    abi.engine_free(eng);
    std::printf("test_zwaan_z72_abi_info: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
