// Zwaan C99 ABI Wrapper for Bidirectional Encoders / Embeddings / Rerankers (D-ABI-1).
#include "zwaan_encode.h"
#include "zwaan_encoder_runner.h"

#include <exception>
#include <memory>
#include <string>

struct zwaan_encode_context {
    std::unique_ptr<zwaan::native::ext::EncoderRunner> runner;
};

namespace {

thread_local std::string g_encode_err;

void set_err(const std::string & msg) { g_encode_err = msg; }
void clear_err() { g_encode_err.clear(); }

template <typename T>
bool valid_pod(const T * p) {
    return p && p->struct_size >= sizeof(T) && p->abi_version == ZWAAN_ENCODE_ABI_VERSION;
}

} // namespace

extern "C" {

uint32_t zwaan_encode_abi_version(void) { return ZWAAN_ENCODE_ABI_VERSION; }

zwaan_encode_params_t zwaan_encode_default_params(void) {
    zwaan_encode_params_t p{};
    p.struct_size = sizeof(zwaan_encode_params_t);
    p.abi_version = ZWAAN_ENCODE_ABI_VERSION;
    p.n_gpu_layers = 0;
    p.n_threads = 2;
    p.n_ctx_max = 0;
    p.max_memory_bytes = 0;
    p.reserved = 0;
    return p;
}

const char * zwaan_encode_last_error_message(void) {
    return g_encode_err.empty() ? nullptr : g_encode_err.c_str();
}

zwaan_status_t zwaan_encode_load(
        const char *                  model_path,
        const zwaan_encode_params_t * params,
        zwaan_encode_context_t **     out_ctx) {
    clear_err();
    if (!model_path || !model_path[0] || !out_ctx) {
        set_err("invalid arguments to zwaan_encode_load");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    *out_ctx = nullptr;
    zwaan_encode_params_t eff = zwaan_encode_default_params();
    if (params) {
        if (!valid_pod(params)) {
            set_err("zwaan_encode_params_t struct_size or abi_version mismatch");
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        eff = *params;
    }
    try {
        std::unique_ptr<zwaan::native::ext::EncoderRunner> runner;
        std::string err;
        const auto st = zwaan::native::ext::EncoderRunner::create(model_path, eff, runner, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); return st; }
        auto * h = new zwaan_encode_context{std::move(runner)};
        *out_ctx = h;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_encode_load");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

void zwaan_encode_free(zwaan_encode_context_t * ctx) {
    delete ctx;
}

zwaan_status_t zwaan_encode_get_info(
        const zwaan_encode_context_t * ctx,
        zwaan_encode_info_t *          out_info) {
    clear_err();
    if (!ctx || !ctx->runner || !out_info) {
        set_err("invalid arguments to zwaan_encode_get_info");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (out_info->struct_size < sizeof(zwaan_encode_info_t) || out_info->abi_version != ZWAAN_ENCODE_ABI_VERSION) {
        set_err("zwaan_encode_info_t struct_size or abi_version mismatch");
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    ctx->runner->fill_info(*out_info);
    return ZWAAN_STATUS_OK;
}

zwaan_status_t zwaan_encode_set_task_lora(
        zwaan_encode_context_t * ctx,
        const char *             adapter_gguf_path,
        float                    scale) {
    clear_err();
    if (!ctx || !ctx->runner) {
        set_err("null context in zwaan_encode_set_task_lora");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::string err;
        const auto st = ctx->runner->set_task_lora(adapter_gguf_path, scale, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_encode_set_task_lora");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

zwaan_status_t zwaan_encode_run(
        zwaan_encode_context_t *     ctx,
        const zwaan_encode_input_t * input,
        zwaan_encode_view_t *        out_view) {
    clear_err();
    if (!ctx || !ctx->runner || !input || !out_view) {
        set_err("invalid arguments to zwaan_encode_run");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (!valid_pod(input)) {
        set_err("zwaan_encode_input_t struct_size or abi_version mismatch");
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    if (out_view->struct_size < sizeof(zwaan_encode_view_t) || out_view->abi_version != ZWAAN_ENCODE_ABI_VERSION) {
        set_err("zwaan_encode_view_t struct_size or abi_version mismatch");
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    try {
        std::string err;
        const auto st = ctx->runner->run(*input, *out_view, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_encode_run");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
