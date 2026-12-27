// Zwaan C99 ABI Wrapper for Masked Diffusion Language Models (D-SUB-4f).
#include "zwaan_diffusion.h"
#include "zwaan_diffusion_runner.h"

#include <exception>
#include <memory>
#include <string>

struct zwaan_diffusion_context {
    std::unique_ptr<zwaan::native::ext::DiffusionRunner> runner;
};

namespace {

thread_local std::string g_diff_err;

void set_err(const std::string & msg) { g_diff_err = msg; }
void clear_err() { g_diff_err.clear(); }

template <typename T>
bool valid_pod(const T * p) {
    return p && p->struct_size >= sizeof(T) && p->abi_version == ZWAAN_DIFFUSION_ABI_VERSION;
}

} // namespace

extern "C" {

uint32_t zwaan_diffusion_abi_version(void) { return ZWAAN_DIFFUSION_ABI_VERSION; }

zwaan_diffusion_params_t zwaan_diffusion_default_params(void) {
    zwaan_diffusion_params_t p{};
    p.struct_size = sizeof(zwaan_diffusion_params_t);
    p.abi_version = ZWAAN_DIFFUSION_ABI_VERSION;
    p.n_gpu_layers = 0;
    p.n_threads = 2;
    p.max_memory_bytes = 0;
    p.reserved = 0;
    return p;
}

const char * zwaan_diffusion_last_error_message(void) {
    return g_diff_err.empty() ? nullptr : g_diff_err.c_str();
}

zwaan_status_t zwaan_diffusion_load(
        const char *                     model_path,
        const zwaan_diffusion_params_t * params,
        zwaan_diffusion_context_t **     out_ctx) {
    clear_err();
    if (!model_path || !model_path[0] || !out_ctx) {
        set_err("invalid arguments to zwaan_diffusion_load");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    *out_ctx = nullptr;
    zwaan_diffusion_params_t eff = zwaan_diffusion_default_params();
    if (params) {
        if (!valid_pod(params)) {
            set_err("zwaan_diffusion_params_t struct_size or abi_version mismatch");
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        eff = *params;
    }
    try {
        std::unique_ptr<zwaan::native::ext::DiffusionRunner> runner;
        std::string err;
        const auto st = zwaan::native::ext::DiffusionRunner::create(model_path, eff, runner, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); return st; }
        *out_ctx = new zwaan_diffusion_context{std::move(runner)};
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_diffusion_load");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

void zwaan_diffusion_free(zwaan_diffusion_context_t * ctx) {
    delete ctx;
}

zwaan_status_t zwaan_diffusion_get_info(
        const zwaan_diffusion_context_t * ctx,
        zwaan_diffusion_info_t *          out_info) {
    clear_err();
    if (!ctx || !ctx->runner || !out_info) {
        set_err("invalid arguments to zwaan_diffusion_get_info");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (!valid_pod(out_info)) {
        set_err("zwaan_diffusion_info_t struct_size or abi_version mismatch");
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    ctx->runner->fill_info(*out_info);
    return ZWAAN_STATUS_OK;
}

zwaan_status_t zwaan_diffusion_logits(
        zwaan_diffusion_context_t * ctx,
        const zwaan_token_t *       tokens,
        size_t                      n_tokens,
        float *                     out_logits,
        size_t                      out_logits_len) {
    clear_err();
    if (!ctx || !ctx->runner) { set_err("null context in zwaan_diffusion_logits"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
    try {
        std::string err;
        const auto st = ctx->runner->eval_logits(tokens, n_tokens, out_logits, out_logits_len, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_diffusion_logits");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

zwaan_status_t zwaan_diffusion_step(
        zwaan_diffusion_context_t *           ctx,
        const zwaan_diffusion_step_params_t * params,
        zwaan_diffusion_step_result_t *       out_result) {
    clear_err();
    if (!ctx || !ctx->runner || !params || !out_result) {
        set_err("invalid arguments to zwaan_diffusion_step");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (!valid_pod(params) || !valid_pod(out_result)) {
        set_err("diffusion step struct_size or abi_version mismatch");
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    try {
        std::string err;
        const auto st = ctx->runner->step(*params, *out_result, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_diffusion_step");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
