// Zwaan C99 ABI Wrapper for Encoder-Decoder (T5) Models (D-ABI-3).
#include "zwaan_encdec.h"
#include "zwaan_encdec_runner.h"

#include <exception>
#include <memory>
#include <string>

struct zwaan_encdec_context {
    std::unique_ptr<zwaan::native::ext::EncDecRunner> runner;
};

namespace {

thread_local std::string g_encdec_err;

void set_err(const std::string & msg) { g_encdec_err = msg; }
void clear_err() { g_encdec_err.clear(); }

template <typename T>
bool valid_pod(const T * p) {
    return p && p->struct_size >= sizeof(T) && p->abi_version == ZWAAN_ENCDEC_ABI_VERSION;
}

} // namespace

extern "C" {

uint32_t zwaan_encdec_abi_version(void) { return ZWAAN_ENCDEC_ABI_VERSION; }

zwaan_encdec_params_t zwaan_encdec_default_params(void) {
    zwaan_encdec_params_t p{};
    p.struct_size = sizeof(zwaan_encdec_params_t);
    p.abi_version = ZWAAN_ENCDEC_ABI_VERSION;
    p.n_gpu_layers = 0;
    p.n_threads = 2;
    p.n_ctx = 256;
    p.n_seq_max = 1;
    p.max_memory_bytes = 0;
    return p;
}

const char * zwaan_encdec_last_error_message(void) {
    return g_encdec_err.empty() ? nullptr : g_encdec_err.c_str();
}

zwaan_status_t zwaan_encdec_load(
        const char *                  model_path,
        const zwaan_encdec_params_t * params,
        zwaan_encdec_context_t **     out_ctx) {
    clear_err();
    if (!model_path || !model_path[0] || !out_ctx) {
        set_err("invalid arguments to zwaan_encdec_load");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    *out_ctx = nullptr;
    zwaan_encdec_params_t eff = zwaan_encdec_default_params();
    if (params) {
        if (!valid_pod(params)) {
            set_err("zwaan_encdec_params_t struct_size or abi_version mismatch");
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        eff = *params;
    }
    try {
        std::unique_ptr<zwaan::native::ext::EncDecRunner> runner;
        std::string err;
        const auto st = zwaan::native::ext::EncDecRunner::create(model_path, eff, runner, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); return st; }
        *out_ctx = new zwaan_encdec_context{std::move(runner)};
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_encdec_load");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

void zwaan_encdec_free(zwaan_encdec_context_t * ctx) {
    delete ctx;
}

zwaan_status_t zwaan_encdec_get_info(
        const zwaan_encdec_context_t * ctx,
        zwaan_encdec_info_t *          out_info) {
    clear_err();
    if (!ctx || !ctx->runner || !out_info) {
        set_err("invalid arguments to zwaan_encdec_get_info");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (!valid_pod(out_info)) {
        set_err("zwaan_encdec_info_t struct_size or abi_version mismatch");
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    ctx->runner->fill_info(*out_info);
    return ZWAAN_STATUS_OK;
}

zwaan_status_t zwaan_encdec_encode(
        zwaan_encdec_context_t * ctx,
        zwaan_seq_id_t           seq_id,
        const zwaan_token_t *    enc_tokens,
        size_t                   n_enc_tokens) {
    clear_err();
    if (!ctx || !ctx->runner) { set_err("null context in zwaan_encdec_encode"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
    try {
        std::string err;
        const auto st = ctx->runner->encode(seq_id, enc_tokens, n_enc_tokens, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_encdec_encode");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

zwaan_status_t zwaan_encdec_decode(
        zwaan_encdec_context_t *     ctx,
        zwaan_seq_id_t               seq_id,
        const zwaan_token_t *        dec_tokens,
        size_t                       n_dec_tokens,
        zwaan_pos_t                  pos_start,
        int32_t                      all_logits,
        zwaan_encdec_logits_view_t * out_view) {
    clear_err();
    if (!ctx || !ctx->runner || !out_view) { set_err("invalid arguments to zwaan_encdec_decode"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
    if (!valid_pod(out_view)) {
        set_err("zwaan_encdec_logits_view_t struct_size or abi_version mismatch");
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    try {
        std::string err;
        const auto st = ctx->runner->decode(seq_id, dec_tokens, n_dec_tokens, pos_start, all_logits != 0, *out_view, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_encdec_decode");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

zwaan_status_t zwaan_encdec_rollback_decoder(
        zwaan_encdec_context_t * ctx,
        zwaan_seq_id_t           seq_id,
        zwaan_pos_t              new_pos_len) {
    clear_err();
    if (!ctx || !ctx->runner) { set_err("null context in zwaan_encdec_rollback_decoder"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
    try {
        std::string err;
        const auto st = ctx->runner->rollback_decoder(seq_id, new_pos_len, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_encdec_rollback_decoder");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

zwaan_status_t zwaan_encdec_clear_encoder_state(
        zwaan_encdec_context_t * ctx,
        zwaan_seq_id_t           seq_id) {
    clear_err();
    if (!ctx || !ctx->runner) { set_err("null context in zwaan_encdec_clear_encoder_state"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
    try {
        std::string err;
        const auto st = ctx->runner->clear_encoder_state(seq_id, err);
        if (st != ZWAAN_STATUS_OK) { set_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_err(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_err("unknown exception in zwaan_encdec_clear_encoder_state");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
