// Zwaan Native Speculative Sidecar C99 ABI Implementation (D-SUB-4(e)).
// Zero libllama dependency; exception firewall + versioned POD validation.

#include "zwaan_spec.h"
#include "zwaan_spec_framework.h"
#include "zwaan_spec_ngram.h"
#include "zwaan_spec_runner.h"
#include "zwaan_native_abi_internal.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

using namespace zwaan::native::spec;

struct zwaan_spec_context {
    std::unique_ptr<SpecDraftRunner> runner;
};

struct zwaan_spec_session {
    std::unique_ptr<SpecSession> session;
};

namespace {

thread_local std::string g_spec_last_error;

void set_spec_err(const std::string & msg) { g_spec_last_error = msg; }
void clear_spec_err() { g_spec_last_error.clear(); }

template <typename T>
bool check_pod(const T * p, const char * name) {
    if (!p) { return true; }
    if (p->abi_version != ZWAAN_SPEC_ABI_VERSION || p->struct_size < sizeof(T)) {
        set_spec_err(std::string("ABI mismatch in ") + name + " (abi=" +
                     std::to_string(p->abi_version) + ", size=" + std::to_string(p->struct_size) + ")");
        return false;
    }
    return true;
}

template <typename T>
bool check_pod_out(T * p, const char * name) {
    if (!p) {
        set_spec_err(std::string("null output pointer: ") + name);
        return false;
    }
    if (p->abi_version != 0 && p->abi_version != ZWAAN_SPEC_ABI_VERSION) {
        set_spec_err(std::string("ABI mismatch in output ") + name);
        return false;
    }
    if (p->struct_size != 0 && p->struct_size < sizeof(T)) {
        set_spec_err(std::string("struct_size too small in output ") + name);
        return false;
    }
    return true;
}

zwaan_status_t map_spec_status(SpecStatus st) {
    switch (st) {
        case SpecStatus::Ok:                return ZWAAN_STATUS_OK;
        case SpecStatus::InvalidArgument:   return ZWAAN_STATUS_INVALID_ARGUMENT;
        case SpecStatus::Unsupported:       return ZWAAN_STATUS_UNSUPPORTED;
        case SpecStatus::AdmissionRejected: return ZWAAN_STATUS_ADMISSION_REJECTED;
        case SpecStatus::OutOfMemory:       return ZWAAN_STATUS_OUT_OF_MEMORY;
        case SpecStatus::InternalError:     return ZWAAN_STATUS_INTERNAL_ERROR;
    }
    return ZWAAN_STATUS_INTERNAL_ERROR;
}

} // namespace

extern "C" {

ZWAAN_EXT_API uint32_t zwaan_spec_abi_version(void) {
    return ZWAAN_SPEC_ABI_VERSION;
}

ZWAAN_EXT_API zwaan_spec_params_t zwaan_spec_default_params(void) {
    zwaan_spec_params_t p{};
    p.struct_size          = sizeof(zwaan_spec_params_t);
    p.abi_version          = ZWAAN_SPEC_ABI_VERSION;
    p.n_ctx                = 512;
    p.n_seq_max            = 1;
    p.n_threads            = 2;
    p.max_draft_vram_bytes = 0;
    return p;
}

ZWAAN_EXT_API const char * zwaan_spec_last_error_message(void) {
    return g_spec_last_error.c_str();
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_load(
        zwaan_engine_t *            eng,
        const char *                draft_gguf_path,
        zwaan_context_t *           target_ctx,
        const zwaan_spec_params_t * params,
        zwaan_spec_context_t **     out_spec) {
    (void)eng;
    clear_spec_err();
    if (!out_spec) {
        set_spec_err("out_spec must not be null");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    *out_spec = nullptr;
    if (!draft_gguf_path || !*draft_gguf_path) {
        set_spec_err("draft_gguf_path must not be null or empty");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (!check_pod(params, "zwaan_spec_params_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    try {
        zwaan_spec_params_t eff = params ? *params : zwaan_spec_default_params();
        SpecConfig cfg{};
        cfg.n_ctx                = eff.n_ctx;
        cfg.n_seq_max            = eff.n_seq_max;
        cfg.n_threads            = eff.n_threads;
        cfg.max_draft_vram_bytes = eff.max_draft_vram_bytes;
        const ggml_tensor * tgt_embd = (target_ctx && target_ctx->model && target_ctx->model->weights)
            ? target_ctx->model->weights->tok_embd() : nullptr;
        const ggml_tensor * tgt_out = (target_ctx && target_ctx->model && target_ctx->model->weights)
            ? target_ctx->model->weights->output() : nullptr;
        std::unique_ptr<SpecDraftRunner> runner;
        std::string err;
        const SpecStatus st = SpecDraftRunner::load(draft_gguf_path, cfg, tgt_embd, tgt_out, runner, err);
        if (st != SpecStatus::Ok) {
            set_spec_err(err);
            return map_spec_status(st);
        }
        auto * h = new zwaan_spec_context{std::move(runner)};
        *out_spec = h;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_load: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_load");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API void zwaan_spec_free(zwaan_spec_context_t * spec) {
    delete spec;
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_get_info(
        const zwaan_spec_context_t * spec,
        zwaan_spec_info_t *          out_info) {
    clear_spec_err();
    if (!spec || !spec->runner) {
        set_spec_err("null spec context");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (!check_pod_out(out_info, "zwaan_spec_info_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    const auto & src = spec->runner->info();
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->struct_size          = sizeof(zwaan_spec_info_t);
    out_info->abi_version          = ZWAAN_SPEC_ABI_VERSION;
    out_info->arch                 = static_cast<uint32_t>(src.arch);
    out_info->n_embd               = src.n_embd;
    out_info->n_embd_target        = src.n_embd_target;
    out_info->n_vocab              = src.n_vocab;
    out_info->n_draft_vocab        = src.n_draft_vocab;
    out_info->n_layers             = src.n_layers;
    out_info->n_extract_layers     = src.n_extract_layers;
    out_info->extract_layers[0]    = src.extract_layers[0];
    out_info->extract_layers[1]    = src.extract_layers[1];
    out_info->extract_layers[2]    = src.extract_layers[2];
    out_info->norm_before_residual = src.norm_before_residual;
    out_info->norm_before_fc       = src.norm_before_fc;
    out_info->has_own_tok_embd     = src.has_own_tok_embd;
    out_info->has_own_output       = src.has_own_output;
    out_info->has_d2t              = src.has_d2t;
    out_info->weight_bytes         = src.weight_bytes;
    out_info->kv_bytes             = src.kv_bytes;
    const size_t cn = std::min(src.arch_name.size(), sizeof(out_info->arch_name) - 1);
    if (cn > 0) { std::memcpy(out_info->arch_name, src.arch_name.data(), cn); }
    out_info->arch_name[cn] = '\0';
    return ZWAAN_STATUS_OK;
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_encode_features(
        zwaan_spec_context_t * spec,
        zwaan_seq_id_t         seq_id,
        const float *          target_hidden,
        size_t                 n_tokens,
        size_t                 n_embd_in,
        float *                out_g_embd,
        size_t                 out_g_len) {
    clear_spec_err();
    if (!spec || !spec->runner) {
        set_spec_err("null spec context");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::string err;
        const SpecStatus st = spec->runner->encode_features(
            seq_id, target_hidden, n_tokens, n_embd_in, out_g_embd, out_g_len, err);
        if (st != SpecStatus::Ok) { set_spec_err(err); }
        return map_spec_status(st);
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_encode_features: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_encode_features");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_draft_step(
        zwaan_spec_context_t *             spec,
        const zwaan_spec_draft_request_t * req) {
    clear_spec_err();
    if (!spec || !spec->runner || !req) {
        set_spec_err("null spec context or request");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (!check_pod(req, "zwaan_spec_draft_request_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    try {
        std::string err;
        const SpecStatus st = spec->runner->draft_step(
            req->seq_id, req->tokens, req->positions, req->n_tokens,
            req->g_embd, req->g_embd_len, req->out_logits, req->out_logits_len,
            req->out_h_next, req->out_h_next_len, err);
        if (st != SpecStatus::Ok) { set_spec_err(err); }
        return map_spec_status(st);
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_draft_step: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_draft_step");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_draft_from_target(
        zwaan_spec_context_t * spec,
        zwaan_context_t *      target_ctx,
        zwaan_seq_id_t         seq_id,
        const zwaan_token_t *  tokens,
        const zwaan_pos_t *    positions,
        size_t                 n_tokens,
        float *                out_logits,
        size_t                 out_logits_len,
        float *                out_h_next,
        size_t                 out_h_next_len) {
    clear_spec_err();
    if (!spec || !spec->runner || !target_ctx || !target_ctx->runner || !tokens || !positions || n_tokens == 0) {
        set_spec_err("invalid arguments to zwaan_spec_draft_from_target");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    try {
        auto & tr = *target_ctx->runner;
        if (!tr.hidden_capture_enabled()) {
            set_spec_err("target context hidden capture is disabled");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        const auto & info = spec->runner->info();
        std::string err;
        std::vector<float> fused_in;
        size_t in_width = 0;
        if (info.arch == ZWAAN_SPEC_ARCH_EAGLE3) {
            in_width = static_cast<size_t>(info.n_embd_target) * 3u;
            fused_in.resize(n_tokens * in_width);
            for (int l = 0; l < 3; ++l) {
                int32_t ne = 0, nt = 0;
                const int32_t tap_id = resolve_layer_inp_tap_id(info.extract_layers[l]);
                const float * h = tr.captured_hidden(tap_id, ne, nt);
                if (!h || ne != info.n_embd_target || static_cast<size_t>(nt) < n_tokens) {
                    set_spec_err("missing or mismatched captured target hidden layer " + std::to_string(info.extract_layers[l]));
                    return ZWAAN_STATUS_INVALID_ARGUMENT;
                }
                for (size_t t = 0; t < n_tokens; ++t) {
                    const size_t src_t = static_cast<size_t>(nt) - n_tokens + t;
                    std::memcpy(fused_in.data() + t * in_width + static_cast<size_t>(l) * static_cast<size_t>(ne),
                                h + src_t * static_cast<size_t>(ne),
                                static_cast<size_t>(ne) * sizeof(float));
                }
            }
        } else {
            in_width = static_cast<size_t>(info.n_embd_target);
            int32_t ne = 0, nt = 0;
            const float * h = tr.captured_hidden(-1, ne, nt);
            if (!h || ne != info.n_embd_target || static_cast<size_t>(nt) < n_tokens) {
                set_spec_err("missing or mismatched captured target result_norm hidden state");
                return ZWAAN_STATUS_INVALID_ARGUMENT;
            }
            fused_in.resize(n_tokens * in_width);
            for (size_t t = 0; t < n_tokens; ++t) {
                const size_t src_t = static_cast<size_t>(nt) - n_tokens + t;
                std::memcpy(fused_in.data() + t * in_width,
                            h + src_t * static_cast<size_t>(ne),
                            static_cast<size_t>(ne) * sizeof(float));
            }
        }
        const size_t g_width = (info.arch == ZWAAN_SPEC_ARCH_EAGLE3)
            ? static_cast<size_t>(info.n_embd) : static_cast<size_t>(info.n_embd_target);
        std::vector<float> g_buf(n_tokens * g_width);
        SpecStatus st = spec->runner->encode_features(seq_id, fused_in.data(), n_tokens, in_width, g_buf.data(), g_buf.size(), err);
        if (st != SpecStatus::Ok) { set_spec_err(err); return map_spec_status(st); }
        st = spec->runner->draft_step(seq_id, tokens, positions, n_tokens, g_buf.data(), g_buf.size(),
                                      out_logits, out_logits_len, out_h_next, out_h_next_len, err);
        if (st != SpecStatus::Ok) { set_spec_err(err); }
        return map_spec_status(st);
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_draft_from_target: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_draft_from_target");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_rollback(
        zwaan_spec_context_t * spec,
        zwaan_context_t *      target_ctx,
        zwaan_seq_id_t         seq_id,
        zwaan_pos_t            n_past,
        zwaan_pos_t *          out_draft_pos_max) {
    clear_spec_err();
    if (!spec || !spec->runner || n_past < 0 || seq_id < 0 || seq_id >= spec->runner->config().n_seq_max) {
        set_spec_err("invalid arguments to zwaan_spec_rollback");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    try {
        // Validate target rollback first so failure leaves draft KV intact.
        if (target_ctx && target_ctx->runner) {
            auto tr = target_ctx->runner->kv_rollback_seq(seq_id, n_past, -1);
            if (!tr.ok()) {
                set_spec_err("target rollback failed: " + tr.error);
                return zwaan_native_abi_detail::map_exec_status(tr.status);
            }
        }
        std::string err;
        int32_t dpos = -1;
        const SpecStatus st = spec->runner->rollback_seq(seq_id, n_past, &dpos, err);
        if (st != SpecStatus::Ok) {
            set_spec_err(err);
            return map_spec_status(st);
        }
        if (out_draft_pos_max) { *out_draft_pos_max = dpos; }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_rollback: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_rollback");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_reset_seq(
        zwaan_spec_context_t * spec,
        zwaan_seq_id_t         seq_id) {
    clear_spec_err();
    if (!spec || !spec->runner) {
        set_spec_err("null spec context");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    std::string err;
    const SpecStatus st = spec->runner->reset_seq(seq_id, err);
    if (st != SpecStatus::Ok) { set_spec_err(err); }
    return map_spec_status(st);
}

ZWAAN_EXT_API zwaan_spec_ngram_params_t zwaan_spec_ngram_default_params(void) {
    zwaan_spec_ngram_params_t p{};
    p.struct_size       = sizeof(zwaan_spec_ngram_params_t);
    p.abi_version       = ZWAAN_SPEC_ABI_VERSION;
    p.enabled           = false;
    p.n_gram_min        = 2;
    p.n_gram_max        = 4;
    p.max_draft_tokens  = 4;
    p.max_lookup_window = 4096u;
    return p;
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_ngram_draft(
        const zwaan_token_t *             history,
        size_t                            history_len,
        const zwaan_spec_ngram_params_t * params,
        zwaan_token_t *                   out_draft,
        size_t                            out_draft_cap,
        size_t *                          out_draft_len) {
    clear_spec_err();
    if (!out_draft_len) {
        set_spec_err("out_draft_len must not be null");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    *out_draft_len = 0;
    if (!check_pod(params, "zwaan_spec_ngram_params_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    const zwaan_spec_ngram_params_t eff = params ? *params : zwaan_spec_ngram_default_params();
    std::string err;
    if (!validate_ngram_params(eff, err)) {
        set_spec_err(err);
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    try {
        *out_draft_len = ngram_draft_tokens(history, history_len, eff, out_draft, out_draft_cap);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_ngram_draft: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_ngram_draft");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_ngram_generate(
        zwaan_context_t *                 ctx,
        zwaan_seq_id_t                    seq_id,
        const zwaan_token_t *             prompt_tokens,
        size_t                            n_prompt,
        size_t                            max_new_tokens,
        const zwaan_token_t *             stop_tokens,
        size_t                            n_stop_tokens,
        const zwaan_spec_ngram_params_t * params,
        zwaan_token_t *                   out_tokens,
        size_t                            out_tokens_cap,
        size_t *                          out_n_generated,
        zwaan_spec_ngram_stats_t *        out_stats) {
    clear_spec_err();
    if (!check_pod(params, "zwaan_spec_ngram_params_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    if (out_stats && !check_pod_out(out_stats, "zwaan_spec_ngram_stats_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    const zwaan_spec_ngram_params_t eff = params ? *params : zwaan_spec_ngram_default_params();
    try {
        std::string err;
        const zwaan_status_t st = ngram_generate(
            ctx, seq_id, prompt_tokens, n_prompt, max_new_tokens, stop_tokens, n_stop_tokens,
            eff, out_tokens, out_tokens_cap, out_n_generated, out_stats, err);
        if (st != ZWAAN_STATUS_OK) { set_spec_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_ngram_generate: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_ngram_generate");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"

/* ---------- Additive v2 Adaptive Speculative Session C99 ABI ---------- */

namespace {

template <typename T>
bool check_v2_pod(const T * p, const char * name) {
    if (!p) { return true; }
    if (p->abi_version != ZWAAN_SPEC_SESSION_ABI_VERSION || p->struct_size < sizeof(T)) {
        set_spec_err(std::string("ABI v2 mismatch in ") + name + " (abi=" +
                     std::to_string(p->abi_version) + ", size=" + std::to_string(p->struct_size) + ")");
        return false;
    }
    return true;
}

template <typename T>
bool check_v2_pod_out(T * p, const char * name) {
    if (!p) { set_spec_err(std::string("null output pointer: ") + name); return false; }
    if (p->abi_version != 0 && p->abi_version != ZWAAN_SPEC_SESSION_ABI_VERSION) {
        set_spec_err(std::string("ABI v2 mismatch in output ") + name);
        return false;
    }
    if (p->struct_size != 0 && p->struct_size < sizeof(T)) {
        set_spec_err(std::string("struct_size too small in output ") + name);
        return false;
    }
    return true;
}

} // namespace

extern "C" {

ZWAAN_EXT_API zwaan_status_t zwaan_spec_probe_capabilities(
        zwaan_context_t *          ctx,
        const char *               draft_gguf_path,
        size_t                     max_extra_vram_bytes,
        size_t                     max_extra_ram_bytes,
        zwaan_spec_method_caps_t * out_caps,
        size_t                     caps_cap,
        size_t *                   out_count) {
    clear_spec_err();
    if (!ctx || !out_count) {
        set_spec_err("null ctx or out_count in zwaan_spec_probe_capabilities");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    *out_count = 0;
    try {
        std::vector<SpecCapabilities> caps;
        std::string err;
        const SpecStatus st = SpecCapabilityRegistry::probe(
            ctx, draft_gguf_path, max_extra_vram_bytes, max_extra_ram_bytes, caps, err);
        if (st != SpecStatus::Ok) { set_spec_err(err); return map_spec_status(st); }
        *out_count = caps.size();
        if (out_caps && caps_cap > 0) {
            const size_t n = std::min(caps_cap, caps.size());
            for (size_t i = 0; i < n; ++i) {
                auto & dst = out_caps[i];
                if (!check_v2_pod_out(&dst, "zwaan_spec_method_caps_t")) {
                    return ZWAAN_STATUS_ABI_MISMATCH;
                }
                const auto & src = caps[i];
                std::memset(&dst, 0, sizeof(dst));
                dst.struct_size               = sizeof(zwaan_spec_method_caps_t);
                dst.abi_version               = ZWAAN_SPEC_SESSION_ABI_VERSION;
                dst.method                    = static_cast<uint32_t>(src.method);
                dst.admitted                  = src.admitted;
                dst.requires_hidden_capture   = src.requires_hidden_capture;
                dst.supports_recurrent_target = src.supports_recurrent_target;
                dst.requires_own_kv           = src.requires_own_kv;
                dst.has_d2t                   = src.has_d2t;
                dst.has_pairwise_selector     = src.has_pairwise_selector;
                dst.parallel_block_size       = src.parallel_block_size;
                dst.tap_layer_count           = static_cast<int32_t>(std::min<size_t>(8u, src.tap_layer_ids.size()));
                for (int32_t t = 0; t < dst.tap_layer_count; ++t) {
                    dst.tap_layers[t] = src.tap_layer_ids[static_cast<size_t>(t)];
                }
                dst.estimated_weight_bytes  = src.estimated_weight_bytes;
                dst.estimated_kv_bytes      = src.estimated_kv_bytes;
                dst.estimated_scratch_bytes = src.estimated_scratch_bytes;
                const char * mname = spec_method_name(src.method);
                std::strncpy(dst.name, mname, sizeof(dst.name) - 1);
                std::strncpy(dst.reject_reason, src.reject_reason.c_str(), sizeof(dst.reject_reason) - 1);
            }
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_probe_capabilities: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_probe_capabilities");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_spec_session_params_t zwaan_spec_session_default_params(void) {
    zwaan_spec_session_params_t p{};
    p.struct_size       = sizeof(zwaan_spec_session_params_t);
    p.abi_version       = ZWAAN_SPEC_SESSION_ABI_VERSION;
    p.mode              = ZWAAN_SPEC_MODE_OFF;
    p.forced_method     = ZWAAN_SPEC_METHOD_NONE;
    p.disabled_mask     = 0;
    p.max_draft_tokens  = 4;
    p.hysteresis_pct    = 5;
    p.allow_composition = false;
    p.n_ctx             = 512;
    p.n_seq_max         = 1;
    p.n_threads         = 2;
    return p;
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_session_create(
        zwaan_context_t *                   ctx,
        const char *                        draft_gguf_path,
        const zwaan_spec_session_params_t * params,
        zwaan_spec_session_t **             out_session) {
    clear_spec_err();
    if (!out_session) { set_spec_err("out_session must not be null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
    *out_session = nullptr;
    if (!check_v2_pod(params, "zwaan_spec_session_params_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
    try {
        const auto eff = params ? *params : zwaan_spec_session_default_params();
        std::unique_ptr<SpecSession> sess;
        std::string err;
        const SpecStatus st = SpecSession::create(ctx, draft_gguf_path, eff, sess, err);
        if (st != SpecStatus::Ok) { set_spec_err(err); return map_spec_status(st); }
        *out_session = new zwaan_spec_session{std::move(sess)};
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_session_create: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_session_create");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API void zwaan_spec_session_free(zwaan_spec_session_t * session) {
    delete session;
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_session_generate(
        zwaan_spec_session_t *       session,
        zwaan_seq_id_t               seq_id,
        const zwaan_token_t *        prompt_tokens,
        size_t                       n_prompt,
        size_t                       max_new_tokens,
        const zwaan_token_t *        stop_tokens,
        size_t                       n_stop_tokens,
        zwaan_token_t *              out_tokens,
        size_t                       out_tokens_cap,
        size_t *                     out_n_generated,
        zwaan_spec_session_stats_t * out_stats) {
    clear_spec_err();
    if (!session || !session->session) {
        set_spec_err("null spec session");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (out_stats && !check_v2_pod_out(out_stats, "zwaan_spec_session_stats_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    try {
        std::string err;
        const zwaan_status_t st = session->session->generate(
            seq_id, prompt_tokens, n_prompt, max_new_tokens, stop_tokens, n_stop_tokens,
            out_tokens, out_tokens_cap, out_n_generated, out_stats, err);
        if (st != ZWAAN_STATUS_OK) { set_spec_err(err); }
        return st;
    } catch (const std::exception & e) {
        set_spec_err(std::string("exception in zwaan_spec_session_generate: ") + e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_spec_err("unknown exception in zwaan_spec_session_generate");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_spec_session_get_stats(
        const zwaan_spec_session_t * session,
        zwaan_spec_session_stats_t * out_stats) {
    clear_spec_err();
    if (!session || !session->session) {
        set_spec_err("null spec session");
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (!check_v2_pod_out(out_stats, "zwaan_spec_session_stats_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    session->session->get_stats(*out_stats);
    return ZWAAN_STATUS_OK;
}

} // extern "C"
