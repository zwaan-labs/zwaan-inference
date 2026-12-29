// Zwaan Native C ABI v1: Execution, Logits, Sampling, KV, Telemetry & Tokenizer (G3.9).
// Zero libllama dependency.

#include "zwaan_native_abi_internal.h"
#include "ggml-backend.h"

#include <cstring>
#include <exception>
#include <vector>

using namespace zwaan::native;
using namespace zwaan_native_abi_detail;

extern "C" {

ZWAAN_API zwaan_status_t zwaan_kv_rollback(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id,
        zwaan_pos_t       pos_min,
        zwaan_pos_t       pos_max) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (seq_id == -1) {
            const int32_t n_seq_max = ctx->runner->config().n_seq_max;
            for (int32_t s = 0; s < n_seq_max; ++s) {
                if (!ctx->runner->is_seq_active(s)) { continue; }
                auto r = ctx->runner->kv_rollback_seq(s, pos_min, pos_max);
                if (!r.ok()) {
                    set_last_error(r.error);
                    return map_exec_status(r.status);
                }
            }
            return ZWAAN_STATUS_OK;
        }
        auto r = ctx->runner->kv_rollback_seq(seq_id, pos_min, pos_max);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_kv_rollback");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_kv_seq_pos_max(
        const zwaan_context_t * ctx,
        zwaan_seq_id_t          seq_id,
        zwaan_pos_t *           out_pos) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_pos) { set_last_error("out_pos is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (!ctx->runner->is_seq_active(seq_id)) {
            set_last_error("invalid or inactive seq_id");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        *out_pos = ctx->runner->kv_pos_max(seq_id);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_kv_seq_pos_max");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_seq_create(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    requested_seq_id,
        zwaan_seq_id_t *  out_seq_id) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_seq_id) { set_last_error("out_seq_id is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        int32_t allocated = -1;
        auto r = ctx->runner->seq_create(requested_seq_id, allocated);
        if (!r.ok()) {
            set_last_error(r.error);
            return map_exec_status(r.status);
        }
        *out_seq_id = allocated;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_seq_create");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_seq_destroy(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        auto r = ctx->runner->seq_destroy(seq_id);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_seq_destroy");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_seq_reset(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        auto r = ctx->runner->seq_reset(seq_id);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_seq_reset");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_seq_set_seed(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id,
        uint32_t          seed) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        auto r = ctx->runner->seq_set_seed(seq_id, seed);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_seq_set_seed");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_eval_prefill(
        zwaan_context_t *     ctx,
        zwaan_seq_id_t        seq_id,
        const zwaan_token_t * tokens,
        size_t                n_tokens,
        zwaan_pos_t           pos_start,
        bool                  compute_last_logits) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        auto r = ctx->runner->eval_seq_tokens(seq_id, tokens, n_tokens, pos_start, compute_last_logits);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_eval_prefill");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_eval_decode(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id,
        zwaan_token_t     token,
        zwaan_pos_t       pos,
        bool              compute_logits) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        auto r = ctx->runner->eval_seq_tokens(seq_id, &token, 1, pos, compute_logits);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_eval_decode");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_eval_batch(
        zwaan_context_t *          ctx,
        const zwaan_batch_view_t * batch) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!batch) { set_last_error("null batch"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (!validate_pod_in(batch, "zwaan_batch_view_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        if (!batch->tokens || !batch->positions || batch->n_tokens == 0) {
            set_last_error("empty batch or null tokens/positions");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        auto r = ctx->runner->eval_batch(
            batch->tokens, batch->positions, batch->seq_ids, batch->logits_mask, batch->n_tokens);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_eval_batch");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_context_get_logits_view(
        const zwaan_context_t * ctx,
        int32_t                 output_index,
        zwaan_logits_view_t *   out_view) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_view, "zwaan_logits_view_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        if (ctx->runner->is_invalid()) {
            set_last_error("context is invalidated");
            return ZWAAN_STATUS_CONTEXT_INVALID;
        }
        const float * ptr = ctx->runner->logits_data(output_index);
        if (!ptr) {
            set_last_error("no logits computed for requested output_index");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        std::memset(out_view, 0, sizeof(*out_view));
        out_view->struct_size = sizeof(zwaan_logits_view_t);
        out_view->abi_version = ZWAAN_ENGINE_ABI_VERSION;
        out_view->data        = ptr;
        out_view->vocab_size  = ctx->runner->vocab_size();
        out_view->generation  = ctx->runner->logits_generation();
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_get_logits_view");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

static zwaan_status_t run_sample_next(
        zwaan_context_t *               ctx,
        int32_t                         output_index,
        const zwaan_sampling_params_t & base,
        float                           frequency_penalty,
        float                           presence_penalty,
        const zwaan_token_t *           recent_tokens,
        size_t                          n_recent_tokens,
        const zwaan_token_t *           stop_tokens,
        size_t                          n_stop_tokens,
        bool *                          out_stopped,
        zwaan_token_t *                 out_token) {
    SamplingConfig cfg{};
    cfg.temperature       = base.temperature;
    cfg.top_k             = base.top_k;
    cfg.top_p             = base.top_p;
    cfg.min_p             = base.min_p;
    cfg.repeat_penalty    = base.repeat_penalty;
    cfg.frequency_penalty = frequency_penalty;
    cfg.presence_penalty  = presence_penalty;
    cfg.repeat_last_n     = base.repeat_last_n;
    cfg.seed              = base.seed;

    int32_t tok = -1;
    auto r = ctx->runner->sample_next(output_index, cfg, recent_tokens, n_recent_tokens, tok);
    if (!r.ok()) { set_last_error(r.error); return map_exec_status(r.status); }
    *out_token = tok;
    if (out_stopped) {
        bool stopped = ctx->model && ctx->model->tokenizer && ctx->model->tokenizer->is_eog(tok);
        if (!stopped && stop_tokens && n_stop_tokens > 0) {
            for (size_t i = 0; i < n_stop_tokens; ++i) {
                if (stop_tokens[i] == tok) {
                    stopped = true;
                    break;
                }
            }
        }
        *out_stopped = stopped;
    }
    return ZWAAN_STATUS_OK;
}

ZWAAN_API zwaan_status_t zwaan_sample_next(
        zwaan_context_t *               ctx,
        int32_t                         output_index,
        const zwaan_sampling_params_t * params,
        const zwaan_token_t *           recent_tokens,
        size_t                          n_recent_tokens,
        zwaan_token_t *                 out_token) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_token) { set_last_error("out_token is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (!validate_pod_in(params, "zwaan_sampling_params_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        if (ctx->runner->is_invalid()) {
            set_last_error("context is invalidated");
            return ZWAAN_STATUS_CONTEXT_INVALID;
        }
        const zwaan_sampling_params_t eff = params ? *params : zwaan_sampling_default_params();
        return run_sample_next(
            ctx, output_index, eff, 0.0f, 0.0f, recent_tokens, n_recent_tokens, nullptr, 0, nullptr, out_token);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_sample_next");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_sample_next_ex(
        zwaan_context_t *                  ctx,
        int32_t                            output_index,
        const zwaan_sampling_ex_params_t * params,
        const zwaan_token_t *              recent_tokens,
        size_t                             n_recent_tokens,
        zwaan_token_t *                    out_token) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_token) { set_last_error("out_token is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (!validate_pod_in(params, "zwaan_sampling_ex_params_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        if (ctx->runner->is_invalid()) {
            set_last_error("context is invalidated");
            return ZWAAN_STATUS_CONTEXT_INVALID;
        }
        const zwaan_sampling_ex_params_t eff = params ? *params : zwaan_sampling_ex_default_params();
        if (params && !validate_pod_in(&params->base, "zwaan_sampling_ex_params_t.base")) {
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        return run_sample_next(
            ctx,
            output_index,
            eff.base,
            eff.frequency_penalty,
            eff.presence_penalty,
            recent_tokens,
            n_recent_tokens,
            eff.stop_tokens,
            eff.n_stop_tokens,
            eff.out_stopped,
            out_token);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_sample_next_ex");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_context_get_telemetry(
        const zwaan_context_t * ctx,
        zwaan_telemetry_t *     out_telemetry) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_telemetry, "zwaan_telemetry_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        const auto s = ctx->runner->stats();
        std::memset(out_telemetry, 0, sizeof(*out_telemetry));
        out_telemetry->struct_size         = sizeof(zwaan_telemetry_t);
        out_telemetry->abi_version         = ZWAAN_ENGINE_ABI_VERSION;
        out_telemetry->eval_prefill_calls  = s.eval_prefill_calls;
        out_telemetry->eval_decode_calls   = s.eval_decode_calls;
        out_telemetry->tokens_prefilled    = s.tokens_prefilled;
        out_telemetry->tokens_decoded      = s.tokens_decoded;
        out_telemetry->last_eval_us        = s.last_compute_us;
        out_telemetry->last_logits_view_us = s.last_logits_d2h_us;
        out_telemetry->last_cancel_us      = s.last_cancel_us;
        uint64_t kv_mirror_cells = 0;
        if (ctx->runner->uses_paged_kv()) {
            const auto ps = ctx->runner->paged_kv_cache().stats();
            kv_mirror_cells = static_cast<uint64_t>(ps.host_blocks_used) * static_cast<uint64_t>(ps.block_size);
        }
        bool p3_ready = false;
        uint64_t p3_calls = 0;
        uint64_t p3_arena_bytes = 0;
        int32_t p3_buffers_active = 0;
        if (const auto * strm = ctx->runner->moe_streamer()) {
            const auto ms = strm->extended_stats();
            p3_ready          = strm->enabled();
            p3_calls          = ms.base.prefetch_requests;
            p3_arena_bytes    = ms.vram_stage_bytes_alloc;
            p3_buffers_active = static_cast<int32_t>(ms.active_ring_slots);
        }
        out_telemetry->kv_mirror_cells     = kv_mirror_cells;
        out_telemetry->kv_total_cells      = static_cast<uint64_t>(ctx->runner->config().n_ctx);
        out_telemetry->p3_calls            = p3_calls;
        out_telemetry->p3_arena_bytes      = p3_arena_bytes;
        out_telemetry->p3_buffers_active   = p3_buffers_active;
        out_telemetry->p3_ready            = p3_ready;
        out_telemetry->context_invalid     = s.context_invalid;
        if (ctx->model && ctx->model->weights && ctx->model->weights->gpu_device()) {
            size_t vf = 0, vt = 0;
            ggml_backend_dev_memory(ctx->model->weights->gpu_device(), &vf, &vt);
            out_telemetry->vram_free_bytes  = vf;
            out_telemetry->vram_total_bytes = vt;
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_get_telemetry");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_seq_fork_prefix(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    src_seq_id,
        zwaan_seq_id_t    dst_seq_id,
        int32_t           prefix_len,
        int32_t *         out_reused_tokens) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_reused_tokens) { set_last_error("out_reused_tokens is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        int32_t reused = 0;
        auto r = ctx->runner->seq_fork_prefix(src_seq_id, dst_seq_id, prefix_len, reused);
        if (!r.ok()) {
            set_last_error(r.error);
            return map_exec_status(r.status);
        }
        *out_reused_tokens = reused;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_seq_fork_prefix");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_kv_get_paged_stats(
        const zwaan_context_t *  ctx,
        zwaan_paged_kv_stats_t * out_stats) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_stats, "zwaan_paged_kv_stats_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        if (!ctx->runner->uses_paged_kv()) {
            set_last_error("context was not created with paged KV enabled");
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        const auto s = ctx->runner->paged_kv_cache().stats();
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->struct_size            = sizeof(zwaan_paged_kv_stats_t);
        out_stats->abi_version            = ZWAAN_ENGINE_ABI_VERSION;
        out_stats->block_size             = s.block_size;
        out_stats->gpu_blocks_total       = s.gpu_blocks_total;
        out_stats->gpu_blocks_used        = s.gpu_blocks_used;
        out_stats->gpu_blocks_pinned      = s.gpu_blocks_pinned;
        out_stats->host_blocks_total      = s.host_blocks_total;
        out_stats->host_blocks_used       = s.host_blocks_used;
        out_stats->host_blocks_pinned     = s.host_blocks_pinned;
        out_stats->shared_blocks          = s.shared_blocks;
        out_stats->cached_unreferenced    = s.cached_unreferenced;
        out_stats->migrating_blocks       = s.migrating_blocks;
        out_stats->gpu_bytes_total        = s.gpu_bytes_total;
        out_stats->host_bytes_total       = s.host_bytes_total;
        out_stats->logical_kv_bytes       = s.logical_kv_bytes;
        out_stats->physical_kv_bytes_used = s.physical_kv_bytes_used;
        out_stats->prefix_hits            = s.prefix_hits;
        out_stats->prefix_misses          = s.prefix_misses;
        out_stats->cow_copies             = s.cow_copies;
        out_stats->cow_bytes              = s.cow_bytes;
        out_stats->mig_h2d_count          = s.mig_h2d_count;
        out_stats->mig_d2h_count          = s.mig_d2h_count;
        out_stats->mig_bytes              = s.mig_bytes;
        out_stats->evictions              = s.evictions;
        out_stats->reclaims               = s.reclaims;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_kv_get_paged_stats");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_kv_migrate_seq(
        zwaan_context_t * ctx,
        zwaan_seq_id_t    seq_id,
        uint32_t          target_tier) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (target_tier > 1u) {
            set_last_error("invalid target_tier (expected 0=host or 1=gpu)");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        auto r = ctx->runner->kv_migrate_seq(seq_id, target_tier == 1u ? KvTier::Gpu : KvTier::Host, false);
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_kv_migrate_seq");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_context_get_exec_stats(
        const zwaan_context_t * ctx,
        zwaan_exec_stats_t *    out_stats) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_stats, "zwaan_exec_stats_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        const auto s = ctx->runner->stats();
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->struct_size           = sizeof(zwaan_exec_stats_t);
        out_stats->abi_version           = ZWAAN_ENGINE_ABI_VERSION;
        out_stats->graph_builds          = s.graph_builds;
        out_stats->graph_allocs          = s.graph_allocs;
        out_stats->graph_reuses          = s.graph_reuses;
        out_stats->sync_calls            = s.sync_calls;
        out_stats->last_graph_build_us   = s.last_graph_build_us;
        out_stats->last_graph_alloc_us   = s.last_graph_alloc_us;
        out_stats->last_compute_us       = s.last_compute_us;
        out_stats->last_logits_d2h_us    = s.last_logits_d2h_us;
        out_stats->compute_workspace_gpu = s.compute_workspace_gpu;
        out_stats->compute_workspace_cpu = s.compute_workspace_cpu;
        out_stats->kv_cache_bytes        = s.kv_cache_bytes;
        out_stats->last_sched_splits     = s.last_sched_splits;
        out_stats->last_n_outputs        = s.last_n_outputs;
        out_stats->using_flash_attn      = s.using_flash_attn;
        out_stats->using_gpu_argmax      = s.using_gpu_argmax;
        out_stats->using_pinned_host     = s.using_pinned_host;
        out_stats->paged_kv_active       = ctx->runner->uses_paged_kv();
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_get_exec_stats");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_tokenize(
        const zwaan_model_t * model,
        const char *          text,
        size_t                text_len,
        bool                  add_special,
        bool                  parse_special,
        zwaan_token_t *       out_tokens,
        size_t                max_tokens,
        size_t *              out_n_tokens) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_n_tokens) { set_last_error("out_n_tokens is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        const std::string s = (text && text_len > 0) ? std::string(text, text_len) : std::string{};
        const auto ids = model->tokenizer->encode(s, add_special, parse_special);
        *out_n_tokens = ids.size();
        if (!out_tokens || max_tokens < ids.size()) {
            return ids.empty() ? ZWAAN_STATUS_OK : ZWAAN_STATUS_BUFFER_TOO_SMALL;
        }
        if (!ids.empty()) {
            std::memcpy(out_tokens, ids.data(), ids.size() * sizeof(zwaan_token_t));
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_tokenize");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_token_to_piece(
        const zwaan_model_t * model,
        zwaan_token_t         token,
        bool                  special,
        char *                out_buf,
        size_t                buf_size,
        size_t *              out_len) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        const std::string p = model->tokenizer->token_to_piece(token, special);
        *out_len = p.size();
        if (!out_buf || buf_size < p.size()) {
            return p.empty() ? ZWAAN_STATUS_OK : ZWAAN_STATUS_BUFFER_TOO_SMALL;
        }
        if (!p.empty()) { std::memcpy(out_buf, p.data(), p.size()); }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_token_to_piece");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_detokenize(
        const zwaan_model_t * model,
        const zwaan_token_t * tokens,
        size_t                n_tokens,
        bool                  remove_special,
        bool                  unparse_special,
        char *                out_buf,
        size_t                buf_size,
        size_t *              out_len) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        const std::string s = model->tokenizer->decode(tokens, n_tokens, remove_special, unparse_special);
        *out_len = s.size();
        if (!out_buf || buf_size < s.size()) {
            return s.empty() ? ZWAAN_STATUS_OK : ZWAAN_STATUS_BUFFER_TOO_SMALL;
        }
        if (!s.empty()) { std::memcpy(out_buf, s.data(), s.size()); }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_detokenize");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API bool zwaan_token_is_eog(const zwaan_model_t * model, zwaan_token_t token) {
    if (!model || !model->tokenizer) { return false; }
    return model->tokenizer->is_eog(token);
}

ZWAAN_API zwaan_status_t zwaan_apply_chat_template(
        const zwaan_model_t *        model,
        const char *                 tmpl_override,
        const zwaan_chat_message_t * messages,
        size_t                       n_messages,
        bool                         add_assistant,
        char *                       out_buf,
        size_t                       buf_size,
        size_t *                     out_len) {
    clear_last_error_impl();
    try {
        if (!model || !model->tokenizer) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_len) { set_last_error("out_len is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (n_messages > 0 && !messages) { set_last_error("messages is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }

        std::vector<ChatMessage> vec;
        vec.reserve(n_messages);
        for (size_t i = 0; i < n_messages; ++i) {
            vec.push_back(ChatMessage{
                messages[i].role ? messages[i].role : "",
                messages[i].content ? messages[i].content : ""
            });
        }
        std::string rendered;
        auto r = model->tokenizer->apply_chat_template(
            vec, add_assistant, tmpl_override ? tmpl_override : "", rendered);
        if (!r.ok) {
            set_last_error(r.error);
            return ZWAAN_STATUS_UNSUPPORTED;
        }
        *out_len = rendered.size();
        if (!out_buf || buf_size < rendered.size()) {
            return rendered.empty() ? ZWAAN_STATUS_OK : ZWAAN_STATUS_BUFFER_TOO_SMALL;
        }
        if (!rendered.empty()) { std::memcpy(out_buf, rendered.data(), rendered.size()); }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_apply_chat_template");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
