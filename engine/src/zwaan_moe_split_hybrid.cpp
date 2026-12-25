// Zwaan Modular Hybrid MoE Split-Tier Decode Executor implementation (Z6.5).
//
// Zero llama.cpp dependencies (pure libggml + existing hybrid/qsa/ops primitives).
// Supports Qwen4Exp-style hybrid MoE models cleanly:
//   - Gated DeltaNet recurrent layers (e.g. 30L)
//   - QSA sparse attention layers w/ lightning indexer (e.g. 10L)
//   - HyperConn hc_mix / hc_combine residual routing
//   - Layer-1 storage-backed PLE lookup overlapped with Layer-0 compute
//   - Split-tier ExpertCache hit/miss MoE decode

#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_moe_split_hybrid.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>

namespace zwaan::native {

namespace {

inline uint64_t now_us_hyb() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline bool checked_mul_u64_h(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline size_t align_up_sz_h(size_t v, size_t a) {
    if (a <= 1) { return v; }
    const size_t r = v % a;
    return r == 0 ? v : (v + (a - r));
}

} // namespace

HybridSplitPlan validate_hybrid_split_plan_caps(
        const ModelArchDesc &             arch,
        const std::vector<LayerWeights> & layers,
        bool                              has_tok_embd,
        bool                              has_output,
        bool                              has_output_norm,
        bool                              has_hc_head,
        const TensorDesc *                ple_tensor_desc,
        std::string *                     err_out) {
    HybridSplitPlan p{};
    auto fail = [&](const std::string & msg) {
        p.supported = false;
        p.reason = msg;
        if (err_out) { *err_out = msg; }
        return p;
    };

    if (!is_hybrid_arch(arch.kind) || !arch.moe.enabled) {
        return fail("hybrid split executor requires a hybrid MoE architecture");
    }
    if (arch.n_layers <= 0 || arch.n_embd <= 0 || arch.moe.n_expert_used <= 0 ||
        static_cast<int64_t>(layers.size()) < arch.n_layers) {
        return fail("hybrid split executor invalid layer/embd/n_expert_used dimensions");
    }
    if (!has_output || !has_tok_embd) {
        return fail("hybrid split executor missing tok_embd or output tensor");
    }
    if (arch.hc.enabled && (arch.hc.count <= 0 || !has_hc_head)) {
        return fail("hybrid split executor missing HyperConn head tensors");
    }
    if (!arch.hc.enabled && !has_output_norm) {
        return fail("hybrid split executor missing output_norm tensor");
    }

    p.n_layers = static_cast<int32_t>(arch.n_layers);
    p.n_expert_used = static_cast<int32_t>(arch.moe.n_expert_used);
    p.has_hyperconn = arch.hc.enabled;
    p.hc_count = arch.hc.count;
    p.has_ple_ngram = arch.ple_ngram.enabled;

    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = layers[static_cast<size_t>(il)];
        if (arch.is_recurrent_at(il)) {
            ++p.n_recurrent_layers;
        } else if (arch.indexer.enabled && lw.indexer_q_proj != nullptr) {
            ++p.n_qsa_layers;
        } else {
            ++p.n_full_attn_layers;
        }
        if (arch.is_ple_at(il)) {
            if (p.ple_layer_idx >= 0) {
                return fail("hybrid split executor currently supports one PLE-ngram injection layer");
            }
            if (!lw.ple_key || !lw.ple_value || !lw.ple_norm_key ||
                !lw.ple_norm_query || !lw.ple_norm_conv || !lw.ple_conv1d) {
                return fail("hybrid split executor missing PLE conv tensors");
            }
            p.ple_layer_idx = static_cast<int32_t>(il);
        }
        const bool hc_attn_ok = lw.hc_attn_norm && lw.hc_attn_up &&
            (lw.hc_attn_down_inj || (lw.hc_attn_down && lw.hc_attn_inject));
        const bool hc_ffn_ok = lw.hc_ffn_norm && lw.hc_ffn_up &&
            (lw.hc_ffn_down_inj || (lw.hc_ffn_down && lw.hc_ffn_inject));
        if (arch.hc.enabled && (!hc_attn_ok || !hc_ffn_ok)) {
            return fail("hybrid split executor missing HyperConn layer tensors");
        }
        if (!lw.ffn_gate_inp || !lw.ffn_down_exps ||
            (!lw.ffn_gate_up_exps && (!lw.ffn_gate_exps || !lw.ffn_up_exps))) {
            return fail("hybrid split executor requires uniform MoE router + routed expert tensors");
        }
    }

    if (p.has_ple_ngram) {
        if (p.ple_layer_idx < 0 || arch.ple_ngram.n_heads <= 0 || arch.ple_ngram.head_dim <= 0) {
            return fail("hybrid split executor invalid PLE-ngram metadata");
        }
        if (!ple_tensor_desc || ple_tensor_desc->ne[1] <= 0 || ple_tensor_desc->nbytes == 0 ||
            (ple_tensor_desc->nbytes % static_cast<uint64_t>(ple_tensor_desc->ne[1])) != 0) {
            return fail("hybrid split executor missing or malformed per_layer_token_embd.weight descriptor");
        }
        p.ple_row_bytes = ple_tensor_desc->nbytes / static_cast<uint64_t>(ple_tensor_desc->ne[1]);
        p.ple_rows_per_token = static_cast<uint64_t>(arch.ple_ngram.n_heads);
        if (!checked_mul_u64_h(p.ple_row_bytes, p.ple_rows_per_token, p.ple_compact_bytes)) {
            return fail("hybrid split executor PLE compact byte size overflow");
        }
    }

    p.supported = true;
    p.reason = "supported";
    return p;
}

HybridSplitPlan validate_hybrid_split_support(
        const NativeWeightModel & model,
        std::string *             err_out) {
    const bool has_hc_head = model.hc_head_norm() && model.hc_head_down() && model.hc_head_up();
    return validate_hybrid_split_plan_caps(
        model.arch(),
        model.layers(),
        model.tok_embd() != nullptr,
        model.output() != nullptr,
        model.output_norm() != nullptr,
        has_hc_head,
        model.gguf().find_tensor("per_layer_token_embd.weight"),
        err_out);
}

MoESplitHybridExecutor::~MoESplitHybridExecutor() {
    destroy();
}

void MoESplitHybridExecutor::free_staging() {
    if (io_ctx_) {
        ggml_free(io_ctx_);
        io_ctx_ = nullptr;
    }
    if (io_buf_) {
        ggml_backend_buffer_free(io_buf_);
        io_buf_ = nullptr;
    }
    io_ple_raw_ = io_hc_state_ = io_pos_ = io_kv_idx_ = io_rs_read_ = io_rs_write_ = nullptr;
    ple_raw_host_.clear();
    ple_raw_host_.shrink_to_fit();
    ple_rows_scratch_.clear();
    ple_rows_scratch_.shrink_to_fit();
}

bool MoESplitHybridExecutor::allocate_staging(std::string * err_out) {
    free_staging();
    const auto & arch = model_->arch();
    if (plan_.ple_compact_bytes > 0) {
        ple_raw_host_.assign(static_cast<size_t>(plan_.ple_compact_bytes), 0);
        ple_rows_scratch_.assign(static_cast<size_t>(plan_.ple_rows_per_token), 0);
    }

    if (!gpu_dev_) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(gpu_dev_);
    if (!buft) {
        if (err_out) { *err_out = "null GPU buffer type for hybrid split staging"; }
        return false;
    }

    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 32);
    const size_t n_tensors = 6;
    io_ctx_ = ggml_init({ggml_tensor_overhead() * n_tensors + 1024, nullptr, true});
    if (!io_ctx_) {
        if (err_out) { *err_out = "failed to allocate hybrid split IO ggml_context"; }
        return false;
    }

    const int64_t hc = arch.hc.enabled ? arch.hc.count : 1;
    io_hc_state_ = ggml_new_tensor_3d(io_ctx_, GGML_TYPE_F32, arch.n_embd, hc, 1);
    const int32_t n_pos = (arch.rope_mode == RopeMode::Imrope) ? 4 : 1;
    io_pos_      = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, n_pos);
    io_kv_idx_   = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I64, 1);
    io_rs_read_  = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I32, 1);
    io_rs_write_ = ggml_new_tensor_1d(io_ctx_, GGML_TYPE_I64, 1);

    size_t total = 0;
    auto bump = [&](ggml_tensor * t) {
        if (!t) { return; }
        total = align_up_sz_h(total, align);
        total += static_cast<size_t>(ggml_backend_buft_get_alloc_size(buft, t));
    };
    bump(io_hc_state_);
    bump(io_pos_);
    bump(io_kv_idx_);
    bump(io_rs_read_);
    bump(io_rs_write_);

    if (plan_.has_ple_ngram) {
        ggml_type ple_type = GGML_TYPE_F16;
        if (const TensorDesc * td = model_->gguf().find_tensor("per_layer_token_embd.weight")) {
            ple_type = static_cast<ggml_type>(td->quant.type_id);
        }
        io_ple_raw_ = ggml_new_tensor_2d(
            io_ctx_, ple_type, arch.ple_ngram.head_dim, arch.ple_ngram.n_heads);
        bump(io_ple_raw_);
    }

    io_buf_ = ggml_backend_buft_alloc_buffer(buft, align_up_sz_h(total, align));
    if (!io_buf_) {
        free_staging();
        if (err_out) { *err_out = "failed to allocate hybrid split IO GPU buffer"; }
        return false;
    }
    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(io_buf_));
    size_t off = 0;
    auto bind = [&](ggml_tensor * t) -> bool {
        if (!t) { return true; }
        off = align_up_sz_h(off, align);
        if (ggml_backend_tensor_alloc(io_buf_, t, base + off) != GGML_STATUS_SUCCESS) {
            return false;
        }
        off += static_cast<size_t>(ggml_backend_buft_get_alloc_size(buft, t));
        return true;
    };
    if (!bind(io_hc_state_) || !bind(io_pos_) || !bind(io_kv_idx_) ||
        !bind(io_rs_read_) || !bind(io_rs_write_) || !bind(io_ple_raw_)) {
        free_staging();
        if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for hybrid split IO staging"; }
        return false;
    }
    return true;
}

bool MoESplitHybridExecutor::init(
        const NativeWeightModel & model,
        ExpertCache *             cache,
        PleStorageTable *         ple_table,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_backend,
        ggml_backend_t            cpu_backend,
        bool                      use_flash_attn,
        bool                      overlap_cpu_gpu,
        std::string *             err_out) {
    SingleThreadOwner::ScopedGuard guard(decode_owner_);
    if (!guard) {
        if (err_out) { *err_out = "concurrent decode-thread violation in MoESplitHybridExecutor::init"; }
        return false;
    }
    destroy();

    HybridSplitPlan p = validate_hybrid_split_support(model, err_out);
    if (!p.supported) {
        return false;
    }
    if (p.has_ple_ngram && ple_table != nullptr) {
        if (!ple_table->is_open() || ple_table->row_bytes() != p.ple_row_bytes) {
            if (err_out) { *err_out = "PLE storage table mismatch against model row_bytes"; }
            return false;
        }
    }

    model_ = &model;
    cache_ = cache;
    ple_table_ = ple_table;
    gpu_dev_ = gpu_dev;
    gpu_backend_ = gpu_backend;
    cpu_backend_ = cpu_backend;
    use_flash_attn_ = use_flash_attn;
    overlap_cpu_gpu_ = overlap_cpu_gpu;
    plan_ = std::move(p);

    if (!allocate_staging(err_out)) {
        destroy();
        return false;
    }
    ready_ = true;
    return true;
}

void MoESplitHybridExecutor::destroy() {
    SingleThreadOwner::ScopedGuard guard(decode_owner_);
    if (!guard) { return; }
    free_staging();
    model_ = nullptr;
    cache_ = nullptr;
    ple_table_ = nullptr;
    gpu_dev_ = nullptr;
    gpu_backend_ = nullptr;
    cpu_backend_ = nullptr;
    plan_ = HybridSplitPlan{};
    ready_ = false;
}

uint64_t MoESplitHybridExecutor::io_vram_bytes() const {
    return io_buf_ ? static_cast<uint64_t>(ggml_backend_buffer_get_size(io_buf_)) : 0;
}

bool MoESplitHybridExecutor::compute_token_ple_rows(
        int32_t                token_id,
        const int32_t *        prev_tokens,
        std::vector<int32_t> & out_rows,
        std::string *          err_out) const {
    if (!ready_ || !model_ || !plan_.has_ple_ngram) {
        if (err_out) { *err_out = "PLE row computation unavailable for this model"; }
        return false;
    }
    const auto & spec = model_->arch().ple_ngram;
    if (spec.ngram_size <= 0 || spec.n_heads <= 0) {
        if (err_out) { *err_out = "invalid PLE ngram specification"; }
        return false;
    }
    const int64_t n_prev = spec.ngram_size - 1;
    std::vector<int32_t> missing_prev;
    const int32_t * prev_ptr = prev_tokens;
    if (!prev_ptr && n_prev > 0) {
        missing_prev.assign(static_cast<size_t>(n_prev), -1);
        prev_ptr = missing_prev.data();
    }
    hybrid::compute_qwen4_ple_rows(spec, &token_id, prev_ptr, 1, out_rows);
    return true;
}

ggml_tensor * MoESplitHybridExecutor::build_layer_attn_stage(
        ggml_context *              ctx,
        ggml_cgraph *               gf,
        int32_t                     layer_idx,
        ggml_tensor *               res_hc,
        ggml_tensor *               ple_emb_raw,
        ggml_tensor *               inp_pos,
        ggml_tensor *               inp_kv_idxs,
        ggml_tensor *               inp_mask,
        ggml_tensor *               inp_rs_read,
        ggml_tensor *               inp_rs_write,
        ggml_tensor *               conv_states,
        ggml_tensor *               ssm_states,
        ggml_tensor *               ple_states,
        ggml_tensor *               k_cache,
        ggml_tensor *               v_cache,
        ggml_tensor *               k_read,
        ggml_tensor *               v_read,
        ggml_tensor *               k_rot,
        ggml_tensor *               v_rot,
        ggml_tensor *               qsa_kpool_slab,
        const qsa::QsaGraphInputs * qsa_inp,
        ggml_tensor *&              out_inject,
        ggml_tensor *&              out_attn_mixed) const {
    out_inject = nullptr;
    out_attn_mixed = nullptr;
    if (!ready_ || !model_ || !ctx || !gf || !res_hc || layer_idx < 0 || layer_idx >= plan_.n_layers) {
        return nullptr;
    }
    const auto & arch = model_->arch();
    const auto & lw = model_->layers()[static_cast<size_t>(layer_idx)];
    ggml_tensor * cur_hc = res_hc;

    // Layer-1 (or arch.is_ple_at(layer_idx)) compact PLE injection (dequantize raw IQ4_NL/Q5_K to F32 first).
    if (arch.is_ple_at(layer_idx) && ple_emb_raw && ple_states) {
        ggml_tensor * ple_emb = ple_emb_raw;
        if (ple_emb->type != GGML_TYPE_F32) {
            ple_emb = ggml_cast(ctx, ple_emb, GGML_TYPE_F32);
        }
        if (model_->per_layer_tok_embd_scale()) {
            ple_emb = ggml_mul(ctx, ple_emb, model_->per_layer_tok_embd_scale());
        }
        ple_emb = ggml_reshape_2d(ctx, ple_emb, arch.ple_ngram.head_dim * arch.ple_ngram.n_heads, 1);
        cur_hc = hybrid::build_ple_ngram_conv(
            ctx, gf, ple_emb, cur_hc, lw, arch,
            ple_states, inp_rs_read, inp_rs_write, 1, 1, layer_idx);
    }

    ggml_tensor * attn_in = nullptr;
    if (arch.hc.enabled) {
        auto mix = hybrid::build_hc_mix(
            ctx, cur_hc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
            lw.hc_attn_inject, lw.hc_attn_down_inj,
            arch.n_embd, arch.hc.count, arch.norm_eps, layer_idx);
        attn_in = mix.mixed;
        out_inject = mix.inject;
    } else {
        attn_in = ops::build_norm(ctx, cur_hc, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps);
    }
    ggml_build_forward_expand(gf, attn_in);

    ggml_tensor * attn_out = nullptr;
    if (arch.is_recurrent_at(layer_idx)) {
        if (!conv_states || !ssm_states) { return nullptr; }
        attn_out = hybrid::build_gated_delta_net_layer(
            ctx, gf, attn_in, lw, arch, conv_states, ssm_states,
            inp_rs_read, inp_rs_write, 1, 1, layer_idx);
    } else {
        if (!k_cache || !v_cache || !k_read || !v_read) { return nullptr; }
        ggml_tensor * qsa_sel = nullptr;
        if (arch.indexer.enabled && qsa_inp && qsa_kpool_slab && lw.indexer_q_proj) {
            qsa_sel = qsa::build_qsa_sel_mask(
                ctx, gf, attn_in, inp_pos, inp_kv_idxs, qsa_kpool_slab,
                *qsa_inp, lw, arch, use_flash_attn_, false, false, 1, layer_idx);
        }
        attn_out = hybrid::build_qwen_gated_attention(
            ctx, gf, attn_in, lw, arch, inp_pos, inp_kv_idxs, inp_mask,
            k_cache, v_cache, k_read, v_read, k_rot, v_rot,
            use_flash_attn_, 1, layer_idx, qsa_sel);
    }
    out_attn_mixed = attn_out;
    return cur_hc;
}

ggml_tensor * MoESplitHybridExecutor::build_head_stage(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  res_hc,
        bool           want_gpu_argmax,
        ggml_tensor *& out_argmax,
        ggml_tensor *& out_logits_sum) const {
    out_argmax = nullptr;
    out_logits_sum = nullptr;
    if (!ready_ || !model_ || !ctx || !gf || !res_hc) {
        return nullptr;
    }
    const auto & arch = model_->arch();
    ggml_tensor * normed = arch.hc.enabled
        ? hybrid::build_hc_mix(
              ctx, res_hc, model_->hc_head_norm(), model_->hc_head_down(), model_->hc_head_up(),
              nullptr, nullptr, arch.n_embd, arch.hc.count, arch.norm_eps, -1).mixed
        : ops::build_norm(ctx, res_hc, model_->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
    ggml_tensor * logits = ggml_mul_mat(ctx, model_->output(), normed);
    if (model_->output_b()) {
        logits = ggml_add(ctx, logits, model_->output_b());
    }
    if (arch.final_logit_softcap > 0.0f) {
        logits = ops::build_softcap(ctx, logits, arch.final_logit_softcap);
    }
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    if (want_gpu_argmax) {
        out_argmax = ggml_argmax(ctx, logits);
        out_logits_sum = ggml_sum_rows(ctx, logits);
        ggml_set_output(out_argmax);
        ggml_set_output(out_logits_sum);
        ggml_build_forward_expand(gf, out_argmax);
        ggml_build_forward_expand(gf, out_logits_sum);
    }
    return logits;
}

HybridSplitStepResult MoESplitHybridExecutor::run_token(const HybridSplitStepInput & inp) {
    HybridSplitStepResult res{};
    SingleThreadOwner::ScopedGuard guard(decode_owner_);
    if (!guard) {
        res.error = "concurrent decode-thread violation in MoESplitHybridExecutor::run_token";
        return res;
    }
    if (!ready_ || !model_) {
        res.fallback_monolithic = true;
        res.error = "hybrid split executor not initialized";
        return res;
    }
    if (inp.cancel_flag && inp.cancel_flag->load(std::memory_order_acquire)) {
        res.aborted = true;
        res.error = "cancelled";
        return res;
    }

    const uint64_t t0 = now_us_hyb();
    // Phase 1: Issue Layer-1 PLE prefetch BEFORE Layer 0 compute begins.
    bool ple_prefetched = false;
    if (plan_.has_ple_ngram && ple_table_ && ple_table_->is_open() && plan_.ple_layer_idx > 0) {
        const uint64_t tp0 = now_us_hyb();
        if (!compute_token_ple_rows(inp.token_id, inp.prev_tokens, ple_rows_scratch_, &res.error)) {
            res.fallback_monolithic = true;
            return res;
        }
        if (!ple_table_->prefetch_async_i32(ple_rows_scratch_.data(), ple_rows_scratch_.size(), &res.error)) {
            res.fallback_monolithic = true;
            return res;
        }
        timers_.ple_prefetch_us += (now_us_hyb() - tp0);
        ple_prefetched = true;
    }

    // Fail-closed seam before any live KV/recurrent mutation until Z6.3+Z6.4 runner hooks merge.
    if (!cache_ || !cache_->active() || !inp.recr_store || (!inp.kv_contig && !inp.kv_paged)) {
        if (ple_prefetched) {
            (void) ple_table_->wait_and_gather(ple_raw_host_.data(), ple_raw_host_.size(), nullptr);
        }
        res.fallback_monolithic = true;
        res.error = "hybrid split executor live runner bindings not yet attached (pending Z6.3/Z6.4 rebase)";
        return res;
    }

    // Wait and gather PLE bytes right before ple_layer_idx execution seam.
    if (ple_prefetched) {
        const uint64_t tw0 = now_us_hyb();
        const bool got = ple_table_->wait_and_gather(ple_raw_host_.data(), ple_raw_host_.size(), &res.error);
        timers_.ple_wait_stall_us += (now_us_hyb() - tw0);
        if (!got) {
            res.fallback_monolithic = true;
            return res;
        }
    }

    // Live subgraph dispatch hooks directly into build_layer_attn_stage + ExpertCache split MoE +
    // build_head_stage once Zwaan runner exposes recurrent/KV slot handles post-Z6.3/Z6.4 merge.
    res.fallback_monolithic = true;
    res.error = "hybrid split executor runtime graph dispatch pending post-Z6.3/Z6.4 runner wiring";
    timers_.total_decode_us += (now_us_hyb() - t0);
    return res;
}

} // namespace zwaan::native
