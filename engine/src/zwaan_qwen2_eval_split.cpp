// Zwaan Native Qwen2 / Hybrid Runner — Split-Tier MoE Decode & Prefill Dispatch.
// Split out of zwaan_qwen2_eval.cpp to keep translation units cohesive and <850 lines.

#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace zwaan::native {

namespace {

inline uint16_t f32_to_f16_mask_sd(float v) {
    if (v == 0.0f) { return 0x0000u; }
    if (std::isinf(v) && v < 0.0f) { return 0xFC00u; }
    return ggml_fp32_to_fp16(v);
}

} // namespace

bool Qwen2Runner::try_eval_split_decode(
        const int32_t *              tokens,
        const std::vector<int32_t> & out_ids,
        bool                         need_eval_cb,
        bool                         use_gpu_argmax,
        bool                         time_phases,
        int32_t                      n_kv,
        const BatchKvPlan &          plan,
        PagedBatchPlan &             pplan,
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        bool                         plan_is_overwrite,
        const SplitPlanHooks &       hooks,
        bool &                       plan_settled,
        ExecResult &                 out_res,
        int32_t                      rs_slot,
        const qsa::QsaKpoolPlan *    qsa_plan,
        RecurrentBatchPlan *         rplan) {
    if (out_ids.size() != 1 || need_eval_cb || !expert_cache_ || !expert_cache_->active() ||
        (cfg_.paged_kv && pplan.exec_tier != KvTier::Gpu) ||
        (!cfg_.paged_kv && !kv_.on_gpu())) {
        return false;
    }
    auto fill_1row_global_mask = [&](PinnedHostBuf & buf, int32_t eff_n_kv, bool single_seq_f,
                                     const void *& out_ptr, size_t & out_bytes) {
        const int32_t p_i = plan_positions[0];
        if (use_flash_attn_) {
            const uint16_t h_zero = f32_to_f16_mask_sd(0.0f);
            const uint16_t h_ninf = f32_to_f16_mask_sd(-INFINITY);
            out_bytes = static_cast<size_t>(eff_n_kv) * sizeof(uint16_t);
            const bool had_bytes = buf.capacity() >= out_bytes;
            const uint64_t cur_pkv_epoch = cfg_.paged_kv ? pkv_.layout_epoch() : 0u;
            const bool can_delta_base = had_bytes && cached_mask_is_split_ && !plan_is_overwrite &&
                cached_mask_nkv_ == eff_n_kv && cached_mask_pos_ >= 0 && p_i == cached_mask_pos_ + 1;
            const bool paged_delta = can_delta_base && cfg_.paged_kv &&
                cached_mask_seq_id_ == plan_seq_ids[0] &&
                cached_mask_paged_epoch_ == cur_pkv_epoch &&
                plan_kv_idxs[0] >= 0 && plan_kv_idxs[0] < eff_n_kv;
            const bool contig_delta = can_delta_base && !cfg_.paged_kv && single_seq_f &&
                p_i >= 0 && p_i < eff_n_kv;
            buf.ensure_bytes(out_bytes);
            uint16_t * row = buf.as<uint16_t>();
            if (paged_delta) {
                row[static_cast<size_t>(plan_kv_idxs[0])] = h_zero;
                cached_mask_pos_ = p_i;
            } else if (contig_delta) {
                row[static_cast<size_t>(p_i)] = h_zero;
                cached_mask_pos_ = p_i;
            } else {
                if (single_seq_f) {
                    const int32_t hi = std::min<int32_t>(std::max<int32_t>(0, p_i + 1), eff_n_kv);
                    if (hi > 0) { std::memset(row, 0, static_cast<size_t>(hi) * sizeof(uint16_t)); }
                    if (hi < eff_n_kv) { std::fill_n(row + hi, static_cast<size_t>(eff_n_kv - hi), h_ninf); }
                } else if (!cfg_.paged_kv) {
                    const int32_t s_i = plan_seq_ids[0];
                    for (int32_t c = 0; c < eff_n_kv; ++c) {
                        row[c] = (kv_.cell_seq_id(c) == s_i && kv_.cell_pos(c) >= 0 && kv_.cell_pos(c) <= p_i) ? h_zero : h_ninf;
                    }
                } else {
                    std::fill_n(row, static_cast<size_t>(eff_n_kv), h_ninf);
                    pkv_.seq_block_slots(plan_seq_ids[0], paged_slots_scratch_);
                    const uint32_t bs = pkv_.block_size();
                    for (int32_t cp = 0; cp <= p_i; ++cp) {
                        const size_t lb = static_cast<size_t>(cp) / bs;
                        if (lb < paged_slots_scratch_.size() &&
                            paged_slots_scratch_[lb] != std::numeric_limits<uint32_t>::max()) {
                            const int32_t c = static_cast<int32_t>(
                                paged_slots_scratch_[lb] * bs + (static_cast<uint32_t>(cp) % bs));
                            if (c >= 0 && c < eff_n_kv) { row[c] = h_zero; }
                        }
                    }
                }
                if (cfg_.paged_kv || single_seq_f) {
                    cached_mask_pos_ = p_i;
                    cached_mask_nkv_ = eff_n_kv;
                    cached_mask_seq_id_ = plan_seq_ids[0];
                    cached_mask_paged_epoch_ = cur_pkv_epoch;
                    cached_mask_is_split_ = true;
                } else {
                    invalidate_cached_mask();
                }
            }
            out_ptr = row;
        } else {
            out_bytes = static_cast<size_t>(eff_n_kv) * sizeof(float);
            buf.ensure_bytes(out_bytes);
            float * row = buf.as<float>();
            if (single_seq_f) {
                for (int32_t c = 0; c < eff_n_kv; ++c) { row[c] = (c <= p_i) ? 0.0f : -INFINITY; }
            } else if (!cfg_.paged_kv) {
                const int32_t s_i = plan_seq_ids[0];
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    row[c] = (kv_.cell_seq_id(c) == s_i && kv_.cell_pos(c) >= 0 && kv_.cell_pos(c) <= p_i) ? 0.0f : -INFINITY;
                }
            } else {
                std::fill_n(row, static_cast<size_t>(eff_n_kv), -INFINITY);
                pkv_.seq_block_slots(plan_seq_ids[0], paged_slots_scratch_);
                const uint32_t bs = pkv_.block_size();
                for (int32_t cp = 0; cp <= p_i; ++cp) {
                    const size_t lb = static_cast<size_t>(cp) / bs;
                    if (lb < paged_slots_scratch_.size() &&
                        paged_slots_scratch_[lb] != std::numeric_limits<uint32_t>::max()) {
                        const int32_t c = static_cast<int32_t>(
                            paged_slots_scratch_[lb] * bs + (static_cast<uint32_t>(cp) % bs));
                        if (c >= 0 && c < eff_n_kv) { row[c] = 0.0f; }
                    }
                }
            }
            invalidate_cached_mask();
            out_ptr = row;
        }
    };
    if (is_hybrid_) {
        std::vector<HybridHiddenCaptureSpec> hcaps;
        if (hidden_capture_enabled_ && !prepare_hybrid_hidden_capture(hcaps)) {
            return false;
        }
        if (!hybrid_split_exec_ || n_kv > hybrid_split_exec_->max_mask_nkv()) {
            return false;
        }
        if (!hybrid_split_exec_->ready() &&
            hybrid_split_exec_->should_try_reacquire(expert_cache_->arena_generation(), current_glm_bucket_epoch())) {
            (void)hybrid_split_exec_->reacquire_buffers();
        }
        if (!hybrid_split_exec_->ready()) {
            return false;
        }
        const auto & arch = model_->arch();
        split_embd_scratch_.resize(static_cast<size_t>(arch.n_embd));
        if (!dequant_tokens_to_host(tokens, 1, split_embd_scratch_.data())) {
            hooks.abort();
            out_res = {ExecStatus::InternalError, "host token embedding dequantization failed in hybrid split decode"};
            return true;
        }
        const void * mg_ptr = nullptr;
        size_t mg_b = 0;
        if (has_global_attn_) {
            const bool single_seq_f = !cfg_.paged_kv && kv_.is_contiguous_single_seq();
            fill_1row_global_mask(pinned_mask_, n_kv, single_seq_f, mg_ptr, mg_b);
        }
        prev_toks_scratch_.clear();
        if (arch.ple_ngram.enabled && arch.ple_ngram.ngram_size > 1) {
            const int64_t n_prev = arch.ple_ngram.ngram_size - 1;
            prev_toks_scratch_.assign(static_cast<size_t>(n_prev), -1);
            const auto hist = recr_.seq_tokens(rs_slot);
            for (int64_t k = 0; k < n_prev; ++k) {
                const int64_t back = n_prev - k;
                const int64_t h_idx = static_cast<int64_t>(hist.size()) - back;
                if (h_idx >= 0) { prev_toks_scratch_[static_cast<size_t>(k)] = hist[static_cast<size_t>(h_idx)]; }
            }
        }
        float * full_lg = nullptr;
        if (!use_gpu_argmax) {
            pinned_logits_.ensure_bytes(static_cast<size_t>(arch.n_vocab) * sizeof(float));
            full_lg = pinned_logits_.as<float>();
        }
        HybridSplitStepInput hin{};
        hin.token_id          = tokens[0];
        hin.prev_tokens       = prev_toks_scratch_.empty() ? nullptr : prev_toks_scratch_.data();
        hin.n_kv              = n_kv;
        hin.pos_val           = plan_positions[0];
        hin.kv_slot           = plan_kv_idxs[0];
        hin.rs_read_slot      = rs_slot;
        hin.rs_write_slot     = static_cast<int64_t>(rs_slot);
        hin.embd_host_f32     = split_embd_scratch_.data();
        hin.mask_global       = mg_ptr;
        hin.mask_global_bytes = mg_b;
        hin.kv_contig         = cfg_.paged_kv ? nullptr : &kv_;
        hin.kv_paged          = cfg_.paged_kv ? &pkv_ : nullptr;
        hin.recr_store        = &recr_;
        hin.qsa_plan          = qsa_plan;
        hin.step_id           = split_step_id_++;
        hin.want_gpu_argmax   = use_gpu_argmax;
        hin.logits_host_out   = full_lg;
        hin.hidden_capture    = hcaps.empty() ? nullptr : &hcaps;
        hin.cancel_flag       = &cancel_flag_;
        const HybridSplitStepResult hres = hybrid_split_exec_->run_token(hin);
        stats_.sync_calls += hres.sync_calls;
        if (!hres.ok) {
            gpu_argmax_ready_ = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_ = false;
            if (!hres.state_mutated && !hres.aborted && hres.fallback_monolithic) {
                invalidate_cached_mask();
                return false;
            }
            if (plan_is_overwrite && hres.state_mutated) {
                hooks.release_pins();
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
                out_res = {hres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, hres.error};
                return true;
            }
            hooks.abort();
            out_res = {hres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, hres.error};
            return true;
        }
        if (use_gpu_argmax) {
            gpu_argmax_token_   = hres.argmax_token;
            gpu_logits_sum_     = hres.logits_sum;
            gpu_argmax_ready_   = true;
            last_logits_tensor_ = hybrid_split_exec_->last_logits_tensor();
            logits_host_valid_  = false;
        } else {
            gpu_argmax_ready_   = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_  = true;
        }
        n_outputs_ = 1;
        output_seq_ids_.assign(1, plan_seq_ids[0]);
        if (cfg_.paged_kv) { pkv_.commit_batch_write(pplan); pkv_.release_exec_pins(pplan); }
        else               { kv_.commit_batch_write(plan); }
        if (rplan) { recr_.commit_batch_write(*rplan); }
        if (qsa_active_) { qsa_dirty_ = false; }
        if (!hcaps.empty()) { commit_hybrid_hidden_capture(hcaps); }
        {
            const uint64_t split_ws_gpu = hybrid_split_exec_->io_vram_bytes();
            stats_.last_eval_used_split_exec = true;
            stats_.last_sched_splits = 0;
            stats_.decode_sched_splits = 0;
            stats_.decode_workspace_gpu = split_ws_gpu;
            stats_.compute_workspace_gpu = (gpu_backend_ && sched_ ? ggml_backend_sched_get_buffer_size(sched_, gpu_backend_) : 0ULL) + split_ws_gpu;
        }
        if (time_phases) { stats_.phase_eval_count++; }
        plan_settled = true;
        logits_generation_++;
        out_res = {ExecStatus::Ok, {}};
        return true;
    }
    if (hidden_capture_enabled_) {
        return false;
    }
    if (qsa_active_ || !split_exec_ || n_kv > split_exec_->max_mask_nkv()) {
        return false;
    }
    if (!split_exec_->ready() && split_exec_->should_try_reacquire(expert_cache_->arena_generation(), current_glm_bucket_epoch())) {
        (void)split_exec_->reacquire_buffers();
    }
    if (!split_exec_->ready()) {
        return false;
    }

    const auto & arch = model_->arch();
    split_embd_scratch_.resize(static_cast<size_t>(arch.n_embd));
    if (!dequant_tokens_to_host(tokens, 1, split_embd_scratch_.data())) {
        hooks.abort();
        out_res = {ExecStatus::InternalError, "host token embedding dequantization failed in split decode"};
        return true;
    }
    const bool single_seq_f = !cfg_.paged_kv && kv_.is_contiguous_single_seq();
    const bool swa_ring = !cfg_.paged_kv && kv_.is_swa_ring_active();
    const int32_t n_kv_swa = swa_ring ? std::min<int32_t>(n_kv, kv_.swa_kv_capacity()) : n_kv;
    auto build_1row_mask = [&](PinnedHostBuf & buf, int64_t swa_w, int32_t eff_n_kv, bool use_ring, const void *& out_ptr, size_t & out_bytes) {
        out_ptr = nullptr; out_bytes = 0;
        if (swa_w == 0 && !use_ring) {
            fill_1row_global_mask(buf, eff_n_kv, single_seq_f, out_ptr, out_bytes);
            return;
        }
        if (use_flash_attn_) {
            const uint16_t h_zero = f32_to_f16_mask_sd(0.0f);
            const uint16_t h_ninf = f32_to_f16_mask_sd(-INFINITY);
            out_bytes = static_cast<size_t>(eff_n_kv) * sizeof(uint16_t);
            buf.ensure_bytes(out_bytes);
            uint16_t * row = buf.as<uint16_t>();
            const int32_t p_i = plan_positions[0];
            const int32_t p_min = (swa_w > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_w) + 1) : 0;
            if (use_ring) {
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    const int32_t cp = kv_.swa_cell_pos(c);
                    row[c] = (cp >= 0 && cp >= p_min && cp <= p_i) ? h_zero : h_ninf;
                }
            } else if (single_seq_f) {
                const int32_t lo = std::min<int32_t>(std::max<int32_t>(0, p_min), eff_n_kv);
                const int32_t hi = std::min<int32_t>(std::max<int32_t>(lo, p_i + 1), eff_n_kv);
                if (lo > 0) { std::fill_n(row, static_cast<size_t>(lo), h_ninf); }
                if (hi > lo) { std::memset(row + lo, 0, static_cast<size_t>(hi - lo) * sizeof(uint16_t)); }
                if (hi < eff_n_kv) { std::fill_n(row + hi, static_cast<size_t>(eff_n_kv - hi), h_ninf); }
            } else if (!cfg_.paged_kv) {
                const int32_t s_i = plan_seq_ids[0];
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    row[c] = (kv_.cell_seq_id(c) == s_i && kv_.cell_pos(c) >= p_min && kv_.cell_pos(c) <= p_i) ? h_zero : h_ninf;
                }
            } else {
                std::fill_n(row, static_cast<size_t>(eff_n_kv), h_ninf);
                pkv_.seq_block_slots(plan_seq_ids[0], paged_slots_scratch_);
                const uint32_t bs = pkv_.block_size();
                for (int32_t cp = p_min; cp <= p_i; ++cp) {
                    const size_t lb = static_cast<size_t>(cp) / bs;
                    if (lb < paged_slots_scratch_.size() &&
                        paged_slots_scratch_[lb] != std::numeric_limits<uint32_t>::max()) {
                        const int32_t c = static_cast<int32_t>(
                            paged_slots_scratch_[lb] * bs + (static_cast<uint32_t>(cp) % bs));
                        if (c >= 0 && c < eff_n_kv) { row[c] = h_zero; }
                    }
                }
            }
            out_ptr = row;
        } else {
            out_bytes = static_cast<size_t>(eff_n_kv) * sizeof(float);
            buf.ensure_bytes(out_bytes);
            float * row = buf.as<float>();
            const int32_t p_i = plan_positions[0];
            const int32_t p_min = (swa_w > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_w) + 1) : 0;
            if (use_ring) {
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    const int32_t cp = kv_.swa_cell_pos(c);
                    row[c] = (cp >= 0 && cp >= p_min && cp <= p_i) ? 0.0f : -INFINITY;
                }
            } else if (single_seq_f) {
                for (int32_t c = 0; c < eff_n_kv; ++c) { row[c] = (c >= p_min && c <= p_i) ? 0.0f : -INFINITY; }
            } else if (!cfg_.paged_kv) {
                const int32_t s_i = plan_seq_ids[0];
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    row[c] = (kv_.cell_seq_id(c) == s_i && kv_.cell_pos(c) >= p_min && kv_.cell_pos(c) <= p_i) ? 0.0f : -INFINITY;
                }
            } else {
                std::fill_n(row, static_cast<size_t>(eff_n_kv), -INFINITY);
                pkv_.seq_block_slots(plan_seq_ids[0], paged_slots_scratch_);
                const uint32_t bs = pkv_.block_size();
                for (int32_t cp = p_min; cp <= p_i; ++cp) {
                    const size_t lb = static_cast<size_t>(cp) / bs;
                    if (lb < paged_slots_scratch_.size() &&
                        paged_slots_scratch_[lb] != std::numeric_limits<uint32_t>::max()) {
                        const int32_t c = static_cast<int32_t>(
                            paged_slots_scratch_[lb] * bs + (static_cast<uint32_t>(cp) % bs));
                        if (c >= 0 && c < eff_n_kv) { row[c] = 0.0f; }
                    }
                }
            }
            out_ptr = row;
        }
    };
    const void * mg_ptr = nullptr, * ms_ptr = nullptr;
    size_t mg_b = 0, ms_b = 0;
    if (has_global_attn_) { build_1row_mask(pinned_mask_, 0, n_kv, false, mg_ptr, mg_b); }
    if (arch.any_swa_layer) { build_1row_mask(pinned_mask_swa_, arch.sliding_window, n_kv_swa, swa_ring, ms_ptr, ms_b); }

    float * full_lg = nullptr;
    if (!use_gpu_argmax) {
        pinned_logits_.ensure_bytes(static_cast<size_t>(arch.n_vocab) * sizeof(float));
        full_lg = pinned_logits_.as<float>();
    }
    const auto sres = split_exec_->run_token(
        n_kv, plan_positions[0], plan_kv_idxs[0], split_embd_scratch_.data(),
        mg_ptr, mg_b, ms_ptr, ms_b,
        cfg_.paged_kv ? nullptr : &kv_, cfg_.paged_kv ? &pkv_ : nullptr,
        split_step_id_++, use_gpu_argmax, full_lg, &cancel_flag_,
        routing_trace_enabled_ ? &routing_ring_ : nullptr, routing_step_);
    if (!sres.ok) {
        stats_.sync_calls += sres.sync_calls;
        gpu_argmax_ready_ = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_ = false;
        if (!sres.kv_mutated && !sres.aborted && sres.fallback_monolithic) {
            invalidate_cached_mask();
            return false;
        }
        if (plan_is_overwrite && sres.kv_mutated) {
            hooks.release_pins();
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            out_res = {sres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, sres.error};
            return true;
        }
        hooks.abort();
        out_res = {sres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, sres.error};
        return true;
    }
    if (routing_trace_enabled_) { routing_step_++; }
    if (use_gpu_argmax) {
        gpu_argmax_token_   = sres.argmax_token;
        gpu_logits_sum_     = sres.logits_sum;
        gpu_argmax_ready_   = true;
        last_logits_tensor_ = split_exec_->last_logits_tensor();
        logits_host_valid_  = false;
    } else {
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_  = true;
    }
    n_outputs_ = 1;
    output_seq_ids_.assign(1, plan_seq_ids[0]);
    stats_.sync_calls += sres.sync_calls;
    {
        const uint64_t split_ws_gpu = split_exec_->io_vram_bytes();
        stats_.last_eval_used_split_exec = true;
        stats_.last_sched_splits = 0;
        stats_.decode_sched_splits = 0;
        stats_.decode_workspace_gpu = split_ws_gpu;
        stats_.compute_workspace_gpu = (gpu_backend_ && sched_ ? ggml_backend_sched_get_buffer_size(sched_, gpu_backend_) : 0ULL) + split_ws_gpu;
    }
    if (cfg_.paged_kv) { pkv_.commit_batch_write(pplan); pkv_.release_exec_pins(pplan); }
    else               { kv_.commit_batch_write(plan); }
    if (time_phases) { stats_.phase_eval_count++; }
    plan_settled = true;
    logits_generation_++;
    out_res = {ExecStatus::Ok, {}};
    return true;
}

bool Qwen2Runner::try_eval_split_prefill(
        const int32_t *              tokens,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids,
        bool                         need_eval_cb,
        bool                         use_gpu_argmax,
        bool                         time_phases,
        int32_t                      n_kv,
        const BatchKvPlan &          plan,
        PagedBatchPlan &             pplan,
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        bool                         plan_is_overwrite,
        const SplitPlanHooks &       hooks,
        bool &                       plan_settled,
        ExecResult &                 out_res,
        int32_t                      rs_slot,
        const qsa::QsaKpoolPlan *    qsa_plan,
        RecurrentBatchPlan *         rplan) {
    if (n_tokens <= 1 || n_tokens > cfg_.n_ubatch || need_eval_cb ||
        !expert_cache_ || !expert_cache_->active() ||
        (cfg_.paged_kv && pplan.exec_tier != KvTier::Gpu) ||
        (!cfg_.paged_kv && !kv_.on_gpu())) {
        return false;
    }
    const bool single_seq_f = !cfg_.paged_kv && kv_.is_contiguous_single_seq();
    const bool swa_ring = !cfg_.paged_kv && kv_.is_swa_ring_active();
    const int32_t n_kv_swa = swa_ring ? std::min<int32_t>(n_kv, kv_.swa_kv_capacity()) : n_kv;
    auto build_mask = [&](PinnedHostBuf & buf, int64_t swa_w, int32_t eff_n_kv, bool use_ring,
                          const void *& out_ptr, size_t & out_bytes) {
        out_ptr = nullptr; out_bytes = 0;
        const size_t elems = static_cast<size_t>(eff_n_kv) * static_cast<size_t>(n_tokens);
        auto fill_rows = [&](auto * mptr, auto zero_v, auto ninf_v) {
            using ElemT = std::remove_pointer_t<decltype(mptr)>;
            for (int32_t i = 0; i < n_tokens; ++i) {
                ElemT * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(eff_n_kv);
                const int32_t p_i = plan_positions[static_cast<size_t>(i)];
                const int32_t p_min = (swa_w > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_w) + 1) : 0;
                if (use_ring) {
                    for (int32_t c = 0; c < eff_n_kv; ++c) {
                        const int32_t cp = kv_.swa_cell_pos(c);
                        row[c] = (cp >= 0 && cp >= p_min && cp <= p_i) ? zero_v : ninf_v;
                    }
                } else if (single_seq_f) {
                    const int32_t lo = std::min<int32_t>(std::max<int32_t>(0, p_min), eff_n_kv);
                    const int32_t hi = std::min<int32_t>(std::max<int32_t>(lo, p_i + 1), eff_n_kv);
                    if (lo > 0) { std::fill_n(row, static_cast<size_t>(lo), ninf_v); }
                    if (hi > lo) { std::memset(row + lo, 0, static_cast<size_t>(hi - lo) * sizeof(ElemT)); }
                    if (hi < eff_n_kv) { std::fill_n(row + hi, static_cast<size_t>(eff_n_kv - hi), ninf_v); }
                } else if (!cfg_.paged_kv) {
                    const int32_t s_i = plan_seq_ids[static_cast<size_t>(i)];
                    for (int32_t c = 0; c < eff_n_kv; ++c) {
                        row[c] = (kv_.cell_seq_id(c) == s_i && kv_.cell_pos(c) >= p_min && kv_.cell_pos(c) <= p_i) ? zero_v : ninf_v;
                    }
                } else {
                    std::fill_n(row, static_cast<size_t>(eff_n_kv), ninf_v);
                    pkv_.seq_block_slots(plan_seq_ids[static_cast<size_t>(i)], paged_slots_scratch_);
                    const uint32_t bs = pkv_.block_size();
                    for (int32_t cp = p_min; cp <= p_i; ++cp) {
                        const size_t lb = static_cast<size_t>(cp) / bs;
                        if (lb < paged_slots_scratch_.size() &&
                            paged_slots_scratch_[lb] != std::numeric_limits<uint32_t>::max()) {
                            const int32_t c = static_cast<int32_t>(
                                paged_slots_scratch_[lb] * bs + (static_cast<uint32_t>(cp) % bs));
                            if (c >= 0 && c < eff_n_kv) { row[c] = zero_v; }
                        }
                    }
                }
            }
        };
        if (use_flash_attn_) {
            out_bytes = elems * sizeof(uint16_t);
            buf.ensure_bytes(out_bytes);
            fill_rows(buf.as<uint16_t>(), f32_to_f16_mask_sd(0.0f), f32_to_f16_mask_sd(-INFINITY));
        } else {
            out_bytes = elems * sizeof(float);
            buf.ensure_bytes(out_bytes);
            fill_rows(buf.as<float>(), 0.0f, -INFINITY);
        }
        out_ptr = buf.data();
    };

    if (is_hybrid_) {
        if (n_tokens > kMaxHybridVerifyBatchTokens || out_ids.empty() ||
            !hybrid_split_exec_ || n_kv > hybrid_split_exec_->max_mask_nkv()) {
            return false;
        }
        for (int32_t i = 1; i < n_tokens; ++i) {
            if (plan_seq_ids[static_cast<size_t>(i)] != plan_seq_ids[0] ||
                plan_positions[static_cast<size_t>(i)] != plan_positions[static_cast<size_t>(i - 1)] + 1) {
                return false;
            }
        }
        std::vector<HybridHiddenCaptureSpec> hcaps;
        if (hidden_capture_enabled_ && !prepare_hybrid_hidden_capture(hcaps)) {
            return false;
        }
        if (!hybrid_split_exec_->ready() &&
            hybrid_split_exec_->should_try_reacquire(expert_cache_->arena_generation(), current_glm_bucket_epoch())) {
            (void)hybrid_split_exec_->reacquire_buffers();
        }
        if (!hybrid_split_exec_->ready()) {
            return false;
        }
        const auto & arch = model_->arch();
        const size_t embd_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(arch.n_embd) * sizeof(float);
        pinned_embd_.ensure_bytes(embd_bytes);
        if (!dequant_tokens_to_host(tokens, n_tokens, pinned_embd_.as<float>())) {
            hooks.abort();
            out_res = {ExecStatus::InternalError, "host token embedding dequantization failed in hybrid split batch"};
            return true;
        }
        const void * mg_ptr = nullptr;
        size_t mg_b = 0;
        if (has_global_attn_) {
            invalidate_cached_mask();
            build_mask(pinned_mask_, 0, n_kv, false, mg_ptr, mg_b);
        }
        prev_toks_scratch_.clear();
        if (arch.ple_ngram.enabled && arch.ple_ngram.ngram_size > 1) {
            const int64_t n_prev = arch.ple_ngram.ngram_size - 1;
            prev_toks_scratch_.assign(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_prev), -1);
            const auto hist = recr_.seq_tokens(rs_slot);
            for (int32_t t = 0; t < n_tokens; ++t) {
                for (int64_t k = 0; k < n_prev; ++k) {
                    const int64_t rel = static_cast<int64_t>(t) - (n_prev - k);
                    if (rel >= 0) {
                        prev_toks_scratch_[static_cast<size_t>(t * n_prev + k)] = tokens[static_cast<size_t>(rel)];
                    } else {
                        const int64_t h_idx = static_cast<int64_t>(hist.size()) + rel;
                        if (h_idx >= 0) { prev_toks_scratch_[static_cast<size_t>(t * n_prev + k)] = hist[static_cast<size_t>(h_idx)]; }
                    }
                }
            }
        }
        bool all_seq_out = (static_cast<int32_t>(out_ids.size()) == n_tokens);
        for (int32_t i = 0; all_seq_out && i < n_tokens; ++i) {
            all_seq_out = (out_ids[static_cast<size_t>(i)] == i);
        }
        const bool want_am = (out_ids.size() == 1 && use_gpu_argmax);
        float * full_lg = nullptr;
        if (!want_am) {
            pinned_logits_.ensure_bytes(out_ids.size() * static_cast<size_t>(arch.n_vocab) * sizeof(float));
            full_lg = pinned_logits_.as<float>();
        }
        HybridSplitBatchInput hin{};
        hin.token_ids         = tokens;
        hin.prev_tokens       = prev_toks_scratch_.empty() ? nullptr : prev_toks_scratch_.data();
        hin.n_tokens          = n_tokens;
        hin.n_kv              = n_kv;
        hin.positions         = plan_positions.data();
        hin.kv_slots          = plan_kv_idxs.data();
        hin.rs_read_slot      = rs_slot;
        hin.rs_write_slot     = static_cast<int64_t>(rs_slot);
        hin.embd_host_f32     = pinned_embd_.as<float>();
        hin.mask_global       = mg_ptr;
        hin.mask_global_bytes = mg_b;
        hin.kv_contig         = cfg_.paged_kv ? nullptr : &kv_;
        hin.kv_paged          = cfg_.paged_kv ? &pkv_ : nullptr;
        hin.recr_store        = &recr_;
        hin.qsa_plan          = qsa_plan;
        hin.step_id           = split_step_id_++;
        hin.out_ids           = all_seq_out ? nullptr : out_ids.data();
        hin.n_out             = all_seq_out ? 0 : static_cast<int32_t>(out_ids.size());
        hin.want_gpu_argmax   = want_am;
        hin.logits_host_out   = full_lg;
        hin.hidden_capture    = hcaps.empty() ? nullptr : &hcaps;
        hin.cancel_flag       = &cancel_flag_;
        const HybridSplitBatchResult hres = hybrid_split_exec_->run_batch(hin);
        stats_.sync_calls += hres.sync_calls;
        if (!hres.ok) {
            gpu_argmax_ready_ = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_ = false;
            if (!hres.state_mutated && !hres.aborted && hres.fallback_monolithic) {
                invalidate_cached_mask();
                return false;
            }
            if (plan_is_overwrite && hres.state_mutated) {
                hooks.release_pins();
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
                out_res = {hres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, hres.error};
                return true;
            }
            hooks.abort();
            out_res = {hres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, hres.error};
            return true;
        }
        if (want_am) {
            gpu_argmax_token_ = hres.argmax_token;
            gpu_logits_sum_ = hres.logits_sum;
            gpu_argmax_ready_ = true;
            last_logits_tensor_ = hybrid_split_exec_->last_batch_logits_tensor();
            logits_host_valid_ = false;
            n_outputs_ = 1;
            output_seq_ids_.assign(1, plan_seq_ids[static_cast<size_t>(out_ids[0])]);
        } else {
            gpu_argmax_ready_ = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_ = true;
            n_outputs_ = static_cast<int32_t>(out_ids.size());
            output_seq_ids_.clear();
            output_seq_ids_.reserve(out_ids.size());
            for (int32_t oid : out_ids) { output_seq_ids_.push_back(plan_seq_ids[static_cast<size_t>(oid)]); }
        }
        stats_.last_prefill_op_offload_enabled = (hres.misses == 0);
        stats_.last_prefill_op_offload_reason = (hres.misses == 0) ? "hybrid_split_batch_all_hit" : "hybrid_split_batch_partial_hit";
        {
            const uint64_t split_ws_gpu = hybrid_split_exec_->io_vram_bytes();
            stats_.last_eval_used_split_exec = true;
            stats_.last_sched_splits = 0;
            stats_.prefill_sched_splits = 0;
            stats_.prefill_workspace_gpu = split_ws_gpu;
            stats_.compute_workspace_gpu = (gpu_backend_ && sched_ ? ggml_backend_sched_get_buffer_size(sched_, gpu_backend_) : 0ULL) + split_ws_gpu;
        }
        if (cfg_.paged_kv) { pkv_.commit_batch_write(pplan); pkv_.release_exec_pins(pplan); }
        else               { kv_.commit_batch_write(plan); }
        if (rplan) { recr_.commit_batch_write(*rplan); }
        if (qsa_active_) { qsa_dirty_ = false; }
        if (!hcaps.empty()) { commit_hybrid_hidden_capture(hcaps); }
        if (time_phases) { stats_.phase_eval_count++; }
        plan_settled = true;
        logits_generation_++;
        out_res = {ExecStatus::Ok, {}};
        return true;
    }

    // Non-hybrid split prefill / small-batch speculative verify path.
    if (hidden_capture_enabled_ || qsa_active_ || !split_exec_ || n_kv > split_exec_->max_mask_nkv()) {
        return false;
    }
    const bool can_hold_all = expert_cache_->all_cached_groups_hold_all();
    // Honor ForceOff/ForceOn and Auto oo=1 on monolithic path for bulk prefill (> 8 tokens),
    // while allowing cached small-batch speculative verify (2..8 tokens) through split_exec_.
    const bool is_small_verify = (n_tokens >= 2 && n_tokens <= kMaxHybridVerifyBatchTokens);
    if (!can_hold_all && !is_small_verify &&
        (cfg_.op_offload_mode == OpOffloadMode::ForceOff ||
         cfg_.op_offload_mode == OpOffloadMode::ForceOn ||
         (cfg_.op_offload_mode == OpOffloadMode::Auto && cur_op_offload_))) {
        return false;
    }
    if (!can_hold_all && n_tokens > 256) {
        return false;
    }
    if (!split_exec_->ready() && split_exec_->should_try_reacquire(expert_cache_->arena_generation(), current_glm_bucket_epoch())) {
        (void)split_exec_->reacquire_buffers();
    }
    if (!split_exec_->ready()) {
        return false;
    }

    const auto & arch = model_->arch();
    const size_t embd_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(arch.n_embd) * sizeof(float);
    pinned_embd_.ensure_bytes(embd_bytes);
    if (!dequant_tokens_to_host(tokens, n_tokens, pinned_embd_.as<float>())) {
        hooks.abort();
        out_res = {ExecStatus::InternalError, "host token embedding dequantization failed in split prefill"};
        return true;
    }
    const void * mg_ptr = nullptr, * ms_ptr = nullptr;
    size_t mg_b = 0, ms_b = 0;
    if (has_global_attn_) {
        invalidate_cached_mask();
        build_mask(pinned_mask_, 0, n_kv, false, mg_ptr, mg_b);
    }
    if (arch.any_swa_layer) { build_mask(pinned_mask_swa_, arch.sliding_window, n_kv_swa, swa_ring, ms_ptr, ms_b); }

    float * full_lg = nullptr;
    if (!out_ids.empty() && !use_gpu_argmax) {
        pinned_logits_.ensure_bytes(out_ids.size() * static_cast<size_t>(arch.n_vocab) * sizeof(float));
        full_lg = pinned_logits_.as<float>();
    }
    const auto sres = split_exec_->run_prefill(
        n_tokens, n_kv, plan_positions.data(), plan_kv_idxs.data(), pinned_embd_.as<float>(),
        mg_ptr, mg_b, ms_ptr, ms_b, out_ids,
        cfg_.paged_kv ? nullptr : &kv_, cfg_.paged_kv ? &pkv_ : nullptr,
        split_step_id_++, use_gpu_argmax, full_lg, &cancel_flag_);
    if (!sres.ok) {
        stats_.sync_calls += sres.sync_calls;
        gpu_argmax_ready_ = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_ = false;
        if (!sres.kv_mutated && !sres.aborted && sres.fallback_monolithic) {
            invalidate_cached_mask();
            return false;
        }
        if (plan_is_overwrite && sres.kv_mutated) {
            hooks.release_pins();
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            out_res = {sres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, sres.error};
            return true;
        }
        hooks.abort();
        out_res = {sres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, sres.error};
        return true;
    }

    if (out_ids.empty()) {
        gpu_argmax_ready_ = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_ = false;
        n_outputs_ = 0;
        output_seq_ids_.clear();
    } else if (out_ids.size() == 1 && use_gpu_argmax) {
        gpu_argmax_token_ = sres.argmax_token;
        gpu_logits_sum_ = sres.logits_sum;
        gpu_argmax_ready_ = true;
        last_logits_tensor_ = split_exec_->last_logits_tensor();
        logits_host_valid_ = false;
        n_outputs_ = 1;
        output_seq_ids_.assign(1, plan_seq_ids[static_cast<size_t>(out_ids[0])]);
    } else {
        gpu_argmax_ready_ = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_ = true;
        n_outputs_ = static_cast<int32_t>(out_ids.size());
        output_seq_ids_.clear();
        output_seq_ids_.reserve(out_ids.size());
        for (int32_t oid : out_ids) { output_seq_ids_.push_back(plan_seq_ids[static_cast<size_t>(oid)]); }
    }
    stats_.sync_calls += sres.sync_calls;
    stats_.last_prefill_op_offload_enabled = sres.used_all_hit_fast;
    stats_.last_prefill_op_offload_reason = sres.used_all_hit_fast ? "expert_cache_all_hit" : "expert_cache_partial_hit";
    {
        const uint64_t split_ws_gpu = split_exec_->io_vram_bytes();
        stats_.last_eval_used_split_exec = true;
        stats_.last_sched_splits = 0;
        stats_.prefill_sched_splits = 0;
        stats_.prefill_workspace_gpu = split_ws_gpu;
        stats_.compute_workspace_gpu = (gpu_backend_ && sched_ ? ggml_backend_sched_get_buffer_size(sched_, gpu_backend_) : 0ULL) + split_ws_gpu;
    }
    if (cfg_.paged_kv) { pkv_.commit_batch_write(pplan); pkv_.release_exec_pins(pplan); }
    else               { kv_.commit_batch_write(plan); }
    if (time_phases) { stats_.phase_eval_count++; }
    plan_settled = true;
    logits_generation_++;
    out_res = {ExecStatus::Ok, {}};
    return true;
}

} // namespace zwaan::native
