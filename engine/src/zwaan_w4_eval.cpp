// Zwaan Z10-Final Wave 1.5 Execution Adapter (wires GraniteSwitch + MLA-Next into Qwen2Runner).
// Zero llama.cpp dependencies (uses Qwen2Runner::sched_ + Z10fW4RunnerState).

#include "zwaan_qwen2_runner.h"
#include "zwaan_w4_dense.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace zwaan::native {

ExecResult Qwen2Runner::eval_w4_dense_ubatch(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids,
        int32_t                      n_seqs) {
    if (!w4_state_ || !model_->w4_weights()) {
        return {ExecStatus::InternalError, "W4 runner state not initialized"};
    }
    if (!sched_) {
        return {ExecStatus::OutOfMemory, "compute scheduler not initialized"};
    }
    const auto & arch = model_->arch();
    const auto & w4   = *model_->w4_weights();
    const int32_t eff_n_seqs = w4_state_->has_kda() ? std::max<int32_t>(1, n_seqs) : 1;
    if (w4_state_->has_kda() && (n_tokens % eff_n_seqs) != 0) {
        return {ExecStatus::InvalidArgument, "KDA ubatch token count must be divisible by n_seqs"};
    }

    Z10fW4BatchPlan wplan{};
    if (!w4_state_->prepare_batch(tokens, seq_ids, positions, n_tokens, wplan)) {
        return {ExecStatus::InvalidArgument, wplan.error};
    }

    const int32_t n_kv = wplan.active_kv_pad;
    release_last_temp_graph();
    invalidate_cached_graph();

    const size_t min_bytes = std::max<size_t>(graph_meta_min_bytes_, 2u << 20);
    std::vector<uint8_t> meta_buf(min_bytes);
    ggml_init_params gp{meta_buf.size(), meta_buf.data(), true};
    ggml_context * gctx = ggml_init(gp);
    if (!gctx) {
        w4_state_->abort_batch(wplan);
        return {ExecStatus::OutOfMemory, "ggml_init failed for W4 graph"};
    }
    const size_t cap = std::max<size_t>(graph_nodes_cap_, static_cast<size_t>(arch.n_layers) * 256u + 4096u);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, cap, false);
    Z10fW4GraphHandles gh{};
    if (!build_w4_dense_graph(gctx, gf, *model_, *w4_state_, n_tokens, eff_n_seqs, n_kv, out_ids, gh)) {
        ggml_free(gctx);
        w4_state_->abort_batch(wplan);
        return {ExecStatus::InternalError, "failed to build W4 compute graph"};
    }

    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, gf)) {
        ggml_free(gctx);
        w4_state_->abort_batch(wplan);
        return {ExecStatus::OutOfMemory, "ggml_backend_sched_alloc_graph failed for W4 graph"};
    }

    // Upload tokens (+ GraniteSwitch substitution & 1-head router signals).
    if (w4_state_->is_granite_switch()) {
        std::vector<int32_t> sub_tok;
        std::vector<float> r_ksig, r_vval, r_q;
        w4_state_->fill_granite_switch_inputs(w4, tokens, n_tokens, sub_tok, r_ksig, r_vval, r_q);
        ggml_backend_tensor_set(gh.inp_tokens, sub_tok.data(), 0, sub_tok.size() * sizeof(int32_t));
        ggml_backend_tensor_set(gh.inp_router_ksig, r_ksig.data(), 0, r_ksig.size() * sizeof(float));
        ggml_backend_tensor_set(gh.inp_router_vval, r_vval.data(), 0, r_vval.size() * sizeof(float));
        ggml_backend_tensor_set(gh.inp_router_q,    r_q.data(),    0, r_q.size() * sizeof(float));
    } else if (gh.inp_tokens && gh.inp_tokens->buffer) {
        ggml_backend_tensor_set(gh.inp_tokens, tokens, 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));
    }

    if (gh.inp_pos && gh.inp_pos->buffer) {
        ggml_backend_tensor_set(gh.inp_pos, wplan.positions.data(), 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));
    }
    if (gh.inp_kv_idxs && gh.inp_kv_idxs->buffer) {
        ggml_backend_tensor_set(gh.inp_kv_idxs, wplan.kv_idxs.data(), 0, static_cast<size_t>(n_tokens) * sizeof(int64_t));
    }
    if (gh.inp_out_id && gh.inp_out_id->buffer) {
        ggml_backend_tensor_set(gh.inp_out_id, out_ids.data(), 0, out_ids.size() * sizeof(int32_t));
    }
    if (gh.inp_ssmax_logpos && gh.inp_ssmax_logpos->buffer) {
        std::vector<float> lp(static_cast<size_t>(n_tokens));
        for (int32_t i = 0; i < n_tokens; ++i) {
            lp[static_cast<size_t>(i)] = std::log(static_cast<float>(std::max<int32_t>(0, wplan.positions[static_cast<size_t>(i)]) + 1));
        }
        ggml_backend_tensor_set(gh.inp_ssmax_logpos, lp.data(), 0, lp.size() * sizeof(float));
    }

    auto upload_mask = [&](ggml_tensor * m, int64_t swa_window) {
        if (!m || !m->buffer) { return; }
        std::vector<float> mbuf(static_cast<size_t>(n_kv * n_tokens), -std::numeric_limits<float>::infinity());
        for (int32_t i = 0; i < n_tokens; ++i) {
            const int32_t s_i = wplan.seq_ids[static_cast<size_t>(i)];
            const int32_t p_i = wplan.positions[static_cast<size_t>(i)];
            const int32_t p_min = (swa_window > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_window) + 1) : 0;
            for (int32_t c = 0; c < n_kv; ++c) {
                if (w4_state_->cell_seq_id(c) == s_i) {
                    const int32_t cp = w4_state_->cell_pos(c);
                    if (cp >= p_min && cp <= p_i) {
                        mbuf[static_cast<size_t>(i * n_kv + c)] = 0.0f;
                    }
                }
            }
        }
        ggml_backend_tensor_set(m, mbuf.data(), 0, mbuf.size() * sizeof(float));
    };
    upload_mask(gh.inp_mask, 0);
    upload_mask(gh.inp_mask_swa, arch.sliding_window);

    if (gh.inp_rs_read && gh.inp_rs_read->buffer && gh.inp_rs_write && gh.inp_rs_write->buffer) {
        std::vector<int32_t> rr(static_cast<size_t>(eff_n_seqs));
        std::vector<int64_t> rw(static_cast<size_t>(eff_n_seqs));
        const int32_t n_st = n_tokens / eff_n_seqs;
        for (int32_t s = 0; s < eff_n_seqs; ++s) {
            const int32_t sid = wplan.seq_ids[static_cast<size_t>(s * n_st)];
            rr[static_cast<size_t>(s)] = sid;
            rw[static_cast<size_t>(s)] = static_cast<int64_t>(sid);
        }
        ggml_backend_tensor_set(gh.inp_rs_read,  rr.data(), 0, rr.size() * sizeof(int32_t));
        ggml_backend_tensor_set(gh.inp_rs_write, rw.data(), 0, rw.size() * sizeof(int64_t));
    }

    for (size_t e = 0; e < gh.inp_engram_ids.size(); ++e) {
        std::vector<int32_t> eids;
        std::vector<float>   eval;
        w4_state_->fill_engram_inputs(w4, static_cast<int32_t>(e), tokens,
                                      wplan.seq_ids.data(), wplan.positions.data(), n_tokens, eids, eval);
        if (gh.inp_engram_ids[e] && gh.inp_engram_ids[e]->buffer) {
            ggml_backend_tensor_set(gh.inp_engram_ids[e], eids.data(), 0, eids.size() * sizeof(int32_t));
        }
        if (gh.inp_engram_valid[e] && gh.inp_engram_valid[e]->buffer) {
            ggml_backend_tensor_set(gh.inp_engram_valid[e], eval.data(), 0, eval.size() * sizeof(float));
        }
    }

    eval_aborted_.store(false, std::memory_order_release);
    const enum ggml_status st = ggml_backend_sched_graph_compute_async(sched_, gf);
    ggml_backend_sched_synchronize(sched_);
    stats_.sync_calls++;
    stats_.graph_builds++;
    stats_.graph_allocs++;

    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(gctx);
        w4_state_->abort_batch(wplan);
        return {ExecStatus::InternalError, "W4 graph compute failed with status " + std::to_string(static_cast<int>(st))};
    }

    if (gh.logits && gh.n_outputs > 0) {
        const size_t logits_bytes = static_cast<size_t>(gh.n_outputs) * static_cast<size_t>(arch.n_vocab) * sizeof(float);
        pinned_logits_.ensure_bytes(logits_bytes);
        ggml_backend_tensor_get(gh.logits, pinned_logits_.data(), 0, logits_bytes);
        logits_host_valid_  = true;
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        n_outputs_ = gh.n_outputs;
        output_seq_ids_.clear();
        output_seq_ids_.reserve(out_ids.size());
        for (int32_t oid : out_ids) {
            output_seq_ids_.push_back(wplan.seq_ids[static_cast<size_t>(oid)]);
        }
    } else {
        n_outputs_ = 0;
        output_seq_ids_.clear();
        logits_host_valid_ = false;
    }

    ggml_free(gctx);
    w4_state_->commit_batch(wplan, tokens);
    logits_generation_++;
    return {ExecStatus::Ok, {}};
}

} // namespace zwaan::native
