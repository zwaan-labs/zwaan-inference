// Zwaan Native Qwen2 / Hybrid Runner — Microbatch Execution (Z1 / Z2 / Z4.2).
// Zero llama.cpp dependencies (uses libggml compute substrate).

#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_repack_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace zwaan::native {

namespace {

inline uint64_t elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

} // namespace

void Qwen2Runner::collect_qsa_seq_cells(
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        int32_t                      n_tokens,
        std::vector<std::vector<std::pair<int32_t, int32_t>>> & out_cells) const {
    const int32_t n_seq_cap = std::max<int32_t>(1, cfg_.n_seq_max);
    if (static_cast<int32_t>(out_cells.size()) != n_seq_cap) {
        out_cells.resize(static_cast<size_t>(n_seq_cap));
    }
    for (auto & dst : out_cells) { dst.clear(); }
    if (cfg_.paged_kv) {
        const uint32_t bs = pkv_.block_size();
        for (int32_t s = 0; s < n_seq_cap; ++s) {
            if (!pkv_.is_seq_active(s)) { continue; }
            qsa_slots_scratch_.clear();
            pkv_.seq_block_slots(s, qsa_slots_scratch_);
            const int32_t used = pkv_.seq_n_used(s);
            auto & dst = out_cells[static_cast<size_t>(s)];
            dst.reserve(static_cast<size_t>(std::max<int32_t>(0, used)) + static_cast<size_t>(n_tokens));
            for (int32_t p = 0; p < used; ++p) {
                const size_t lb = static_cast<size_t>(p) / bs;
                if (lb >= qsa_slots_scratch_.size() || qsa_slots_scratch_[lb] == std::numeric_limits<uint32_t>::max()) { continue; }
                dst.emplace_back(p, static_cast<int32_t>(qsa_slots_scratch_[lb] * bs + (static_cast<uint32_t>(p) % bs)));
            }
        }
    } else {
        const int32_t cap = kv_.kv_size_padded();
        for (int32_t c = 0; c < cap; ++c) {
            const int32_t s = kv_.cell_seq_id(c);
            const int32_t p = kv_.cell_pos(c);
            if (s >= 0 && s < n_seq_cap && p >= 0) {
                out_cells[static_cast<size_t>(s)].emplace_back(p, c);
            }
        }
    }
    // Merge newly planned batch cells (overwrite pos if already present).
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t s = plan_seq_ids[static_cast<size_t>(i)];
        const int32_t p = plan_positions[static_cast<size_t>(i)];
        const int32_t c = static_cast<int32_t>(plan_kv_idxs[static_cast<size_t>(i)]);
        if (s < 0 || s >= n_seq_cap || p < 0 || c < 0) { continue; }
        auto & dst = out_cells[static_cast<size_t>(s)];
        bool replaced = false;
        for (auto & kv : dst) {
            if (kv.first == p) { kv.second = c; replaced = true; break; }
        }
        if (!replaced) { dst.emplace_back(p, c); }
    }
    auto by_pos = [](const auto & a, const auto & b) { return a.first < b.first; };
    for (auto & dst : out_cells) {
        if (!std::is_sorted(dst.begin(), dst.end(), by_pos)) {
            std::sort(dst.begin(), dst.end(), by_pos);
        }
    }
}

ExecResult Qwen2Runner::eval_ubatch(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids,
        int32_t                      n_seqs,
        const int32_t *              rs_slots,
        bool                         skip_tx_backups) {
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) {
        return {ExecStatus::InternalError, "concurrent decode-thread ownership violation in Qwen2Runner::eval_ubatch"};
    }
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated; destroy and recreate"};
    }
    if (!sched_) {
        return {ExecStatus::OutOfMemory, "compute scheduler not initialized"};
    }
    const bool time_phases = phase_timers_enabled_;
    const auto t_phase_start = time_phases ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint64_t step_build_us = 0;
    uint64_t step_alloc_us = 0;
    const auto & arch = model_->arch();
    const int32_t eff_n_seqs = is_hybrid_ ? std::max<int32_t>(1, n_seqs) : 1;
    if (is_hybrid_ && (n_tokens % eff_n_seqs) != 0) {
        return {ExecStatus::InvalidArgument, "hybrid ubatch token count must be divisible by n_seqs"};
    }
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= arch.n_vocab) {
            return {ExecStatus::InvalidArgument,
                    "token ID out of vocab range: " + std::to_string(tokens[i])};
        }
    }
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) {
        if (hidden_capture_enabled_ || parity_trace_layers_enabled()) {
            return {ExecStatus::Unsupported, "hidden capture and parity trace are unsupported on W4 custom architectures"};
        }
        return eval_w4_dense_ubatch(tokens, positions, seq_ids, n_tokens, out_ids, n_seqs);
    }
// [Z10F-W4-DENSE-END]

    BatchKvPlan        plan{};
    PagedBatchPlan     pplan{};
    RecurrentBatchPlan rplan{};
    std::vector<int32_t> zero_sids;
    const int32_t * eff_seq_ids = seq_ids;
    if (!has_kv_) {
        plan.seq_ids.resize(static_cast<size_t>(n_tokens));
        plan.positions.assign(positions, positions + n_tokens);
        for (int32_t i = 0; i < n_tokens; ++i) { plan.seq_ids[static_cast<size_t>(i)] = seq_ids ? seq_ids[i] : 0; }
        eff_seq_ids = plan.seq_ids.data();
    } else if (cfg_.paged_kv) {
        if (!eff_seq_ids) {
            zero_sids.assign(static_cast<size_t>(n_tokens), 0);
            eff_seq_ids = zero_sids.data();
        }
        const PagedKvStatus pst = pkv_.prepare_batch_write(
            tokens, eff_seq_ids, positions, static_cast<size_t>(n_tokens), pkv_.default_exec_tier(), pplan);
        if (pst != PagedKvStatus::Ok) {
            ExecStatus st = ExecStatus::InvalidArgument;
            if (pst == PagedKvStatus::OutOfMemory) { st = ExecStatus::OutOfMemory; }
            else if (pst == PagedKvStatus::ContextOverflow) { st = ExecStatus::ContextOverflow; }
            else if (pst == PagedKvStatus::Unsupported) { st = ExecStatus::Unsupported; }
            else if (pst == PagedKvStatus::TransferFailed || pst == PagedKvStatus::TransferIncomplete) { st = ExecStatus::InternalError; }
            return {st, pplan.error.empty() ? paged_kv_status_name(pst) : pplan.error};
        }
    } else {
        if (!kv_.prepare_batch_write(seq_ids, positions, static_cast<size_t>(n_tokens), plan)) {
            ExecStatus st = ExecStatus::InvalidArgument;
            if (plan.overflow) {
                st = (plan.error.find("KV pool capacity exhausted") != std::string::npos)
                    ? ExecStatus::OutOfMemory
                    : ExecStatus::ContextOverflow;
            }
            return {st, plan.error};
        }
    }

    if (is_hybrid_) {
        if (qsa_active_ && has_kv_ && cfg_.paged_kv && recr_.is_allocated()) {
            bind_qsa_paged_aux_mirror(pkv_, recr_, qsa_dirty_);
        }
        if (has_kv_ && cfg_.paged_kv && recr_.is_allocated() && recr_.active_tier() != pplan.exec_tier) {
            std::string merr;
            const RecurrentStatus mst = recr_.migrate_all_tier(pplan.exec_tier, /*verify_checksum=*/true, &merr);
            if (mst != RecurrentStatus::Ok) {
                pkv_.abort_batch_write(pplan);
                return {mst == RecurrentStatus::OutOfMemory ? ExecStatus::OutOfMemory :
                        mst == RecurrentStatus::Unsupported ? ExecStatus::Unsupported : ExecStatus::InternalError,
                        merr.empty() ? recurrent_status_name(mst) : merr};
            }
            invalidate_cached_graph();
        }
        if (qsa_active_ && has_kv_ && cfg_.paged_kv && !pplan.cow_slot_copies.empty()) {
            const uint32_t bs = pkv_.block_size();
            for (const auto & cp : pplan.cow_slot_copies) {
                const uint64_t src_r = static_cast<uint64_t>(cp.src_slot) * bs;
                const uint64_t dst_r = static_cast<uint64_t>(cp.dst_slot) * bs;
                std::string qerr;
                if (src_r > std::numeric_limits<uint32_t>::max() ||
                    dst_r > std::numeric_limits<uint32_t>::max() ||
                    recr_.copy_qsa_kpool_rows(static_cast<uint32_t>(src_r),
                                              static_cast<uint32_t>(dst_r),
                                              cp.n_rows, &qerr) != RecurrentStatus::Ok) {
                    pkv_.abort_batch_write(pplan);
                    return {ExecStatus::InternalError,
                            qerr.empty() ? "QSA k-pool COW copy failed" : qerr};
                }
            }
            qsa_dirty_ = true;
        }
        const RecurrentStatus rst = recr_.prepare_batch_write(
            tokens, eff_seq_ids, positions, static_cast<size_t>(n_tokens), rplan, skip_tx_backups);
        if (rst != RecurrentStatus::Ok) {
            if (has_kv_) {
                if (cfg_.paged_kv) { pkv_.abort_batch_write(pplan); }
                else               { kv_.abort_batch_write(plan); }
            }
            return {rst == RecurrentStatus::Unsupported ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    rplan.error.empty() ? recurrent_status_name(rst) : rplan.error};
        }
    }

    bool plan_settled = false;
    // RAII guard ensures exec_pins and staged sequence edits roll back without std::function allocation.
    struct PlanAbortCtx {
        Qwen2Runner *        self;
        bool *               settled;
        BatchKvPlan *        plan;
        PagedBatchPlan *     pplan;
        RecurrentBatchPlan * rplan;
        bool                 skip_tx_backups;
    } plan_ctx{this, &plan_settled, &plan, &pplan, &rplan, skip_tx_backups};
    auto abort_fn = [](void * p) {
        auto & c = *static_cast<PlanAbortCtx *>(p);
        if (*c.settled) { return; }
        *c.settled = true;
        auto * self = c.self;
        if (self->has_kv_) {
            if (self->cfg_.paged_kv) { self->pkv_.abort_batch_write(*c.pplan); }
            else                     { self->kv_.abort_batch_write(*c.plan); }
        }
        // When skip_tx_backups is true, eval_batch owns pre_snaps rollback (and invalidates on restore failure).
        if (self->is_hybrid_ && !c.skip_tx_backups) {
            std::string rerr;
            if (self->recr_.abort_batch_write(*c.rplan, &rerr) != RecurrentStatus::Ok) {
                self->invalidated_.store(true, std::memory_order_release);
                self->stats_.context_invalid = true;
            }
        }
        if (self->qsa_active_) { self->qsa_dirty_ = true; }
    };
    auto release_pins_fn = [](void * p) {
        auto & c = *static_cast<PlanAbortCtx *>(p);
        *c.settled = true;
        if (c.self->has_kv_ && c.self->cfg_.paged_kv) { c.self->pkv_.release_exec_pins(*c.pplan); }
    };
    const SplitPlanHooks split_hooks{abort_fn, release_pins_fn, &plan_ctx};
    auto abort_active_plan = [&]() { abort_fn(&plan_ctx); };
    struct PlanGuard {
        bool & settled;
        void (*on_abort)(void *);
        void * user;
        ~PlanGuard() { if (!settled) { on_abort(user); } }
    } plan_guard{plan_settled, abort_fn, &plan_ctx};
    const bool use_pplan         = has_kv_ && cfg_.paged_kv;
    const bool plan_is_overwrite = use_pplan ? pplan.is_overwrite : plan.is_overwrite;
    const auto & plan_seq_ids    = use_pplan ? pplan.seq_ids      : plan.seq_ids;
    const auto & plan_positions  = use_pplan ? pplan.positions    : plan.positions;
    const auto & plan_kv_idxs    = use_pplan ? pplan.kv_idxs      : plan.kv_idxs;

    const auto t_cancel_check = std::chrono::steady_clock::now();
    if (check_aborted()) {
        // Nothing has been written to KV prior to graph launch, so rollback is safe even on overwrite.
        abort_active_plan();
        stats_.last_cancel_us = elapsed_us(t_cancel_check, std::chrono::steady_clock::now());
        return {ExecStatus::Cancelled, "execution cancelled before launch"};
    }

    int32_t target_threads = (n_tokens > 1) ? cfg_.n_threads_batch : cfg_.n_threads;
    if (auto_threads_decode_ && n_tokens == 1 && (++thermal_check_ctr_ % 32u == 0u)) {
        const double tc = platform::cpu_package_temp_c();
        if (tc >= 0.0) {
            stats_.hw_cpu_temp_c = tc;
            if (tc >= 92.0) { thermal_throttled_ = true; }
            else if (tc < 80.0) { thermal_throttled_ = false; }
        }
    }
    if (auto_threads_decode_ && n_tokens == 1 && thermal_throttled_) {
        target_threads = std::min(target_threads, std::max<int32_t>(1, cpu_phys_cores_ - 1));
    }
    set_cpu_threads(target_threads, /*is_batch=*/n_tokens > 1);
    ScopedThreadpoolPause tp_pause(cpu_tp_);
    if (n_tokens == 1 && cfg_.pin_decode_p_cores && !decode_affinity_done_) {
        decode_affinity_done_ = true;
        stats_.decode_affinity_pinned = platform::pin_current_thread_to_p_cores();
    }
    eval_aborted_.store(false, std::memory_order_release);

    // Z6.1 B.1 / v0.1.2: cost-model-driven op_offload switching.
    // Allow QSA models to use op_offload=auto during prefill (n_tokens > 1) while locking single-token decode to oo=0.
    const bool ec_all_fit = expert_cache_ && expert_cache_->active() &&
                            expert_cache_->capacity() >= expert_cache_->total_model_experts() &&
                            split_exec_ && split_exec_->ready();
    const bool allow_auto_oo = !qsa_active_ || n_tokens > 1 || cur_op_offload_;
    if (cfg_.op_offload_mode == OpOffloadMode::Auto && gpu_backend_ && cpu_exp_bytes_ > 0 && allow_auto_oo &&
        !(n_tokens > 1 && ec_all_fit)) {
        size_t free_vram = static_cast<size_t>(cached_auto_oo_free_vram_);
        size_t tot_vram  = static_cast<size_t>(cached_auto_oo_tot_vram_);
        if (n_tokens > 1 || tot_vram == 0 || (auto_oo_vram_query_step_++ & 15u) == 0u) {
            ggml_backend_dev_t gdev = ggml_backend_get_device(gpu_backend_);
            if (gdev) {
                ggml_backend_dev_memory(gdev, &free_vram, &tot_vram);
                cached_auto_oo_free_vram_ = static_cast<uint64_t>(free_vram);
                cached_auto_oo_tot_vram_  = static_cast<uint64_t>(tot_vram);
            }
        }
        zwaan_policy_op_offload_input_c_t mi{};
        mi.n_tokens                    = n_tokens;
        mi.n_moe_layers                = static_cast<int32_t>(arch.n_layers);
        mi.n_experts                   = static_cast<int32_t>(arch.moe.n_expert);
        mi.n_experts_used              = static_cast<int32_t>(arch.moe.n_expert_used);
        mi.cpu_exp_bytes               = cpu_exp_bytes_;
        mi.max_single_exp_tensor_bytes = max_cpu_exp_tensor_bytes_;
        mi.measured_ws_delta_bytes     = measured_oo1_ws_delta_;
        mi.exp_bytes_per_param         = cpu_exp_bpp_;
        mi.free_vram_bytes             = static_cast<uint64_t>(free_vram);
        mi.vram_reserve_bytes          = cfg_.vram_reserve_bytes;
        const OpOffloadH2dResolution h2d_res = resolve_op_offload_h2d_bandwidth(
            cpu_exp_pinned_bytes_, cpu_exp_pageable_bytes_,
            hw_prof_.pcie_h2d_bps, hw_prof_.pcie_pageable_h2d_bps,
            hw_prof_.pcie_h2d_stats.rel_iqr, hw_prof_.pcie_pageable_h2d_stats.rel_iqr);
        stats_.hw_op_offload_h2d_gbs    = h2d_res.effective_bps / 1e9;
        stats_.hw_op_offload_h2d_source = h2d_res.source_kind;
        mi.pcie_h2d_bps                = h2d_res.effective_bps;
        mi.ddr_bw_bps                  = hw_prof_.ddr_bw_bps;
        mi.cpu_moe_gflops              = hw_prof_.cpu_moe_gflops;
        mi.gpu_moe_gflops              = hw_prof_.gpu_moe_gflops;
        mi.pcie_h2d_rel_iqr            = h2d_res.effective_rel_iqr;
        mi.cpu_moe_gflops_rel_iqr      = hw_prof_.cpu_moe_stats.rel_iqr;
        mi.gpu_moe_gflops_rel_iqr      = hw_prof_.gpu_moe_stats.rel_iqr;
        mi.repack_active               = (model_->stats().repack_anon_bytes > 0) ? 1u : 0u;
        mi.currently_enabled           = cur_op_offload_ ? 1u : 0u;
        zwaan_policy_op_offload_decision_c_t dec{};
        (void) zwaan_internal_estimate_op_offload(&mi, &dec);
        bool dec_enable = (dec.enable_offload != 0u);
        const char * dec_reason = dec.reason ? dec.reason : "unset";
        if (qsa_active_ && n_tokens == 1 && dec_enable) {
            dec_enable = false;
            dec_reason = "qsa_decode_force_oo0";
        }
        stats_.last_op_offload_reason = dec_reason;
        if (n_tokens > 1) {
            stats_.last_prefill_op_offload_enabled = dec_enable;
            stats_.last_prefill_op_offload_reason  = dec_reason;
        }
        if (dec_enable != cur_op_offload_) {
            if (recreate_sched(dec_enable)) {
                stats_.op_offload_switches++;
                if (gpu_backend_) { stats_.compute_workspace_gpu = ggml_backend_sched_get_buffer_size(sched_, gpu_backend_); }
                stats_.compute_workspace_cpu = ggml_backend_sched_get_buffer_size(sched_, cpu_backend_);
            } else {
                // Transactional recreate_sched already failed for dec.enable_offload and kept valid state;
                // fail closed if cur_op_offload_ was true (avoid duplicate recreate_sched(false) retry).
                if (!cur_op_offload_) {
                    stats_.last_op_offload_reason = "recreate_failed_fallback_cpu";
                    if (n_tokens > 1) {
                        stats_.last_prefill_op_offload_enabled = false;
                        stats_.last_prefill_op_offload_reason  = "recreate_failed_fallback_cpu";
                    }
                } else {
                    abort_active_plan();
                    return {ExecStatus::OutOfMemory, "failed to recreate scheduler for adaptive op_offload"};
                }
            }
        }
    }

    const bool use_gpu_fa = use_pplan && (pplan.exec_tier == KvTier::Gpu) && use_flash_attn_;
    const int32_t n_kv = !has_kv_
        ? 0
        : (cfg_.paged_kv
            ? (use_gpu_fa ? std::min(pkv_.tier_slot_capacity(pplan.exec_tier), ((pplan.active_kv_pad + 255) / 256) * 256)
                          : pplan.active_kv_pad)
            : plan.active_kv_pad);

    const bool need_eval_cb = static_cast<bool>(node_observer_) || (abort_cb_ != nullptr);
    if (need_eval_cb != last_eval_cb_) {
        ggml_backend_sched_set_eval_callback(
            sched_,
            need_eval_cb ? &Qwen2Runner::ggml_eval_observe_trampoline : nullptr,
            need_eval_cb ? this : nullptr);
        last_eval_cb_ = need_eval_cb;
    }

    qsa::QsaKpoolPlan qsa_plan{};
    const qsa::QsaKpoolPlan * qsa_plan_ptr = nullptr;
    if (qsa_active_) {
        collect_qsa_seq_cells(plan_seq_ids, plan_positions, plan_kv_idxs, n_tokens, qsa_seq_cells_scratch_);
        const bool ok_kp = qsa::build_kpool_plan(
            static_cast<uint32_t>(arch.indexer.kpool),
            static_cast<uint32_t>(arch.indexer.top_k),
            n_kv,
            kv_tier_row_capacity(),
            plan_seq_ids.data(),
            plan_positions.data(),
            plan_kv_idxs.data(),
            n_tokens,
            qsa_seq_cells_scratch_,
            use_flash_attn_ && qsa_use_li_op_,
            qsa_dirty_,
            qsa_plan);
        if (!ok_kp) {
            abort_active_plan();
            return {ExecStatus::InternalError, "failed to construct QSA k-pool plan"};
        }
        qsa_plan_ptr = &qsa_plan;
    }

    // Runtime VRAM reserve guard: re-check live GPU headroom on prefill boundaries (including
    // Mixed-mode layer-major prefill) and every 16 single-token decode steps across all paths.
    const bool check_vram_reserve = (n_tokens > 1) || ((vram_reserve_decode_step_++ & 15u) == 0u);
    if (expert_cache_ && expert_cache_->active() && check_vram_reserve) {
        enforce_expert_cache_vram_reserve();
    } else if (expert_cache_ && !expert_cache_->active() && split_exec_ && split_exec_->has_buffers()) {
        release_split_exec_buffers();
    }

    // Route MoE layer-major GPU streaming path when enabled and not observing internal monolithic nodes.
    if (moe_streamer_ && moe_streamer_->enabled() && !need_eval_cb &&
        !hidden_capture_enabled_ && !parity_trace_layers_enabled() &&
        (cfg_.moe_policy == MoEPlacementPolicy::GpuStreamLayerMajor ||
         (cfg_.moe_policy == MoEPlacementPolicy::Mixed && n_tokens > 1))) {
        auto lm_res = eval_ubatch_layer_major(
            tokens, positions, eff_seq_ids, n_tokens, n_kv, out_ids, eff_n_seqs, rs_slots, qsa_plan_ptr);
        if (!lm_res.ok()) {
            if (!invalidated_.load(std::memory_order_acquire)) { abort_active_plan(); }
            return lm_res;
        }
        if (has_kv_) {
            if (cfg_.paged_kv) { pkv_.commit_batch_write(pplan); pkv_.release_exec_pins(pplan); }
            else               { kv_.commit_batch_write(plan); }
        }
        if (is_hybrid_) { recr_.commit_batch_write(rplan); }
        if (qsa_active_) { qsa_dirty_ = false; }
        if (time_phases) {
        stats_.phase_logits_d2h_us += stats_.last_logits_d2h_us;
        stats_.phase_eval_count++;
    }
    plan_settled = true;
        logits_generation_++;
        return {ExecStatus::Ok, {}};
    }

    const bool use_host_embd  = can_use_host_embd(need_eval_cb);
    const bool use_gpu_argmax = gpu_argmax_cap_ && (out_ids.size() == 1) && !need_eval_cb;

    // Z6.2 Phases B/C: fast single-token split-tier MoE decode executor (zero sched_reset/alloc per layer).
    if (n_tokens == 1) {
        ExecResult split_res{};
        if (try_eval_split_decode(
                tokens, out_ids, need_eval_cb, use_gpu_argmax, time_phases, n_kv,
                plan, pplan, plan_seq_ids, plan_positions, plan_kv_idxs, plan_is_overwrite,
                split_hooks, plan_settled, split_res,
                rs_slots ? rs_slots[0] : (plan_seq_ids.empty() ? 0 : plan_seq_ids[0]),
                qsa_plan_ptr, is_hybrid_ ? &rplan : nullptr)) {
            return split_res;
        }
    } else if (n_tokens > 1) {
        ExecResult split_pp_res{};
        if (try_eval_split_prefill(
                tokens, n_tokens, out_ids, need_eval_cb, use_gpu_argmax, time_phases, n_kv,
                plan, pplan, plan_seq_ids, plan_positions, plan_kv_idxs, plan_is_overwrite,
                split_hooks, plan_settled, split_pp_res,
                rs_slots ? rs_slots[0] : (plan_seq_ids.empty() ? 0 : plan_seq_ids[0]),
                qsa_plan_ptr, is_hybrid_ ? &rplan : nullptr)) {
            return split_pp_res;
        }
    }
    const bool trace_layers = parity_trace_layers_enabled();
    if (trace_layers != last_trace_layers_) {
        if (sched_ && !recreate_sched(cur_op_offload_)) {
            abort_active_plan();
            return {ExecStatus::OutOfMemory, "failed to recreate scheduler for parity trace transition"};
        }
        last_trace_layers_ = trace_layers;
    }
    const bool can_cache_decode = (n_tokens == 1 && out_ids.size() == 1 && !need_eval_cb && !trace_layers);
    const bool qsa_shape_match = !qsa_active_ || (
        !qsa_dirty_ && qsa_plan_ptr &&
        cached_decode_.qsa.n_pool == static_cast<int32_t>(qsa_plan_ptr->n_pool) &&
        cached_decode_.qsa.n_new == static_cast<int32_t>(qsa_plan_ptr->n_new) &&
        cached_decode_.qsa.kpool == static_cast<int32_t>(qsa_plan_ptr->kpool) &&
        cached_decode_.qsa.n_top_pool == static_cast<int32_t>(qsa_plan_ptr->n_top_pool) &&
        cached_decode_.qsa.pool_mask &&
        cached_decode_.qsa.pool_mask->type == (qsa_uses_f16_mask() ? GGML_TYPE_F16 : GGML_TYPE_F32));
    const uint64_t  cur_glm_epoch = current_glm_bucket_epoch();
    const uint64_t  cur_kv_fp     = current_kv_layout_fingerprint();
    const bool reusing_cached = can_cache_decode && cached_decode_.valid &&
                                cached_decode_.n_tokens == 1 &&
                                cached_decode_.n_seqs == eff_n_seqs &&
                                cached_decode_.n_kv == n_kv &&
                                cached_decode_.host_embd == use_host_embd &&
                                cached_decode_.gpu_argmax == use_gpu_argmax &&
                                cached_decode_.glm_bucket_epoch == cur_glm_epoch &&
                                cached_decode_.kv_layout_fingerprint == cur_kv_fp &&
                                qsa_shape_match;

    GraphHandles local_gh{};
    GraphHandles * gh_ptr = nullptr;

    if (reusing_cached) {
        gh_ptr = &cached_decode_;
        logits_host_valid_  = false;
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        stats_.graph_reuses++;
        stats_.last_graph_build_us = 0;
        stats_.last_graph_alloc_us = 0;
        stats_.last_eval_used_split_exec = false;
        if (n_tokens == 1) {
            stats_.last_sched_splits = ggml_backend_sched_get_n_splits(sched_);
            stats_.decode_sched_splits = stats_.last_sched_splits;
            if (gpu_backend_) {
                const uint64_t ws_gpu = ggml_backend_sched_get_buffer_size(sched_, gpu_backend_);
                stats_.compute_workspace_gpu = ws_gpu;
                stats_.decode_workspace_gpu = ws_gpu;
            }
        }
    } else {
        release_last_temp_graph();
        invalidate_cached_graph();
        const auto t_build0 = std::chrono::steady_clock::now();
        GraphHandles & target = can_cache_decode ? cached_decode_ : local_gh;
        if (!build_graph(n_tokens, n_kv, out_ids, use_host_embd, use_gpu_argmax, target, eff_n_seqs, qsa_plan_ptr)) {
            abort_active_plan();
            return {ExecStatus::InternalError, "failed to build Qwen2 compute graph"};
        }
        if (trace_layers) { tag_parity_trace_nodes(target); }
        const auto t_build1 = std::chrono::steady_clock::now();
        step_build_us = elapsed_us(t_build0, t_build1);
        stats_.graph_builds++;
        stats_.last_graph_build_us = step_build_us;

        const auto t_alloc0 = std::chrono::steady_clock::now();
        ggml_backend_sched_reset(sched_);
        pin_graph_inputs_to_gpu(target);
        bool alloc_ok = ggml_backend_sched_alloc_graph(sched_, target.gf);
        if (!alloc_ok && !can_cache_decode && cfg_.op_offload_mode == OpOffloadMode::Auto && cur_op_offload_) {
            if (recreate_sched(false)) {
                stats_.last_op_offload_reason = "alloc_failed_fallback_cpu";
                ggml_backend_sched_reset(sched_);
                pin_graph_inputs_to_gpu(target);
                alloc_ok = ggml_backend_sched_alloc_graph(sched_, target.gf);
            }
        }
        const auto t_alloc1 = std::chrono::steady_clock::now();
        step_alloc_us = elapsed_us(t_alloc0, t_alloc1);
        stats_.graph_allocs++;
        stats_.last_graph_alloc_us = step_alloc_us;
        stats_.last_eval_used_split_exec = false;
        stats_.last_sched_splits = ggml_backend_sched_get_n_splits(sched_);
        uint64_t ws_gpu = 0;
        if (alloc_ok && gpu_backend_) {
            ws_gpu = ggml_backend_sched_get_buffer_size(sched_, gpu_backend_);
            stats_.compute_workspace_gpu = ws_gpu;
        }
        if (alloc_ok) {
            if (n_tokens > 1) {
                stats_.prefill_sched_splits = stats_.last_sched_splits;
                stats_.prefill_workspace_gpu = ws_gpu;
            } else {
                stats_.decode_sched_splits = stats_.last_sched_splits;
                stats_.decode_workspace_gpu = ws_gpu;
            }
        }

        if (!alloc_ok) {
            if (can_cache_decode) { invalidate_cached_graph(); }
            else { ggml_free(local_gh.gctx); }
            abort_active_plan();
            return {ExecStatus::OutOfMemory, "ggml_backend_sched_alloc_graph failed"};
        }
        target.glm_bucket_epoch      = cur_glm_epoch;
        target.kv_layout_fingerprint = cur_kv_fp;
        gh_ptr = &target;
    }
    GraphHandles & gh = *gh_ptr;
    auto release_temp_graph_now = [&]() {
        if (!can_cache_decode && local_gh.gctx) {
            ggml_free(local_gh.gctx);
            local_gh.gctx = nullptr;
        }
    };

    // Helper: non-blocking async H2D from pinned host memory when tensor is on GPU (zero extra syncs!).
    auto set_input_pinned = [&](ggml_tensor * t, const void * pinned_src, size_t offset, size_t nbytes, bool src_is_pinned) {
// [Z10F-DENSE-BEGIN]
        if (!t || !t->buffer || nbytes == 0) { return; }
// [Z10F-DENSE-END]
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched_, t);
        if (be && be == gpu_backend_ && src_is_pinned) {
            ggml_backend_tensor_set_async(be, t, pinned_src, offset, nbytes);
        } else {
            ggml_backend_tensor_set(t, pinned_src, offset, nbytes);
        }
    };

    // 1. Upload token embeddings (host-dequantized single GPU split) OR token IDs
    if (gh.host_embd) {
        const size_t embd_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(arch.n_embd) * sizeof(float);
        pinned_embd_.ensure_bytes(embd_bytes);
        float * embd_dst = pinned_embd_.as<float>();
        if (!dequant_tokens_to_host(tokens, n_tokens, embd_dst)) {
            release_temp_graph_now();
            abort_active_plan();
            return {ExecStatus::InternalError, "host token embedding dequantization failed"};
        }
        set_input_pinned(gh.inp_embd, embd_dst, 0, embd_bytes, pinned_embd_.is_pinned());
    } else {
        const size_t tok_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
        pinned_tokens_.ensure_bytes(tok_bytes);
        std::memcpy(pinned_tokens_.data(), tokens, tok_bytes);
        set_input_pinned(gh.inp_tokens, pinned_tokens_.data(), 0, tok_bytes, pinned_tokens_.is_pinned());
    }

    // 2. Upload positions and KV write indices (I64) from persistent pinned buffers
    const int32_t n_pos_per_embd = (arch.rope_mode == RopeMode::Imrope) ? 4 : 1;
    const size_t pos_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_pos_per_embd) * sizeof(int32_t);
    const size_t idx_bytes = static_cast<size_t>(n_tokens) * sizeof(int64_t);
    pinned_pos_.ensure_bytes(pos_bytes);
    if (gh.inp_pos) {
        if (n_pos_per_embd == 4) {
            // IMRoPE expects [t, y, x, e] planes; 1D text tokens use [p, p, p, 0] (matches llama.cpp).
            int32_t * pp = pinned_pos_.as<int32_t>();
            std::memcpy(pp + static_cast<size_t>(n_tokens) * 0, plan_positions.data(), static_cast<size_t>(n_tokens) * sizeof(int32_t));
            std::memcpy(pp + static_cast<size_t>(n_tokens) * 1, plan_positions.data(), static_cast<size_t>(n_tokens) * sizeof(int32_t));
            std::memcpy(pp + static_cast<size_t>(n_tokens) * 2, plan_positions.data(), static_cast<size_t>(n_tokens) * sizeof(int32_t));
            std::memset(pp + static_cast<size_t>(n_tokens) * 3, 0, static_cast<size_t>(n_tokens) * sizeof(int32_t));
        } else {
            std::memcpy(pinned_pos_.data(), plan_positions.data(), pos_bytes);
        }
        set_input_pinned(gh.inp_pos, pinned_pos_.data(), 0, pos_bytes, pinned_pos_.is_pinned());
    }
// [Z10F-DENSE-BEGIN]
    if (gh.inp_attn_scale) {
        const size_t sc_bytes = static_cast<size_t>(n_tokens) * sizeof(float);
        pinned_attn_scale_.ensure_bytes(sc_bytes);
        ops::fill_attn_temp_scale(plan_positions.data(), n_tokens,
                                  arch.attn_temp_scale, arch.attn_temp_offset,
                                  arch.attn_temp_floor_scale, pinned_attn_scale_.as<float>());
        set_input_pinned(gh.inp_attn_scale, pinned_attn_scale_.data(), 0, sc_bytes, pinned_attn_scale_.is_pinned());
    }
// [Z10F-DENSE-END]
    if (gh.inp_kv_idxs) {
        pinned_kv_idxs_.ensure_bytes(idx_bytes);
        std::memcpy(pinned_kv_idxs_.data(), plan_kv_idxs.data(), idx_bytes);
        set_input_pinned(gh.inp_kv_idxs, pinned_kv_idxs_.data(), 0, idx_bytes, pinned_kv_idxs_.is_pinned());
    }
    if (gh.inp_kv_idxs_swa) {
        pinned_kv_idxs_swa_.ensure_bytes(idx_bytes);
        int64_t * sp = pinned_kv_idxs_swa_.as<int64_t>();
        for (int32_t i = 0; i < n_tokens; ++i) {
            sp[i] = static_cast<int64_t>(kv_.swa_kv_slot(plan_positions[static_cast<size_t>(i)]));
        }
        set_input_pinned(gh.inp_kv_idxs_swa, sp, 0, idx_bytes, pinned_kv_idxs_swa_.is_pinned());
    }

    if (gh.inp_out_id) {
        const size_t oid_bytes = out_ids.size() * sizeof(int32_t);
        pinned_out_ids_.ensure_bytes(oid_bytes);
        std::memcpy(pinned_out_ids_.data(), out_ids.data(), oid_bytes);
        set_input_pinned(gh.inp_out_id, pinned_out_ids_.data(), 0, oid_bytes, pinned_out_ids_.is_pinned());
    }

    if (is_hybrid_ && gh.inp_rs_read && gh.inp_rs_write) {
        const size_t r_bytes = static_cast<size_t>(eff_n_seqs) * sizeof(int32_t);
        const size_t w_bytes = static_cast<size_t>(eff_n_seqs) * sizeof(int64_t);
        pinned_rs_read_.ensure_bytes(r_bytes);
        pinned_rs_write_.ensure_bytes(w_bytes);
        int32_t * rp = pinned_rs_read_.as<int32_t>();
        int64_t * wp = pinned_rs_write_.as<int64_t>();
        for (int32_t s = 0; s < eff_n_seqs; ++s) {
            const int32_t sid = rs_slots ? rs_slots[s] : (eff_seq_ids ? eff_seq_ids[static_cast<size_t>(s * (n_tokens / eff_n_seqs))] : 0);
            rp[s] = sid;
            wp[s] = static_cast<int64_t>(sid);
        }
        set_input_pinned(gh.inp_rs_read, rp, 0, r_bytes, pinned_rs_read_.is_pinned());
        set_input_pinned(gh.inp_rs_write, wp, 0, w_bytes, pinned_rs_write_.is_pinned());
    }
    if (gh.inp_ple_raw || gh.inp_ple_rows) {
        std::string ple_err;
        if (!upload_ple_inputs(
                gh, tokens, n_tokens, eff_n_seqs,
                gh.inp_rs_read ? pinned_rs_read_.as<int32_t>() : nullptr,
                n_tokens > 1, ple_err)) {
            release_temp_graph_now();
            abort_active_plan();
            return {ExecStatus::InternalError, ple_err.empty() ? "PLE input upload failed" : ple_err};
        }
    }

    // 3. Upload unpadded causal (+ optional sliding-window) masks via extracted helper.
    const bool swa_ring = has_kv_ && !cfg_.paged_kv && kv_.is_swa_ring_active();
    const int32_t n_kv_swa = swa_ring ? std::min<int32_t>(n_kv, kv_.swa_kv_capacity()) : n_kv;
    const bool single_seq_fast = has_kv_ && !cfg_.paged_kv && kv_.is_contiguous_single_seq();
    upload_attention_mask(
        gh.inp_mask, pinned_mask_, 0, n_kv, false, true,
        n_tokens, reusing_cached, can_cache_decode, plan_is_overwrite, single_seq_fast,
        plan_seq_ids, plan_positions, plan_kv_idxs, gpu_backend_);
    upload_attention_mask(
        gh.inp_mask_swa, pinned_mask_swa_, arch.sliding_window, n_kv_swa, swa_ring, false,
        n_tokens, reusing_cached, can_cache_decode, plan_is_overwrite, single_seq_fast,
        plan_seq_ids, plan_positions, plan_kv_idxs, gpu_backend_);
// [Z10F-W4-HYBRID-BEGIN]
    if (is_z10f_hybrid_ && (gh.dsub4.inp_la_slopes || gh.dsub4.inp_rel_idx_swa || gh.dsub4.inp_rel_idx_full)) {
        std::vector<int32_t> kpos;
        if (gh.dsub4.inp_rel_idx_swa || gh.dsub4.inp_rel_idx_full) {
            kpos.assign(static_cast<size_t>(n_kv), -1);
            if (!cfg_.paged_kv) {
                for (int32_t c = 0; c < n_kv; ++c) { kpos[static_cast<size_t>(c)] = kv_.cell_pos(c); }
            } else if (n_tokens > 0) {
                std::vector<uint32_t> slots;
                const uint32_t bs = pkv_.block_size();
                for (size_t ti = 0; ti < plan_seq_ids.size(); ++ti) {
                    const int32_t sid = plan_seq_ids[ti];
                    if (ti > 0 && sid == plan_seq_ids[ti - 1]) { continue; }
                    slots.clear();
                    pkv_.seq_block_slots(sid, slots);
                    for (size_t lb = 0; lb < slots.size(); ++lb) {
                        if (slots[lb] == std::numeric_limits<uint32_t>::max()) { continue; }
                        for (uint32_t o = 0; o < bs; ++o) {
                            const int32_t cell = static_cast<int32_t>(slots[lb] * bs + o);
                            if (cell >= 0 && cell < n_kv) { kpos[static_cast<size_t>(cell)] = static_cast<int32_t>(lb * bs + o); }
                        }
                    }
                }
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                const int64_t c = plan_kv_idxs[static_cast<size_t>(i)];
                if (c >= 0 && c < n_kv) { kpos[static_cast<size_t>(c)] = plan_positions[static_cast<size_t>(i)]; }
            }
        }
        populate_z10f_dsub4_inputs(gh.dsub4, arch.n_head, n_tokens, n_tokens / eff_n_seqs, eff_n_seqs, n_kv,
                                   plan_positions.data(), kpos.empty() ? nullptr : kpos.data());
    }
// [Z10F-W4-HYBRID-END]

    if (qsa_active_ && qsa_plan_ptr && gh.qsa.pool_cells) {
        auto copy_qsa = [&](ggml_tensor * dst, PinnedHostBuf & buf, const void * src, size_t nb) {
            if (!dst || !dst->buffer || nb == 0) { return; }
            buf.ensure_bytes(nb);
            std::memcpy(buf.data(), src, nb);
            set_input_pinned(dst, buf.data(), 0, nb, buf.is_pinned());
        };
        copy_qsa(gh.qsa.pool_cells,    pinned_qsa_pool_cells_, qsa_plan.pool_cells.data(),    qsa_plan.pool_cells.size() * sizeof(int32_t));
        copy_qsa(gh.qsa.pool_idxs,     pinned_qsa_pool_idxs_,  qsa_plan.pool_idxs.data(),     qsa_plan.pool_idxs.size() * sizeof(int32_t));
        if (gh.qsa.pool_mask->type == GGML_TYPE_F16) {
            copy_qsa(gh.qsa.pool_mask, pinned_qsa_pool_mask_,  qsa_plan.pool_mask_f16.data(), qsa_plan.pool_mask_f16.size() * sizeof(uint16_t));
        } else {
            copy_qsa(gh.qsa.pool_mask, pinned_qsa_pool_mask_,  qsa_plan.pool_mask_f32.data(), qsa_plan.pool_mask_f32.size() * sizeof(float));
        }
        copy_qsa(gh.qsa.tail_idxs,     pinned_qsa_tail_idxs_,  qsa_plan.tail_idxs.data(),     qsa_plan.tail_idxs.size() * sizeof(int32_t));
        copy_qsa(gh.qsa.new_pool_idxs, pinned_qsa_new_idxs_,   qsa_plan.new_pool_idxs.data(), qsa_plan.new_pool_idxs.size() * sizeof(int32_t));
        copy_qsa(gh.qsa.new_pool_rep,  pinned_qsa_new_rep_,    qsa_plan.new_pool_rep.data(),  qsa_plan.new_pool_rep.size() * sizeof(int64_t));
        copy_qsa(gh.qsa.new_pool_pos,  pinned_qsa_new_pos_,    qsa_plan.new_pool_pos.data(),  qsa_plan.new_pool_pos.size() * sizeof(int32_t));
    }

    // 4. Launch compute graph + queue async pinned output D2H BEFORE single synchronize!
    // On GPU greedy path (gh.gpu_argmax), transfer ONLY 8 bytes (argmax int32 + finite-guard float)
    // and keep gh.logits resident on GPU for lazy on-demand full logits_data() reads!
    const auto t_comp0 = std::chrono::steady_clock::now();
    if (time_phases) {
        const uint64_t total_pre_us = elapsed_us(t_phase_start, t_comp0);
        const uint64_t graph_us = step_build_us + step_alloc_us;
        stats_.phase_host_prep_us   += (total_pre_us > graph_us) ? (total_pre_us - graph_us) : 0;
        stats_.phase_graph_build_us += step_build_us;
        stats_.phase_graph_alloc_us += step_alloc_us;
    }
    const enum ggml_status st = ggml_backend_sched_graph_compute_async(sched_, gh.gf);

    bool async_scalar_queued = false;
    bool async_logits_queued = false;
    size_t logits_bytes = 0;
    if (st == GGML_STATUS_SUCCESS && gh.logits && gh.n_outputs > 0) {
        if (gh.gpu_argmax && gh.argmax && gh.logits_sum) {
            ggml_backend_t be_am = ggml_backend_sched_get_tensor_backend(sched_, gh.argmax);
            ggml_backend_t be_sm = ggml_backend_sched_get_tensor_backend(sched_, gh.logits_sum);
            if (be_am && be_sm) {
                ggml_backend_tensor_get_async(be_am, gh.argmax, pinned_scalars_.data(), 0, sizeof(int32_t));
                ggml_backend_tensor_get_async(be_sm, gh.logits_sum, pinned_scalars_.data() + 4, 0, sizeof(float));
                async_scalar_queued = true;
            }
        } else {
            logits_bytes = static_cast<size_t>(gh.n_outputs) * static_cast<size_t>(arch.n_vocab) * sizeof(float);
            pinned_logits_.ensure_bytes(logits_bytes);
            ggml_backend_t logits_be = ggml_backend_sched_get_tensor_backend(sched_, gh.logits);
            if (logits_be) {
                ggml_backend_tensor_get_async(logits_be, gh.logits, pinned_logits_.data(), 0, logits_bytes);
                async_logits_queued = true;
            }
        }
    }

    ggml_backend_sched_synchronize(sched_);
    stats_.sync_calls++;
    stats_.last_n_outputs = static_cast<uint32_t>(gh.n_outputs);
    const auto t_comp1 = std::chrono::steady_clock::now();
    stats_.last_compute_us = elapsed_us(t_comp0, t_comp1);
    if (time_phases) {
        stats_.phase_compute_sync_us += stats_.last_compute_us;
    }

    const bool aborted = (st == GGML_STATUS_ABORTED) || eval_aborted_.load(std::memory_order_acquire) || check_aborted();
    if (aborted || st != GGML_STATUS_SUCCESS) {
        release_temp_graph_now();
        if (can_cache_decode) { invalidate_cached_graph(); }
        logits_generation_++;
        n_outputs_ = 0;
        output_seq_ids_.clear();
        if (plan_is_overwrite) {
            release_pins_fn(&plan_ctx);
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {aborted ? ExecStatus::Cancelled : ExecStatus::InternalError,
                    "execution aborted/failed during KV overwrite; context invalidated for safety"};
        }
        abort_active_plan();
        if (aborted) {
            stats_.last_cancel_us = elapsed_us(t_comp0, std::chrono::steady_clock::now());
            return {ExecStatus::Cancelled, "execution cancelled and KV watermark rolled back cleanly"};
        }
        return {ExecStatus::InternalError, "ggml_backend_sched_graph_compute_async failed with status " +
                                           std::to_string(static_cast<int>(st))};
    }

    capture_routing_trace(gh, n_tokens, time_phases);
// [Z10F-W4-NATIVE-EXT-BEGIN]
    if (hidden_capture_enabled_ && !gh.hidden_nodes.empty()) {
        capture_hidden_states(gh);
    }
// [Z10F-W4-NATIVE-EXT-END]
    if (trace_layers) { emit_parity_trace_layers(gh, n_tokens); }

    if (gh.logits && gh.n_outputs > 0) {
        if (async_scalar_queued) {
            std::memcpy(&gpu_argmax_token_, pinned_scalars_.data(), sizeof(int32_t));
            std::memcpy(&gpu_logits_sum_, pinned_scalars_.data() + 4, sizeof(float));
            gpu_argmax_ready_   = true;
            last_logits_tensor_ = gh.logits;
            logits_host_valid_  = false;
            stats_.last_logits_d2h_us = 0;
            // Keep temp graph metadata alive so lazy logits_data() stays valid until next eval/reset!
            if (!can_cache_decode) {
                last_temp_gh_ = local_gh;
                local_gh.gctx = nullptr;
            }
        } else if (async_logits_queued) {
            gpu_argmax_ready_   = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_  = true;
            stats_.last_logits_d2h_us = 0;
            release_temp_graph_now();
        } else {
            const auto t_d2h0 = std::chrono::steady_clock::now();
            logits_bytes = static_cast<size_t>(gh.n_outputs) * static_cast<size_t>(arch.n_vocab) * sizeof(float);
            pinned_logits_.ensure_bytes(logits_bytes);
            ggml_backend_tensor_get(gh.logits, pinned_logits_.data(), 0, logits_bytes);
            stats_.last_logits_d2h_us = elapsed_us(t_d2h0, std::chrono::steady_clock::now());
            gpu_argmax_ready_   = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_  = true;
            release_temp_graph_now();
        }
        n_outputs_ = gh.n_outputs;
        output_seq_ids_.clear();
        output_seq_ids_.reserve(out_ids.size());
        for (int32_t oid : out_ids) {
            output_seq_ids_.push_back(plan_seq_ids[static_cast<size_t>(oid)]);
        }
    } else {
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_  = false;
        n_outputs_ = 0;
        output_seq_ids_.clear();
        release_temp_graph_now();
    }

    if (has_kv_) {
        if (cfg_.paged_kv) {
            pkv_.commit_batch_write(pplan);
            pkv_.release_exec_pins(pplan);
        } else {
            kv_.commit_batch_write(plan);
        }
    }
    if (is_hybrid_) {
        recr_.commit_batch_write(rplan);
    }
    if (qsa_active_) {
        qsa_dirty_ = false;
    }
    if (time_phases) {
        stats_.phase_logits_d2h_us += stats_.last_logits_d2h_us;
        stats_.phase_eval_count++;
    }
    plan_settled = true;
    logits_generation_++;
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::rollback_recurrent_tx(RecurrentTxHandle & tx, int32_t pos_min) {
    if (invalidated_.load(std::memory_order_acquire)) {
        recr_.commit_seq_tx(tx);
        return {ExecStatus::ContextInvalid, "invalidated context cannot roll back recurrent tx"};
    }
    if (!is_hybrid_) {
        return {ExecStatus::Unsupported, "rollback_recurrent_tx requires hybrid/recurrent context"};
    }
    if (!tx.valid || pos_min < 0 || pos_min != tx.prefix_len) {
        return {ExecStatus::InvalidArgument, "recurrent tx invalid or prefix_len mismatch"};
    }
    const int32_t seq_id = tx.seq_id;
    // Keep cached_decode_ alive across same-shape/same-tier rollbacks; clear only delta-mask cursors.
    release_last_temp_graph();
    invalidate_cached_mask();
    logits_generation_++;
    n_outputs_ = 0;
    output_seq_ids_.clear();
    if (qsa_active_) { qsa_dirty_ = true; }
    std::string rerr;
    const RecurrentStatus rst = recr_.rollback_seq_tx(tx, &rerr);
    if (rst != RecurrentStatus::Ok) {
        if (rst == RecurrentStatus::IntegrityMismatch) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid, rerr};
        }
        return {rst == RecurrentStatus::IncompatibleState ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                rerr.empty() ? recurrent_status_name(rst) : rerr};
    }
    if (!has_kv_) { return {ExecStatus::Ok, {}}; }
    if (cfg_.paged_kv) {
        std::string err;
        if (pkv_.rollback_seq_range(seq_id, pos_min, -1, &err) != PagedKvStatus::Ok) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid, "KV rollback failed after recurrent tx restore; context invalidated: " + err};
        }
        return {ExecStatus::Ok, {}};
    }
    if (kv_.rollback_seq_range(seq_id, pos_min, -1) != KvRollbackStatus::Ok) {
        invalidated_.store(true, std::memory_order_release);
        stats_.context_invalid = true;
        return {ExecStatus::ContextInvalid, "KV rollback failed after recurrent tx restore; context invalidated"};
    }
    return {ExecStatus::Ok, {}};
}

} // namespace zwaan::native
