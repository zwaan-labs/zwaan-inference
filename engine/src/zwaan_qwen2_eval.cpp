// Zwaan Native Qwen2 / Hybrid Runner — Microbatch Execution (Z1 / Z2 / Z4.2).
// Zero llama.cpp dependencies (uses libggml compute substrate).

#include "zwaan_hybrid_ops.h"
#include "zwaan_qwen2_runner.h"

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

inline uint16_t f32_to_f16_mask(float v) {
    if (v == 0.0f) { return 0x0000u; }
    if (std::isinf(v) && v < 0.0f) { return 0xFC00u; }
    return ggml_fp32_to_fp16(v);
}

} // namespace

void Qwen2Runner::collect_qsa_seq_cells(
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        int32_t                      n_tokens,
        std::vector<std::vector<std::pair<int32_t, int32_t>>> & out_cells) const {
    const int32_t n_seq_cap = std::max<int32_t>(1, cfg_.n_seq_max);
    out_cells.assign(static_cast<size_t>(n_seq_cap), {});
    if (cfg_.paged_kv) {
        const uint32_t bs = pkv_.block_size();
        for (int32_t s = 0; s < n_seq_cap; ++s) {
            if (!pkv_.is_seq_active(s)) { continue; }
            std::vector<uint32_t> slots;
            pkv_.seq_block_slots(s, slots);
            const int32_t used = pkv_.seq_n_used(s);
            auto & dst = out_cells[static_cast<size_t>(s)];
            dst.reserve(static_cast<size_t>(std::max<int32_t>(0, used)) + static_cast<size_t>(n_tokens));
            for (int32_t p = 0; p < used; ++p) {
                const size_t lb = static_cast<size_t>(p) / bs;
                if (lb >= slots.size() || slots[lb] == std::numeric_limits<uint32_t>::max()) { continue; }
                dst.emplace_back(p, static_cast<int32_t>(slots[lb] * bs + (static_cast<uint32_t>(p) % bs)));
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
    for (auto & dst : out_cells) {
        std::sort(dst.begin(), dst.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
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

    BatchKvPlan        plan{};
    PagedBatchPlan     pplan{};
    RecurrentBatchPlan rplan{};
    std::vector<int32_t> zero_sids;
    const int32_t * eff_seq_ids = seq_ids;
    if (cfg_.paged_kv) {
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
        if (cfg_.paged_kv && recr_.is_allocated() && recr_.active_tier() != pplan.exec_tier) {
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
        const RecurrentStatus rst = recr_.prepare_batch_write(
            tokens, eff_seq_ids, positions, static_cast<size_t>(n_tokens), rplan, skip_tx_backups);
        if (rst != RecurrentStatus::Ok) {
            if (cfg_.paged_kv) { pkv_.abort_batch_write(pplan); }
            else               { kv_.abort_batch_write(plan); }
            return {rst == RecurrentStatus::Unsupported ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    rplan.error.empty() ? recurrent_status_name(rst) : rplan.error};
        }
    }

    bool plan_settled = false;
    auto abort_active_plan = [&]() {
        if (plan_settled) { return; }
        if (time_phases) {
        stats_.phase_logits_d2h_us += stats_.last_logits_d2h_us;
        stats_.phase_eval_count++;
    }
    plan_settled = true;
        if (cfg_.paged_kv) { pkv_.abort_batch_write(pplan); }
        else               { kv_.abort_batch_write(plan); }
        // When skip_tx_backups is true, eval_batch owns pre_snaps rollback (and invalidates on restore failure).
        if (is_hybrid_ && !skip_tx_backups) {
            std::string rerr;
            if (recr_.abort_batch_write(rplan, &rerr) != RecurrentStatus::Ok) {
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
            }
        }
        if (qsa_active_) { qsa_dirty_ = true; }
    };
    auto release_pins_only = [&]() {
        if (time_phases) {
        stats_.phase_logits_d2h_us += stats_.last_logits_d2h_us;
        stats_.phase_eval_count++;
    }
    plan_settled = true;
        if (cfg_.paged_kv) { pkv_.release_exec_pins(pplan); }
    };
    // RAII guard ensures exec_pins and staged sequence edits roll back if any allocation throws.
    struct PlanGuard {
        bool & settled;
        const std::function<void()> on_abort;
        ~PlanGuard() { if (!settled) { on_abort(); } }
    } plan_guard{plan_settled, abort_active_plan};
    const bool plan_is_overwrite = cfg_.paged_kv ? pplan.is_overwrite : plan.is_overwrite;
    const auto & plan_seq_ids    = cfg_.paged_kv ? pplan.seq_ids      : plan.seq_ids;
    const auto & plan_positions  = cfg_.paged_kv ? pplan.positions    : plan.positions;
    const auto & plan_kv_idxs    = cfg_.paged_kv ? pplan.kv_idxs      : plan.kv_idxs;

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
    set_cpu_threads(target_threads);
    eval_aborted_.store(false, std::memory_order_release);

    // Z6.1 B.1: cost-model-driven op_offload switching (only in Auto mode with CPU-resident MoE experts).
    if (cfg_.op_offload_mode == OpOffloadMode::Auto && gpu_backend_ && cpu_exp_bytes_ > 0 && !qsa_active_) {
        size_t free_vram = 0, tot_vram = 0;
        ggml_backend_dev_t gdev = ggml_backend_get_device(gpu_backend_);
        if (gdev) { ggml_backend_dev_memory(gdev, &free_vram, &tot_vram); }
        OpOffloadModelInput mi{};
        mi.n_tokens                    = n_tokens;
        mi.n_moe_layers                = static_cast<int32_t>(arch.n_layers);
        mi.n_experts                   = static_cast<int32_t>(arch.moe.n_expert);
        mi.n_experts_used              = static_cast<int32_t>(arch.moe.n_expert_used);
        mi.cpu_exp_bytes               = cpu_exp_bytes_;
        mi.max_single_exp_tensor_bytes = max_cpu_exp_tensor_bytes_;
        mi.exp_bytes_per_param         = cpu_exp_bpp_;
        mi.free_vram_bytes             = static_cast<uint64_t>(free_vram);
        mi.vram_reserve_bytes          = cfg_.vram_reserve_bytes;
        mi.pcie_h2d_bps                = hw_prof_.pcie_h2d_bps;
        mi.ddr_bw_bps                  = hw_prof_.ddr_bw_bps;
        mi.cpu_moe_gflops              = hw_prof_.cpu_moe_gflops;
        mi.gpu_moe_gflops              = hw_prof_.gpu_moe_gflops;
        mi.pcie_h2d_rel_iqr            = hw_prof_.pcie_h2d_stats.rel_iqr;
        mi.cpu_moe_gflops_rel_iqr      = hw_prof_.cpu_moe_stats.rel_iqr;
        mi.gpu_moe_gflops_rel_iqr      = hw_prof_.gpu_moe_stats.rel_iqr;
        mi.repack_active               = (model_->stats().repack_anon_bytes > 0);
        mi.currently_enabled           = cur_op_offload_;
        const OpOffloadDecision dec = estimate_op_offload(mi);
        stats_.last_op_offload_reason = dec.reason;
        if (n_tokens > 1) {
            stats_.last_prefill_op_offload_enabled = dec.enable_offload;
            stats_.last_prefill_op_offload_reason  = dec.reason;
        }
        if (dec.enable_offload != cur_op_offload_) {
            if (recreate_sched(dec.enable_offload)) {
                stats_.op_offload_switches++;
            } else if (!recreate_sched(false)) {
                abort_active_plan();
                return {ExecStatus::OutOfMemory, "failed to recreate scheduler for adaptive op_offload"};
            } else {
                stats_.last_op_offload_reason = "recreate_failed_fallback_cpu";
                if (n_tokens > 1) {
                    stats_.last_prefill_op_offload_enabled = false;
                    stats_.last_prefill_op_offload_reason  = "recreate_failed_fallback_cpu";
                }
            }
        }
    }

    const bool use_gpu_fa = cfg_.paged_kv && (pplan.exec_tier == KvTier::Gpu) && use_flash_attn_;
    const int32_t n_kv = cfg_.paged_kv
        ? (use_gpu_fa ? std::min(pkv_.tier_slot_capacity(pplan.exec_tier), ((pplan.active_kv_pad + 255) / 256) * 256)
                      : pplan.active_kv_pad)
        : plan.active_kv_pad;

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
        std::vector<std::vector<std::pair<int32_t, int32_t>>> seq_cells;
        collect_qsa_seq_cells(plan_seq_ids, plan_positions, plan_kv_idxs, n_tokens, seq_cells);
        const bool ok_kp = qsa::build_kpool_plan(
            static_cast<uint32_t>(arch.indexer.kpool),
            static_cast<uint32_t>(arch.indexer.top_k),
            n_kv,
            kv_tier_row_capacity(),
            plan_seq_ids.data(),
            plan_positions.data(),
            plan_kv_idxs.data(),
            n_tokens,
            seq_cells,
            use_flash_attn_ && qsa_use_li_op_,
            qsa_dirty_,
            qsa_plan);
        if (!ok_kp) {
            abort_active_plan();
            return {ExecStatus::InternalError, "failed to construct QSA k-pool plan"};
        }
        qsa_plan_ptr = &qsa_plan;
    }

    // Route MoE layer-major GPU streaming path when enabled and not observing internal monolithic nodes.
    if (moe_streamer_ && moe_streamer_->enabled() && !need_eval_cb &&
        (cfg_.moe_policy == MoEPlacementPolicy::GpuStreamLayerMajor ||
         (cfg_.moe_policy == MoEPlacementPolicy::Mixed && n_tokens > 1))) {
        auto lm_res = eval_ubatch_layer_major(
            tokens, positions, eff_seq_ids, n_tokens, n_kv, out_ids, eff_n_seqs, rs_slots, qsa_plan_ptr);
        if (!lm_res.ok()) {
            if (!invalidated_.load(std::memory_order_acquire)) { abort_active_plan(); }
            return lm_res;
        }
        if (cfg_.paged_kv) { pkv_.commit_batch_write(pplan); pkv_.release_exec_pins(pplan); }
        else               { kv_.commit_batch_write(plan); }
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

    // Runtime VRAM reserve guard: re-check live GPU headroom on prefill boundaries and every
    // 16 single-token decode steps across BOTH split and monolithic decode (including n_kv > 4096).
    const bool check_vram_reserve = (n_tokens > 1) || ((vram_reserve_decode_step_++ & 15u) == 0u);
    if (expert_cache_ && expert_cache_->active() && check_vram_reserve) {
        enforce_expert_cache_vram_reserve();
    } else if (expert_cache_ && !expert_cache_->active() && split_exec_ && split_exec_->has_buffers()) {
        release_split_exec_buffers();
    }

    // Z6.2 Phases B/C: fast single-token split-tier MoE decode executor (zero sched_reset/alloc per layer).
    if (n_tokens == 1 && out_ids.size() == 1 && !need_eval_cb && !is_hybrid_ && !qsa_active_ &&
        split_exec_ && expert_cache_ && expert_cache_->active() &&
        n_kv <= 4096 && (!cfg_.paged_kv || pplan.exec_tier == KvTier::Gpu) && (cfg_.paged_kv || kv_.on_gpu())) {
        if (!split_exec_->ready() && split_exec_->should_try_reacquire(expert_cache_->arena_generation())) {
            (void)split_exec_->reacquire_buffers();
        }
    }
    if (n_tokens == 1 && out_ids.size() == 1 && !need_eval_cb && !is_hybrid_ && !qsa_active_ &&
        split_exec_ && split_exec_->ready() && expert_cache_ && expert_cache_->active() &&
        n_kv <= 4096 && (!cfg_.paged_kv || pplan.exec_tier == KvTier::Gpu) && (cfg_.paged_kv || kv_.on_gpu())) {
        std::vector<float> embd_row(static_cast<size_t>(arch.n_embd));
        if (!dequant_tokens_to_host(tokens, 1, embd_row.data())) {
            abort_active_plan();
            return {ExecStatus::InternalError, "host token embedding dequantization failed in split decode"};
        }
        const bool single_seq_f = !cfg_.paged_kv && kv_.is_contiguous_single_seq();
        auto build_1row_mask = [&](PinnedHostBuf & buf, int64_t swa_w, const void *& out_ptr, size_t & out_bytes) {
            out_ptr = nullptr; out_bytes = 0;
            if (use_flash_attn_) {
                const uint16_t h_zero = f32_to_f16_mask(0.0f);
                const uint16_t h_ninf = f32_to_f16_mask(-INFINITY);
                out_bytes = static_cast<size_t>(n_kv) * sizeof(uint16_t);
                buf.ensure_bytes(out_bytes);
                uint16_t * row = buf.as<uint16_t>();
                const int32_t p_i = plan_positions[0];
                const int32_t p_min = (swa_w > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_w) + 1) : 0;
                if (single_seq_f) {
                    const int32_t lo = std::min<int32_t>(std::max<int32_t>(0, p_min), n_kv);
                    const int32_t hi = std::min<int32_t>(std::max<int32_t>(lo, p_i + 1), n_kv);
                    if (lo > 0) { std::fill_n(row, static_cast<size_t>(lo), h_ninf); }
                    if (hi > lo) { std::memset(row + lo, 0, static_cast<size_t>(hi - lo) * sizeof(uint16_t)); }
                    if (hi < n_kv) { std::fill_n(row + hi, static_cast<size_t>(n_kv - hi), h_ninf); }
                } else if (!cfg_.paged_kv) {
                    const int32_t s_i = plan_seq_ids[0];
                    for (int32_t c = 0; c < n_kv; ++c) {
                        row[c] = (kv_.cell_seq_id(c) == s_i && kv_.cell_pos(c) >= p_min && kv_.cell_pos(c) <= p_i) ? h_zero : h_ninf;
                    }
                } else {
                    std::fill_n(row, static_cast<size_t>(n_kv), h_ninf);
                    std::vector<uint32_t> slots;
                    pkv_.seq_block_slots(plan_seq_ids[0], slots);
                    const uint32_t bs = pkv_.block_size();
                    for (int32_t cp = p_min; cp <= p_i; ++cp) {
                        const size_t lb = static_cast<size_t>(cp) / bs;
                        if (lb < slots.size() && slots[lb] != std::numeric_limits<uint32_t>::max()) {
                            const int32_t c = static_cast<int32_t>(slots[lb] * bs + (static_cast<uint32_t>(cp) % bs));
                            if (c >= 0 && c < n_kv) { row[c] = h_zero; }
                        }
                    }
                }
                out_ptr = row;
            } else {
                out_bytes = static_cast<size_t>(n_kv) * sizeof(float);
                buf.ensure_bytes(out_bytes);
                float * row = buf.as<float>();
                const int32_t p_i = plan_positions[0];
                const int32_t p_min = (swa_w > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_w) + 1) : 0;
                if (single_seq_f) {
                    for (int32_t c = 0; c < n_kv; ++c) { row[c] = (c >= p_min && c <= p_i) ? 0.0f : -INFINITY; }
                } else if (!cfg_.paged_kv) {
                    const int32_t s_i = plan_seq_ids[0];
                    for (int32_t c = 0; c < n_kv; ++c) {
                        row[c] = (kv_.cell_seq_id(c) == s_i && kv_.cell_pos(c) >= p_min && kv_.cell_pos(c) <= p_i) ? 0.0f : -INFINITY;
                    }
                } else {
                    std::fill_n(row, static_cast<size_t>(n_kv), -INFINITY);
                    std::vector<uint32_t> slots;
                    pkv_.seq_block_slots(plan_seq_ids[0], slots);
                    const uint32_t bs = pkv_.block_size();
                    for (int32_t cp = p_min; cp <= p_i; ++cp) {
                        const size_t lb = static_cast<size_t>(cp) / bs;
                        if (lb < slots.size() && slots[lb] != std::numeric_limits<uint32_t>::max()) {
                            const int32_t c = static_cast<int32_t>(slots[lb] * bs + (static_cast<uint32_t>(cp) % bs));
                            if (c >= 0 && c < n_kv) { row[c] = 0.0f; }
                        }
                    }
                }
                out_ptr = row;
            }
        };
        const void * mg_ptr = nullptr, * ms_ptr = nullptr;
        size_t mg_b = 0, ms_b = 0;
        if (has_global_attn_) { build_1row_mask(pinned_mask_, 0, mg_ptr, mg_b); }
        if (arch.any_swa_layer) { build_1row_mask(pinned_mask_swa_, arch.sliding_window, ms_ptr, ms_b); }

        float * full_lg = nullptr;
        if (!use_gpu_argmax) {
            pinned_logits_.ensure_bytes(static_cast<size_t>(arch.n_vocab) * sizeof(float));
            full_lg = pinned_logits_.as<float>();
        }
        const auto sres = split_exec_->run_token(
            n_kv, plan_positions[0], plan_kv_idxs[0], embd_row.data(),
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
                cached_mask_pos_ = -2;
                cached_mask_nkv_ = 0;
            } else {
                if (plan_is_overwrite && sres.kv_mutated) {
                    release_pins_only();
                    invalidated_.store(true, std::memory_order_release);
                    stats_.context_invalid = true;
                    return {sres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, sres.error};
                }
                abort_active_plan();
                return {sres.aborted ? ExecStatus::Cancelled : ExecStatus::InternalError, sres.error};
            }
        } else {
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
            if (cfg_.paged_kv) { pkv_.commit_batch_write(pplan); pkv_.release_exec_pins(pplan); }
            else               { kv_.commit_batch_write(plan); }
            if (time_phases) { stats_.phase_eval_count++; }
            plan_settled = true;
            logits_generation_++;
            return {ExecStatus::Ok, {}};
        }
    }
    const bool can_cache_decode = (n_tokens == 1 && out_ids.size() == 1 && !need_eval_cb);
    const bool qsa_shape_match = !qsa_active_ || (
        !qsa_dirty_ && qsa_plan_ptr &&
        cached_decode_.qsa.n_pool == static_cast<int32_t>(qsa_plan_ptr->n_pool) &&
        cached_decode_.qsa.n_new == static_cast<int32_t>(qsa_plan_ptr->n_new) &&
        cached_decode_.qsa.kpool == static_cast<int32_t>(qsa_plan_ptr->kpool) &&
        cached_decode_.qsa.n_top_pool == static_cast<int32_t>(qsa_plan_ptr->n_top_pool) &&
        cached_decode_.qsa.pool_mask &&
        cached_decode_.qsa.pool_mask->type == (qsa_uses_f16_mask() ? GGML_TYPE_F16 : GGML_TYPE_F32));
    const bool reusing_cached = can_cache_decode && cached_decode_.valid &&
                                cached_decode_.n_tokens == 1 &&
                                cached_decode_.n_seqs == eff_n_seqs &&
                                cached_decode_.n_kv == n_kv &&
                                cached_decode_.host_embd == use_host_embd &&
                                cached_decode_.gpu_argmax == use_gpu_argmax &&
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
    } else {
        release_last_temp_graph();
        invalidate_cached_graph();
        const auto t_build0 = std::chrono::steady_clock::now();
        GraphHandles & target = can_cache_decode ? cached_decode_ : local_gh;
        if (!build_graph(n_tokens, n_kv, out_ids, use_host_embd, use_gpu_argmax, target, eff_n_seqs, qsa_plan_ptr)) {
            abort_active_plan();
            return {ExecStatus::InternalError, "failed to build Qwen2 compute graph"};
        }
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
        stats_.last_sched_splits = ggml_backend_sched_get_n_splits(sched_);
        if (alloc_ok && gpu_backend_) {
            stats_.compute_workspace_gpu = ggml_backend_sched_get_buffer_size(sched_, gpu_backend_);
        }

        if (!alloc_ok) {
            if (can_cache_decode) { invalidate_cached_graph(); }
            else { ggml_free(local_gh.gctx); }
            abort_active_plan();
            return {ExecStatus::OutOfMemory, "ggml_backend_sched_alloc_graph failed"};
        }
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
    auto set_input_pinned = [&](ggml_tensor * t, const void * pinned_src, size_t offset, size_t nbytes) {
        if (!t || nbytes == 0) { return; }
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched_, t);
        if (be && be == gpu_backend_ && pinned_logits_.is_pinned()) {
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
        set_input_pinned(gh.inp_embd, embd_dst, 0, embd_bytes);
    } else {
        const size_t tok_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
        pinned_tokens_.ensure_bytes(tok_bytes);
        std::memcpy(pinned_tokens_.data(), tokens, tok_bytes);
        set_input_pinned(gh.inp_tokens, pinned_tokens_.data(), 0, tok_bytes);
    }

    // 2. Upload positions and KV write indices (I64) from persistent pinned buffers
    const int32_t n_pos_per_embd = (arch.rope_mode == RopeMode::Imrope) ? 4 : 1;
    const size_t pos_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_pos_per_embd) * sizeof(int32_t);
    const size_t idx_bytes = static_cast<size_t>(n_tokens) * sizeof(int64_t);
    pinned_pos_.ensure_bytes(pos_bytes);
    pinned_kv_idxs_.ensure_bytes(idx_bytes);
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
    std::memcpy(pinned_kv_idxs_.data(), plan_kv_idxs.data(), idx_bytes);
    set_input_pinned(gh.inp_pos, pinned_pos_.data(), 0, pos_bytes);
    set_input_pinned(gh.inp_kv_idxs, pinned_kv_idxs_.data(), 0, idx_bytes);

    if (gh.inp_out_id) {
        const size_t oid_bytes = out_ids.size() * sizeof(int32_t);
        pinned_out_ids_.ensure_bytes(oid_bytes);
        std::memcpy(pinned_out_ids_.data(), out_ids.data(), oid_bytes);
        set_input_pinned(gh.inp_out_id, pinned_out_ids_.data(), 0, oid_bytes);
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
        set_input_pinned(gh.inp_rs_read, rp, 0, r_bytes);
        set_input_pinned(gh.inp_rs_write, wp, 0, w_bytes);

        if (arch.ple_ngram.enabled && gh.inp_ple_rows) {
            const int64_t n_prev = arch.ple_ngram.ngram_size - 1;
            const int32_t n_st = n_tokens / eff_n_seqs;
            std::vector<int32_t> prev(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_prev), -1);
            for (int32_t s = 0; s < eff_n_seqs; ++s) {
                const int32_t sid = rp[s];
                const auto hist = recr_.seq_tokens(sid);
                for (int32_t t = 0; t < n_st; ++t) {
                    const int32_t idx_tok = s * n_st + t;
                    for (int64_t k = 0; k < n_prev; ++k) {
                        // oldest-first: offset back = n_prev - k
                        const int64_t back = n_prev - k;
                        int32_t ptok = -1;
                        if (t >= back) {
                            ptok = tokens[s * n_st + (t - static_cast<int32_t>(back))];
                        } else {
                            const int64_t h_idx = static_cast<int64_t>(hist.size()) - (back - t);
                            if (h_idx >= 0) { ptok = hist[static_cast<size_t>(h_idx)]; }
                        }
                        prev[static_cast<size_t>(idx_tok) * static_cast<size_t>(n_prev) + static_cast<size_t>(k)] = ptok;
                    }
                }
            }
            std::vector<int32_t> ple_rows;
            hybrid::compute_qwen4_ple_rows(arch.ple_ngram, tokens, prev.data(), n_tokens, ple_rows);
            const size_t pb = ple_rows.size() * sizeof(int32_t);
            pinned_ple_rows_.ensure_bytes(pb);
            std::memcpy(pinned_ple_rows_.data(), ple_rows.data(), pb);
            set_input_pinned(gh.inp_ple_rows, pinned_ple_rows_.data(), 0, pb);
        }
    }

    // 3. Upload unpadded causal (+ optional sliding-window) masks (contiguous single-seq fast path,
    //    coalesced paged block-slot interval fill, and per-(seq_id, pos) multi-seq isolation).
    const size_t mask_elems = static_cast<size_t>(n_kv) * static_cast<size_t>(n_tokens);
    const bool single_seq_fast = !cfg_.paged_kv && kv_.is_contiguous_single_seq();
    auto fill_paged_mask_rows = [&](auto * mptr, auto ninf_val, int64_t swa_window) {
        using ElemT = std::remove_pointer_t<decltype(mptr)>;
        const uint32_t bs = pkv_.block_size();
        const size_t n_seq_cap = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_seq_max));
        if (pkv_slot_cache_.size() != n_seq_cap) {
            pkv_slot_cache_.assign(n_seq_cap, {});
            pkv_slot_cached_.assign(n_seq_cap, 0u);
        } else {
            std::fill(pkv_slot_cached_.begin(), pkv_slot_cached_.end(), 0u);
        }
        for (int32_t i = 0; i < n_tokens; ++i) {
            ElemT * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(n_kv);
            std::fill_n(row, static_cast<size_t>(n_kv), ninf_val);
            const int32_t s_i = plan_seq_ids[static_cast<size_t>(i)];
            const int32_t p_i = plan_positions[static_cast<size_t>(i)];
            if (s_i < 0 || static_cast<size_t>(s_i) >= n_seq_cap || p_i < 0) { continue; }
            const int32_t p_min = (swa_window > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_window) + 1) : 0;
            auto & slots = pkv_slot_cache_[static_cast<size_t>(s_i)];
            if (!pkv_slot_cached_[static_cast<size_t>(s_i)]) {
                pkv_.seq_block_slots(s_i, slots);
                pkv_slot_cached_[static_cast<size_t>(s_i)] = 1u;
            }
            const size_t min_lb = static_cast<size_t>(p_min) / bs;
            const size_t max_lb = static_cast<size_t>(p_i) / bs;
            int32_t run_start = -1, run_end = -1;
            for (size_t lb = min_lb; lb <= max_lb && lb < slots.size(); ++lb) {
                const uint32_t slot = slots[lb];
                if (slot == std::numeric_limits<uint32_t>::max()) { continue; }
                const int32_t b_start = static_cast<int32_t>(lb * bs);
                const int32_t off_lo  = std::max<int32_t>(0, p_min - b_start);
                const int32_t off_hi  = std::min<int32_t>(static_cast<int32_t>(bs), p_i - b_start + 1);
                const int32_t base    = static_cast<int32_t>(slot * bs) + off_lo;
                const int32_t end     = std::min<int32_t>(static_cast<int32_t>(slot * bs) + off_hi, n_kv);
                if (base >= end) { continue; }
                if (run_start < 0) { run_start = base; run_end = end; }
                else if (base == run_end) { run_end = end; }
                else {
                    std::memset(row + run_start, 0, static_cast<size_t>(run_end - run_start) * sizeof(ElemT));
                    run_start = base; run_end = end;
                }
            }
            if (run_start >= 0 && run_start < run_end) {
                std::memset(row + run_start, 0, static_cast<size_t>(run_end - run_start) * sizeof(ElemT));
            }
        }
    };
    auto fill_contig_mask_rows = [&](auto * mptr, auto zero_val, auto ninf_val, int64_t swa_window) {
        using ElemT = std::remove_pointer_t<decltype(mptr)>;
        for (int32_t i = 0; i < n_tokens; ++i) {
            ElemT * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(n_kv);
            const int32_t p_i = plan_positions[static_cast<size_t>(i)];
            const int32_t p_min = (swa_window > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_window) + 1) : 0;
            if (single_seq_fast) {
                const int32_t lo = std::min<int32_t>(std::max<int32_t>(0, p_min), n_kv);
                const int32_t hi = std::min<int32_t>(std::max<int32_t>(lo, p_i + 1), n_kv);
                if (lo > 0) { std::fill_n(row, static_cast<size_t>(lo), ninf_val); }
                if (hi > lo) { std::memset(row + lo, 0, static_cast<size_t>(hi - lo) * sizeof(ElemT)); }
                if (hi < n_kv) { std::fill_n(row + hi, static_cast<size_t>(n_kv - hi), ninf_val); }
            } else {
                const int32_t s_i = plan_seq_ids[static_cast<size_t>(i)];
                for (int32_t c = 0; c < n_kv; ++c) {
                    const int32_t cs = kv_.cell_seq_id(c);
                    const int32_t cp = kv_.cell_pos(c);
                    row[c] = (cs == s_i && cp >= p_min && cp <= p_i) ? zero_val : ninf_val;
                }
            }
        }
    };
    auto upload_mask = [&](ggml_tensor * target, PinnedHostBuf & buf, int64_t swa_window, bool allow_delta) {
        if (!target) { return; }
        if (use_flash_attn_) {
            const uint16_t h_zero = f32_to_f16_mask(0.0f);
            const uint16_t h_ninf = f32_to_f16_mask(-INFINITY);
            buf.ensure_bytes(mask_elems * sizeof(uint16_t));
            uint16_t * mptr = buf.as<uint16_t>();
            if (allow_delta && single_seq_fast && reusing_cached && n_tokens == 1 &&
                cached_mask_nkv_ == n_kv && plan_positions[0] == cached_mask_pos_ + 1 &&
                plan_positions[0] >= 0 && plan_positions[0] < n_kv) {
                mptr[plan_positions[0]] = h_zero;
                cached_mask_pos_ = plan_positions[0];
            } else {
                if (cfg_.paged_kv) { fill_paged_mask_rows(mptr, h_ninf, swa_window); }
                else { fill_contig_mask_rows(mptr, h_zero, h_ninf, swa_window); }
                if (allow_delta) {
                    if (single_seq_fast && can_cache_decode && n_tokens == 1) {
                        cached_mask_pos_ = plan_positions[0]; cached_mask_nkv_ = n_kv;
                    } else { cached_mask_pos_ = -2; cached_mask_nkv_ = 0; }
                }
            }
            set_input_pinned(target, mptr, 0, mask_elems * sizeof(uint16_t));
        } else {
            buf.ensure_bytes(mask_elems * sizeof(float));
            float * mptr = buf.as<float>();
            if (cfg_.paged_kv) { fill_paged_mask_rows(mptr, -INFINITY, swa_window); }
            else { fill_contig_mask_rows(mptr, 0.0f, -INFINITY, swa_window); }
            if (allow_delta) { cached_mask_pos_ = -2; cached_mask_nkv_ = 0; }
            set_input_pinned(target, mptr, 0, mask_elems * sizeof(float));
        }
    };
    upload_mask(gh.inp_mask,     pinned_mask_,     0,                   true);
    upload_mask(gh.inp_mask_swa, pinned_mask_swa_, arch.sliding_window, false);

    if (qsa_active_ && qsa_plan_ptr && gh.qsa.pool_cells) {
        auto copy_qsa = [&](ggml_tensor * dst, PinnedHostBuf & buf, const void * src, size_t nb) {
            if (!dst || !dst->buffer || nb == 0) { return; }
            buf.ensure_bytes(nb);
            std::memcpy(buf.data(), src, nb);
            set_input_pinned(dst, buf.data(), 0, nb);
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
            release_pins_only();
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

    if (routing_trace_enabled_ && !gh.topk_nodes.empty()) {
        const auto t_rc0 = time_phases ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint8_t phase = (n_tokens == 1) ? kRoutingPhaseDecode : kRoutingPhasePrefill;
        const uint16_t nb = static_cast<uint16_t>(std::min<int32_t>(n_tokens, 65535));
        const auto & layers = model_->layers();
        for (const auto & ref : gh.topk_nodes) {
            const ggml_tensor * t = ref.node;
            if (!t || t->type != GGML_TYPE_I32) { continue; }
            const int64_t k_dim = std::min<int64_t>(t->ne[0], 32);
            const int64_t n_tok = std::max<int64_t>(1, t->ne[1]);
            const size_t n_elem = static_cast<size_t>(ggml_nelements(t));
            if (n_elem == 0) { continue; }
            const int32_t * src_ids = nullptr;
            if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
                topk_scratch_.resize(n_elem);
                ggml_backend_tensor_get(t, topk_scratch_.data(), 0, n_elem * sizeof(int32_t));
                src_ids = topk_scratch_.data();
            } else if (t->data) {
                src_ids = static_cast<const int32_t *>(t->data);
            } else {
                continue;
            }
            const size_t tok_idx = (phase == kRoutingPhasePrefill) ? static_cast<size_t>(n_tok - 1) : 0u;
            uint8_t bkind = 0u;
            if (ref.layer < layers.size()) {
                const auto & lw = layers[ref.layer];
                const ggml_tensor * ew = lw.ffn_down_exps ? lw.ffn_down_exps : lw.ffn_gate_exps;
                if (ew && ew->buffer && !ggml_backend_buffer_is_host(ew->buffer)) { bkind = 1u; }
            }
            RoutingRingEntry rec{};
            rec.step           = routing_step_;
            rec.layer          = ref.layer;
            rec.k              = static_cast<uint8_t>(k_dim);
            rec.phase          = phase;
            rec.n_tokens_batch = nb;
            rec.backend_kind   = bkind;
            for (int64_t j = 0; j < k_dim; ++j) {
                rec.ids[j] = src_ids[tok_idx * static_cast<size_t>(t->ne[0]) + static_cast<size_t>(j)];
            }
            routing_ring_.push(rec);
        }
        routing_step_++;
        if (time_phases) {
            stats_.phase_routing_capture_us += elapsed_us(t_rc0, std::chrono::steady_clock::now());
        }
    }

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

    if (cfg_.paged_kv) {
        pkv_.commit_batch_write(pplan);
        pkv_.release_exec_pins(pplan);
    } else {
        kv_.commit_batch_write(plan);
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

} // namespace zwaan::native
