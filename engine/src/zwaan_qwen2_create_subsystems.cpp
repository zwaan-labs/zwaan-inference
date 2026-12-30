// Zwaan Native Qwen2 / Hybrid Runner — Subsystem Init (PLE, MoE Streamer, ExpertCache/Split) & Memory Estimate.
// Split out of zwaan_qwen2_create.cpp to stay strictly below the 1000-line ceiling without behavior change.

#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace zwaan::native {

ExecResult Qwen2Runner::init_ple_storage_subsystem(
        const NativeWeightModel & model,
        size_t                    ubatch_sz) {
    const auto & arch = model.arch();
    const auto & ms = model.stats();
    if (model.per_layer_tok_embd() == nullptr) {
        return {ExecStatus::Ok, {}};
    }
    const bool ple_unbound = (model.per_layer_tok_embd()->data == nullptr);
    const PleStorageOverride ple_ov = parse_ple_storage_override_env();
    if (ple_unbound || ple_ov == PleStorageOverride::ForceStorage) {
        const TensorDesc * ple_td = model.gguf().find_tensor("per_layer_token_embd.weight");
        if (!ple_td) {
            return {ExecStatus::InternalError, "missing per_layer_token_embd.weight descriptor for storage-backed PLE"};
        }
        const uint64_t total_cpu_mat = ms.cpu_zero_copy_bytes + ms.cpu_copied_bytes;
        const uint64_t bound_ple = ple_unbound ? 0u : ple_td->nbytes;
        const uint64_t sub_ple = (total_cpu_mat >= bound_ple) ? (total_cpu_mat - bound_ple) : 0u;
        const uint64_t non_ple_host = (sub_ple >= cpu_exp_bytes_) ? (sub_ple - cpu_exp_bytes_) : 0u;
        const ZwaanHostMemorySnapshot hsnap = zwaan_probe_host_memory();
        uint64_t explicit_cache = parse_ple_cache_mib_env();
        if (explicit_cache == 0) {
            const PleResidencyDecision auto_dec = select_ple_residency_policy(
                hsnap, ple_td->nbytes, non_ple_host, cpu_exp_bytes_, 0);
            if (auto_dec.policy == PleResidencyPolicy::RamResident) {
                explicit_cache = std::min<uint64_t>(
                    ple_td->nbytes,
                    std::clamp<uint64_t>(auto_dec.spare_ram_bytes / 16u, 64ULL << 20, 512ULL << 20));
            }
        }
        PleTableConfig pcfg{};
        pcfg.cache_budget_bytes    = explicit_cache;
        pcfg.non_ple_host_bytes    = non_ple_host;
        pcfg.moe_expert_host_bytes = cpu_exp_bytes_;
        if (const char * env_od = std::getenv("ZWAAN_PLE_O_DIRECT"); env_od && std::strcmp(env_od, "1") == 0) {
            pcfg.use_o_direct = true;
        }
        std::string ple_err;
        if (!ple_table_.open(model.gguf(), *ple_td, hsnap, pcfg, &ple_err)) {
            return {ExecStatus::InternalError, "PLE storage open failed: " + ple_err};
        }
        ple_storage_active_ = true;
        stats_.ple_storage_backed = true;
        stats_.ple_policy_reason  = ple_table_.decision().reason;
        stats_.ple_io_backend     = ple_io_backend_name(ple_table_.io_backend());
        const uint64_t rows_per_tok = arch.ple_ngram.enabled ? static_cast<uint64_t>(arch.ple_ngram.n_heads) : 1u;
        const uint64_t row_f32_elems = static_cast<uint64_t>(model.per_layer_tok_embd()->ne[0]);
        const uint64_t raw_ple_bytes = static_cast<uint64_t>(ubatch_sz * rows_per_tok * row_f32_elems * sizeof(float));
        ZwaanSequenceResourceContext bctx{};
        bctx.next_workload_peak_host_bytes = raw_ple_bytes;
        bctx.optional_cache_host_bytes     = explicit_cache;
        (void) model.residency().evaluate_boundary(
            ZwaanBoundaryEventKind::PreLargeAlloc, hsnap, zwaan_sequence_monotonic_ms(), bctx);
        pinned_ple_raw_.ensure_bytes(static_cast<size_t>(raw_ple_bytes));
    } else if (model.per_layer_tok_embd()->data == nullptr) {
        return {ExecStatus::InternalError, "unbound per_layer_token_embd.weight without active PLE storage"};
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::init_moe_streamer_subsystem(
        const NativeWeightModel &  model,
        ggml_backend_dev_t         gpu_dev,
        const Qwen2ContextConfig & cfg) {
    const auto & arch = model.arch();
    if (arch.moe.enabled && gpu_backend_ && !is_z10f_hybrid_ &&
        (cfg.moe_policy == MoEPlacementPolicy::GpuStreamLayerMajor || cfg.moe_policy == MoEPlacementPolicy::Mixed)) {
        auto strm = std::make_unique<NativeMoEStreamer>();
        std::string serr;
        if (strm->init(model, gpu_dev, gpu_backend_, cfg.vram_reserve_bytes, &serr) != MoEStreamStatus::Ok) {
            return {ExecStatus::InternalError, serr};
        }
        std::vector<MoEStreamLayerPlan> plans(static_cast<size_t>(arch.n_layers));
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            auto & lp = plans[static_cast<size_t>(il)];
            lp.layer_idx = static_cast<int32_t>(il);
            if (strm->is_layer_pinned_on_gpu(static_cast<int32_t>(il))) {
                lp.residence = MoEStreamTier::VramPinned;
            } else if (cfg.moe_host_pin_budget_bytes > 0) {
                lp.residence = MoEStreamTier::HostPinned;
            } else {
                lp.residence = MoEStreamTier::HostMmap;
            }
        }
        MoEStreamConfig scfg{};
        scfg.vram_stage_budget_bytes = cfg.moe_vram_stage_budget_bytes;
        scfg.host_pin_budget_bytes   = cfg.moe_host_pin_budget_bytes;
        scfg.ring_slots              = cfg.moe_ring_slots;
        scfg.async_prefetch          = cfg.moe_async_prefetch;
        scfg.enforce_swap_guard      = cfg.moe_enforce_swap_guard;
        const MoEStreamStatus pst = strm->plan_layers(plans, scfg, &serr);
        if (pst != MoEStreamStatus::Ok) {
            return {pst == MoEStreamStatus::OutOfBudget || pst == MoEStreamStatus::SwapPressure
                        ? ExecStatus::OutOfMemory : ExecStatus::InternalError,
                    serr};
        }
        moe_streamer_ = std::move(strm);
    } else if (arch.moe.enabled && gpu_backend_ && cfg.moe_policy == MoEPlacementPolicy::CpuExperts) {
        auto strm = std::make_unique<NativeMoEStreamer>();
        std::string serr;
        if (strm->init(model, gpu_dev, gpu_backend_, cfg.vram_reserve_bytes, &serr) == MoEStreamStatus::Ok) {
            moe_streamer_ = std::move(strm);
        }
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::init_expert_cache_and_split_subsystem(
        const NativeWeightModel &    model,
        ggml_backend_dev_t           gpu_dev,
        const Qwen2ContextConfig &   cfg,
        const PagedKvConfig *        saved_pcfg,
        int32_t &                    max_kv_rows,
        int32_t &                    max_swa_kv_rows,
        const std::vector<int32_t> & measure_out,
        const qsa::QsaKpoolPlan *    measure_qsa_ptr) {
    const auto & arch = model.arch();
    // Z6.2: optional global expert residency cache + split-tier decode executor.
    if (cfg.expert_cache.mode != ExpertCacheMode::Off && arch.moe.enabled &&
        (gpu_backend_ || glm_elastic_active()) && !is_z10f_hybrid_) {
        ExpertCacheConfig ecfg = cfg.expert_cache;
        if (ecfg.vram_reserve_bytes == 0) { ecfg.vram_reserve_bytes = cfg.vram_reserve_bytes; }
        uint64_t extra_ws = 0;
        if (gpu_backend_) {
            size_t ec_free_vram = 0, ec_total_vram = 0;
            ggml_backend_dev_memory(gpu_dev, &ec_free_vram, &ec_total_vram);
            const uint64_t split_est_ws = is_hybrid_
                ? MoESplitHybridExecutor::estimate_vram_bytes(model, max_kv_rows, use_flash_attn_)
                : MoESplitDecodeExecutor::estimate_vram_bytes(model, max_kv_rows, max_swa_kv_rows, use_flash_attn_);
            extra_ws = split_est_ws + compute_expert_cache_runtime_margin(static_cast<uint64_t>(ec_total_vram));
        }
        if (gpu_backend_ && cfg_.op_offload_mode == OpOffloadMode::Auto && !cur_op_offload_ && cpu_exp_bytes_ > 0 && !qsa_active_) {
            const uint64_t ws_oo0 = stats_.compute_workspace_gpu;
            if (recreate_sched(true)) {
                GraphHandles m1{};
                if (build_graph(cfg_.n_ubatch, max_kv_rows, measure_out, host_embd_cap_, gpu_argmax_cap_, m1, 1, measure_qsa_ptr)) {
                    if (last_trace_layers_) { tag_parity_trace_nodes(m1); }
                    pin_graph_inputs_to_gpu(m1);
                    if (ggml_backend_sched_reserve(sched_, m1.gf)) {
                        const uint64_t ws_oo1 = ggml_backend_sched_get_buffer_size(sched_, gpu_backend_);
                        if (ws_oo1 > ws_oo0) {
                            measured_oo1_ws_delta_ = ws_oo1 - ws_oo0;
                            extra_ws += measured_oo1_ws_delta_;
                        }
                    }
                    ggml_free(m1.gctx);
                }
                if (!recreate_sched(false)) {
                    return {ExecStatus::OutOfMemory, "failed restoring oo=0 sched after measuring oo=1 delta"};
                }
                GraphHandles m0{};
                if (!build_graph(cfg_.n_ubatch, max_kv_rows, measure_out, host_embd_cap_, gpu_argmax_cap_, m0, 1, measure_qsa_ptr)) {
                    return {ExecStatus::InternalError, "failed building measure graph while restoring oo=0 sched"};
                }
                if (last_trace_layers_) { tag_parity_trace_nodes(m0); }
                pin_graph_inputs_to_gpu(m0);
                const bool m0_ok = ggml_backend_sched_reserve(sched_, m0.gf);
                ggml_free(m0.gctx);
                if (!m0_ok) {
                    return {ExecStatus::OutOfMemory, "failed reserving restored oo=0 sched after measuring oo=1 delta"};
                }
                if (gpu_backend_) {
                    stats_.compute_workspace_gpu = ggml_backend_sched_get_buffer_size(sched_, gpu_backend_);
                }
                stats_.compute_workspace_cpu = ggml_backend_sched_get_buffer_size(sched_, cpu_backend_);
            }
        }
        ecfg.extra_ws_reserved_bytes = std::max(ecfg.extra_ws_reserved_bytes, extra_ws);
        std::string ec_err;
        if (!init_expert_cache_with_glm(model, gpu_dev, ecfg, saved_pcfg, &ec_err)) {
            return {ExecStatus::InvalidArgument, ec_err.empty() ? "expert cache init failed" : ec_err};
        }
        if (!glm_elastic_active() && cfg.paged_kv && has_kv_) {
            max_kv_rows = kv_tier_row_capacity();
            max_swa_kv_rows = kv_swa_row_capacity();
            const auto pst = pkv_.stats();
            stats_.kv_cache_bytes = pst.gpu_bytes_total + pst.host_bytes_total;
        }
        if (expert_cache_ && expert_cache_->active() && gpu_backend_) {
            auto decline_split_glm = [&](const char * reason, const std::string & detail) {
                glm_admission_reason_ = reason;
                if (glm_coord_) {
                    glm_coord_->set_reclaim_bytes_callback(nullptr);
                    glm_coord_->set_reclaim_callback(nullptr);
                    glm_coord_->set_admission_reason(reason);
                }
                expert_cache_->release_arena_with_reason(reason, detail);
            };
            const char * env_hs = std::getenv("ZWAAN_HYBRID_SPLIT");
            const bool allow_hs = !(env_hs && std::strcmp(env_hs, "0") == 0);
            if (is_hybrid_ && allow_hs) {
                auto hse = std::make_unique<MoESplitHybridExecutor>();
                hse->set_time_phases(phase_timers_enabled_);
                std::string se_err;
                if (hse->init(model, expert_cache_.get(), ple_storage_active_ ? &ple_table_ : nullptr,
                              gpu_dev, gpu_backend_, cpu_backend_,
                              use_flash_attn_, ecfg.overlap_cpu_gpu,
                              max_kv_rows, qsa_active_, qsa_use_li_op_, qsa_use_topk_mask_op_,
                              &se_err)) {
                    hybrid_split_exec_ = std::move(hse);
                    stats_.hybrid_split_active = true;
                    enforce_expert_cache_vram_reserve();
                } else {
                    std::fprintf(stderr, "[zwaan-native] hybrid split init declined: %s\n", se_err.c_str());
                    decline_split_glm("hybrid_split_declined", se_err);
                }
            } else if (!is_hybrid_) {
                auto se = std::make_unique<MoESplitDecodeExecutor>();
                se->set_time_phases(phase_timers_enabled_);
                std::string se_err;
                if (se->init(model, *expert_cache_, gpu_dev, gpu_backend_, cpu_backend_,
                             use_flash_attn_, ecfg.overlap_cpu_gpu, &se_err,
                             max_kv_rows, max_swa_kv_rows)) {
                    split_exec_ = std::move(se);
                    enforce_expert_cache_vram_reserve();
                } else {
                    decline_split_glm("split_exec_declined", se_err);
                }
            } else {
                decline_split_glm("hybrid_split_disabled_by_env", "ZWAAN_HYBRID_SPLIT=0");
            }
        }
        if (expert_cache_) {
            log_expert_cache_summary(expert_cache_->stats());
            emit_expert_cache_runtime_json_if_env(expert_cache_->stats(), hybrid_split_exec_ != nullptr);
        } else {
            ExpertCacheStats off_st{};
            off_st.mode = cfg.expert_cache.mode;
            off_st.status_reason = glm_admission_reason_.empty() ? "disabled" : glm_admission_reason_.c_str();
            emit_expert_cache_runtime_json_if_env(off_st, false);
        }
    } else {
        ExpertCacheStats off_st{};
        off_st.mode = cfg.expert_cache.mode;
        off_st.status_reason = !gpu_backend_ ? "no_gpu_backend" : (!arch.moe.enabled ? "dense_model" : (is_z10f_hybrid_ ? "z10f_hybrid" : "disabled"));
        emit_expert_cache_runtime_json_if_env(off_st, false);
    }
    return {ExecStatus::Ok, {}};
}

NativeMemoryEstimate Qwen2Runner::memory_estimate() const {
    if (!model_) { return {}; }
    auto est = estimate_native_memory(
        *model_, cfg_.n_ctx, cfg_.n_seq_max, cfg_.kv_type_k, cfg_.kv_type_v,
        cfg_.moe_vram_stage_budget_bytes, cfg_.moe_host_pin_budget_bytes,
        cfg_.recurrent_max_checkpoint_bytes, cfg_.enable_recurrent_tx_backups,
        cfg_.vram_reserve_bytes, kv_tier_row_capacity());
    est.compute_workspace_gpu = stats_.compute_workspace_gpu;
    est.compute_workspace_cpu = stats_.compute_workspace_cpu;
    est.kv_cache_bytes = stats_.kv_cache_bytes > 0 ? stats_.kv_cache_bytes : est.kv_cache_bytes;
    return est;
}

} // namespace zwaan::native
