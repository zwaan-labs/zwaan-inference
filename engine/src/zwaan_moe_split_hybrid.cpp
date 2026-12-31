// Zwaan Modular Hybrid MoE Split-Tier Decode Executor — Token Execution (Z6.5).
// Split out of zwaan_moe_split_hybrid_init.cpp to stay strictly below the 1000-line ceiling.

#include "zwaan_arch_ops.h"
#include "zwaan_backend.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_moe_split_hybrid.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace zwaan::native {

namespace {

inline uint64_t now_us_hyb() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

} // namespace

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
    const bool tp = time_phases_;
    auto ema_upd = [](double & ema, double sample) { ema = (ema <= 0.0) ? sample : (0.85 * ema + 0.15 * sample); };
    bool ple_prefetched = false;
    if (plan_.has_ple_ngram && ple_table_ && ple_table_->is_open() && plan_.ple_layer_idx > 0) {
        const uint64_t tp0 = now_us_hyb();
        if (!compute_token_ple_rows(inp.token_id, inp.prev_tokens, ple_rows_scratch_, &res.error) ||
            !ple_table_->prefetch_async_i32(ple_rows_scratch_.data(), ple_rows_scratch_.size(), &res.error)) {
            res.fallback_monolithic = true;
            return res;
        }
        timers_.ple_prefetch_us += (now_us_hyb() - tp0);
        ple_prefetched = true;
    }

    auto drain_ple = [&](std::string * err_out) -> bool {
        if (!ple_prefetched) { return true; }
        ple_prefetched = false;
        const uint64_t tw0 = now_us_hyb();
        const bool ok = ple_table_->wait_and_gather(ple_raw_host_.data(), ple_raw_host_.size(), err_out);
        timers_.ple_wait_stall_us += (now_us_hyb() - tw0);
        return ok;
    };

    if (!cache_ || !cache_->active() || !gpu_backend_ || !cpu_backend_ || !inp.embd_host_f32 ||
        !inp.recr_store || (!inp.kv_contig && !inp.kv_paged) ||
        inp.n_kv <= 0 || inp.n_kv > max_mask_nkv_) {
        (void)drain_ple(nullptr);
        res.fallback_monolithic = true;
        res.error = "hybrid split executor missing live runner bindings";
        return res;
    }
    if (qsa_active_ && (!inp.qsa_plan ||
        static_cast<int32_t>(inp.qsa_plan->n_pool) > qsa_max_n_pool_ ||
        static_cast<int32_t>(inp.qsa_plan->n_new) > qsa_max_n_new_)) {
        (void)drain_ple(nullptr);
        res.fallback_monolithic = true;
        res.error = "QSA plan missing or exceeds hybrid split staging capacity";
        return res;
    }

    ExpertCache::ScopedDecodeOwner ec_owner = cache_->acquire_decode_owner();
    if (!ec_owner) {
        (void)drain_ple(nullptr);
        res.error = "concurrent decode-thread violation in ExpertCache";
        return res;
    }

    uint64_t step_syncs = 0;
    const int do_cap = prepare_tok_capture(inp.hidden_capture, &res.error);
    if (do_cap < 0) { (void)drain_ple(nullptr); res.fallback_monolithic = true; return res; }
    const uint64_t cur_gen = cache_->arena_generation();
    const uint64_t cur_glm = cache_->glm_coordinator() ? cache_->glm_coordinator()->graph_bucket_epoch() : 0u;
    const uint64_t cur_kv_fp = inp.kv_paged ? inp.kv_paged->graph_layout_fingerprint(inp.kv_paged->default_exec_tier())
                                            : (inp.kv_contig ? inp.kv_contig->graph_layout_fingerprint() : 0u);
    bool rebuilt_step = false;
    if (built_arena_gen_ != cur_gen || built_glm_epoch_ != cur_glm) {
        if (has_failed_arena_gen_ && failed_arena_gen_ == cur_gen && failed_glm_epoch_ == cur_glm) {
            (void)drain_ple(nullptr);
            res.fallback_monolithic = true;
            res.error = "hybrid split subgraph rebuild previously failed for current arena generation";
            return res;
        }
        ggml_backend_synchronize(gpu_backend_);
        step_syncs++;
        if (!build_static_subgraphs()) {
            (void)drain_ple(nullptr);
            has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; failed_glm_epoch_ = cur_glm;
            release_buffers();
            res.sync_calls = step_syncs; res.fallback_monolithic = true;
            res.error = "failed rebuilding hybrid split static subgraphs";
            return res;
        }
        rebuilt_step = true; has_failed_arena_gen_ = false; failed_arena_gen_ = 0; failed_glm_epoch_ = 0;
    }

    const int32_t q_np = (qsa_active_ && inp.qsa_plan) ? static_cast<int32_t>(inp.qsa_plan->n_pool) : 0;
    const int32_t q_nn = (qsa_active_ && inp.qsa_plan) ? static_cast<int32_t>(inp.qsa_plan->n_new) : 0;
    const void * kv_tag = inp.kv_paged ? static_cast<const void *>(inp.kv_paged) : static_cast<const void *>(inp.kv_contig);
    const void * recr_tag = static_cast<const void *>(inp.recr_store);
    if (built_n_kv_ != inp.n_kv || built_qsa_n_pool_ != q_np || built_qsa_n_new_ != q_nn ||
        built_kv_tag_ != kv_tag || built_recr_tag_ != recr_tag || built_kv_fingerprint_ != cur_kv_fp) {
        if (!rebuild_nkv_graphs(inp.n_kv, inp.qsa_plan, inp.kv_contig, inp.kv_paged, inp.recr_store)) {
            (void)drain_ple(nullptr);
            res.sync_calls = step_syncs;
            res.fallback_monolithic = true;
            res.error = "failed rebuilding hybrid split n_kv/QSA graphs";
            return res;
        }
        rebuilt_step = true; built_kv_fingerprint_ = cur_kv_fp;
        step_syncs++;
    }

    bool gpu_submitted = false;
    bool state_mutated = false;
    int32_t pending_hit_slots = 0;
    int32_t global_hit_slots[32]{};
    auto fail_step = [&](bool aborted, const std::string & msg) -> HybridSplitStepResult {
        (void)drain_ple(nullptr);
        if (gpu_submitted && gpu_backend_) {
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
        }
        last_mask_shadow_.clear();
        if (pending_hit_slots > 0) {
            cache_->release_acquired_slots(global_hit_slots, pending_hit_slots, nullptr, inp.step_id, false);
            pending_hit_slots = 0;
        }
        timers_.sync_calls += step_syncs;
        split_timers_.sync_calls += step_syncs;
        res.ok = false;
        res.aborted = aborted;
        res.state_mutated = state_mutated;
        res.fallback_monolithic = !state_mutated && !aborted;
        res.sync_calls = step_syncs;
        res.error = msg;
        return res;
    };

    if (io_mask_ && inp.mask_global && inp.mask_global_bytes > ggml_nbytes(io_mask_)) {
        return fail_step(false, "mask bytes exceed hybrid split io_mask capacity");
    }
    if (plan_.has_ple_ngram && !ple_prefetched) {
        if (!compute_token_ple_rows(inp.token_id, inp.prev_tokens, ple_rows_scratch_, &res.error)) {
            return fail_step(false, res.error);
        }
        const bool gathered = (ple_table_ && ple_table_->is_open())
            ? ple_table_->gather_batch_i32(ple_rows_scratch_.data(), ple_rows_scratch_.size(),
                                           ple_raw_host_.data(), ple_raw_host_.size(), false, &res.error)
            : gather_ram_resident_ple_rows(&res.error);
        if (!gathered) {
            return fail_step(false, res.error);
        }
    }

    // Upload initial HyperConn state [n_embd, hc, 1] + position/KV/recurrent/QSA inputs.
    const uint64_t temb0 = tp ? now_us_hyb() : 0;
    const size_t embd_b = static_cast<size_t>(n_embd_) * sizeof(float);
    for (int64_t c = 0; c < hc_; ++c) {
        std::memcpy(h_hc_init_ + static_cast<size_t>(c) * n_embd_, inp.embd_host_f32, embd_b);
    }
    if (inp.hidden_capture) {
        for (auto & sp : *inp.hidden_capture) {
            if (sp.dst && sp.layer == -4) {
                sp.n_embd = n_embd_; sp.n_tokens = 1;
                sp.dst->assign(inp.embd_host_f32, inp.embd_host_f32 + static_cast<size_t>(n_embd_));
            }
        }
    }
    if (model_->arch().rope_mode == RopeMode::Imrope) {
        h_pos_[0] = inp.pos_val; h_pos_[1] = inp.pos_val; h_pos_[2] = inp.pos_val; h_pos_[3] = 0;
    } else {
        h_pos_[0] = inp.pos_val;
    }
    *h_kv_idx_ = inp.kv_slot;
    *h_rs_read_ = inp.rs_read_slot;
    *h_rs_write_ = inp.rs_write_slot;
    gpu_submitted = true;
    ggml_backend_tensor_set_async(gpu_backend_, io_hc_state_, h_hc_init_, 0, embd_b * static_cast<size_t>(hc_));
    ggml_backend_tensor_set_async(gpu_backend_, io_pos_, h_pos_, 0, ggml_nbytes(io_pos_));
    ggml_backend_tensor_set_async(gpu_backend_, io_kv_idx_, h_kv_idx_, 0, sizeof(int64_t));
    ggml_backend_tensor_set_async(gpu_backend_, io_rs_read_, h_rs_read_, 0, sizeof(int32_t));
    ggml_backend_tensor_set_async(gpu_backend_, io_rs_write_, h_rs_write_, 0, sizeof(int64_t));
    if (io_mask_ && inp.mask_global && inp.mask_global_bytes > 0) {
        const auto * src = static_cast<const uint8_t *>(inp.mask_global);
        const size_t nbytes = inp.mask_global_bytes;
        if (rebuilt_step || last_mask_shadow_.size() != nbytes) {
            ggml_backend_tensor_set_async(gpu_backend_, io_mask_, src, 0, nbytes);
            last_mask_shadow_.assign(src, src + nbytes);
        } else if (std::memcmp(last_mask_shadow_.data(), src, nbytes) != 0) {
            size_t first = 0;
            while (first < nbytes && last_mask_shadow_[first] == src[first]) { ++first; }
            size_t last = nbytes;
            while (last > first && last_mask_shadow_[last - 1] == src[last - 1]) { --last; }
            ggml_backend_tensor_set_async(gpu_backend_, io_mask_, src + first, first, last - first);
            std::memcpy(last_mask_shadow_.data() + first, src + first, last - first);
        }
    }
    if (qsa_active_ && inp.qsa_plan && io_qsa_pool_cells_) {
        const auto & qp = *inp.qsa_plan;
        if (!qp.pool_cells.empty()) { ggml_backend_tensor_set_async(gpu_backend_, io_qsa_pool_cells_, qp.pool_cells.data(), 0, qp.pool_cells.size() * sizeof(int32_t)); }
        if (!qp.pool_idxs.empty())  { ggml_backend_tensor_set_async(gpu_backend_, io_qsa_pool_idxs_,  qp.pool_idxs.data(),  0, qp.pool_idxs.size() * sizeof(int32_t)); }
        if (io_qsa_pool_mask_->type == GGML_TYPE_F16 && !qp.pool_mask_f16.empty()) {
            ggml_backend_tensor_set_async(gpu_backend_, io_qsa_pool_mask_, qp.pool_mask_f16.data(), 0, qp.pool_mask_f16.size() * sizeof(uint16_t));
        } else if (!qp.pool_mask_f32.empty()) {
            ggml_backend_tensor_set_async(gpu_backend_, io_qsa_pool_mask_, qp.pool_mask_f32.data(), 0, qp.pool_mask_f32.size() * sizeof(float));
        }
        if (!qp.tail_idxs.empty())     { ggml_backend_tensor_set_async(gpu_backend_, io_qsa_tail_idxs_, qp.tail_idxs.data(), 0, qp.tail_idxs.size() * sizeof(int32_t)); }
        if (!qp.new_pool_idxs.empty()) { ggml_backend_tensor_set_async(gpu_backend_, io_qsa_new_idxs_, qp.new_pool_idxs.data(), 0, qp.new_pool_idxs.size() * sizeof(int32_t)); }
        if (!qp.new_pool_rep.empty())  { ggml_backend_tensor_set_async(gpu_backend_, io_qsa_new_rep_, qp.new_pool_rep.data(), 0, qp.new_pool_rep.size() * sizeof(int64_t)); }
        if (!qp.new_pool_pos.empty())  { ggml_backend_tensor_set_async(gpu_backend_, io_qsa_new_pos_, qp.new_pool_pos.data(), 0, qp.new_pool_pos.size() * sizeof(int32_t)); }
    }
    auto upload_ple_f32 = [&](std::string & err) -> bool {
        const ggml_tensor * pt = model_->per_layer_tok_embd();
        if (!pt) { err = "missing per_layer_tok_embd"; return false; }
        const int64_t n_elems = static_cast<int64_t>(ple_f32_host_.size());
        if (pt->type == GGML_TYPE_F32) {
            const size_t need_bytes = static_cast<size_t>(n_elems) * sizeof(float);
            if (ple_raw_host_.size() < need_bytes) {
                err = "PLE raw host buffer smaller than expected F32 payload";
                return false;
            }
            std::memcpy(ple_f32_host_.data(), ple_raw_host_.data(), need_bytes);
        } else {
            const ggml_type_traits * tr = ggml_get_type_traits(pt->type);
            if (!tr || !tr->to_float) {
                err = std::string("missing CPU dequantizer for PLE type ") + ggml_type_name(pt->type);
                return false;
            }
            tr->to_float(ple_raw_host_.data(), ple_f32_host_.data(), n_elems);
        }
        ggml_backend_tensor_set_async(gpu_backend_, io_ple_raw_, ple_f32_host_.data(), 0,
                                      ple_f32_host_.size() * sizeof(float));
        return true;
    };
    if (plan_.has_ple_ngram && plan_.ple_layer_idx == 0 && io_ple_raw_) {
        std::string perr;
        if (!drain_ple(&perr) || !upload_ple_f32(perr)) {
            return fail_step(false, perr.empty() ? "PLE gather/dequant failed for layer 0" : perr);
        }
    }

    if (tp) { split_timers_.embd_h2d_us += now_us_hyb() - temb0; }
    cache_->begin_decode_step(inp.step_id);
    int32_t miss_ids[32];
    float   miss_w[32];

    const uint64_t tr0 = tp ? now_us_hyb() : 0;
    if (!pre_moe_graphs_prebound_ &&
        (!ggml_gallocr_alloc_graph(pre_moe_galloc_, pre_0_.gf) ||
         ggml_gallocr_get_buffer_size(pre_moe_galloc_, 0) != pre_moe_buf_size_)) {
        return fail_step(false, "hybrid pre_0 gallocr invariant violated");
    }
    state_mutated = true;
    if (ggml_backend_graph_compute_async(gpu_backend_, pre_0_.gf) != GGML_STATUS_SUCCESS) {
        return fail_step(false, "hybrid pre_0 GPU compute failed");
    }
    const uint64_t td2h0 = tp ? now_us_hyb() : 0;
    ggml_backend_tensor_get_async(gpu_backend_, io_d2h_pkt_, h_d2h_pkt_, 0, d2h_pkt_bytes_);
    ggml_backend_synchronize(gpu_backend_);
    step_syncs++;
    if (tp) {
        const uint64_t sdt = now_us_hyb() - td2h0;
        ema_upd(pre_only_ema_us_, static_cast<double>(sdt));
        split_timers_.router_sync_us += td2h0 - tr0;
        split_timers_.act_d2h_us += sdt;
    }

    const int32_t n_layers = plan_.n_layers;
    const int32_t n_used = plan_.n_expert_used;
    for (int32_t il = 0; il < n_layers; ++il) {
        if (inp.cancel_flag && inp.cancel_flag->load(std::memory_order_acquire)) {
            return fail_step(true, "hybrid split decode cancelled");
        }
        const size_t li = static_cast<size_t>(il);
        const uint8_t lmode = (li < layer_mode_.size()) ? layer_mode_[li] : 1u;
        const int32_t gid = (li < layer_group_id_.size()) ? layer_group_id_[li] : -1;
        const bool has_sh = (li < layer_has_shared_ffn_.size() && layer_has_shared_ffn_[li] != 0);
        if (model_->arch().is_recurrent_at(il)) { timers_.gdn_layers_exec++; }
        else if (qsa_active_) { timers_.qsa_layers_exec++; }
        if (plan_.has_hyperconn) { timers_.hc_mix_ops += 2; }

        const uint64_t tpart0 = tp ? now_us_hyb() : 0;
        int32_t n_hit = 0, n_miss = 0;
        if (lmode == 1u && gid >= 0) {
            for (int32_t j = 0; j < n_used; ++j) {
                const int32_t eid = h_topk_[j];
                const float   w   = h_weights_[j];
                const int32_t slot = cache_->lookup_and_acquire(il, eid, true);
                if (slot >= 0) {
                    global_hit_slots[n_hit] = slot;
                    h_hit_slots_[n_hit] = static_cast<int32_t>(cache_->arena_slot_index(slot));
                    h_hit_weights_[n_hit] = w;
                    n_hit++;
                } else {
                    miss_ids[static_cast<size_t>(n_miss)] = eid;
                    miss_w[static_cast<size_t>(n_miss)] = w;
                    n_miss++;
                }
            }
            pending_hit_slots = n_hit;
        } else if (lmode == 2u) {
            n_hit = n_used;
        } else if (lmode == 3u) {
            for (int32_t j = 0; j < n_used; ++j) {
                miss_ids[static_cast<size_t>(j)] = h_topk_[j];
                miss_w[static_cast<size_t>(j)] = h_weights_[j];
            }
            n_miss = n_used;
        }

        if (tp) { split_timers_.partition_us += now_us_hyb() - tpart0; }
        const uint64_t tgl0 = tp ? now_us_hyb() : 0;
        ggml_cgraph * branch_gf = nullptr;
        if (lmode == 0u || lmode == 2u) {
            branch_gf = branch_[li][0].gf;
            if (lmode == 2u) { timers_.moe_hit_launches++; if (tp) { split_timers_.hit_launches++; } }
            if (tp && has_sh) { split_timers_.shared_ffn_launches++; }
        } else if (lmode == 1u && n_hit > 0) {
            const size_t hs = static_cast<size_t>(n_hit);
            ggml_backend_tensor_set_async(gpu_backend_, io_hit_pkt_[hs], h_hit_pkt_, 0, hit_pkt_bytes_[hs]);
            branch_gf = has_sh ? branch_[li][hs].gf : hit_experts_g_[static_cast<size_t>(gid)][hs].gf;
            timers_.moe_hit_launches++;
            if (tp) { split_timers_.hit_launches++; if (has_sh) { split_timers_.shared_ffn_launches++; } }
        } else if (has_sh) {
            branch_gf = branch_[li][0].gf;
            if (tp) { split_timers_.shared_ffn_launches++; }
        }
        if (branch_gf) {
            if ((!static_graphs_prebound_ &&
                 (!ggml_gallocr_alloc_graph(static_gpu_galloc_, branch_gf) ||
                  ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0) != static_gpu_buf_size_)) ||
                ggml_backend_graph_compute_async(gpu_backend_, branch_gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "hybrid GPU branch compute failed");
            }
        }
        const uint64_t tgl1 = tp ? now_us_hyb() : 0;
        if (tp) { split_timers_.gpu_branch_launch_us += tgl1 - tgl0; }
        if (!overlap_cpu_gpu_ && branch_gf) {
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            if (tp) { const uint64_t sdt = now_us_hyb() - tgl1; split_timers_.gpu_branch_serial_us += sdt; ema_upd(branch_no_cpu_ema_us_, static_cast<double>(sdt)); }
        }

        const uint64_t tcpu0 = tp ? now_us_hyb() : 0;
        if (n_miss > 0) {
            const size_t ms = static_cast<size_t>(n_miss);
            if (c_moe_in_->data != h_moe_in_) { std::memcpy(c_moe_in_->data, h_moe_in_, embd_b); }
            std::memcpy(c_miss_ids_[ms]->data, miss_ids, ms * sizeof(int32_t));
            std::memcpy(c_miss_weights_[ms]->data, miss_w, ms * sizeof(float));
            if ((!cpu_graphs_prebound_ && !ggml_gallocr_alloc_graph(cpu_galloc_, cpu_miss_[li][ms].gf)) ||
                ggml_backend_graph_compute(cpu_backend_, cpu_miss_[li][ms].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "hybrid CPU miss_experts compute failed");
            }
            if (h_miss_sum_ != c_miss_sum_->data) { std::memcpy(h_miss_sum_, c_miss_sum_->data, embd_b); }
            timers_.moe_miss_launches++;
            if (tp) { split_timers_.miss_launches++; }
        }
        const uint64_t tcpu_dt = tp ? (now_us_hyb() - tcpu0) : 0;
        if (tp) { split_timers_.cpu_miss_us += tcpu_dt; }

        if (pending_hit_slots > 0) {
            // In serial mode (!overlap_cpu_gpu_), GPU branch was already synchronized above (OPT-17).
            cache_->release_acquired_slots(global_hit_slots, pending_hit_slots, nullptr, inp.step_id, overlap_cpu_gpu_);
            pending_hit_slots = 0;
        }
        if (lmode == 1u || lmode == 3u) {
            cache_->observe_layer_decode(il, h_topk_, n_used, n_hit, inp.step_id);
        }
        if (do_cap > 0) { snapshot_tok_trace(lmode, n_used); }

        const uint64_t tj0 = tp ? now_us_hyb() : 0;
        if (n_miss > 0) {
            ggml_backend_tensor_set_async(gpu_backend_, io_miss_sum_, h_miss_sum_, 0, embd_b);
        }
        const size_t pmode = (lmode == 0u) ? 0u : ((n_hit == 0) ? 0u : ((n_miss == 0) ? 1u : 2u));
        if (il + 1 < n_layers) {
            // Wait & upload Layer-(il+1) PLE bytes RIGHT BEFORE post_pre_[il] launches (maximizes blk.0 overlap!).
            if (plan_.has_ple_ngram && (il + 1) == plan_.ple_layer_idx && io_ple_raw_) {
                std::string perr;
                if (!drain_ple(&perr) || !upload_ple_f32(perr)) {
                    return fail_step(false, perr.empty() ? "PLE wait_and_gather/dequant failed before layer 1" : perr);
                }
            }
            if ((!pre_moe_graphs_prebound_ &&
                 (!ggml_gallocr_alloc_graph(pre_moe_galloc_, post_pre_[li][pmode].gf) ||
                  ggml_gallocr_get_buffer_size(pre_moe_galloc_, 0) != pre_moe_buf_size_)) ||
                ggml_backend_graph_compute_async(gpu_backend_, post_pre_[li][pmode].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "hybrid post_pre GPU compute failed");
            }
            const uint64_t td0 = tp ? now_us_hyb() : 0;
            ggml_backend_tensor_get_async(gpu_backend_, io_d2h_pkt_, h_d2h_pkt_, 0, d2h_pkt_bytes_);
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            if (tp) {
                const uint64_t sdt = now_us_hyb() - td0;
                split_timers_.join_h2d_launch_us += td0 - tj0;
                split_timers_.act_d2h_us += sdt;
                if (n_miss == 0 && branch_gf && pre_only_ema_us_ > 0.0) {
                    ema_upd(branch_no_cpu_ema_us_, std::max(0.0, static_cast<double>(sdt) - pre_only_ema_us_));
                }
                if (overlap_cpu_gpu_ && n_miss > 0 && branch_gf) {
                    split_timers_.overlap_eff_den_us += static_cast<double>(tcpu_dt);
                    if (branch_no_cpu_ema_us_ > 0.0) { split_timers_.overlap_eff_num_us += std::min(static_cast<double>(tcpu_dt), branch_no_cpu_ema_us_); }
                }
            }
        } else {
            if ((!static_graphs_prebound_ &&
                 (!ggml_gallocr_alloc_graph(static_gpu_galloc_, post_lm_[pmode].gf) ||
                  ggml_gallocr_get_buffer_size(static_gpu_galloc_, 0) != static_gpu_buf_size_)) ||
                ggml_backend_graph_compute_async(gpu_backend_, post_lm_[pmode].gf) != GGML_STATUS_SUCCESS) {
                return fail_step(false, "hybrid post_lm GPU compute failed");
            }
            if (inp.logits_host_out) {
                ggml_backend_tensor_get_async(gpu_backend_, io_logits_, inp.logits_host_out, 0,
                                              static_cast<size_t>(n_vocab_) * sizeof(float));
            }
            if (inp.want_gpu_argmax) {
                ggml_backend_tensor_get_async(gpu_backend_, io_argmax_, h_argmax_, 0, sizeof(int32_t));
                ggml_backend_tensor_get_async(gpu_backend_, io_logits_sum_, h_logits_sum_, 0, sizeof(float));
            }
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            if (tp) {
                split_timers_.lm_head_sync_us += now_us_hyb() - tj0;
                if (overlap_cpu_gpu_ && n_miss > 0 && branch_gf) {
                    split_timers_.overlap_eff_den_us += static_cast<double>(tcpu_dt);
                    if (branch_no_cpu_ema_us_ > 0.0) { split_timers_.overlap_eff_num_us += std::min(static_cast<double>(tcpu_dt), branch_no_cpu_ema_us_); }
                }
            }
        }
        if (do_cap > 0) { capture_tok_layer_out(il, inp.hidden_capture, lmode, n_used); }
    }

    timers_.sync_calls += step_syncs;
    split_timers_.sync_calls += step_syncs;
    const uint64_t total_dt = now_us_hyb() - t0;
    timers_.total_decode_us += total_dt;
    timers_.eval_tokens++;
    if (!rebuilt_step) { timers_.step_reuses++; split_timers_.step_reuses++; }
    if (tp) { split_timers_.total_decode_us += total_dt; split_timers_.eval_tokens++; }
    res.sync_calls = step_syncs;
    res.ok = true;
    res.state_mutated = true;
    if (inp.want_gpu_argmax) { res.argmax_token = *h_argmax_; res.logits_sum = *h_logits_sum_; }
    return res;
}

} // namespace zwaan::native
