// Zwaan Native Expert Residency Cache (Z6.2 Phases A, B, D / Z10F Heterogeneous Groups).
//
// Zero llama.cpp dependencies (pure libggml backend + event APIs + C++17 stdlib).
// Stores cached routed experts in ONE contiguous device-side buffer holding 1..K
// shape/quant-grouped SoA arenas:
//   - fused:    [arena_gate_up, arena_down, (optional arena_down_scale)]
//   - separate: [arena_gate, arena_up, arena_down, (optional arena_down_scale)]
//
// Copies raw un-repacked GGUF expert slices (never CPU_REPACK scrambled buffers).
// Background single promoter thread handles Evicting -> Promoting -> Ready
// asynchronously over a dedicated GGML transfer stream using explicit device events.

#include "zwaan_backend.h"
#include "zwaan_expert_cache.h"
#include "zwaan_repack_loader.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace zwaan::native {

namespace {

inline uint64_t now_us_ec() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline bool checked_align_up_u64(uint64_t v, uint64_t align, uint64_t & out) {
    if (align <= 1) { out = v; return true; }
    const uint64_t r = v % align;
    if (r == 0) { out = v; return true; }
    const uint64_t pad = align - r;
    if (v > std::numeric_limits<uint64_t>::max() - pad) { return false; }
    out = v + pad;
    return true;
}

inline bool checked_mul_u64_ec(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

} // namespace

ExpertCache::~ExpertCache() {
    destroy();
}

void ExpertCache::destroy() {
    stop_promoter();
    if (compute_backend_) {
        ggml_backend_synchronize(compute_backend_);
    }
    if (xfer_backend_ && xfer_backend_ != compute_backend_) {
        ggml_backend_synchronize(xfer_backend_);
    }
    free_arena();
    if (stage_buf_) {
        ggml_backend_buffer_free(stage_buf_);
        stage_buf_ = nullptr;
    }
    stage_ptr_ = nullptr;
    stage_cap_ = 0;
    stage_fallback_.clear();
    stage_fallback_.shrink_to_fit();
    if (owns_xfer_be_ && xfer_backend_) {
        ggml_backend_free(xfer_backend_);
    }
    xfer_backend_ = nullptr;
    owns_xfer_be_ = false;
    compute_backend_ = nullptr;
    gpu_dev_ = nullptr;
    model_ = nullptr;
    groups_.clear();
    raw_descs_.clear();
    layer_n_experts_.clear();
    layer_lookup_offset_.clear();
    total_lookup_entries_ = 0;
    layer_group_.clear();
    layer_disp_.clear();
    layer_fallback_reason_.clear();
    layer_hits_.reset();
    layer_misses_.reset();
    lookup_.reset();
    lfu_scores_.clear();
    lfu_last_decay_step_.clear();
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        in_flight_promo_.clear();
        dma_per_promo_ema_us_ = 0.0;
        promo_bytes_ema_ = 0.0;
    }
    step_ema_us_ = 0.0;
    last_step_t_us_ = 0;
    last_adaptive_budget_.store(0u, std::memory_order_relaxed);
    init_events_us_.store(0u, std::memory_order_relaxed);
    active_.store(false, std::memory_order_release);
    n_layers_ = 0;
    n_experts_ = 0;
    total_cacheable_experts_ = 0;
    total_moe_layers_ = 0;
    dense_layers_ = 0;
    already_gpu_layers_ = 0;
    fallback_cpu_layers_ = 0;
    slot_bytes_ = 0;
    min_slot_bytes_ = 0;
    max_slot_bytes_ = 0;
    shadow_slots_.store(0u, std::memory_order_release);
    detail_reason_.clear();
    unused_vram_bytes_ = 0;
    post_init_free_vram_bytes_ = 0;
    status_reason_.store("disabled", std::memory_order_release);
    resident_slots_.store(0, std::memory_order_release);
}

void ExpertCache::reset_stats() {
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);
    hit_bytes_.store(0, std::memory_order_relaxed);
    miss_bytes_.store(0, std::memory_order_relaxed);
    all_k_hits_.store(0, std::memory_order_relaxed);
    partial_hits_.store(0, std::memory_order_relaxed);
    zero_hits_.store(0, std::memory_order_relaxed);
    promos_enq_.store(0, std::memory_order_relaxed);
    promos_done_.store(0, std::memory_order_relaxed);
    promos_fail_.store(0, std::memory_order_relaxed);
    promos_busy_.store(0, std::memory_order_relaxed);
    evictions_.store(0, std::memory_order_relaxed);
    promo_bytes_.store(0, std::memory_order_relaxed);
    promo_dma_us_.store(0, std::memory_order_relaxed);
    promo_wait_evict_us_.store(0, std::memory_order_relaxed);
    null_event_sync_fallbacks_.store(0, std::memory_order_relaxed);
    init_events_us_.store(0, std::memory_order_relaxed);
    vram_pressure_shrinks_.store(0, std::memory_order_relaxed);
    tokens_obs_.store(0, std::memory_order_relaxed);
    for (auto & gp : groups_) {
        if (!gp) { continue; }
        gp->hits.store(0, std::memory_order_relaxed);
        gp->misses.store(0, std::memory_order_relaxed);
        gp->hit_bytes.store(0, std::memory_order_relaxed);
        gp->miss_bytes.store(0, std::memory_order_relaxed);
        gp->evictions.store(0, std::memory_order_relaxed);
        gp->promos_done.store(0, std::memory_order_relaxed);
        gp->promos_fail.store(0, std::memory_order_relaxed);
        gp->promo_bytes.store(0, std::memory_order_relaxed);
        gp->promo_dma_us.store(0, std::memory_order_relaxed);
    }
    if (layer_hits_) {
        for (uint32_t il = 0; il < n_layers_; ++il) { layer_hits_[il].store(0, std::memory_order_relaxed); }
    }
    if (layer_misses_) {
        for (uint32_t il = 0; il < n_layers_; ++il) { layer_misses_[il].store(0, std::memory_order_relaxed); }
    }
}

bool ExpertCache::read_raw_slice(
        const TensorDesc & td,
        uint64_t           offset_in_tensor,
        uint64_t           nbytes,
        uint8_t *          dst) const {
    if (!model_ || !dst || nbytes == 0) { return false; }
    return model_->gguf().read_tensor_slice(td, offset_in_tensor, nbytes, dst).ok();
}

void ExpertCache::free_arena() {
    const bool had_arena = (slots_ != nullptr || arena_ctx_ != nullptr || arena_buf_ != nullptr);
    if (slots_) {
        for (size_t i = 0; i < slots_count_; ++i) {
            wait_slot_use_complete(slots_[i]);
            if (slots_[i].ready_event) {
                ggml_backend_event_free(slots_[i].ready_event);
                slots_[i].ready_event = nullptr;
            }
            if (slots_[i].use_event) {
                ggml_backend_event_free(slots_[i].use_event);
                slots_[i].use_event = nullptr;
            }
            slots_[i].last_use_event = nullptr;
        }
        slots_.reset();
    }
    if (glm_coord_ && glm_coord_->is_initialized()) {
        for (auto & gp : groups_) {
            if (!gp) { continue; }
            for (const auto & ch : gp->elastic_handles) {
                const GlmStatus bst = glm_coord_->begin_reclaim_ec_chunk(ch, 0u);
                if (bst == GlmStatus::Ok || bst == GlmStatus::ErrInvalidTransition) {
                    (void)glm_coord_->finish_reclaim_after_fence(ch);
                }
            }
            for (const auto & ch : gp->pending_reclaim_handles) {
                (void)glm_coord_->finish_reclaim_after_fence(ch);
            }
        }
        (void)glm_coord_->poll_reclaim_fences(true);
    }
    slots_count_ = 0;
    events_allocated_.store(0u, std::memory_order_relaxed);
    init_events_us_.store(0u, std::memory_order_relaxed);
    if (arena_ctx_) {
        ggml_free(arena_ctx_);
        arena_ctx_ = nullptr;
    }
    if (owns_arena_buf_ && arena_buf_) {
        ggml_backend_buffer_free(arena_buf_);
    }
    arena_buf_ = nullptr;
    owns_arena_buf_ = true;
    arena_ = ExpertArenaTensors{};
    for (auto & gp : groups_) {
        if (!gp) { continue; }
        gp->arena = ExpertArenaTensors{};
        gp->capacity.store(0u, std::memory_order_release);
        gp->allocated_cap = 0;
        gp->max_physical_slots = 0;
        gp->reversed_arena_slots = false;
        gp->main_cap.store(0u, std::memory_order_release);
        gp->shadow_slots.store(0u, std::memory_order_release);
        gp->arena_vram_bytes.store(0u, std::memory_order_release);
        gp->elastic_handles.clear();
        gp->pending_reclaim_handles.clear();
        gp->resident_slots.store(0, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        for (auto & gp : groups_) {
            if (gp) { gp->free_slots.clear(); }
        }
    }
    capacity_slots_.store(0, std::memory_order_release);
    arena_vram_bytes_.store(0, std::memory_order_release);
    resident_slots_.store(0, std::memory_order_release);
    if (had_arena) {
        arena_generation_.fetch_add(1, std::memory_order_acq_rel);
    }
}

bool ExpertCache::copy_expert_sync_on_backend(
        ggml_backend_t  be,
        uint32_t        slot,
        int32_t         layer,
        int32_t         expert_id,
        uint8_t *       stage_ptr,
        size_t          stage_cap,
        uint64_t &      bytes_out,
        std::string *   err_out,
        bool            sync_after) {
    bytes_out = 0;
    if (!be || !stage_ptr || layer < 0 || static_cast<size_t>(layer) >= raw_descs_.size() ||
        expert_id < 0 || slot >= slots_count_) {
        if (err_out) { *err_out = "invalid expert copy indices"; }
        return false;
    }
    const auto & ld = raw_descs_[static_cast<size_t>(layer)];
    if (!ld.valid || static_cast<uint32_t>(expert_id) >= ld.n_experts ||
        ld.group_id < 0 || static_cast<size_t>(ld.group_id) >= groups_.size()) {
        if (err_out) { *err_out = "layer has no valid grouped raw expert descriptors"; }
        return false;
    }
    const GroupState & gs = *groups_[static_cast<size_t>(ld.group_id)];
    if (!gs.active || slot < gs.slot_base || slot >= gs.slot_base + gs.capacity.load(std::memory_order_acquire)) {
        if (err_out) { *err_out = "slot outside layer group arena range"; }
        return false;
    }
    const uint64_t ei = static_cast<uint64_t>(expert_id);
    const uint64_t si = static_cast<uint64_t>(arena_slot_index(static_cast<int32_t>(slot)));
    uint64_t stage_off = 0;
    auto copy_3d = [&](const TensorDesc * td, ggml_tensor * dst, uint64_t slice_bytes) -> bool {
        if (!td || !dst) { return true; }
        uint64_t off = 0;
        if (!checked_align_up_u64(stage_off, 64u, off) || off > stage_cap || slice_bytes > stage_cap - off) {
            return false;
        }
        uint8_t * ptr = stage_ptr + off;
        if (!read_raw_slice(*td, ei * slice_bytes, slice_bytes, ptr)) { return false; }
        ggml_backend_tensor_set_async(be, dst, ptr, static_cast<size_t>(si * dst->nb[2]), static_cast<size_t>(slice_bytes));
        stage_off = off + slice_bytes;
        bytes_out += slice_bytes;
        return true;
    };
    if (gs.arena.fused) {
        if (!copy_3d(ld.gate_up, gs.arena.gate_up, ld.gu_stride)) {
            if (err_out) { *err_out = "failed reading gate_up expert slice"; }
            return false;
        }
    } else {
        if (!copy_3d(ld.gate, gs.arena.gate, ld.g_stride) || !copy_3d(ld.up, gs.arena.up, ld.u_stride)) {
            if (err_out) { *err_out = "failed reading gate/up expert slice"; }
            return false;
        }
    }
    if (!copy_3d(ld.down, gs.arena.down, ld.d_stride)) {
        if (err_out) { *err_out = "failed reading down expert slice"; }
        return false;
    }
    if (ld.down_scale && gs.arena.down_scale) {
        uint64_t off = 0;
        if (!checked_align_up_u64(stage_off, 64u, off) || off > stage_cap || ld.ds_stride > stage_cap - off ||
            !read_raw_slice(*ld.down_scale, ei * ld.ds_stride, ld.ds_stride, stage_ptr + off)) {
            if (err_out) { *err_out = "failed reading down_scale expert slice"; }
            return false;
        }
        ggml_backend_tensor_set_async(be, gs.arena.down_scale, stage_ptr + off,
                                      static_cast<size_t>(si * ld.ds_stride), static_cast<size_t>(ld.ds_stride));
        stage_off = off + ld.ds_stride;
        bytes_out += ld.ds_stride;
    }
    if (sync_after) {
        ggml_backend_synchronize(be);
    }
    return true;
}

bool ExpertCache::init(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            compute_backend,
        const ExpertCacheConfig & cfg,
        std::string *             err_out) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in ExpertCache::init"; }
        return false;
    }
    destroy();
    cfg_ = cfg;
    if (cfg.mode == ExpertCacheMode::Off) {
        status_reason_.store("disabled", std::memory_order_release);
        return true;
    }
    const auto & arch = model.arch();
    if (!gpu_dev || !compute_backend || !arch.moe.enabled || arch.moe.n_expert <= 0 || arch.n_layers <= 0) {
        status_reason_.store("unsupported_model_or_backend", std::memory_order_release);
        detail_reason_ = "missing GPU backend or non-MoE model";
        return true;
    }
    model_           = &model;
    gpu_dev_         = gpu_dev;
    compute_backend_ = compute_backend;
    n_layers_        = static_cast<uint32_t>(arch.n_layers);

    raw_descs_.assign(n_layers_, {});
    layer_n_experts_.assign(n_layers_, 0u);
    layer_lookup_offset_.assign(n_layers_, 0u);
    layer_group_.assign(n_layers_, -1);
    layer_disp_.assign(n_layers_, ExpertLayerDisposition::DenseFfn);
    layer_fallback_reason_.assign(n_layers_, {});
    layer_hits_.reset(new std::atomic<uint64_t>[n_layers_]);
    layer_misses_.reset(new std::atomic<uint64_t>[n_layers_]);
    for (uint32_t il = 0; il < n_layers_; ++il) {
        layer_hits_[il].store(0, std::memory_order_relaxed);
        layer_misses_[il].store(0, std::memory_order_relaxed);
    }

    auto mark_fallback = [&](uint32_t il, const char * reason) {
        layer_disp_[il] = ExpertLayerDisposition::FallbackCpu;
        layer_group_[il] = -1;
        layer_fallback_reason_[il] = reason;
        raw_descs_[il].disposition = ExpertLayerDisposition::FallbackCpu;
        raw_descs_[il].fallback_reason = reason;
        raw_descs_[il].valid = false;
        fallback_cpu_layers_++;
        if (detail_reason_.empty()) {
            detail_reason_ = "blk." + std::to_string(il) + ":" + reason;
        }
    };

    bool saw_ne = false;
    bool uniform_ne = true;
    uint32_t ref_ne = 0;
    uint32_t max_ne = 0;
    uint64_t max_stage_bytes = 0;
    min_slot_bytes_ = UINT64_MAX;
    max_slot_bytes_ = 0;

    for (uint32_t il = 0; il < n_layers_; ++il) {
        const auto & lw = model.layers()[il];
        if (!lw.ffn_gate_inp) {
            if (lw.ffn_gate && lw.ffn_up && lw.ffn_down) {
                dense_layers_++;
            }
            layer_disp_[il] = ExpertLayerDisposition::DenseFfn;
            continue;
        }
        total_moe_layers_++;
        if (!lw.ffn_down_exps) {
            mark_fallback(il, "missing_down_exps");
            continue;
        }
        const uint32_t layer_ne = static_cast<uint32_t>(std::max<int64_t>(0, lw.ffn_down_exps->ne[2]));
        layer_n_experts_[il] = layer_ne;
        if (layer_ne == 0) {
            mark_fallback(il, "missing_raw_expert_desc");
            continue;
        }
        if (!saw_ne) { ref_ne = layer_ne; saw_ne = true; }
        else if (layer_ne != ref_ne) { uniform_ne = false; }
        max_ne = std::max(max_ne, layer_ne);

        const bool l_fused = (lw.ffn_gate_up_exps != nullptr);
        auto is_gpu_t = [](const ggml_tensor * t) -> bool {
            return t && t->buffer && !is_host_or_cpu_repack_buffer(t->buffer);
        };
        const bool d_gpu = is_gpu_t(lw.ffn_down_exps);
        const bool gu_gpu = l_fused ? is_gpu_t(lw.ffn_gate_up_exps)
                                    : (is_gpu_t(lw.ffn_gate_exps) && is_gpu_t(lw.ffn_up_exps));
        const bool any_gpu = d_gpu || (l_fused ? is_gpu_t(lw.ffn_gate_up_exps)
                                               : (is_gpu_t(lw.ffn_gate_exps) || is_gpu_t(lw.ffn_up_exps)));
        if (d_gpu && gu_gpu) {
            layer_disp_[il] = ExpertLayerDisposition::AlreadyOnGpu;
            raw_descs_[il].disposition = ExpertLayerDisposition::AlreadyOnGpu;
            raw_descs_[il].n_experts = layer_ne;
            already_gpu_layers_++;
            continue;
        }
        if (any_gpu) {
            mark_fallback(il, "mixed_device_expert_tensors");
            continue;
        }

        const std::string p = "blk." + std::to_string(il) + ".";
        LayerRawExpertDesc ld{};
        ExpertGroupKey key{};
        key.fused = l_fused;
        if (l_fused) {
            ld.gate_up = model.gguf().find_tensor(p + "ffn_gate_up_exps.weight");
            if (!ld.gate_up || lw.ffn_gate_up_exps->ne[2] != static_cast<int64_t>(layer_ne)) {
                mark_fallback(il, "missing_raw_expert_desc");
                continue;
            }
            key.t_gu = lw.ffn_gate_up_exps->type;
            key.ne_gu0 = lw.ffn_gate_up_exps->ne[0];
            key.ne_gu1 = lw.ffn_gate_up_exps->ne[1];
            key.gu_stride = static_cast<uint64_t>(lw.ffn_gate_up_exps->nb[2]);
            ld.gu_stride = key.gu_stride;
            uint64_t expect_b = 0;
            if (ld.gu_stride == 0 || !checked_mul_u64_ec(ld.gu_stride, layer_ne, expect_b) ||
                static_cast<uint64_t>(ld.gate_up->nbytes) != expect_b) {
                mark_fallback(il, "non_contiguous_expert_tensor");
                continue;
            }
        } else {
            ld.gate = model.gguf().find_tensor(p + "ffn_gate_exps.weight");
            ld.up   = model.gguf().find_tensor(p + "ffn_up_exps.weight");
            if (!ld.gate || !ld.up || !lw.ffn_gate_exps || !lw.ffn_up_exps ||
                lw.ffn_gate_exps->ne[2] != static_cast<int64_t>(layer_ne) ||
                lw.ffn_up_exps->ne[2] != static_cast<int64_t>(layer_ne)) {
                mark_fallback(il, "missing_raw_expert_desc");
                continue;
            }
            key.t_g = lw.ffn_gate_exps->type;
            key.ne_g0 = lw.ffn_gate_exps->ne[0];
            key.ne_g1 = lw.ffn_gate_exps->ne[1];
            key.g_stride = static_cast<uint64_t>(lw.ffn_gate_exps->nb[2]);
            key.t_u = lw.ffn_up_exps->type;
            key.ne_u0 = lw.ffn_up_exps->ne[0];
            key.ne_u1 = lw.ffn_up_exps->ne[1];
            key.u_stride = static_cast<uint64_t>(lw.ffn_up_exps->nb[2]);
            ld.g_stride = key.g_stride;
            ld.u_stride = key.u_stride;
            uint64_t eg = 0, eu = 0;
            if (ld.g_stride == 0 || ld.u_stride == 0 ||
                !checked_mul_u64_ec(ld.g_stride, layer_ne, eg) ||
                !checked_mul_u64_ec(ld.u_stride, layer_ne, eu) ||
                static_cast<uint64_t>(ld.gate->nbytes) != eg ||
                static_cast<uint64_t>(ld.up->nbytes) != eu) {
                mark_fallback(il, "non_contiguous_expert_tensor");
                continue;
            }
        }
        ld.down = model.gguf().find_tensor(p + "ffn_down_exps.weight");
        if (!ld.down) {
            mark_fallback(il, "missing_raw_expert_desc");
            continue;
        }
        key.t_d = lw.ffn_down_exps->type;
        key.ne_d0 = lw.ffn_down_exps->ne[0];
        key.ne_d1 = lw.ffn_down_exps->ne[1];
        key.d_stride = static_cast<uint64_t>(lw.ffn_down_exps->nb[2]);
        ld.d_stride = key.d_stride;
        uint64_t ed = 0;
        if (ld.d_stride == 0 || !checked_mul_u64_ec(ld.d_stride, layer_ne, ed) ||
            static_cast<uint64_t>(ld.down->nbytes) != ed) {
            mark_fallback(il, "non_contiguous_expert_tensor");
            continue;
        }
        if (lw.ffn_down_exps_s != nullptr) {
            key.has_ds = true;
            key.t_ds = lw.ffn_down_exps_s->type;
            key.ds_stride = static_cast<uint64_t>(ggml_type_size(key.t_ds));
            ld.down_scale = model.gguf().find_tensor(p + "ffn_down_exps.scale");
            uint64_t eds = 0;
            if (!ld.down_scale || key.ds_stride == 0 ||
                !checked_mul_u64_ec(key.ds_stride, layer_ne, eds) ||
                static_cast<uint64_t>(ld.down_scale->nbytes) != eds) {
                mark_fallback(il, "missing_raw_expert_scale");
                continue;
            }
            ld.ds_stride = key.ds_stride;
        }

        int32_t gid = -1;
        for (size_t g = 0; g < groups_.size(); ++g) {
            if (groups_[g]->key == key) { gid = static_cast<int32_t>(g); break; }
        }
        if (gid < 0) {
            auto gs = std::make_unique<GroupState>();
            gs->key = key;
            gid = static_cast<int32_t>(groups_.size());
            groups_.push_back(std::move(gs));
        }
        auto & grp = *groups_[static_cast<size_t>(gid)];
        grp.n_layers++;
        grp.total_experts = static_cast<uint32_t>(
            std::min<uint64_t>(static_cast<uint64_t>(grp.total_experts) + layer_ne, UINT32_MAX));
        const uint64_t gsb = key.slot_bytes();
        min_slot_bytes_ = std::min(min_slot_bytes_, gsb);
        max_slot_bytes_ = std::max(max_slot_bytes_, gsb);
        uint64_t grp_stg = 0;
        if (!checked_compute_expert_staging_bytes(key, grp_stg)) {
            mark_fallback(il, "expert_staging_size_overflow");
            continue;
        }
        max_stage_bytes = std::max(max_stage_bytes, grp_stg);

        ld.n_experts = layer_ne;
        ld.group_id = gid;
        ld.disposition = ExpertLayerDisposition::Cached;
        ld.valid = true;
        raw_descs_[il] = ld;
        layer_group_[il] = gid;
        layer_disp_[il] = ExpertLayerDisposition::Cached;
    }

    n_experts_ = uniform_ne ? ref_ne : max_ne;
    if (min_slot_bytes_ == UINT64_MAX) { min_slot_bytes_ = 0; }

    if (groups_.empty()) {
        if (already_gpu_layers_ > 0 && already_gpu_layers_ == total_moe_layers_) {
            status_reason_.store("experts_already_on_gpu", std::memory_order_release);
            detail_reason_ = "all MoE layers already reside on GPU";
        } else {
            status_reason_.store("no_cpu_moe_layers", std::memory_order_release);
            if (detail_reason_.empty()) {
                detail_reason_ = "zero cacheable CPU MoE layers";
            }
        }
        return true;
    }

    // Build variable-n_experts flat lookup offsets (bit-identical to il * n_experts_ when uniform).
    total_lookup_entries_ = 0;
    uint64_t cacheable_total = 0;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        layer_lookup_offset_[il] = total_lookup_entries_;
        total_lookup_entries_ += layer_n_experts_[il];
        if (layer_disp_[il] == ExpertLayerDisposition::Cached) {
            cacheable_total += layer_n_experts_[il];
        }
    }
    total_cacheable_experts_ = static_cast<uint32_t>(std::min<uint64_t>(cacheable_total, UINT32_MAX));
    slot_bytes_ = groups_[0]->key.slot_bytes();

    // Load optional ARGETRC v1 calibration trace before VRAM allocation.
    ArgetrcProfile prof{};
    bool has_prof = false;
    if (!cfg.profile_path.empty()) {
        if (!uniform_ne) {
            status_reason_.store("profile_rejected", std::memory_order_release);
            detail_reason_ = "ARGETRC v1 requires uniform per-layer n_experts";
            if (err_out) { *err_out = detail_reason_; }
            return true;
        }
        std::string perr;
        if (!load_argetrc_v1_profile(cfg.profile_path, n_layers_, n_experts_, cfg.expected_fingerprint, prof, &perr)) {
            status_reason_.store("profile_rejected", std::memory_order_release);
            detail_reason_ = perr;
            if (err_out) { *err_out = perr; }
            return true;
        }
        has_prof = true;
    } else if (cfg.mode == ExpertCacheMode::Static) {
        status_reason_.store("missing_static_profile", std::memory_order_release);
        detail_reason_ = "static mode requires ARGETRC v1 profile_path";
        return true;
    }

    // Compute live runtime byte-budgeted cache admission across all groups.
    const size_t stg_sz = static_cast<size_t>(max_stage_bytes);
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(gpu_dev_, &free_vram, &total_vram);
    ZwaanHostMemorySnapshot hsnap = zwaan_probe_host_memory();
    ZwaanPressureLevel ec_pressure = evaluate_expert_cache_host_pressure(hsnap, static_cast<uint64_t>(stg_sz));
    if (ec_pressure == ZWAAN_PRESSURE_CRITICAL && hsnap.psi_available && hsnap.psi_totals_available) {
        ZwaanHostMemorySnapshot no_psi = hsnap;
        no_psi.psi_available = false;
        if (evaluate_expert_cache_host_pressure(no_psi, static_cast<uint64_t>(stg_sz)) != ZWAAN_PRESSURE_CRITICAL) {
            const auto t_psi0 = std::chrono::steady_clock::now();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const uint64_t elapsed_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_psi0).count());
            const ZwaanHostMemorySnapshot after = zwaan_probe_host_memory();
            (void) zwaan_apply_instantaneous_psi_window(hsnap, after, elapsed_us);
            ec_pressure = evaluate_expert_cache_host_pressure(hsnap, static_cast<uint64_t>(stg_sz));
        }
    }

    ExpertCacheGroupBudgetInput gbin{};
    gbin.free_vram_bytes         = static_cast<uint64_t>(free_vram);
    gbin.total_vram_bytes        = static_cast<uint64_t>(total_vram);
    gbin.extra_ws_reserved_bytes = cfg.extra_ws_reserved_bytes;
    gbin.kv_growth_reserve_bytes = cfg.kv_growth_reserve_bytes;
    gbin.device_staging_bytes    = 0;
    gbin.vram_reserve_bytes      = cfg.vram_reserve_bytes;
    gbin.max_slots_cap           = cfg.max_slots_cap;
    gbin.alloc_overhead_frac     = cfg.alloc_overhead_frac;
    gbin.host_pressure           = ec_pressure;
    gbin.groups.reserve(groups_.size());
    for (const auto & gp : groups_) {
        gbin.groups.push_back({gp->key.slot_bytes(), gp->total_experts});
    }
    const ExpertCacheGroupBudgetOutput budget = compute_grouped_expert_cache_budget(gbin);
    gross_budget_      = budget.gross_available_bytes;
    net_budget_        = budget.net_available_bytes;
    unused_vram_bytes_ = budget.unused_vram_bytes;
    detail_reason_     = budget.detail_reason;

    if (budget.total_admitted_slots == 0) {
        for (uint32_t il = 0; il < n_layers_; ++il) {
            if (layer_disp_[il] == ExpertLayerDisposition::Cached) {
                mark_fallback(il, budget.reason);
            }
        }
        status_reason_.store(budget.reason, std::memory_order_release);
        post_init_free_vram_bytes_ = static_cast<uint64_t>(free_vram);
        return true;
    }

    std::vector<uint32_t> group_caps(groups_.size(), 0u);
    for (size_t g = 0; g < groups_.size(); ++g) {
        group_caps[g] = budget.groups[g].admitted_slots;
        if (group_caps[g] == 0) {
            for (uint32_t il = 0; il < n_layers_; ++il) {
                if (layer_group_[il] == static_cast<int32_t>(g)) {
                    mark_fallback(il, "group_below_one_slot");
                }
            }
        }
    }

    force_null_events_for_test_ = cfg.force_null_events_for_test;
    cancel_flag_.store(false, std::memory_order_release);

    // Single pinned host staging buffer sized to max(group.piece_sum).
    ggml_backend_buffer_type_t host_buft = zwaan_backend_host_buffer_type(gpu_dev_);
    if (host_buft) {
        stage_buf_ = ggml_backend_buft_alloc_buffer(host_buft, stg_sz);
        if (stage_buf_) {
            stage_ptr_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(stage_buf_));
            stage_cap_ = stg_sz;
        }
    }
    if (!stage_ptr_) {
        stage_fallback_.resize(stg_sz);
        stage_ptr_ = stage_fallback_.data();
        stage_cap_ = stg_sz;
    }

    std::string aerr;
    if (!allocate_grouped_arena(group_caps, &aerr)) {
        if (err_out) { *err_out = aerr; }
        destroy();
        status_reason_.store("arena_alloc_failed", std::memory_order_release);
        detail_reason_ = aerr;
        return true;
    }

    xfer_backend_ = ggml_backend_dev_init(gpu_dev_, nullptr);
    if (xfer_backend_) {
        owns_xfer_be_ = true;
    } else {
        xfer_backend_ = compute_backend_;
        owns_xfer_be_ = false;
    }

    lookup_.reset(new std::atomic<int32_t>[total_lookup_entries_]);
    for (size_t i = 0; i < total_lookup_entries_; ++i) {
        lookup_[i].store(-1, std::memory_order_relaxed);
    }
    lfu_scores_.assign(total_lookup_entries_, 0.0f);
    lfu_last_decay_step_.assign(total_lookup_entries_, 0u);
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        sync_meta_and_shadow_after_resize();
        in_flight_promo_.assign(total_lookup_entries_, 0);
    }

    // Pin global top-ranked experts from calibration trace strictly within each group's main range.
    const uint64_t t_pin0 = now_us_ec();
    uint32_t pinned = 0;
    std::vector<uint32_t> grp_pinned(groups_.size(), 0u);
    uint64_t max_prof_cnt = 1u;
    if (has_prof && !prof.ranked_global.empty()) {
        const auto & [tl, te] = prof.ranked_global[0];
        if (tl < n_layers_ && te < n_experts_) {
            max_prof_cnt = std::max<uint64_t>(1u, prof.counts[static_cast<size_t>(tl) * n_experts_ + te]);
        }
    }
    if (has_prof && (cfg.mode == ExpertCacheMode::Static || cfg.lfu_warm_start)) {
        for (const auto & [l_u16, e_u16] : prof.ranked_global) {
            if (l_u16 >= n_layers_ || !raw_descs_[l_u16].valid || e_u16 >= layer_n_experts_[l_u16]) { continue; }
            const int32_t gid = raw_descs_[l_u16].group_id;
            if (gid < 0 || static_cast<size_t>(gid) >= groups_.size()) { continue; }
            auto & gs = *groups_[static_cast<size_t>(gid)];
            if (!gs.active || grp_pinned[static_cast<size_t>(gid)] >= gs.main_cap.load(std::memory_order_acquire)) { continue; }
            const uint64_t cnt = prof.counts[static_cast<size_t>(l_u16) * n_experts_ + e_u16];
            if (cnt == 0) { break; }
            const uint32_t dst_slot = gs.slot_base + grp_pinned[static_cast<size_t>(gid)];
            uint64_t bytes = 0;
            std::string cerr;
            if (!copy_expert_sync_on_backend(xfer_backend_, dst_slot, l_u16, e_u16, stage_ptr_, stage_cap_, bytes, &cerr)) {
                if (err_out) { *err_out = cerr; }
                break;
            }
            SlotEntry & s = slots_[dst_slot];
            s.layer.store(l_u16, std::memory_order_release);
            s.expert_id.store(e_u16, std::memory_order_release);
            s.last_use_step = 0;
            s.last_promo_step = 0;
            const size_t idx = pair_index(l_u16, e_u16);
            lookup_[idx].store(static_cast<int32_t>(dst_slot), std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
            if (cfg.mode == ExpertCacheMode::Lfu) {
                const float norm = static_cast<float>(cnt) / static_cast<float>(max_prof_cnt);
                lfu_scores_[idx] = std::max(1.0f, static_cast<float>(cfg.lfu_min_admit_score) * (1.0f + norm));
                lfu_last_decay_step_[idx] = 0u;
            }
            grp_pinned[static_cast<size_t>(gid)]++;
            gs.resident_slots.fetch_add(1, std::memory_order_acq_rel);
            pinned++;
        }
        if (pinned > 0) {
            ggml_backend_synchronize(xfer_backend_);
        }
    }
    pinned_on_load_ = pinned;
    resident_slots_.store(pinned, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        rebuild_free_slots_locked();
    }
    load_pin_ms_ = static_cast<double>(now_us_ec() - t_pin0) / 1000.0;
    fail_next_promo_.store(cfg.fail_next_promo_for_test, std::memory_order_release);
    {
        size_t pf = 0, pt = 0;
        ggml_backend_dev_memory(gpu_dev_, &pf, &pt);
        post_init_free_vram_bytes_ = static_cast<uint64_t>(pf);
    }

    if (cfg.mode == ExpertCacheMode::Lfu) {
        start_promoter();
    }
    status_reason_.store(budget.reason, std::memory_order_release);
    active_.store(true, std::memory_order_release);
    return true;
}

int32_t ExpertCache::lookup_and_acquire(int32_t layer, int32_t expert_id, bool acquire) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return -1; }
    if (!active_.load(std::memory_order_acquire) || layer < 0 || static_cast<uint32_t>(layer) >= n_layers_ ||
        expert_id < 0 || static_cast<uint32_t>(expert_id) >= layer_n_experts_[static_cast<size_t>(layer)] ||
        group_for_layer(layer) < 0) {
        return -1;
    }
    const int32_t slot = lookup_[pair_index(layer, expert_id)].load(std::memory_order_acquire);
    if (slot < 0 || static_cast<size_t>(slot) >= slots_count_) { return -1; }
    SlotEntry & s = slots_[static_cast<size_t>(slot)];
    if (!acquire) {
        const auto st1 = static_cast<ExpertSlotState>(s.state.load(std::memory_order_acquire));
        if (st1 != ExpertSlotState::Ready && st1 != ExpertSlotState::InUse) { return -1; }
        const int32_t sl = s.layer.load(std::memory_order_acquire);
        const int32_t se = s.expert_id.load(std::memory_order_acquire);
        const auto st2 = static_cast<ExpertSlotState>(s.state.load(std::memory_order_acquire));
        return ((st2 == ExpertSlotState::Ready || st2 == ExpertSlotState::InUse) &&
                sl == layer && se == expert_id) ? slot : -1;
    }
    s.refcount.fetch_add(1, std::memory_order_acq_rel);
    uint8_t cur = s.state.load(std::memory_order_acquire);
    while (cur == static_cast<uint8_t>(ExpertSlotState::Ready)) {
        if (s.state.compare_exchange_weak(
                cur, static_cast<uint8_t>(ExpertSlotState::InUse),
                std::memory_order_acq_rel, std::memory_order_acquire)) {
            cur = static_cast<uint8_t>(ExpertSlotState::InUse);
            break;
        }
    }
    if (cur != static_cast<uint8_t>(ExpertSlotState::InUse) ||
        s.layer.load(std::memory_order_acquire) != layer ||
        s.expert_id.load(std::memory_order_acquire) != expert_id) {
        const uint32_t prev = s.refcount.fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1u && cur == static_cast<uint8_t>(ExpertSlotState::InUse)) {
            uint8_t exp_inuse = static_cast<uint8_t>(ExpertSlotState::InUse);
            s.state.compare_exchange_strong(
                exp_inuse, static_cast<uint8_t>(ExpertSlotState::Ready),
                std::memory_order_release, std::memory_order_relaxed);
        }
        return -1;
    }
    return slot;
}

void ExpertCache::release_acquired_slots(
        const int32_t *      slots,
        int32_t              n_slots,
        ggml_backend_event_t use_event,
        uint64_t             step,
        bool                 gpu_work_submitted) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return; }
    if (!active_.load(std::memory_order_acquire) || !slots || n_slots <= 0) { return; }
    for (int32_t i = 0; i < n_slots; ++i) {
        const int32_t si = slots[i];
        if (si < 0 || static_cast<size_t>(si) >= slots_count_) { continue; }
        SlotEntry & s = slots_[static_cast<size_t>(si)];
        s.last_use_step = step;
        if (gpu_work_submitted) {
            ggml_backend_event_t slot_ev = ensure_slot_event(s.use_event);
            if (slot_ev && compute_backend_) {
                ggml_backend_event_record(slot_ev, compute_backend_);
                s.last_use_event = nullptr;
                s.needs_compute_sync.store(false, std::memory_order_relaxed);
                s.use_pending.store(true, std::memory_order_release);
            } else if (use_event) {
                s.last_use_event = use_event;
                s.needs_compute_sync.store(false, std::memory_order_relaxed);
                s.use_pending.store(true, std::memory_order_release);
            } else {
                s.last_use_event = nullptr;
                s.needs_compute_sync.store(true, std::memory_order_relaxed);
                s.use_pending.store(true, std::memory_order_release);
            }
        }
        const uint32_t prev = s.refcount.fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1u) {
            uint8_t expected = static_cast<uint8_t>(ExpertSlotState::InUse);
            if (s.state.compare_exchange_strong(
                    expected, static_cast<uint8_t>(ExpertSlotState::Ready),
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                if (s.refcount.load(std::memory_order_acquire) != 0) {
                    uint8_t exp_r = static_cast<uint8_t>(ExpertSlotState::Ready);
                    s.state.compare_exchange_strong(
                        exp_r, static_cast<uint8_t>(ExpertSlotState::InUse),
                        std::memory_order_release, std::memory_order_relaxed);
                }
            }
        }
    }
}

ExpertSlotState ExpertCache::slot_state(uint32_t slot) const {
    if (!slots_ || slot >= slots_count_) { return ExpertSlotState::Free; }
    return static_cast<ExpertSlotState>(slots_[slot].state.load(std::memory_order_acquire));
}

uint32_t ExpertCache::slot_refcount(uint32_t slot) const {
    if (!slots_ || slot >= slots_count_) { return 0; }
    return slots_[slot].refcount.load(std::memory_order_acquire);
}

} // namespace zwaan::native
