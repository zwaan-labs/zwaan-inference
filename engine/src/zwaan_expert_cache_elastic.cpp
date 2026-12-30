// Zwaan Native ExpertCache — Opt-In GLM Tier-B/C Elastic Resize & Cooperative Reclaim (ZAEF R4.2).
// Discovery, bipolar framing, and init_on_glm_slab live in zwaan_expert_cache_bipolar.cpp.
// Serializes elastic resize/reclaim via elastic_op_mu_ (DAG: PagedKv -> elastic_op_mu_ -> promo_mu_ -> Glm).

#include "zwaan_expert_cache.h"

#include <algorithm>
#include <chrono>
#include <mutex>

namespace zwaan::native {

namespace {

inline uint64_t now_us_ec_el() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

} // namespace

bool ExpertCache::reclaim_elastic_bytes_for_kv(uint64_t needed_bytes) {
    if (needed_bytes == 0 || !glm_coord_ || !glm_coord_->is_bipolar_physical()) {
        return false;
    }
    const GlmBipolarSlabConfig bcfg = glm_coord_->bipolar_config();
    if (bcfg.ec_slot_bytes == 0) { return false; }
    const uint64_t slots_needed = (needed_bytes + bcfg.ec_slot_bytes - 1u) / bcfg.ec_slot_bytes;
    const uint32_t capped = static_cast<uint32_t>(std::min<uint64_t>(slots_needed, bcfg.max_ec_slots));
    return reclaim_elastic_slots_for_kv(capped > 0 ? capped : 1u);
}

void ExpertCache::attach_glm_coordinator(GlmElasticCoordinator * coord) {
    std::lock_guard<std::mutex> lk(promo_mu_);
    glm_coord_             = coord;
    last_glm_bucket_epoch_ = coord ? coord->graph_bucket_epoch() : 0u;
}

GlmElasticCoordinator * ExpertCache::glm_coordinator() const {
    std::lock_guard<std::mutex> lk(promo_mu_);
    return glm_coord_;
}

uint32_t ExpertCache::allocated_capacity() const {
    std::lock_guard<std::mutex> lk(promo_mu_);
    uint32_t total = 0;
    for (const auto & gp : groups_) {
        if (gp && gp->active) { total += gp->allocated_cap; }
    }
    return total;
}

bool ExpertCache::try_elastic_vram_pressure_shrink(const std::vector<uint32_t> & targets, std::string * err_out) {
    if (!glm_coord_ || !glm_coord_->is_initialized()) { return false; }
    if (!elastic_resize_group_targets(targets, err_out)) {
        glm_coord_->record_stw_fallback();
        return false;
    }
    return true;
}

ExpertCache::ScopedPromoPause::ScopedPromoPause(ExpertCache & e) : ec(e) {
    std::unique_lock<std::mutex> lk(ec.promo_mu_);
    ec.promo_pause_count_++;
    ec.promo_done_cv_.wait(lk, [&]() { return ec.promo_inflight_ == 0u; });
}

ExpertCache::ScopedPromoPause::~ScopedPromoPause() {
    {
        std::lock_guard<std::mutex> lk(ec.promo_mu_);
        if (ec.promo_pause_count_ > 0u) { ec.promo_pause_count_--; }
    }
    ec.promo_cv_.notify_all();
}

void ExpertCache::wait_slot_use_complete(SlotEntry & s) {
    if (!s.use_pending.load(std::memory_order_acquire)) { return; }
    const bool force_sync = s.needs_compute_sync.load(std::memory_order_acquire);
    if (!force_sync && s.use_event) {
        ggml_backend_event_synchronize(s.use_event);
    } else if (!force_sync && s.last_use_event) {
        ggml_backend_event_synchronize(s.last_use_event);
    } else if (compute_backend_) {
        ggml_backend_synchronize(compute_backend_);
        null_event_sync_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    }
    s.last_use_event = nullptr;
    s.needs_compute_sync.store(false, std::memory_order_relaxed);
    s.use_pending.store(false, std::memory_order_release);
}

uint32_t ExpertCache::purge_queued_promos_for_range_locked(uint32_t begin_slot, uint32_t end_slot) {
    uint32_t purged = 0;
    auto it = promo_q_.begin();
    while (it != promo_q_.end()) {
        if (it->slot >= begin_slot && it->slot < end_slot) {
            const size_t idx = pair_index(it->layer, it->expert_id);
            if (idx < in_flight_promo_.size()) { in_flight_promo_[idx] = 0; }
            if (slots_ && it->slot < slots_count_) {
                SlotEntry & s = slots_[it->slot];
                s.layer.store(-1, std::memory_order_release);
                s.expert_id.store(-1, std::memory_order_release);
                s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            }
            it = promo_q_.erase(it);
            purged++;
        } else {
            ++it;
        }
    }
    return purged;
}

bool ExpertCache::retire_pending_reclaim_handles(GroupState & gs, bool sync_wait, uint32_t * out_retired) {
    if (out_retired) { *out_retired = 0; }
    if (!glm_coord_ || gs.pending_reclaim_handles.empty()) { return true; }
    (void)glm_coord_->poll_reclaim_fences(sync_wait);
    uint32_t retired = 0;
    auto it = gs.pending_reclaim_handles.begin();
    while (it != gs.pending_reclaim_handles.end()) {
        const GlmStatus fst = glm_coord_->finish_reclaim_after_fence(*it);
        if (fst == GlmStatus::Ok || fst == GlmStatus::ErrStaleGeneration || fst == GlmStatus::ErrDoubleRelease) {
            it = gs.pending_reclaim_handles.erase(it);
            // Every handle in pending_reclaim_handles entered ReclaimingFenceWait; poll_reclaim_fences()
            // above may already have recycled it and bumped its generation (ErrStaleGeneration).
            retired++;
        } else {
            ++it;
        }
    }
    if (out_retired) { *out_retired = retired; }
    return gs.pending_reclaim_handles.empty();
}

bool ExpertCache::elastic_resize_group_targets(const std::vector<uint32_t> & targets, std::string * err_out) {
    std::lock_guard<std::mutex> elastic_lk(elastic_op_mu_);
    if (!glm_coord_ || !glm_coord_->is_initialized()) {
        if (err_out) { *err_out = "GLM coordinator not attached/initialized"; }
        return false;
    }
    if (targets.size() != groups_.size() || !slots_) {
        if (err_out) { *err_out = "elastic resize target size mismatch or arena inactive"; }
        return false;
    }

    ScopedPromoPause pause(*this);
    const uint64_t t0 = now_us_ec_el();
    const uint64_t prev_bucket = glm_coord_->graph_bucket_epoch();
    const uint32_t prev_total_cap = capacity_slots_.load(std::memory_order_acquire);

    // Phase 1: Validate all targets and atomically claim shrinking tail slots (Ready/Free -> Evicting)
    // so concurrent lookup_and_acquire(..., true) cannot race between validation and Phase 3 unlink.
    auto is_queued_locked = [&](uint32_t si) -> bool {
        for (const auto & j : promo_q_) {
            if (j.slot == si) { return true; }
        }
        return false;
    };
    std::vector<std::pair<uint32_t, uint8_t>> claimed_evicts;
    auto restore_claimed_evicts = [&]() {
        for (const auto & [csi, prev_st] : claimed_evicts) {
            slots_[csi].state.store(prev_st, std::memory_order_release);
        }
        claimed_evicts.clear();
    };
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        for (size_t g = 0; g < groups_.size(); ++g) {
            const GroupState & gs = *groups_[g];
            const uint32_t tgt = targets[g];
            if (!gs.active) {
                if (tgt != 0) {
                    restore_claimed_evicts();
                    if (err_out) { *err_out = "cannot elastically grow inactive ExpertCache group"; }
                    return false;
                }
                continue;
            }
            if (tgt > gs.allocated_cap) {
                restore_claimed_evicts();
                if (err_out) { *err_out = "elastic target exceeds fixed-address allocated_cap"; }
                return false;
            }
            const uint32_t gs_cap = gs.capacity.load(std::memory_order_acquire);
            if (tgt < gs_cap) {
                for (uint32_t j = tgt; j < gs_cap; ++j) {
                    const uint32_t si = gs.slot_base + j;
                    if (si >= slots_count_) { continue; }
                    if (is_queued_locked(si)) { continue; }
                    SlotEntry & s = slots_[si];
                    uint8_t cur = s.state.load(std::memory_order_acquire);
                    const uint32_t rc = s.refcount.load(std::memory_order_acquire);
                    if (rc > 0 ||
                        (cur != static_cast<uint8_t>(ExpertSlotState::Ready) &&
                         cur != static_cast<uint8_t>(ExpertSlotState::Free))) {
                        restore_claimed_evicts();
                        if (err_out) { *err_out = "elastic shrink blocked by pinned or promoting expert slot"; }
                        return false;
                    }
                    if (!s.state.compare_exchange_strong(
                            cur, static_cast<uint8_t>(ExpertSlotState::Evicting),
                            std::memory_order_acq_rel, std::memory_order_acquire)) {
                        restore_claimed_evicts();
                        if (err_out) { *err_out = "elastic shrink blocked by concurrent slot transition"; }
                        return false;
                    }
                    if (s.refcount.load(std::memory_order_acquire) > 0u) {
                        s.state.store(cur, std::memory_order_release);
                        restore_claimed_evicts();
                        if (err_out) { *err_out = "elastic shrink blocked by concurrent slot acquire"; }
                        return false;
                    }
                    claimed_evicts.emplace_back(si, cur);
                }
            }
        }
    }

    // Phase 2: Execute ALL group grows first (retiring pending fences before borrow; rollback on failure).
    std::vector<std::pair<size_t, std::vector<GlmChunkHandle>>> borrowed_rollback;
    auto rollback_grows = [&]() {
        for (auto & [rg, rhandles] : borrowed_rollback) {
            GroupState & rgs = *groups_[rg];
            for (const auto & ch : rhandles) {
                if (glm_coord_->begin_reclaim_ec_chunk(ch, 0u) == GlmStatus::Ok) {
                    if (glm_coord_->finish_reclaim_after_fence(ch) == GlmStatus::ErrFencePending) {
                        rgs.pending_reclaim_handles.push_back(ch);
                    }
                }
                if (!rgs.elastic_handles.empty()) { rgs.elastic_handles.pop_back(); }
                if (rgs.capacity.load(std::memory_order_acquire) > 0u) {
                    rgs.capacity.fetch_sub(1u, std::memory_order_acq_rel);
                }
            }
        }
        restore_claimed_evicts();
    };
    for (size_t g = 0; g < groups_.size(); ++g) {
        GroupState & gs = *groups_[g];
        const uint32_t gs_cap = gs.capacity.load(std::memory_order_acquire);
        if (!gs.active || targets[g] <= gs_cap) { continue; }
        if (!retire_pending_reclaim_handles(gs, true) && glm_coord_->is_bipolar_physical()) {
            rollback_grows();
            if (err_out) { *err_out = "pending EC reclaim fence blocks bipolar grow"; }
            return false;
        }
        const uint32_t need = targets[g] - gs_cap;
        std::vector<GlmChunkHandle> leased;
        const GlmStatus gst = glm_coord_->is_bipolar_physical()
            ? glm_coord_->borrow_ec_slots_bipolar(need, static_cast<int32_t>(g), false, &leased)
            : glm_coord_->borrow_for_expert_cache(need, static_cast<int32_t>(g), &leased);
        if (gst != GlmStatus::Ok) {
            rollback_grows();
            if (err_out) { *err_out = std::string("GLM borrow failed during elastic grow: ") + glm_status_name(gst); }
            return false;
        }
        gs.elastic_handles.insert(gs.elastic_handles.end(), leased.begin(), leased.end());
        borrowed_rollback.emplace_back(g, std::move(leased));
        gs.capacity.store(targets[g], std::memory_order_release);
    }

    // Phase 3: Execute ALL group shrinks (purge queued promos, sync slot events outside promo_mu_).
    for (size_t g = 0; g < groups_.size(); ++g) {
        GroupState & gs = *groups_[g];
        const uint32_t old_cap = gs.capacity.load(std::memory_order_acquire);
        if (!gs.active || targets[g] >= old_cap) { continue; }
        const uint32_t tgt = targets[g];
        const uint32_t drop_n = old_cap - tgt;
        {
            std::lock_guard<std::mutex> lk(promo_mu_);
            (void)purge_queued_promos_for_range_locked(gs.slot_base + tgt, gs.slot_base + old_cap);
        }
        for (uint32_t j = tgt; j < old_cap; ++j) {
            const uint32_t si = gs.slot_base + j;
            SlotEntry & s = slots_[si];
            wait_slot_use_complete(s);
            const int32_t sl = s.layer.load(std::memory_order_acquire);
            const int32_t se = s.expert_id.load(std::memory_order_acquire);
            if (sl >= 0 && se >= 0) {
                const size_t idx = pair_index(sl, se);
                if (lookup_ && idx < total_lookup_entries_) {
                    int32_t cur = static_cast<int32_t>(si);
                    lookup_[idx].compare_exchange_strong(cur, -1, std::memory_order_acq_rel);
                }
                s.layer.store(-1, std::memory_order_release);
                s.expert_id.store(-1, std::memory_order_release);
            }
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
        }
        const uint32_t to_rel = std::min<uint32_t>(drop_n, static_cast<uint32_t>(gs.elastic_handles.size()));
        for (uint32_t k = 0; k < to_rel; ++k) {
            const GlmChunkHandle ch = gs.elastic_handles.back();
            gs.elastic_handles.pop_back();
            if (glm_coord_->begin_reclaim_ec_chunk(ch, 0u) == GlmStatus::Ok) {
                if (glm_coord_->finish_reclaim_after_fence(ch) == GlmStatus::ErrFencePending) {
                    gs.pending_reclaim_handles.push_back(ch);
                }
            }
        }
        gs.capacity.store(tgt, std::memory_order_release);
        evictions_.fetch_add(drop_n, std::memory_order_relaxed);
        gs.evictions.fetch_add(drop_n, std::memory_order_relaxed);
    }

    // Phase 4: Recompute metadata, resident/capacity totals, free lists, and arena generation.
    uint32_t new_total_cap = 0, new_resident_total = 0;
    uint64_t new_vram_bytes = 0;
    for (size_t g = 0; g < groups_.size(); ++g) {
        GroupState & gs = *groups_[g];
        if (!gs.active) { continue; }
        const uint32_t gs_cap = gs.capacity.load(std::memory_order_acquire);
        uint32_t res_g = 0;
        for (uint32_t j = 0; j < gs_cap; ++j) {
            const auto st = static_cast<ExpertSlotState>(slots_[gs.slot_base + j].state.load(std::memory_order_acquire));
            if (st == ExpertSlotState::Ready || st == ExpertSlotState::InUse) { res_g++; }
        }
        gs.resident_slots.store(res_g, std::memory_order_release);
        uint64_t g_vram = gs.arena_vram_bytes.load(std::memory_order_acquire);
        if (!owns_arena_buf_) {
            g_vram = static_cast<uint64_t>(gs_cap) * slot_bytes_;
            gs.arena_vram_bytes.store(g_vram, std::memory_order_release);
        }
        new_vram_bytes += g_vram;
        new_resident_total += res_g;
        new_total_cap += gs_cap;
    }
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        capacity_slots_.store(new_total_cap, std::memory_order_release);
        sync_meta_and_shadow_after_resize();
        rebuild_free_slots_locked();
    }
    resident_slots_.store(new_resident_total, std::memory_order_release);
    if (!owns_arena_buf_) { arena_vram_bytes_.store(new_vram_bytes, std::memory_order_release); }
    status_reason_.store("elastic_resized", std::memory_order_release);

    const bool cap_zero_flip = (prev_total_cap == 0u) != (new_total_cap == 0u);
    const uint64_t new_bucket = glm_coord_->graph_bucket_epoch();
    if (cap_zero_flip || new_bucket != prev_bucket || new_bucket != last_glm_bucket_epoch_) {
        last_glm_bucket_epoch_ = new_bucket;
        arena_generation_.fetch_add(1u, std::memory_order_acq_rel);
    }
    glm_coord_->record_elastic_resize_latency_us(now_us_ec_el() - t0);
    return true;
}

bool ExpertCache::reclaim_elastic_slots_for_kv(uint32_t needed_chunks) {
    std::lock_guard<std::mutex> elastic_lk(elastic_op_mu_);
    if (needed_chunks == 0 || !glm_coord_ || !glm_coord_->is_initialized() || !slots_) {
        return false;
    }
    ScopedPromoPause pause(*this);
    const uint64_t t0 = now_us_ec_el();
    uint32_t reclaimed = 0;
    uint32_t retired_total = 0;
    bool state_dirty = false;
    bool cap_changed = false;
    const uint64_t prev_bucket = glm_coord_->graph_bucket_epoch();
    const uint32_t prev_total_cap = capacity_slots_.load(std::memory_order_acquire);

    for (auto & gp : groups_) {
        if (!gp || !gp->active) { continue; }
        // Unconditionally retire pending handles even when elastic_handles is empty (P0-B).
        uint32_t ret_g = 0;
        (void)retire_pending_reclaim_handles(*gp, false, &ret_g);
        if (ret_g > 0) {
            retired_total += ret_g;
            state_dirty = true;
        }
        if (gp->elastic_handles.empty()) { continue; }
        while (reclaimed < needed_chunks && !gp->elastic_handles.empty()) {
            const uint32_t gp_cap = gp->capacity.load(std::memory_order_acquire);
            if (gp_cap == 0u) { break; }
            const uint32_t tail_si = gp->slot_base + (gp_cap - 1u);
            if (tail_si >= slots_count_) { break; }
            {
                std::lock_guard<std::mutex> lk(promo_mu_);
                if (purge_queued_promos_for_range_locked(tail_si, tail_si + 1u) > 0) {
                    state_dirty = true;
                }
            }
            SlotEntry & s = slots_[tail_si];
            uint8_t cur = s.state.load(std::memory_order_acquire);
            if (s.refcount.load(std::memory_order_acquire) > 0u ||
                (cur != static_cast<uint8_t>(ExpertSlotState::Ready) &&
                 cur != static_cast<uint8_t>(ExpertSlotState::Free))) {
                break; // Never steal pinned or active expert slots.
            }
            if (!s.state.compare_exchange_strong(
                    cur, static_cast<uint8_t>(ExpertSlotState::Evicting),
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
            if (s.refcount.load(std::memory_order_acquire) > 0u) {
                s.state.store(cur, std::memory_order_release);
                break;
            }
            wait_slot_use_complete(s);
            const GlmChunkHandle ch = gp->elastic_handles.back();
            if (glm_coord_->begin_reclaim_ec_chunk(ch, 0u) != GlmStatus::Ok) {
                s.state.store(cur, std::memory_order_release);
                break;
            }
            const GlmStatus fst = glm_coord_->finish_reclaim_after_fence(ch);
            if (fst != GlmStatus::Ok && fst != GlmStatus::ErrFencePending) {
                s.state.store(cur, std::memory_order_release);
                break;
            }
            // For BOTH Ok and ErrFencePending: unlink from lookup, clear slot metadata, drop capacity,
            // and keep freelist/epoch consistent so pending-reclaim slots are never re-accessed (P0-B).
            const int32_t sl = s.layer.load(std::memory_order_acquire);
            const int32_t se = s.expert_id.load(std::memory_order_acquire);
            if (sl >= 0 && se >= 0 && lookup_) {
                const size_t idx = pair_index(sl, se);
                if (idx < total_lookup_entries_) {
                    int32_t cur = static_cast<int32_t>(tail_si);
                    lookup_[idx].compare_exchange_strong(cur, -1, std::memory_order_acq_rel);
                }
                s.layer.store(-1, std::memory_order_release);
                s.expert_id.store(-1, std::memory_order_release);
            }
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            gp->elastic_handles.pop_back();
            gp->capacity.fetch_sub(1u, std::memory_order_acq_rel);
            evictions_.fetch_add(1u, std::memory_order_relaxed);
            gp->evictions.fetch_add(1u, std::memory_order_relaxed);
            cap_changed = true;
            state_dirty = true;
            if (fst == GlmStatus::ErrFencePending) {
                gp->pending_reclaim_handles.push_back(ch);
                break; // Memory is NOT reusable until fence completes.
            }
            reclaimed++;
        }
    }
    if (state_dirty || cap_changed || retired_total > 0) {
        uint32_t new_cap = 0, new_res = 0;
        uint64_t new_vram = 0;
        for (auto & gp : groups_) {
            if (!gp || !gp->active) { continue; }
            const uint32_t gp_cap = gp->capacity.load(std::memory_order_acquire);
            new_cap += gp_cap;
            uint32_t rg = 0;
            for (uint32_t j = 0; j < gp_cap; ++j) {
                const auto st = static_cast<ExpertSlotState>(slots_[gp->slot_base + j].state.load(std::memory_order_acquire));
                if (st == ExpertSlotState::Ready || st == ExpertSlotState::InUse) { rg++; }
            }
            gp->resident_slots.store(rg, std::memory_order_release);
            uint64_t g_vram = gp->arena_vram_bytes.load(std::memory_order_acquire);
            if (!owns_arena_buf_) {
                g_vram = static_cast<uint64_t>(gp_cap) * slot_bytes_;
                gp->arena_vram_bytes.store(g_vram, std::memory_order_release);
            }
            new_vram += g_vram;
            new_res += rg;
        }
        {
            std::lock_guard<std::mutex> lk(promo_mu_);
            capacity_slots_.store(new_cap, std::memory_order_release);
            sync_meta_and_shadow_after_resize();
            rebuild_free_slots_locked();
        }
        resident_slots_.store(new_res, std::memory_order_release);
        if (!owns_arena_buf_) { arena_vram_bytes_.store(new_vram, std::memory_order_release); }
        const bool cap_zero_flip = (prev_total_cap == 0u) != (new_cap == 0u);
        const uint64_t new_bucket = glm_coord_->graph_bucket_epoch();
        if (cap_zero_flip || new_bucket != prev_bucket || new_bucket != last_glm_bucket_epoch_) {
            last_glm_bucket_epoch_ = new_bucket;
            arena_generation_.fetch_add(1u, std::memory_order_acq_rel);
        }
        if (cap_changed) {
            glm_coord_->record_elastic_resize_latency_us(now_us_ec_el() - t0);
        }
    }
    return (reclaimed > 0u) || (retired_total > 0u);
}

} // namespace zwaan::native
