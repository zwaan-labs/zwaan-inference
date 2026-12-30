// Zwaan Native GLM Tier-B/C Fence Synchronization & Speculative Transaction Control (ZAEF R4.2).
// Split from zwaan_glm_elastic.cpp to stay well below the 1000-line ceiling and isolate
// cross-stream fence/event lifetime from chunk lease allocation.

#include "zwaan_glm_elastic.h"

#include <algorithm>
#include <vector>

namespace zwaan::native {

GlmStatus GlmElasticCoordinator::record_stream_fence(
        const GlmChunkHandle & h,
        uint32_t               stream_id,
        uint64_t               fence_seq,
        ggml_backend_t         producer_stream) {
    bool need_fallback_sync = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        GlmChunkMeta * c = get_live_locked(h);
        if (!c) { return GlmStatus::ErrStaleGeneration; }
        const bool fence_busy = c->fence_active &&
            (c->pending_fence_seq > c->completed_fence_seq || c->event_pending);
        if (fence_busy && c->last_stream_id != stream_id) {
            return GlmStatus::ErrCrossStreamHazard;
        }
        if (!fence_busy && c->last_stream_id != stream_id) {
            c->pending_fence_seq   = 0;
            c->completed_fence_seq = 0;
            c->event_recorded_seq  = 0;
        }
        c->last_stream_id    = stream_id;
        c->pending_fence_seq = std::max(c->pending_fence_seq, fence_seq);
        c->fence_gen         = c->generation;
        c->fence_active      = (fence_seq > 0 || c->event_pending);
        if (producer_stream) {
            if (gpu_dev_ && dev_supports_events_ && !c->event_sync_inflight) {
                if (!c->fence_event) {
                    c->fence_event = ggml_backend_event_new(gpu_dev_);
                }
                if (c->fence_event) {
                    ggml_backend_event_record(c->fence_event, producer_stream);
                    c->event_recorded_seq = fence_seq;
                    c->event_pending      = true;
                    c->fence_active       = true;
                    c->fence_gen          = c->generation;
                } else {
                    need_fallback_sync = true;
                }
            } else {
                need_fallback_sync = true;
            }
        }
    }
    if (need_fallback_sync && producer_stream) {
        // Synchronize producer outside mu_ whenever backend events are unavailable/null
        // or a prior poll_reclaim_fences(true) is synchronizing c->fence_event.
        ggml_backend_synchronize(producer_stream);
        std::lock_guard<std::mutex> lk(mu_);
        if (GlmChunkMeta * c = get_live_locked(h)) {
            if (c->last_stream_id == stream_id && c->fence_gen == c->generation) {
                if (!c->event_sync_inflight && c->event_recorded_seq <= fence_seq) {
                    c->event_pending = false;
                }
                if (fence_seq > c->completed_fence_seq) {
                    c->completed_fence_seq = fence_seq;
                }
                if (!c->event_pending && c->completed_fence_seq >= c->pending_fence_seq) {
                    c->fence_active = false;
                }
            }
        }
    }
    return GlmStatus::Ok;
}

void GlmElasticCoordinator::complete_fence(uint32_t stream_id, uint64_t fence_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    if (stream_id >= stream_completed_seq_.size()) {
        stream_completed_seq_.resize(static_cast<size_t>(stream_id) + 1u, 0);
    }
    stream_completed_seq_[stream_id] = std::max(stream_completed_seq_[stream_id], fence_seq);
    for_each_slot_locked([&](GlmChunkMeta & c) {
        // Only advance fences on live slots matching both stream_id and generation (no Free poisoning).
        if (c.state != GlmChunkState::Free && c.fence_active &&
            c.last_stream_id == stream_id && c.fence_gen == c.generation) {
            if (fence_seq > c.completed_fence_seq) {
                c.completed_fence_seq = fence_seq;
            }
            if (c.completed_fence_seq >= c.pending_fence_seq && !c.event_pending) {
                c.fence_active = false;
            }
        }
    });
}

uint32_t GlmElasticCoordinator::poll_reclaim_fences(bool sync_pending) {
    struct SyncSnap {
        bool                 is_ec        = false;
        uint32_t             idx          = 0;
        uint32_t             gen          = 0;
        uint64_t             recorded_seq = 0;
        ggml_backend_event_t ev           = nullptr;
    };
    if (sync_pending) {
        std::vector<SyncSnap> snaps;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (bipolar_active_.load(std::memory_order_acquire)) {
                for (uint32_t i = 0; i < bipolar_kv_slots_.size(); ++i) {
                    auto & c = bipolar_kv_slots_[i];
                    if (c.state == GlmChunkState::ReclaimingFenceWait &&
                        c.event_pending && c.fence_event && !c.event_sync_inflight) {
                        c.event_sync_inflight = true;
                        active_event_syncs_++;
                        snaps.push_back({false, i, c.generation, c.event_recorded_seq, c.fence_event});
                    }
                }
                for (uint32_t i = 0; i < bipolar_ec_slots_.size(); ++i) {
                    auto & c = bipolar_ec_slots_[i];
                    if (c.state == GlmChunkState::ReclaimingFenceWait &&
                        c.event_pending && c.fence_event && !c.event_sync_inflight) {
                        c.event_sync_inflight = true;
                        active_event_syncs_++;
                        snaps.push_back({true, i, c.generation, c.event_recorded_seq, c.fence_event});
                    }
                }
            } else {
                for (uint32_t i = 0; i < chunks_.size(); ++i) {
                    auto & c = chunks_[i];
                    if (c.state == GlmChunkState::ReclaimingFenceWait &&
                        c.event_pending && c.fence_event && !c.event_sync_inflight) {
                        c.event_sync_inflight = true;
                        active_event_syncs_++;
                        snaps.push_back({false, i, c.generation, c.event_recorded_seq, c.fence_event});
                    }
                }
            }
        }
        for (const auto & sn : snaps) {
            // Synchronize GPU event OUTSIDE mu_ to avoid blocking concurrent threads.
            // destroy() waits until active_event_syncs_ == 0 before freeing fence_event or vectors.
            ggml_backend_event_synchronize(sn.ev);
        }
        if (!snaps.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto & sn : snaps) {
                GlmChunkMeta * c = nullptr;
                if (bipolar_active_.load(std::memory_order_acquire)) {
                    auto & vec = sn.is_ec ? bipolar_ec_slots_ : bipolar_kv_slots_;
                    if (sn.idx < vec.size()) { c = &vec[sn.idx]; }
                } else if (!sn.is_ec && sn.idx < chunks_.size()) {
                    c = &chunks_[sn.idx];
                }
                if (c) {
                    c->event_sync_inflight = false;
                }
                if (active_event_syncs_ > 0u) {
                    active_event_syncs_--;
                }
                if (c && c->generation == sn.gen && c->fence_gen == sn.gen &&
                    c->state == GlmChunkState::ReclaimingFenceWait) {
                    if (c->event_recorded_seq == sn.recorded_seq) {
                        c->event_pending = false;
                    }
                    c->completed_fence_seq = std::max(c->completed_fence_seq, sn.recorded_seq);
                    if (!c->event_pending && c->completed_fence_seq >= c->pending_fence_seq) {
                        c->fence_active = false;
                    }
                }
            }
            if (active_event_syncs_ == 0u) {
                fence_sync_cv_.notify_all();
            }
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t recycled = 0;
    for_each_slot_locked([&](GlmChunkMeta & c) {
        if (c.state != GlmChunkState::ReclaimingFenceWait) { return; }
        if (c.event_sync_inflight) { return; }
        if (!c.event_pending && c.pending_fence_seq <= c.completed_fence_seq && !fault_.force_fence_pending) {
            recycle_chunk_locked(c);
            recycled++;
        }
    });
    if (recycled > 0) { update_graph_bucket_epoch_locked(); }
    return recycled;
}

GlmStatus GlmElasticCoordinator::begin_spec_tx(
        uint64_t                      tx_epoch,
        uint32_t                      shadow_chunks,
        std::vector<GlmChunkHandle> * out) {
    if (tx_epoch == 0 || !out) { return GlmStatus::ErrInvalidArgument; }
    std::lock_guard<std::mutex> lk(mu_);
    if (cancelled_.load(std::memory_order_acquire)) { return GlmStatus::ErrCancelled; }
    if (active_tx_epoch_ != 0) { return GlmStatus::ErrSpecTxActive; }
    if (bipolar_active_.load(std::memory_order_acquire)) {
        if (shadow_chunks > 0) {
            return GlmStatus::ErrInvalidTransition; // Shadow chunks unsupported in bipolar physical slab mode.
        }
        out->clear();
        active_tx_epoch_ = tx_epoch;
        return GlmStatus::Ok;
    }
    if (count_state_locked(GlmChunkState::Free) < shadow_chunks) {
        alloc_failures_++;
        return GlmStatus::ErrOutOfChunks;
    }
    out->clear();
    out->reserve(shadow_chunks);
    for (uint32_t i = 0; i < shadow_chunks; ++i) {
        const int32_t idx = find_free_index_locked();
        if (idx < 0) { break; }
        auto & c = chunks_[static_cast<size_t>(idx)];
        c.state              = GlmChunkState::SpecTxShadow;
        c.ref_count          = 1;
        c.exec_pins          = 0;
        c.speculative_suffix = false;
        c.tx_epoch           = tx_epoch;
        reset_chunk_fence_locked(c);
        out->push_back({static_cast<uint32_t>(idx), c.generation});
    }
    active_tx_epoch_ = tx_epoch;
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::commit_spec_tx(uint64_t tx_epoch) {
    std::lock_guard<std::mutex> lk(mu_);
    if (active_tx_epoch_ == 0 || tx_epoch != active_tx_epoch_) {
        return GlmStatus::ErrInvalidTransition;
    }
    for (const auto & c : chunks_) {
        if (c.state == GlmChunkState::SpecTxShadow && c.tx_epoch == tx_epoch && c.exec_pins > 0) {
            return GlmStatus::ErrLiveKvPinned;
        }
    }
    for_each_slot_locked([&](GlmChunkMeta & c) {
        if (c.state == GlmChunkState::KvLivePrivate && c.speculative_suffix && c.tx_epoch == tx_epoch) {
            c.speculative_suffix = false;
            c.tx_epoch           = 0;
        } else if (c.state == GlmChunkState::SpecTxShadow && c.tx_epoch == tx_epoch) {
            if (c.event_pending || c.pending_fence_seq > c.completed_fence_seq || fault_.force_fence_pending) {
                c.state = GlmChunkState::ReclaimingFenceWait;
            } else {
                recycle_chunk_locked(c);
            }
        }
    });
    active_tx_epoch_ = 0;
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::rollback_spec_tx(uint64_t tx_epoch) {
    std::lock_guard<std::mutex> lk(mu_);
    if (active_tx_epoch_ == 0 || tx_epoch != active_tx_epoch_) {
        return GlmStatus::ErrInvalidTransition;
    }
    bool pinned = false;
    bool migrating = false;
    for_each_slot_locked([&](const GlmChunkMeta & c) {
        if (c.tx_epoch != tx_epoch) { return; }
        if (c.state == GlmChunkState::SpecTxShadow ||
            (c.state == GlmChunkState::KvLivePrivate && c.speculative_suffix)) {
            if (c.exec_pins > 0) { pinned = true; }
            if (c.mig_pending)   { migrating = true; }
        }
    });
    if (pinned)    { return GlmStatus::ErrLiveKvPinned; }
    if (migrating) { return GlmStatus::ErrMigratingBlock; }
    for_each_slot_locked([&](GlmChunkMeta & c) {
        if (c.tx_epoch != tx_epoch) { return; }
        if (c.state == GlmChunkState::SpecTxShadow ||
            (c.state == GlmChunkState::KvLivePrivate && c.speculative_suffix)) {
            if (c.event_pending || c.pending_fence_seq > c.completed_fence_seq || fault_.force_fence_pending) {
                c.ref_count = 0;
                c.state     = GlmChunkState::ReclaimingFenceWait;
            } else {
                recycle_chunk_locked(c);
            }
        }
    });
    active_tx_epoch_ = 0;
    return GlmStatus::Ok;
}

} // namespace zwaan::native
