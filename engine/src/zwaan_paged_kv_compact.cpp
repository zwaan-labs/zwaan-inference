// Zwaan Native Paged KV Cache — SWA Page Reclamation & Safe Idle Hole Compaction (Z7.2a / #30).
// Zero llama.cpp dependencies, zero GGML patches, zero C ABI changes.

#include "zwaan_paged_kv.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native {

namespace {

inline bool set_err_c(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

} // namespace

uint32_t PagedKvCache::seq_swa_evicted_blocks(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max ||
        !seqs_[static_cast<size_t>(seq_id)].active) {
        return 0u;
    }
    return seqs_[static_cast<size_t>(seq_id)].swa_evicted_blocks;
}

uint32_t PagedKvCache::reclaim_swa_blocks_locked(int32_t seq_id) {
    if (!allocated_ || !swa_reclaim_active_ || cfg_.sliding_window <= 0) {
        return 0u;
    }
    const int32_t s_lo = (seq_id == -1) ? 0 : seq_id;
    const int32_t s_hi = (seq_id == -1) ? cfg_.n_seq_max : (seq_id + 1);
    if (s_lo < 0 || s_hi > cfg_.n_seq_max || s_lo >= s_hi) {
        return 0u;
    }

    uint32_t total_reclaimed = 0u;
    const int64_t bs = static_cast<int64_t>(cfg_.block_size);
    const int64_t win = cfg_.sliding_window;

    for (int32_t s = s_lo; s < s_hi; ++s) {
        SeqState & sq = seqs_[static_cast<size_t>(s)];
        if (!sq.active || sq.n_used <= 0) { continue; }
        const int64_t max_pos = static_cast<int64_t>(sq.n_used) - 1;
        // Strict window boundary: block [lb*bs, (lb+1)*bs - 1] is strictly outside
        // when pos + block_size <= max_pos - swa_window.
        while (sq.swa_evicted_blocks < sq.blocks.size()) {
            const uint32_t lb = sq.swa_evicted_blocks;
            const int64_t b_start = static_cast<int64_t>(lb) * bs;
            if (b_start + bs > max_pos - win) {
                break;
            }
            const BlockHandle h = sq.blocks[lb];
            if (!h.valid()) {
                sq.swa_evicted_blocks += 1u;
                continue;
            }
            PagedKvStatus st = PagedKvStatus::Ok;
            const BlockEntry * b = lookup_block_locked(h, st);
            if (!b) {
                break;
            }
            // Keep evicted range a contiguous prefix [0..swa_evicted_blocks): stop at pinned/migrating block.
            if (b->exec_pins > 0 || b->mig_pending) {
                break;
            }
            // Do not disturb a block still referenced by another sequence if caller holds unique SWA lifetime,
            // Wait: dropping this sequence's reference keeps other holders intact and only frees on ref_count==0.
            // If sealed & last ref, unindex explicitly so pure-SWA slot is immediately recycled back to free pool.
            const bool last_ref = (b->ref_count == 1u);
            if (last_ref && b->sealed_prefix) {
                unindex_prefix_locked(h.id);
                blocks_[h.id].sealed_prefix = false;
            }
            if (release_block_locked(h, nullptr) != PagedKvStatus::Ok) {
                break;
            }
            sq.blocks[lb] = BlockHandle{};
            sq.swa_evicted_blocks += 1u;
            counters_.swa_blocks_reclaimed += 1u;
            total_reclaimed += 1u;
        }
    }
    return total_reclaimed;
}

uint32_t PagedKvCache::reclaim_swa_blocks(int32_t seq_id) {
    std::lock_guard<std::mutex> lk(mu_);
    return reclaim_swa_blocks_locked(seq_id);
}

PagedKvStatus PagedKvCache::compact_tier(
        KvTier        tier,
        uint32_t      max_moves,
        uint32_t *    out_moved,
        std::string * err_out) {
    if (out_moved) { *out_moved = 0u; }
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) {
        set_err_c(err_out, "paged KV cache not allocated");
        return PagedKvStatus::InvalidArgument;
    }
    if (tier == KvTier::Gpu && !has_gpu_) {
        set_err_c(err_out, "GPU tier unavailable");
        return PagedKvStatus::Unsupported;
    }
    const bool glm_tracked = (glm_coord_ && glm_coord_->is_initialized() && tier == glm_tracked_tier_);
    if (glm_tracked && !glm_coord_->is_bipolar_physical()) {
        set_err_c(err_out, "compaction unsupported on non-bipolar GLM tracked tier");
        return PagedKvStatus::Unsupported;
    }
    TierSlab & s = slab(tier);
    if (s.total_blocks == 0 || max_moves == 0) {
        return PagedKvStatus::Ok;
    }

    // Collect free physical slots ascending (low targets).
    std::vector<uint32_t> free_slots;
    for (uint32_t slot = 0; slot < s.total_blocks; ++slot) {
        if (!s.slot_used[slot]) {
            free_slots.push_back(slot);
        }
    }
    if (free_slots.empty()) {
        return PagedKvStatus::Ok;
    }

    // Collect movable unpinned, non-migrating occupied blocks descending by slot_index (tail-first).
    std::vector<uint32_t> movable;
    for (uint32_t id = 0; id < static_cast<uint32_t>(blocks_.size()); ++id) {
        const BlockEntry & b = blocks_[id];
        if (b.state == BlockState::Free || b.tier != tier) { continue; }
        if (b.exec_pins > 0 || b.mig_pending || b.state == BlockState::Migrating) { continue; }
        if (glm_tracked && (!b.glm_chunk.valid() || glm_coord_->is_chunk_fence_busy(b.glm_chunk))) {
            continue;
        }
        movable.push_back(id);
    }
    std::sort(movable.begin(), movable.end(), [&](uint32_t a, uint32_t c) {
        return blocks_[a].slot_index > blocks_[c].slot_index;
    });

    uint32_t moved = 0u;
    size_t free_idx = 0u;
    auto flush_moved_state = [&]() {
        if (moved > 0u) {
            s.free_slots.clear();
            for (uint32_t slot = 0u; slot < s.total_blocks; ++slot) {
                if (!s.slot_used[slot]) { s.free_slots.push_back(slot); }
            }
            std::make_heap(s.free_slots.begin(), s.free_slots.end(), std::greater<uint32_t>{});
            ++layout_epoch_;
        }
        if (out_moved) { *out_moved = moved; }
    };
    for (uint32_t id : movable) {
        if (moved >= max_moves || free_idx >= free_slots.size()) { break; }
        BlockEntry & b = blocks_[id];
        const uint32_t dst_slot = free_slots[free_idx];
        const uint32_t src_slot = b.slot_index;
        if (dst_slot >= src_slot) {
            // Remaining blocks are already packed tightly at or below lowest free slot.
            break;
        }
        GlmChunkHandle dst_glm{};
        if (glm_tracked) {
            if (!glm_acquire_slot_lease_locked(tier, dst_slot, -1, dst_glm, err_out)) {
                flush_moved_state();
                return PagedKvStatus::OutOfMemory;
            }
        }
        const uint32_t n_rows = std::min(b.valid_tokens, cfg_.block_size);
        if (n_rows > 0) {
            std::string cerr;
            const PagedKvStatus cst = copy_all_layers_locked(
                tier, src_slot, tier, dst_slot, n_rows, /*async_transfer=*/false, nullptr, &cerr);
            if (cst != PagedKvStatus::Ok) {
                glm_release_chunk_locked(dst_glm);
                set_err_c(err_out, "compaction copy failed: " + cerr);
                flush_moved_state();
                return cst;
            }
            if (cfg_.enable_checksums && b.has_checksum) {
                BlockEntry probe = b;
                probe.slot_index = dst_slot;
                const uint64_t actual = compute_checksum_locked(probe);
                if (actual != b.checksum) {
                    glm_release_chunk_locked(dst_glm);
                    set_err_c(err_out, "compaction checksum mismatch; source slot preserved");
                    flush_moved_state();
                    return PagedKvStatus::IntegrityMismatch;
                }
            }
            if (aux_mirror_.copy_slots &&
                !mirror_aux_slots_locked(tier, src_slot, dst_slot, n_rows, &cerr)) {
                glm_release_chunk_locked(dst_glm);
                set_err_c(err_out, "compaction auxiliary slot copy failed: " + cerr);
                flush_moved_state();
                return PagedKvStatus::InternalError;
            }
        }
        // Atomic logical-to-physical relink: preserve BlockHandle, refs, prefix seals, and GLM lease.
        if (glm_tracked) {
            if (b.state == BlockState::SharedImmutable) {
                (void)glm_coord_->promote_kv_shared(dst_glm);
            }
            glm_on_free_block_locked(b);
            b.glm_chunk = dst_glm;
        }
        s.slot_used[dst_slot] = true;
        s.slot_used[src_slot] = false;
        b.slot_index = dst_slot;
        b.last_access_tick = ++tick_;
        counters_.compacted_blocks += 1u;
        counters_.compacted_bytes += static_cast<uint64_t>(n_rows) * row_bytes_all_layers_;
        ++free_idx;
        ++moved;
    }

    flush_moved_state();
    return PagedKvStatus::Ok;
}

} // namespace zwaan::native
