// Zwaan Native Heterogeneous Paged KV Cache — Migration, Eviction & Transactional Batch (Z2.3, Z2.5).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_paged_kv.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace zwaan::native {

namespace {

inline bool set_err(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

} // namespace

void PagedKvCache::set_aux_mirror(const PagedAuxMirrorCallbacks & cb) {
    std::lock_guard<std::mutex> lk(mu_);
    aux_mirror_ = cb;
}

bool PagedKvCache::set_coordinated_aux_cross_tier(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    const bool prev = coordinated_aux_cross_tier_;
    coordinated_aux_cross_tier_ = enabled;
    return prev;
}

bool PagedKvCache::has_tier_coupled_aux_locked() const {
    return aux_mirror_.has_tier_coupled_aux && aux_mirror_.has_tier_coupled_aux(aux_mirror_.user_data);
}

bool PagedKvCache::mirror_aux_slots_locked(
        KvTier        tier,
        uint32_t      src_slot,
        uint32_t      dst_slot,
        uint32_t      n_rows,
        std::string * err_out) {
    if (!aux_mirror_.copy_slots || n_rows == 0 || src_slot == dst_slot) {
        return true;
    }
    if (!aux_mirror_.copy_slots(aux_mirror_.user_data, tier, src_slot, dst_slot, cfg_.block_size, n_rows, err_out)) {
        return false;
    }
    if (aux_mirror_.dirty_flag_out) { *aux_mirror_.dirty_flag_out = true; }
    return true;
}

PagedKvStatus PagedKvCache::migrate_block_locked(
        BlockHandle   h,
        KvTier        dst_tier,
        bool          async_transfer,
        std::string * err_out) {
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->state == BlockState::Migrating && b->mig_pending) {
        set_err(err_out, "block migration already in progress");
        return PagedKvStatus::TransferIncomplete;
    }
    if (b->tier == dst_tier) {
        return PagedKvStatus::Ok;
    }
    if (!coordinated_aux_cross_tier_ && has_tier_coupled_aux_locked()) {
        set_err(err_out, "uncoordinated cross-tier migration denied for tier-coupled auxiliary slab (QSA k-pool); use kv_migrate_seq");
        return PagedKvStatus::Unsupported;
    }
    if (dst_tier == KvTier::Gpu && !has_gpu_) {
        set_err(err_out, "GPU tier unavailable");
        return PagedKvStatus::Unsupported;
    }
    if (slab(dst_tier).total_blocks == 0) {
        set_err(err_out, "destination KV tier has zero blocks");
        return PagedKvStatus::Unsupported;
    }
    if (b->exec_pins > 0) {
        set_err(err_out, "cannot migrate block while execution pin is held");
        return PagedKvStatus::BlockPinned;
    }

    uint32_t dst_slot = 0;
    st = alloc_tier_slot_locked(dst_tier, dst_slot);
    if (st == PagedKvStatus::OutOfMemory && !(dst_tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
        // Guard victim selection against evicting/demoting our own source block during this call.
        b->exec_pins += 1;
        glm_on_pin_locked(*b, true);
        const PagedKvStatus est = evict_or_demote_for_tier_locked(dst_tier, nullptr);
        b->exec_pins -= 1;
        glm_on_pin_locked(*b, false);
        if (est == PagedKvStatus::Ok) {
            st = alloc_tier_slot_locked(dst_tier, dst_slot);
        }
    }
    if (st != PagedKvStatus::Ok) {
        counters_.mig_failures += 1;
        set_err(err_out, "destination tier has no free slots for migration");
        return st;
    }

    const KvTier src_tier = b->tier;
    const uint32_t src_slot = b->slot_index;
    const uint32_t n_valid = b->valid_tokens;
    const BlockState prev_state = b->state;

    // Acquire destination GLM physical lease BEFORE writing destination bytes.
    GlmChunkHandle dst_glm{};
    if (src_tier != glm_tracked_tier_ && dst_tier == glm_tracked_tier_) {
        if (!glm_acquire_slot_lease_locked(dst_tier, dst_slot, -1, dst_glm, err_out)) {
            free_tier_slot_locked(dst_tier, dst_slot);
            counters_.mig_failures += 1;
            return PagedKvStatus::OutOfMemory;
        }
    }

    ggml_backend_event_t ev = nullptr;
    std::string cerr;
    st = copy_all_layers_locked(src_tier, src_slot, dst_tier, dst_slot, n_valid, async_transfer, &ev, &cerr);
    if (st != PagedKvStatus::Ok) {
        glm_release_chunk_locked(dst_glm);
        free_tier_slot_locked(dst_tier, dst_slot);
        counters_.mig_failures += 1;
        set_err(err_out, "migration transfer failed: " + cerr);
        return st;
    }

    b->mig_prev_state    = prev_state;
    b->mig_dst_tier      = dst_tier;
    b->mig_dst_slot      = dst_slot;
    b->mig_dst_glm_chunk = dst_glm;
    b->mig_event         = ev;
    b->mig_pending       = true;
    b->state             = BlockState::Migrating;
    glm_on_migrating_locked(*b, true);

    if (async_transfer && ev != nullptr) {
        return PagedKvStatus::Ok;
    }
    return complete_migration_locked(h, err_out);
}

PagedKvStatus PagedKvCache::complete_migration_locked(BlockHandle h, std::string * err_out) {
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->state != BlockState::Migrating || !b->mig_pending) {
        return PagedKvStatus::Ok;
    }
    if (fault_.skip_transfer_completion) {
        set_err(err_out, "migration transfer completion skipped (incomplete)");
        return PagedKvStatus::TransferIncomplete;
    }
    if (b->mig_event) {
        ggml_backend_event_synchronize(b->mig_event);
        ggml_backend_event_free(b->mig_event);
        b->mig_event = nullptr;
    }

    const KvTier old_tier = b->tier;
    const uint32_t old_slot = b->slot_index;
    const KvTier new_tier = b->mig_dst_tier;
    const uint32_t new_slot = b->mig_dst_slot;

    // Verify destination checksum BEFORE committing tier/slot switch or freeing old_slot.
    if (cfg_.enable_checksums && b->has_checksum) {
        BlockEntry probe = *b;
        probe.tier = new_tier;
        probe.slot_index = new_slot;
        const uint64_t actual = compute_checksum_locked(probe);
        if (actual != b->checksum) {
            glm_release_chunk_locked(b->mig_dst_glm_chunk);
            free_tier_slot_locked(new_tier, new_slot);
            b->state = b->mig_prev_state;
            b->mig_pending = false;
            glm_on_migrating_locked(*b, false);
            counters_.mig_failures += 1;
            set_err(err_out, "post-migration KV checksum mismatch; source block preserved");
            return PagedKvStatus::IntegrityMismatch;
        }
    }
    if (old_tier == new_tier && old_slot != new_slot && aux_mirror_.copy_slots && b->valid_tokens > 0) {
        std::string merr;
        const uint32_t n_rows = std::min(b->valid_tokens, cfg_.block_size);
        if (!mirror_aux_slots_locked(old_tier, old_slot, new_slot, n_rows, &merr)) {
            glm_release_chunk_locked(b->mig_dst_glm_chunk);
            free_tier_slot_locked(new_tier, new_slot);
            b->state = b->mig_prev_state;
            b->mig_pending = false;
            glm_on_migrating_locked(*b, false);
            counters_.mig_failures += 1;
            set_err(err_out, merr.empty() ? "auxiliary slab mirror failed during migration commit" : merr);
            return PagedKvStatus::InternalError;
        }
    }

    // Transfer pre-acquired destination GLM lease into block ownership on commit.
    if (old_tier != glm_tracked_tier_ && new_tier == glm_tracked_tier_) {
        b->glm_chunk = b->mig_dst_glm_chunk;
        b->mig_dst_glm_chunk = {};
        if (b->mig_prev_state == BlockState::SharedImmutable) {
            glm_on_promote_shared_locked(*b);
        }
    } else if (old_tier == glm_tracked_tier_ && new_tier != glm_tracked_tier_) {
        glm_release_chunk_locked(b->mig_dst_glm_chunk);
        glm_on_migrating_locked(*b, false);
        glm_on_free_block_locked(*b);
    } else {
        glm_release_chunk_locked(b->mig_dst_glm_chunk);
        glm_on_migrating_locked(*b, false);
    }
    b->tier        = new_tier;
    b->slot_index  = new_slot;
    b->state       = b->mig_prev_state;
    b->mig_pending = false;
    b->last_access_tick = ++tick_;
    free_tier_slot_locked(old_tier, old_slot);

    const uint64_t bytes = static_cast<uint64_t>(b->valid_tokens) * row_bytes_all_layers_;
    if (new_tier == KvTier::Gpu) { counters_.mig_h2d_count += 1; }
    else                         { counters_.mig_d2h_count += 1; }
    counters_.mig_bytes += bytes;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::migrate_block(BlockHandle h, KvTier dst_tier, bool async_transfer, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return migrate_block_locked(h, dst_tier, async_transfer, err_out);
}

PagedKvStatus PagedKvCache::complete_migration(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return complete_migration_locked(h, err_out);
}

PagedKvStatus PagedKvCache::migrate_seq(int32_t seq_id, KvTier dst_tier, bool async_transfer, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    std::vector<BlockHandle> handles = sq.blocks;
    if (!coordinated_aux_cross_tier_ && has_tier_coupled_aux_locked()) {
        for (const auto & h : handles) {
            if (!h.valid()) { continue; }
            PagedKvStatus lk_st = PagedKvStatus::Ok;
            const BlockEntry * b = lookup_block_locked(h, lk_st);
            if (b && b->tier != dst_tier) {
                set_err(err_out, "uncoordinated cross-tier seq migration denied for tier-coupled auxiliary slab (QSA k-pool); use kv_migrate_seq");
                return PagedKvStatus::Unsupported;
            }
        }
    }
    // Pin already-migrated blocks so evict/demote during later blocks cannot undo earlier ones,
    // and roll back moved/pending blocks on partial failure (including async fallback to sync).
    std::vector<BlockHandle> local_pins;
    std::vector<std::pair<BlockHandle, KvTier>> moved;
    std::vector<std::pair<BlockHandle, KvTier>> pending_async;
    std::unordered_set<uint32_t> seen_ids;
    for (const auto & h : handles) {
        if (!h.valid()) { continue; }
        if (!seen_ids.insert(h.id).second) { continue; }
        PagedKvStatus lk_st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, lk_st);
        if (!b) {
            for (const auto & [ph, orig_tier] : pending_async) {
                (void)orig_tier;
                (void)complete_migration_locked(ph, nullptr);
            }
            for (const auto & p : local_pins) { blocks_[p.id].exec_pins -= 1; glm_on_pin_locked(blocks_[p.id], false); }
            set_err(err_out, paged_kv_status_name(lk_st));
            return lk_st;
        }
        const KvTier prev_tier = b->tier;
        PagedKvStatus st = migrate_block_locked(h, dst_tier, async_transfer, err_out);
        if (st != PagedKvStatus::Ok) {
            // Complete any already-dispatched async block migrations before rolling back so
            // no block is left stranded in Migrating state after migrate_seq fails.
            for (const auto & [ph, orig_tier] : pending_async) {
                if (complete_migration_locked(ph, nullptr) == PagedKvStatus::Ok && orig_tier != dst_tier) {
                    moved.emplace_back(ph, orig_tier);
                }
            }
            for (const auto & p : local_pins) { blocks_[p.id].exec_pins -= 1; glm_on_pin_locked(blocks_[p.id], false); }
            for (auto it = moved.rbegin(); it != moved.rend(); ++it) {
                (void)migrate_block_locked(it->first, it->second, false, nullptr);
            }
            return st;
        }
        if (blocks_[h.id].mig_pending) {
            pending_async.emplace_back(h, prev_tier);
        } else {
            if (prev_tier != dst_tier) {
                moved.emplace_back(h, prev_tier);
            }
            blocks_[h.id].exec_pins += 1;
            glm_on_pin_locked(blocks_[h.id], true);
            local_pins.push_back(h);
        }
    }
    for (const auto & p : local_pins) { blocks_[p.id].exec_pins -= 1; glm_on_pin_locked(blocks_[p.id], false); }
    return PagedKvStatus::Ok;
}

bool PagedKvCache::has_other_seq_tier_mismatch(int32_t seq_id, KvTier target_tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) { return false; }
    for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
        if (s == seq_id) { continue; }
        const SeqState & sq = seqs_[static_cast<size_t>(s)];
        if (!sq.active) { continue; }
        for (const auto & h : sq.blocks) {
            if (!h.valid()) { continue; }
            PagedKvStatus st = PagedKvStatus::Ok;
            const BlockEntry * b = lookup_block_locked(h, st);
            if (b && b->tier != target_tier) {
                return true;
            }
        }
    }
    return false;
}

bool PagedKvCache::seq_block_tiers(int32_t seq_id, std::vector<std::pair<BlockHandle, KvTier>> & out) const {
    std::lock_guard<std::mutex> lk(mu_);
    out.clear();
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        return false;
    }
    std::unordered_set<uint32_t> seen;
    for (const auto & h : seqs_[static_cast<size_t>(seq_id)].blocks) {
        if (!h.valid()) { continue; }
        if (!seen.insert(h.id).second) { continue; }
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, st);
        if (!b) { return false; }
        out.emplace_back(h, b->tier);
    }
    return true;
}

PagedKvStatus PagedKvCache::restore_block_tiers(
        const std::vector<std::pair<BlockHandle, KvTier>> & saved,
        std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) {
        set_err(err_out, "paged KV cache not allocated");
        return PagedKvStatus::InternalError;
    }
    std::vector<BlockHandle> local_pins;
    PagedKvStatus first_err = PagedKvStatus::Ok;
    for (const auto & [h, tier] : saved) {
        PagedKvStatus st = migrate_block_locked(h, tier, false, err_out);
        if (st != PagedKvStatus::Ok) {
            if (first_err == PagedKvStatus::Ok) { first_err = st; }
            continue;
        }
        blocks_[h.id].exec_pins += 1;
        glm_on_pin_locked(blocks_[h.id], true);
        local_pins.push_back(h);
    }
    for (const auto & p : local_pins) { blocks_[p.id].exec_pins -= 1; glm_on_pin_locked(blocks_[p.id], false); }
    return first_err;
}

PagedKvStatus PagedKvCache::verify_block_integrity(BlockHandle h, std::string * err_out) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->state == BlockState::Migrating && b->mig_pending) {
        set_err(err_out, "block migration incomplete");
        return PagedKvStatus::TransferIncomplete;
    }
    if (fault_.corrupt_block_id >= 0 && fault_.corrupt_block_id == static_cast<int32_t>(h.id)) {
        set_err(err_out, "injected block corruption detected");
        return PagedKvStatus::IntegrityMismatch;
    }
    if (cfg_.enable_checksums && b->valid_tokens > 0 && b->has_checksum) {
        if (compute_checksum_locked(*b) != b->checksum) {
            set_err(err_out, "block checksum mismatch");
            return PagedKvStatus::IntegrityMismatch;
        }
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::prepare_batch_write(
        const int32_t *  tokens,
        const int32_t *  seq_ids,
        const int32_t *  positions,
        size_t           n_tokens,
        KvTier           exec_tier,
        PagedBatchPlan & plan) {
    plan = PagedBatchPlan{};
    plan.exec_tier = exec_tier;
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || !tokens || !seq_ids || !positions || n_tokens == 0) {
        plan.error = "invalid arguments to prepare_batch_write";
        plan.status = PagedKvStatus::InvalidArgument;
        return plan.status;
    }
    if (exec_tier == KvTier::Gpu && !has_gpu_) {
        plan.error = "GPU execution tier unavailable";
        plan.status = PagedKvStatus::Unsupported;
        return plan.status;
    }

    // Snapshot all sequences before mutating anything for full transactional rollback.
    plan.saved_seq_n_used.resize(seqs_.size(), 0);
    plan.saved_seq_swa_evicted.resize(seqs_.size(), 0);
    plan.saved_seq_blocks.resize(seqs_.size());
    plan.saved_seq_tokens.resize(seqs_.size());
    for (size_t s = 0; s < seqs_.size(); ++s) {
        plan.saved_seq_n_used[s] = seqs_[s].n_used;
        plan.saved_seq_swa_evicted[s] = seqs_[s].swa_evicted_blocks;
        plan.saved_seq_blocks[s] = seqs_[s].blocks;
        plan.saved_seq_tokens[s] = seqs_[s].token_ids;
    }
    plan.kv_idxs.resize(n_tokens, 0);
    plan.seq_ids.assign(seq_ids, seq_ids + n_tokens);
    plan.positions.assign(positions, positions + n_tokens);
    plan.tokens.assign(tokens, tokens + n_tokens);

    std::unordered_set<uint32_t> saved_valid_ids;
    std::unordered_set<uint32_t> pinned_ids;
    auto record_valid = [&](BlockHandle h) {
        if (saved_valid_ids.insert(h.id).second) {
            plan.saved_block_valid.emplace_back(h, blocks_[h.id].valid_tokens);
        }
    };
    auto pin_once = [&](BlockHandle h) {
        if (pinned_ids.insert(h.id).second) {
            blocks_[h.id].exec_pins += 1;
            glm_on_pin_locked(blocks_[h.id], true);
            plan.pinned_blocks.push_back(h);
        }
    };
    auto fail_plan = [&](PagedKvStatus st, const std::string & msg) -> PagedKvStatus {
        // Inline rollback under mu_ (identical to abort_batch_write).
        for (const auto & ph : plan.pinned_blocks) {
            if (ph.valid() && ph.id < blocks_.size() && blocks_[ph.id].generation == ph.generation && blocks_[ph.id].exec_pins > 0) {
                blocks_[ph.id].exec_pins -= 1;
                glm_on_pin_locked(blocks_[ph.id], false);
            }
        }
        plan.pinned_blocks.clear();
        for (size_t s = 0; s < seqs_.size(); ++s) {
            seqs_[s].n_used = plan.saved_seq_n_used[s];
            seqs_[s].swa_evicted_blocks = plan.saved_seq_swa_evicted[s];
            seqs_[s].blocks = plan.saved_seq_blocks[s];
            seqs_[s].token_ids = plan.saved_seq_tokens[s];
        }
        for (const auto & sv : plan.saved_block_valid) {
            if (sv.first.valid() && sv.first.id < blocks_.size() && blocks_[sv.first.id].generation == sv.first.generation) {
                blocks_[sv.first.id].valid_tokens = sv.second;
            }
        }
        for (const auto & nh : plan.new_allocs) {
            release_block_locked(nh, nullptr);
        }
        plan.new_allocs.clear();
        plan.deferred_releases.clear();
        plan.aborted = true;
        plan.ok = false;
        plan.status = st;
        plan.error = msg;
        if (st == PagedKvStatus::OutOfMemory) { plan.oom = true; }
        if (st == PagedKvStatus::ContextOverflow) { plan.overflow = true; }
        if (st == PagedKvStatus::InactiveSequence) { plan.invalid_seq = true; }
        return st;
    };

    // Track unique active sequences so we promote and pin all their read blocks first,
    // and reject duplicate (seq_id, pos) pairs within a single batch (matching NativeKvCache).
    std::unordered_set<int32_t> batch_seqs;
    std::unordered_set<uint64_t> seen_seq_pos;
    seen_seq_pos.reserve(n_tokens * 2u);
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t sid = seq_ids[i];
        const int32_t pos = positions[i];
        if (sid < 0 || sid >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(sid)].active) {
            return fail_plan(PagedKvStatus::InactiveSequence, "batch references inactive or invalid seq_id");
        }
        if (pos < 0 || pos >= cfg_.n_ctx) {
            return fail_plan(PagedKvStatus::ContextOverflow, "batch position exceeds context window");
        }
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sid)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(pos));
        if (!seen_seq_pos.insert(key).second) {
            return fail_plan(PagedKvStatus::InvalidArgument,
                             "duplicate (seq_id, pos) in paged batch: (" + std::to_string(sid) + ", " + std::to_string(pos) + ")");
        }
        batch_seqs.insert(sid);
    }

    // Ensure every existing block of every sequence in this batch is pinned if already on exec_tier
    // first, preventing promotion of one block from evicting/demoting another block in the same batch.
    for (int32_t sid : batch_seqs) {
        SeqState & sq = seqs_[static_cast<size_t>(sid)];
        for (size_t lb = sq.swa_evicted_blocks; lb < sq.blocks.size(); ++lb) {
            const BlockHandle h = sq.blocks[lb];
            PagedKvStatus st = PagedKvStatus::Ok;
            BlockEntry * b = lookup_block_locked(h, st);
            if (!b) { return fail_plan(st, "sequence holds invalid block handle"); }
            if (b->state == BlockState::Migrating && b->mig_pending) {
                return fail_plan(PagedKvStatus::TransferIncomplete, "cannot execute with incomplete migrating block");
            }
            if (b->tier == exec_tier) {
                pin_once(h);
            }
        }
    }
    for (int32_t sid : batch_seqs) {
        SeqState & sq = seqs_[static_cast<size_t>(sid)];
        for (size_t lb = sq.swa_evicted_blocks; lb < sq.blocks.size(); ++lb) {
            const BlockHandle h = sq.blocks[lb];
            PagedKvStatus st = PagedKvStatus::Ok;
            BlockEntry * b = lookup_block_locked(h, st);
            if (!b) { return fail_plan(st, "sequence holds invalid block handle"); }
            if (b->tier != exec_tier) {
                std::string merr;
                st = migrate_block_locked(h, exec_tier, /*async=*/false, &merr);
                if (st != PagedKvStatus::Ok) {
                    return fail_plan(st, "failed to promote block to exec_tier: " + merr);
                }
                pin_once(h);
            }
        }
    }

    int32_t max_phys_row_seen = 0;
    uint64_t cow_copies_delta = 0;
    uint64_t cow_bytes_delta = 0;
    for (int32_t sid : batch_seqs) {
        const SeqState & sq = seqs_[static_cast<size_t>(sid)];
        for (size_t lb = sq.swa_evicted_blocks; lb < sq.blocks.size(); ++lb) {
            const BlockHandle h = sq.blocks[lb];
            if (!h.valid()) { continue; }
            const BlockEntry & b = blocks_[h.id];
            const int32_t end_row = static_cast<int32_t>((b.slot_index + 1u) * cfg_.block_size);
            if (end_row > max_phys_row_seen) { max_phys_row_seen = end_row; }
        }
    }

    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t sid = seq_ids[i];
        const int32_t pos = positions[i];
        const int32_t tok = tokens[i];
        SeqState & sq = seqs_[static_cast<size_t>(sid)];

        const int32_t evicted_pos = static_cast<int32_t>(sq.swa_evicted_blocks * cfg_.block_size);
        if (pos < evicted_pos) {
            return fail_plan(PagedKvStatus::InvalidArgument, "position evicted by sliding window");
        }
        if (pos < sq.n_used) {
            plan.is_overwrite = true;
        } else if (pos > sq.n_used) {
            return fail_plan(PagedKvStatus::InvalidArgument, "non-contiguous forward position gap in paged batch");
        }

        const uint32_t lb = static_cast<uint32_t>(pos) / cfg_.block_size;
        const uint32_t off = static_cast<uint32_t>(pos) % cfg_.block_size;
        while (sq.blocks.size() <= lb) {
            BlockHandle nh{};
            std::string aerr;
            PagedKvStatus st = allocate_block_locked(exec_tier, nh, &aerr);
            if (st == PagedKvStatus::OutOfMemory && !(exec_tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
                if (evict_or_demote_for_tier_locked(exec_tier, nullptr) == PagedKvStatus::Ok) {
                    st = allocate_block_locked(exec_tier, nh, &aerr);
                }
            }
            if (st != PagedKvStatus::Ok) {
                return fail_plan(st, "paged batch block allocation failed: " + aerr);
            }
            plan.new_allocs.push_back(nh);
            sq.blocks.push_back(nh);
            pin_once(nh);
        }

        BlockHandle target_h = sq.blocks[lb];
        BlockEntry & cur_b = blocks_[target_h.id];
        if (cur_b.state != BlockState::PrivateWritable || cur_b.ref_count > 1) {
            // COW while deferring release of the old shared block until commit_batch_write().
            const BlockHandle old_h = target_h;
            const uint32_t src_slot = cur_b.slot_index;
            const uint32_t n_valid = cur_b.valid_tokens;
            const KvTier tier = cur_b.tier;
            BlockHandle nh{};
            std::string aerr;
            PagedKvStatus st = allocate_block_locked(tier, nh, &aerr);
            if (st == PagedKvStatus::OutOfMemory && !(tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
                if (evict_or_demote_for_tier_locked(tier, nullptr) == PagedKvStatus::Ok) {
                    st = allocate_block_locked(tier, nh, &aerr);
                }
            }
            if (st != PagedKvStatus::Ok) {
                counters_.cow_failures += 1;
                return fail_plan(st, "batch COW allocation failed: " + aerr);
            }
            std::string cerr;
            st = copy_all_layers_locked(tier, src_slot, tier, blocks_[nh.id].slot_index, n_valid, /*async=*/false, nullptr, &cerr);
            if (st != PagedKvStatus::Ok) {
                counters_.cow_failures += 1;
                release_block_locked(nh, nullptr);
                return fail_plan(st, "batch COW copy failed: " + cerr);
            }
            blocks_[nh.id].valid_tokens = n_valid;
            blocks_[nh.id].last_access_tick = ++tick_;
            plan.cow_slot_copies.push_back({src_slot, blocks_[nh.id].slot_index, n_valid});
            plan.new_allocs.push_back(nh);
            plan.deferred_releases.push_back(old_h);
            sq.blocks[lb] = nh;
            target_h = nh;
            pin_once(nh);
            cow_copies_delta += 1;
            cow_bytes_delta += static_cast<uint64_t>(n_valid) * row_bytes_all_layers_;
        }

        BlockEntry & wb = blocks_[target_h.id];
        record_valid(target_h);
        if (off + 1u > wb.valid_tokens) {
            wb.valid_tokens = off + 1u;
        }
        wb.last_access_tick = ++tick_;
        const int64_t phys_row = static_cast<int64_t>(wb.slot_index) * static_cast<int64_t>(cfg_.block_size) + static_cast<int64_t>(off);
        plan.kv_idxs[i] = phys_row;
        const int32_t end_row = static_cast<int32_t>((wb.slot_index + 1u) * cfg_.block_size);
        if (end_row > max_phys_row_seen) { max_phys_row_seen = end_row; }

        if (pos == sq.n_used) {
            sq.token_ids.push_back(tok);
            sq.n_used += 1;
        } else {
            sq.token_ids[static_cast<size_t>(pos)] = tok;
        }
    }

    const int32_t cap = static_cast<int32_t>(slab(exec_tier).total_blocks * cfg_.block_size);
    plan.active_kv_pad = std::min(cap, std::max<int32_t>(1, max_phys_row_seen));
    counters_.cow_copies += cow_copies_delta;
    counters_.cow_bytes += cow_bytes_delta;
    plan.ok = true;
    plan.status = PagedKvStatus::Ok;
    return PagedKvStatus::Ok;
}

void PagedKvCache::commit_batch_write(PagedBatchPlan & plan) {
    if (!plan.ok || plan.committed || plan.aborted) { return; }
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & old_h : plan.deferred_releases) {
        release_block_locked(old_h, nullptr);
    }
    plan.deferred_releases.clear();
    plan.new_allocs.clear();
    plan.cow_slot_copies.clear();
    plan.saved_seq_n_used.clear();
    plan.saved_seq_swa_evicted.clear();
    plan.saved_seq_blocks.clear();
    plan.saved_seq_tokens.clear();
    plan.saved_block_valid.clear();
    if (cfg_.enable_checksums) {
        for (const auto & ph : plan.pinned_blocks) {
            PagedKvStatus st = PagedKvStatus::Ok;
            BlockEntry * b = lookup_block_locked(ph, st);
            if (b && b->state == BlockState::PrivateWritable) {
                b->checksum = compute_checksum_locked(*b);
                b->has_checksum = true;
            }
        }
    }
    plan.committed = true;
}

void PagedKvCache::abort_batch_write(PagedBatchPlan & plan) {
    if (plan.aborted || plan.committed) { return; }
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & ph : plan.pinned_blocks) {
        if (ph.valid() && ph.id < blocks_.size() && blocks_[ph.id].generation == ph.generation && blocks_[ph.id].exec_pins > 0) {
            blocks_[ph.id].exec_pins -= 1;
            glm_on_pin_locked(blocks_[ph.id], false);
        }
    }
    plan.pinned_blocks.clear();
    plan.pins_released = true;

    if (plan.saved_seq_n_used.size() == seqs_.size()) {
        for (size_t s = 0; s < seqs_.size(); ++s) {
            seqs_[s].n_used = plan.saved_seq_n_used[s];
            if (plan.saved_seq_swa_evicted.size() == seqs_.size()) {
                seqs_[s].swa_evicted_blocks = plan.saved_seq_swa_evicted[s];
            }
            seqs_[s].blocks = plan.saved_seq_blocks[s];
            seqs_[s].token_ids = plan.saved_seq_tokens[s];
        }
    }
    for (const auto & sv : plan.saved_block_valid) {
        if (sv.first.valid() && sv.first.id < blocks_.size() && blocks_[sv.first.id].generation == sv.first.generation) {
            blocks_[sv.first.id].valid_tokens = sv.second;
        }
    }
    for (const auto & nh : plan.new_allocs) {
        release_block_locked(nh, nullptr);
    }
    plan.new_allocs.clear();
    plan.cow_slot_copies.clear();
    plan.deferred_releases.clear();
    plan.saved_seq_n_used.clear();
    plan.saved_seq_swa_evicted.clear();
    plan.saved_seq_blocks.clear();
    plan.saved_seq_tokens.clear();
    plan.saved_block_valid.clear();
    plan.aborted = true;
    plan.ok = false;
}

void PagedKvCache::release_exec_pins(PagedBatchPlan & plan) {
    if (plan.pins_released) { return; }
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & ph : plan.pinned_blocks) {
        if (ph.valid() && ph.id < blocks_.size() && blocks_[ph.id].generation == ph.generation && blocks_[ph.id].exec_pins > 0) {
            blocks_[ph.id].exec_pins -= 1;
            glm_on_pin_locked(blocks_[ph.id], false);
        }
    }
    plan.pinned_blocks.clear();
    plan.pins_released = true;
}

PagedKvStatus PagedKvCache::rollback_seq_range(int32_t seq_id, int32_t pos_min, int32_t pos_max, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) {
        set_err(err_out, "paged KV cache not allocated");
        return PagedKvStatus::InvalidArgument;
    }
    std::vector<int32_t> targets;
    if (seq_id == -1) {
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (seqs_[static_cast<size_t>(s)].active) { targets.push_back(s); }
        }
    } else if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    } else {
        targets.push_back(seq_id);
    }

    // Pre-validate every target sequence before mutating any state (atomic across seq_id == -1).
    for (int32_t s : targets) {
        const SeqState & sq = seqs_[static_cast<size_t>(s)];
        const int32_t p0 = std::max<int32_t>(0, pos_min);
        const int32_t p1 = (pos_max < 0) ? sq.n_used : pos_max;
        if (pos_max >= 0 && p0 > p1) {
            set_err(err_out, "invalid rollback range");
            return PagedKvStatus::InvalidArgument;
        }
        if (p0 >= sq.n_used) { continue; }
        const int32_t evicted_pos = static_cast<int32_t>(sq.swa_evicted_blocks * cfg_.block_size);
        if (p0 < evicted_pos) {
            set_err(err_out, "cannot roll back past SWA-evicted window");
            return PagedKvStatus::InvalidArgument;
        }
        if (p1 < sq.n_used) {
            set_err(err_out, "interior deletion unsupported in paged sequence table");
            return PagedKvStatus::InvalidArgument;
        }
        const size_t keep_blks = p0 == 0 ? 0u : (static_cast<size_t>(p0) + cfg_.block_size - 1u) / cfg_.block_size;
        for (size_t lb = keep_blks; lb < sq.blocks.size(); ++lb) {
            PagedKvStatus st = PagedKvStatus::Ok;
            const BlockEntry * b = lookup_block_locked(sq.blocks[lb], st);
            if (b && b->ref_count == 1 && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
                if (b->exec_pins > 0) {
                    set_err(err_out, "cannot roll back pinned in-flight block");
                    return PagedKvStatus::BlockPinned;
                }
                if (b->mig_pending) {
                    set_err(err_out, "cannot roll back in-flight migrating block");
                    return PagedKvStatus::TransferIncomplete;
                }
            }
        }
    }

    for (int32_t s : targets) {
        SeqState & sq = seqs_[static_cast<size_t>(s)];
        const int32_t p0 = std::max<int32_t>(0, pos_min);
        if (p0 >= sq.n_used) { continue; }
        const size_t keep_blks = p0 == 0 ? 0u : (static_cast<size_t>(p0) + cfg_.block_size - 1u) / cfg_.block_size;
        for (size_t lb = keep_blks; lb < sq.blocks.size(); ++lb) {
            if (sq.blocks[lb].valid()) {
                release_block_locked(sq.blocks[lb], nullptr);
            }
        }
        sq.blocks.resize(keep_blks);
        if (keep_blks == 0u) { sq.swa_evicted_blocks = 0u; }
        sq.token_ids.resize(static_cast<size_t>(p0));
        if (keep_blks > 0) {
            const uint32_t rem = static_cast<uint32_t>(p0) % cfg_.block_size;
            const uint32_t new_valid = (rem == 0) ? cfg_.block_size : rem;
            const BlockHandle lh = sq.blocks.back();
            PagedKvStatus st = PagedKvStatus::Ok;
            BlockEntry * lb_entry = lookup_block_locked(lh, st);
            if (lb_entry && lb_entry->state == BlockState::PrivateWritable && !lb_entry->mig_pending) {
                lb_entry->valid_tokens = new_valid;
                if (cfg_.enable_checksums) {
                    lb_entry->checksum = compute_checksum_locked(*lb_entry);
                    lb_entry->has_checksum = true;
                }
            }
        }
        sq.n_used = p0;
    }
    return PagedKvStatus::Ok;
}

bool PagedKvCache::copy_block_k_to_host(BlockHandle h, int32_t il, std::vector<uint8_t> & out) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return false; }
    size_t off = 0, nbytes = 0;
    if (!try_get_slab_offset_locked(b->tier, b->slot_index, il, true, off, nbytes)) { return false; }
    const TierSlab & sl = slab(b->tier);
    ggml_tensor * t = sl.k_layers[static_cast<size_t>(il)];
    if (!t) { return false; }
    out.resize(nbytes);
    if (!sl.interleaved_glm) {
        if (b->tier == KvTier::Host) { std::memcpy(out.data(), static_cast<const uint8_t *>(t->data) + off, nbytes); }
        else                         { ggml_backend_tensor_get(t, out.data(), off, nbytes); }
        return true;
    }
    const size_t rb = k_row_bytes_at(il);
    for (uint32_t r = 0; r < cfg_.block_size; ++r) {
        const size_t roff = off + static_cast<size_t>(r) * t->nb[1];
        if (b->tier == KvTier::Host) { std::memcpy(out.data() + static_cast<size_t>(r) * rb, static_cast<const uint8_t *>(t->data) + roff, rb); }
        else                         { ggml_backend_tensor_get(t, out.data() + static_cast<size_t>(r) * rb, roff, rb); }
    }
    return true;
}

bool PagedKvCache::copy_block_v_to_host(BlockHandle h, int32_t il, std::vector<uint8_t> & out) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return false; }
    size_t off = 0, nbytes = 0;
    if (!try_get_slab_offset_locked(b->tier, b->slot_index, il, false, off, nbytes)) { return false; }
    const TierSlab & sl = slab(b->tier);
    ggml_tensor * t = sl.v_layers[static_cast<size_t>(il)];
    if (!t) { return false; }
    out.resize(nbytes);
    if (!sl.interleaved_glm) {
        if (b->tier == KvTier::Host) { std::memcpy(out.data(), static_cast<const uint8_t *>(t->data) + off, nbytes); }
        else                         { ggml_backend_tensor_get(t, out.data(), off, nbytes); }
        return true;
    }
    const size_t rb = v_row_bytes_at(il);
    for (uint32_t r = 0; r < cfg_.block_size; ++r) {
        const size_t roff = off + static_cast<size_t>(r) * t->nb[1];
        if (b->tier == KvTier::Host) { std::memcpy(out.data() + static_cast<size_t>(r) * rb, static_cast<const uint8_t *>(t->data) + roff, rb); }
        else                         { ggml_backend_tensor_get(t, out.data() + static_cast<size_t>(r) * rb, roff, rb); }
    }
    return true;
}

bool PagedKvCache::write_block_k_from_host(BlockHandle h, int32_t il, const std::vector<uint8_t> & src) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b || b->state != BlockState::PrivateWritable) { return false; }
    size_t off = 0, nbytes = 0;
    if (!try_get_slab_offset_locked(b->tier, b->slot_index, il, true, off, nbytes) || src.size() != nbytes) { return false; }
    const TierSlab & sl = slab(b->tier);
    ggml_tensor * t = sl.k_layers[static_cast<size_t>(il)];
    if (!t) { return false; }
    if (!sl.interleaved_glm) {
        if (b->tier == KvTier::Host) { std::memcpy(static_cast<uint8_t *>(t->data) + off, src.data(), nbytes); }
        else                         { ggml_backend_tensor_set(t, src.data(), off, nbytes); }
    } else {
        const size_t rb = k_row_bytes_at(il);
        for (uint32_t r = 0; r < cfg_.block_size; ++r) {
            const size_t roff = off + static_cast<size_t>(r) * t->nb[1];
            if (b->tier == KvTier::Host) { std::memcpy(static_cast<uint8_t *>(t->data) + roff, src.data() + static_cast<size_t>(r) * rb, rb); }
            else                         { ggml_backend_tensor_set(t, src.data() + static_cast<size_t>(r) * rb, roff, rb); }
        }
    }
    if (b->valid_tokens == 0) { b->valid_tokens = cfg_.block_size; }
    if (cfg_.enable_checksums) { b->checksum = compute_checksum_locked(*b); b->has_checksum = true; }
    return true;
}

bool PagedKvCache::write_block_v_from_host(BlockHandle h, int32_t il, const std::vector<uint8_t> & src) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b || b->state != BlockState::PrivateWritable) { return false; }
    size_t off = 0, nbytes = 0;
    if (!try_get_slab_offset_locked(b->tier, b->slot_index, il, false, off, nbytes) || src.size() != nbytes) { return false; }
    const TierSlab & sl = slab(b->tier);
    ggml_tensor * t = sl.v_layers[static_cast<size_t>(il)];
    if (!t) { return false; }
    if (!sl.interleaved_glm) {
        if (b->tier == KvTier::Host) { std::memcpy(static_cast<uint8_t *>(t->data) + off, src.data(), nbytes); }
        else                         { ggml_backend_tensor_set(t, src.data(), off, nbytes); }
    } else {
        const size_t rb = v_row_bytes_at(il);
        for (uint32_t r = 0; r < cfg_.block_size; ++r) {
            const size_t roff = off + static_cast<size_t>(r) * t->nb[1];
            if (b->tier == KvTier::Host) { std::memcpy(static_cast<uint8_t *>(t->data) + roff, src.data() + static_cast<size_t>(r) * rb, rb); }
            else                         { ggml_backend_tensor_set(t, src.data() + static_cast<size_t>(r) * rb, roff, rb); }
        }
    }
    if (b->valid_tokens == 0) { b->valid_tokens = cfg_.block_size; }
    if (cfg_.enable_checksums) { b->checksum = compute_checksum_locked(*b); b->has_checksum = true; }
    return true;
}

} // namespace zwaan::native
