// Zwaan Native Heterogeneous Paged KV Cache — Block Ops, Sequences, Stats & Invariants (Z2.1).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_paged_kv.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native {

namespace {

inline bool set_err(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

inline uint32_t next_generation(uint32_t gen) {
    const uint32_t ng = gen + 1u;
    return ng == 0u ? 1u : ng;
}

inline uint64_t fnv1a_update(uint64_t h, const void * data, size_t len) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool checked_mul_sz(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

} // namespace

PagedKvStatus PagedKvCache::allocate_block_locked(KvTier tier, BlockHandle & out_h, std::string * err_out) {
    out_h = {};
    if (!allocated_) {
        set_err(err_out, "paged KV cache not allocated");
        return PagedKvStatus::InvalidArgument;
    }
    if (tier == KvTier::Gpu && !has_gpu_) {
        set_err(err_out, "GPU tier unavailable");
        return PagedKvStatus::Unsupported;
    }
    if (slab(tier).total_blocks == 0) {
        set_err(err_out, "requested KV tier has zero blocks");
        return PagedKvStatus::Unsupported;
    }
    const int32_t call_idx = alloc_calls_++;
    if (fault_.fail_alloc_on_call >= 0 && call_idx == fault_.fail_alloc_on_call) {
        counters_.alloc_failures += 1;
        set_err(err_out, "injected allocation failure");
        return PagedKvStatus::OutOfMemory;
    }

    uint32_t slot = 0;
    PagedKvStatus st = alloc_tier_slot_locked(tier, slot);
    if (st == PagedKvStatus::OutOfMemory && !(tier == KvTier::Gpu && fault_.force_gpu_exhaustion)) {
        if (reclaim_unused_locked(tier, 1) > 0) {
            st = alloc_tier_slot_locked(tier, slot);
        }
    }
    if (st != PagedKvStatus::Ok) {
        counters_.alloc_failures += 1;
        set_err(err_out, "no free physical slots on requested KV tier");
        return st;
    }
    if (free_block_ids_.empty()) {
        // Attempt reclaim on the other tier to free a logical BlockEntry descriptor if needed.
        const KvTier other = (tier == KvTier::Gpu) ? KvTier::Host : KvTier::Gpu;
        reclaim_unused_locked(other, 1);
    }
    if (free_block_ids_.empty()) {
        free_tier_slot_locked(tier, slot);
        counters_.alloc_failures += 1;
        set_err(err_out, "no free logical block descriptors");
        return PagedKvStatus::OutOfMemory;
    }

    const uint32_t id = free_block_ids_.back();
    BlockEntry & b = blocks_[id];
    if (!glm_on_alloc_block_locked(tier, slot, -1, b, err_out)) {
        free_tier_slot_locked(tier, slot);
        counters_.alloc_failures += 1;
        return PagedKvStatus::OutOfMemory;
    }
    free_block_ids_.pop_back();
    b.state = BlockState::PrivateWritable;
    b.tier = tier;
    b.slot_index = slot;
    b.ref_count = 1;
    b.exec_pins = 0;
    b.valid_tokens = 0;
    b.sealed_prefix = false;
    b.has_prefix_key = false;
    b.has_checksum = false;
    b.prefix_hash = 0;
    b.prev_block_id = std::numeric_limits<uint32_t>::max();
    b.prev_block_gen = 0;
    b.prefix_key = {};
    b.checksum = 0;
    b.last_access_tick = ++tick_;
    b.mig_prev_state = BlockState::Free;
    b.mig_event = nullptr;
    b.mig_pending = false;

    out_h.id = id;
    out_h.generation = b.generation;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::allocate_block(KvTier tier, BlockHandle & out_h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return allocate_block_locked(tier, out_h, err_out);
}

PagedKvStatus PagedKvCache::retain_block(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->ref_count == std::numeric_limits<uint32_t>::max()) {
        set_err(err_out, "ref_count overflow");
        return PagedKvStatus::RefCountOverflow;
    }
    b->ref_count += 1;
    if (b->ref_count > 1 && b->state == BlockState::PrivateWritable) {
        b->state = BlockState::SharedImmutable;
        glm_on_promote_shared_locked(*b);
    }
    b->last_access_tick = ++tick_;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::release_block_locked(BlockHandle h, std::string * err_out) {
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->ref_count == 0) {
        set_err(err_out, "ref_count underflow");
        return PagedKvStatus::RefCountUnderflow;
    }
    if (b->ref_count == 1 && b->exec_pins > 0 && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
        set_err(err_out, "cannot free pinned block while execution is in flight");
        return PagedKvStatus::BlockPinned;
    }
    if (b->ref_count == 1 && b->state == BlockState::Migrating && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
        set_err(err_out, "cannot free block while migration is active");
        return PagedKvStatus::TransferIncomplete;
    }
    b->ref_count -= 1;
    b->last_access_tick = ++tick_;

    if (b->ref_count == 0) {
        if (b->sealed_prefix && b->has_prefix_key && cfg_.enable_prefix_cache) {
            // Keep in bounded evictable LRU prefix cache until evicted/reclaimed.
            // Preserve BlockState::Migrating while an async transfer is still pending so
            // complete_migration_locked() finishes event sync and frees the duplicate slot.
            if (!b->mig_pending) {
                b->state = BlockState::SharedImmutable;
            }
            if (cfg_.max_cached_blocks > 0) {
                uint32_t cached = 0;
                for (const auto & e : blocks_) {
                    if (e.state == BlockState::SharedImmutable && e.ref_count == 0) { ++cached; }
                }
                if (cached > cfg_.max_cached_blocks) {
                    const uint32_t to_evict = cached - cfg_.max_cached_blocks;
                    uint32_t done = reclaim_unused_locked(KvTier::Host, to_evict);
                    if (done < to_evict) {
                        reclaim_unused_locked(KvTier::Gpu, to_evict - done);
                    }
                }
            }
            return PagedKvStatus::Ok;
        }
        glm_on_free_block_locked(*b);
        unindex_prefix_locked(h.id);
        free_tier_slot_locked(b->tier, b->slot_index);
        b->state = BlockState::Free;
        b->sealed_prefix = false;
        b->valid_tokens = 0;
        b->has_checksum = false;
        b->checksum = 0;
        b->slot_index = 0;
        b->generation = next_generation(b->generation);
        free_block_ids_.push_back(h.id);
        counters_.reclaims += 1;
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::release_block(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return release_block_locked(h, err_out);
}

PagedKvStatus PagedKvCache::pin_block(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->exec_pins == std::numeric_limits<uint32_t>::max()) {
        set_err(err_out, "exec_pins overflow");
        return PagedKvStatus::RefCountOverflow;
    }
    b->exec_pins += 1;
    b->last_access_tick = ++tick_;
    glm_on_pin_locked(*b, true);
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::unpin_block(BlockHandle h, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    BlockEntry * b = lookup_block_locked(h, st);
    if (!b) {
        set_err(err_out, paged_kv_status_name(st));
        return st;
    }
    if (b->exec_pins == 0) {
        set_err(err_out, "exec_pins underflow");
        return PagedKvStatus::RefCountUnderflow;
    }
    b->exec_pins -= 1;
    glm_on_pin_locked(*b, false);
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::inspect_block(BlockHandle h, PagedBlockInfo & out_info) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return st; }
    out_info.handle = h;
    out_info.state = b->state;
    out_info.tier = b->tier;
    out_info.slot_index = b->slot_index;
    out_info.ref_count = b->ref_count;
    out_info.exec_pins = b->exec_pins;
    out_info.valid_tokens = b->valid_tokens;
    out_info.sealed_prefix = b->sealed_prefix;
    out_info.migration_active = (b->state == BlockState::Migrating);
    out_info.has_checksum = b->has_checksum;
    out_info.checksum = b->checksum;
    out_info.last_access_tick = b->last_access_tick;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::create_seq(int32_t requested_seq_id, int32_t & out_seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    out_seq_id = -1;
    if (!allocated_) {
        set_err(err_out, "paged KV cache not allocated");
        return PagedKvStatus::InvalidArgument;
    }
    int32_t chosen = requested_seq_id;
    if (chosen < 0) {
        if (chosen != -1) {
            set_err(err_out, "invalid negative seq_id");
            return PagedKvStatus::InvalidArgument;
        }
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (!seqs_[static_cast<size_t>(s)].active) {
                chosen = s;
                break;
            }
        }
        if (chosen < 0) {
            set_err(err_out, "no free sequence slots");
            return PagedKvStatus::OutOfMemory;
        }
    } else if (chosen >= cfg_.n_seq_max) {
        set_err(err_out, "seq_id exceeds n_seq_max");
        return PagedKvStatus::InvalidArgument;
    } else if (seqs_[static_cast<size_t>(chosen)].active) {
        set_err(err_out, "seq_id already active");
        return PagedKvStatus::InvalidArgument;
    }
    SeqState & sq = seqs_[static_cast<size_t>(chosen)];
    sq.active = true;
    sq.seq_gen = next_generation(sq.seq_gen);
    sq.n_used = 0;
    sq.swa_evicted_blocks = 0;
    sq.isolation_domain.clear();
    sq.token_ids.clear();
    sq.blocks.clear();
    out_seq_id = chosen;
    return PagedKvStatus::Ok;
}

void PagedKvCache::release_seq_blocks_locked(SeqState & s) {
    for (const auto & h : s.blocks) {
        if (h.valid()) {
            release_block_locked(h, nullptr);
        }
    }
    s.blocks.clear();
    s.token_ids.clear();
    s.n_used = 0;
    s.swa_evicted_blocks = 0;
}

PagedKvStatus PagedKvCache::destroy_seq(int32_t seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    for (const auto & h : sq.blocks) {
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, st);
        if (b && b->ref_count == 1 && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
            if (b->exec_pins > 0) {
                set_err(err_out, "cannot destroy sequence with pinned in-flight block");
                return PagedKvStatus::BlockPinned;
            }
            if (b->mig_pending) {
                set_err(err_out, "cannot destroy sequence with in-flight migrating block");
                return PagedKvStatus::TransferIncomplete;
            }
        }
    }
    release_seq_blocks_locked(sq);
    sq.isolation_domain.clear();
    sq.active = false;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::reset_seq(int32_t seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    for (const auto & h : sq.blocks) {
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, st);
        if (b && b->ref_count == 1 && !(b->sealed_prefix && cfg_.enable_prefix_cache)) {
            if (b->exec_pins > 0) {
                set_err(err_out, "cannot reset sequence with pinned in-flight block");
                return PagedKvStatus::BlockPinned;
            }
            if (b->mig_pending) {
                set_err(err_out, "cannot reset sequence with in-flight migrating block");
                return PagedKvStatus::TransferIncomplete;
            }
        }
    }
    release_seq_blocks_locked(sq);
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvCache::set_seq_isolation_domain(int32_t seq_id, const std::string & domain, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "invalid or inactive seq_id");
        return PagedKvStatus::InactiveSequence;
    }
    if (domain.rfind("__private_seq_", 0) == 0) {
        set_err(err_out, "isolation_domain prefix '__private_seq_' is reserved");
        return PagedKvStatus::InvalidArgument;
    }
    if (seqs_[static_cast<size_t>(seq_id)].n_used > 0 && seqs_[static_cast<size_t>(seq_id)].isolation_domain != domain) {
        set_err(err_out, "cannot change isolation_domain after sequence owns KV state");
        return PagedKvStatus::InvalidArgument;
    }
    seqs_[static_cast<size_t>(seq_id)].isolation_domain = domain;
    return PagedKvStatus::Ok;
}

std::string PagedKvCache::seq_isolation_domain(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        return {};
    }
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    return sq.isolation_domain.empty() ? default_private_domain(seq_id, sq.seq_gen) : sq.isolation_domain;
}

bool PagedKvCache::is_seq_active(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_ && seq_id >= 0 && seq_id < cfg_.n_seq_max && seqs_[static_cast<size_t>(seq_id)].active;
}

int32_t PagedKvCache::seq_n_used(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) { return 0; }
    return seqs_[static_cast<size_t>(seq_id)].n_used;
}

int32_t PagedKvCache::seq_pos_max(int32_t seq_id) const {
    return seq_n_used(seq_id) - 1;
}

std::vector<BlockHandle> PagedKvCache::seq_block_handles(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) { return {}; }
    return seqs_[static_cast<size_t>(seq_id)].blocks;
}

bool PagedKvCache::seq_block_slots(int32_t seq_id, std::vector<uint32_t> & out_slots) const {
    std::lock_guard<std::mutex> lk(mu_);
    out_slots.clear();
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        return false;
    }
    const auto & blks = seqs_[static_cast<size_t>(seq_id)].blocks;
    out_slots.reserve(blks.size());
    for (const auto & h : blks) {
        PagedKvStatus st = PagedKvStatus::Ok;
        const BlockEntry * b = lookup_block_locked(h, st);
        out_slots.push_back(b ? b->slot_index : std::numeric_limits<uint32_t>::max());
    }
    return true;
}

PagedKvStatus PagedKvCache::resolve_position(
        int32_t       seq_id,
        int32_t       pos,
        KvTier &      out_tier,
        int64_t &     out_phys_slot,
        BlockHandle * out_h) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        return PagedKvStatus::InactiveSequence;
    }
    const SeqState & sq = seqs_[static_cast<size_t>(seq_id)];
    if (pos < 0 || pos >= sq.n_used) {
        return PagedKvStatus::InvalidArgument;
    }
    const uint32_t lb = static_cast<uint32_t>(pos) / cfg_.block_size;
    if (lb < sq.swa_evicted_blocks) {
        return PagedKvStatus::InvalidArgument;
    }
    const uint32_t off = static_cast<uint32_t>(pos) % cfg_.block_size;
    if (lb >= sq.blocks.size()) { return PagedKvStatus::InternalError; }
    const BlockHandle h = sq.blocks[lb];
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return st; }
    if (b->state == BlockState::Migrating && b->mig_pending) {
        return PagedKvStatus::TransferIncomplete;
    }
    out_tier = b->tier;
    out_phys_slot = static_cast<int64_t>(b->slot_index) * static_cast<int64_t>(cfg_.block_size) + static_cast<int64_t>(off);
    if (out_h) { *out_h = h; }
    return PagedKvStatus::Ok;
}

bool PagedKvCache::try_get_slab_offset_locked(
        KvTier   tier,
        uint32_t slot,
        int32_t  il,
        bool     is_k,
        size_t & out_off,
        size_t & out_bytes) const {
    const TierSlab & s = slab(tier);
    if (il < 0 || static_cast<size_t>(il) >= s.k_layers.size() || slot >= s.total_blocks) {
        return false;
    }
    const size_t row_bytes = is_k ? k_row_bytes_at(il) : v_row_bytes_at(il);
    ggml_tensor * t = is_k ? s.k_layers[static_cast<size_t>(il)] : s.v_layers[static_cast<size_t>(il)];
    if (row_bytes == 0u || !t) {
        return false;
    }
    const size_t row_stride = s.interleaved_glm ? static_cast<size_t>(t->nb[1]) : row_bytes;
    size_t row_start = 0;
    if (!checked_mul_sz(slot, cfg_.block_size, row_start) ||
        !checked_mul_sz(row_start, row_stride, out_off) ||
        !checked_mul_sz(cfg_.block_size, row_bytes, out_bytes)) {
        return false;
    }
    return true;
}

uint64_t PagedKvCache::compute_checksum_locked(const BlockEntry & b) const {
    uint64_t h = 14695981039346656037ULL;
    const TierSlab & s = slab(b.tier);
    const uint32_t n_rows = std::min(b.valid_tokens, cfg_.block_size);
    if (n_rows == 0) { return h; }
    std::vector<uint8_t> tmp;
    for (int32_t il = 0; il < static_cast<int32_t>(cfg_.n_layers); ++il) {
        if (!owns_kv_at(il)) { continue; }
        for (int is_k = 0; is_k < 2; ++is_k) {
            if (is_k == 0 && v_row_bytes_at(il) == 0u) { continue; }
            size_t off = 0, full_bytes = 0;
            if (!try_get_slab_offset_locked(b.tier, b.slot_index, il, is_k == 1, off, full_bytes)) { return 0; }
            const size_t row_bytes = is_k ? k_row_bytes_at(il) : v_row_bytes_at(il);
            ggml_tensor * t = is_k ? s.k_layers[static_cast<size_t>(il)] : s.v_layers[static_cast<size_t>(il)];
            if (!t) { return 0; }
            if (!s.interleaved_glm) {
                const size_t nbytes = static_cast<size_t>(n_rows) * row_bytes;
                if (b.tier == KvTier::Host) {
                    h = fnv1a_update(h, static_cast<const uint8_t *>(t->data) + off, nbytes);
                } else {
                    tmp.resize(nbytes);
                    ggml_backend_tensor_get(t, tmp.data(), off, nbytes);
                    h = fnv1a_update(h, tmp.data(), nbytes);
                }
            } else {
                const size_t stride = t->nb[1];
                tmp.resize(row_bytes);
                for (uint32_t r = 0; r < n_rows; ++r) {
                    const size_t roff = off + static_cast<size_t>(r) * stride;
                    if (b.tier == KvTier::Host) {
                        h = fnv1a_update(h, static_cast<const uint8_t *>(t->data) + roff, row_bytes);
                    } else {
                        ggml_backend_tensor_get(t, tmp.data(), roff, row_bytes);
                        h = fnv1a_update(h, tmp.data(), row_bytes);
                    }
                }
            }
        }
    }
    return h;
}

uint64_t PagedKvCache::compute_block_checksum(BlockHandle h) const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStatus st = PagedKvStatus::Ok;
    const BlockEntry * b = lookup_block_locked(h, st);
    if (!b) { return 0; }
    return compute_checksum_locked(*b);
}

void PagedKvCache::refresh_stats_locked(PagedKvStats & out) const {
    out = counters_;
    out.block_size = cfg_.block_size;
    out.gpu_blocks_total = cfg_.gpu_blocks;
    out.host_blocks_total = cfg_.host_blocks;
    out.gpu_bytes_total = gpu_slab_.total_bytes;
    out.host_bytes_total = host_slab_.total_bytes;
    out.gpu_blocks_used = 0;
    out.gpu_blocks_pinned = 0;
    out.host_blocks_used = 0;
    out.host_blocks_pinned = 0;
    out.shared_blocks = 0;
    out.cached_unreferenced = 0;
    out.migrating_blocks = 0;
    out.active_sequences = 0;
    out.total_logical_tokens = 0;
    out.live_slots = 0;
    out.span_slots = 0;
    out.gpu_span_slots = 0;
    out.host_span_slots = 0;
    out.reclaimable_blocks = 0;
    out.span_waste_ratio = 0.0;

    uint32_t gpu_max_slot_end = 0;
    uint32_t host_max_slot_end = 0;
    for (const auto & b : blocks_) {
        if (b.state == BlockState::Free) { continue; }
        out.live_slots += static_cast<uint64_t>(std::min(b.valid_tokens, cfg_.block_size));
        const uint32_t slot_end = b.slot_index + 1u;
        if (b.tier == KvTier::Gpu) {
            out.gpu_blocks_used += 1;
            if (b.exec_pins > 0) { out.gpu_blocks_pinned += 1; }
            if (slot_end > gpu_max_slot_end) { gpu_max_slot_end = slot_end; }
        } else {
            out.host_blocks_used += 1;
            if (b.exec_pins > 0) { out.host_blocks_pinned += 1; }
            if (slot_end > host_max_slot_end) { host_max_slot_end = slot_end; }
        }
        if (b.state == BlockState::SharedImmutable) {
            if (b.ref_count == 0) {
                out.cached_unreferenced += 1;
                if (b.exec_pins == 0 && !b.mig_pending) { out.reclaimable_blocks += 1; }
            } else if (b.ref_count > 1) {
                out.shared_blocks += 1;
            }
        } else if (b.state == BlockState::Migrating) {
            out.migrating_blocks += 1;
        }
    }
    out.gpu_span_slots = static_cast<uint64_t>(gpu_max_slot_end) * static_cast<uint64_t>(cfg_.block_size);
    out.host_span_slots = static_cast<uint64_t>(host_max_slot_end) * static_cast<uint64_t>(cfg_.block_size);
    out.span_slots = out.gpu_span_slots + out.host_span_slots;
    if (out.span_slots > 0) {
        const uint64_t clamped_live = std::min(out.live_slots, out.span_slots);
        out.span_waste_ratio = 1.0 - (static_cast<double>(clamped_live) / static_cast<double>(out.span_slots));
    }
    for (const auto & s : seqs_) {
        if (!s.active) { continue; }
        out.active_sequences += 1;
        out.total_logical_tokens += static_cast<uint64_t>(s.n_used);
    }
    out.logical_kv_bytes = out.total_logical_tokens * row_bytes_all_layers_;
    out.physical_kv_bytes_used = static_cast<uint64_t>(out.gpu_blocks_used + out.host_blocks_used) * block_bytes_all_layers_;
}

PagedKvStats PagedKvCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    PagedKvStats out{};
    refresh_stats_locked(out);
    return out;
}

bool PagedKvCache::check_invariants(std::string * err_out) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) { return true; }

    std::vector<uint32_t> expected_refs(blocks_.size(), 0);
    for (size_t sid = 0; sid < seqs_.size(); ++sid) {
        const SeqState & sq = seqs_[sid];
        if (!sq.active) {
            if (!sq.blocks.empty() || sq.n_used != 0) {
                return set_err(err_out, "inactive sequence still holds blocks or tokens");
            }
            continue;
        }
        if (static_cast<int32_t>(sq.token_ids.size()) != sq.n_used) {
            return set_err(err_out, "sequence token_ids size != n_used");
        }
        const size_t expected_blks = sq.n_used == 0 ? 0u : (static_cast<size_t>(sq.n_used) + cfg_.block_size - 1u) / cfg_.block_size;
        if (sq.blocks.size() != expected_blks) {
            return set_err(err_out, "sequence block table length mismatch");
        }
        if (sq.swa_evicted_blocks > sq.blocks.size()) {
            return set_err(err_out, "sequence swa_evicted_blocks exceeds block table length");
        }
        if (sq.swa_evicted_blocks > 0 && !swa_reclaim_active_) {
            return set_err(err_out, "sequence has evicted SWA blocks while SWA reclamation is inactive");
        }
        for (size_t lb = 0; lb < sq.blocks.size(); ++lb) {
            const BlockHandle h = sq.blocks[lb];
            if (lb < sq.swa_evicted_blocks) {
                if (h.valid()) {
                    return set_err(err_out, "evicted SWA block slot still holds a valid handle");
                }
                continue;
            }
            PagedKvStatus st = PagedKvStatus::Ok;
            const BlockEntry * b = lookup_block_locked(h, st);
            if (!b) {
                return set_err(err_out, "sequence references invalid/stale block handle");
            }
            if (b->ref_count == 0) {
                return set_err(err_out, "sequence references block with ref_count == 0");
            }
            expected_refs[h.id] += 1;
        }
    }

    uint32_t free_count = 0;
    std::vector<bool> gpu_seen(gpu_slab_.total_blocks, false);
    std::vector<bool> host_seen(host_slab_.total_blocks, false);
    for (uint32_t id = 0; id < static_cast<uint32_t>(blocks_.size()); ++id) {
        const BlockEntry & b = blocks_[id];
        if (b.generation == 0) {
            return set_err(err_out, "block has invalid generation == 0");
        }
        if (b.state == BlockState::Free) {
            ++free_count;
            if (b.ref_count != 0 || b.exec_pins != 0 || b.has_prefix_key || b.mig_pending) {
                return set_err(err_out, "free block retains ref/pin/prefix/migration state");
            }
            continue;
        }
        if (b.ref_count < expected_refs[id]) {
            return set_err(err_out, "block ref_count under-counts sequence references at id=" + std::to_string(id));
        }
        if (b.state == BlockState::PrivateWritable && b.ref_count != 1) {
            return set_err(err_out, "PrivateWritable block does not have ref_count == 1");
        }
        if (b.valid_tokens > cfg_.block_size) {
            return set_err(err_out, "block valid_tokens exceeds block_size");
        }
        auto & seen = (b.tier == KvTier::Gpu) ? gpu_seen : host_seen;
        if (b.slot_index >= seen.size() || seen[b.slot_index] || !slab(b.tier).slot_used[b.slot_index]) {
            return set_err(err_out, "duplicate or unmarked physical slab slot ownership");
        }
        seen[b.slot_index] = true;
        if ((b.state == BlockState::Migrating) != b.mig_pending) {
            return set_err(err_out, "block state/mig_pending inconsistency at id=" + std::to_string(id));
        }
        if (b.mig_pending) {
            auto & dseen = (b.mig_dst_tier == KvTier::Gpu) ? gpu_seen : host_seen;
            if (b.mig_dst_slot >= dseen.size() || dseen[b.mig_dst_slot] || !slab(b.mig_dst_tier).slot_used[b.mig_dst_slot]) {
                return set_err(err_out, "migration destination slot ownership mismatch");
            }
            dseen[b.mig_dst_slot] = true;
        }
    }
    if (free_count != static_cast<uint32_t>(free_block_ids_.size())) {
        return set_err(err_out, "free_block_ids size mismatch");
    }
    for (uint32_t i = 0; i < gpu_slab_.total_blocks; ++i) {
        if (gpu_slab_.slot_used[i] != gpu_seen[i]) {
            return set_err(err_out, "GPU slab slot_used leak or mismatch");
        }
    }
    for (uint32_t i = 0; i < host_slab_.total_blocks; ++i) {
        if (host_slab_.slot_used[i] != host_seen[i]) {
            return set_err(err_out, "Host slab slot_used leak or mismatch");
        }
    }
    return true;
}

} // namespace zwaan::native
