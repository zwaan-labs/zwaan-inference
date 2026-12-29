// Zwaan PLE / Engram Row Cache & Residency Policy (split from zwaan_ple_storage.cpp in Z10F C1b).
//
// Zero llama.cpp dependencies and zero ggml.h exposure.
// Implements:
//   - Dynamic residency policy selection (select_ple_residency_policy)
//   - Tier 1 RAM-head pin initialization (bad_alloc-safe, optional bounded VirtualLock/mlock)
//   - Tier 2 immediate-admit CLOCK/LRU flat open-addressed table (backward-shift deletion)

#include "zwaan_ple_storage.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>

#if defined(_WIN32)
#  include <windows.h>
#endif

namespace zwaan::native {

namespace {

inline uint64_t sat_add_u64_c(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
        ? std::numeric_limits<uint64_t>::max()
        : (a + b);
}

inline bool checked_mul_u64_c(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline uint64_t mix_row_id(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

inline uint64_t next_pow2_u64(uint64_t v) {
    if (v <= 8) { return 8; }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1;
}

inline uint64_t index_bytes_for_cap(uint64_t cap_rows, uint64_t & out_hash_cap) {
    if (cap_rows == 0) {
        out_hash_cap = 0;
        return 0;
    }
    const uint64_t doubled = (cap_rows > (std::numeric_limits<uint64_t>::max() / 2u))
        ? std::numeric_limits<uint64_t>::max()
        : (cap_rows * 2u);
    out_hash_cap = next_pow2_u64(doubled);
    uint64_t hb = 0, sb = 0;
    if (!checked_mul_u64_c(out_hash_cap, sizeof(uint32_t), hb) ||
        !checked_mul_u64_c(cap_rows, sizeof(uint64_t) + sizeof(uint8_t), sb)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return sat_add_u64_c(hb, sb);
}

inline uint64_t fit_cap_rows_to_budget(uint64_t budget_bytes, uint64_t row_bytes, uint64_t max_rows) {
    if (row_bytes == 0 || max_rows == 0 || budget_bytes < row_bytes) {
        return 0;
    }
    const uint64_t est_stride = sat_add_u64_c(row_bytes, 17u);
    uint64_t hi = std::min<uint64_t>(max_rows, budget_bytes / row_bytes);
    uint64_t lo = std::min<uint64_t>(hi, budget_bytes / est_stride);
    if (lo == 0) {
        uint64_t hcap = 0;
        const uint64_t idx = index_bytes_for_cap(1, hcap);
        return (sat_add_u64_c(row_bytes, idx) <= budget_bytes) ? 1u : 0u;
    }
    auto fits = [&](uint64_t c) -> bool {
        uint64_t arena_b = 0, hcap = 0;
        if (!checked_mul_u64_c(c, row_bytes, arena_b)) { return false; }
        const uint64_t idx_b = index_bytes_for_cap(c, hcap);
        return sat_add_u64_c(arena_b, idx_b) <= budget_bytes;
    };
    if (!fits(lo)) {
        hi = lo;
        lo = 0;
    }
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo + 1u) / 2u);
        if (fits(mid)) { lo = mid; }
        else { hi = mid - 1u; }
    }
    return lo;
}

} // namespace

PleResidencyDecision select_ple_residency_policy(
        const ZwaanHostMemorySnapshot & host_mem,
        uint64_t                        ple_table_bytes,
        uint64_t                        non_ple_host_bytes,
        uint64_t                        moe_expert_host_bytes,
        uint64_t                        explicit_cache_budget_bytes,
        uint64_t                        min_cache_bytes,
        uint64_t                        max_cache_bytes) {
    PleResidencyDecision out{};
    out.os_reserve_bytes = static_cast<uint64_t>(host_mem.dynamic_os_reserve_bytes());
    const uint64_t eff_avail = static_cast<uint64_t>(host_mem.effective_available_bytes());
    const uint64_t base_req = sat_add_u64_c(
        sat_add_u64_c(non_ple_host_bytes, moe_expert_host_bytes),
        out.os_reserve_bytes);
    out.spare_ram_bytes = (eff_avail > base_req) ? (eff_avail - base_req) : 0;

    if (explicit_cache_budget_bytes > 0) {
        out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
        out.cache_budget_bytes = (ple_table_bytes > 0)
            ? std::min<uint64_t>(explicit_cache_budget_bytes, ple_table_bytes)
            : explicit_cache_budget_bytes;
        out.reason = "explicit_cache_budget";
        return out;
    }
    if (ple_table_bytes == 0) {
        out.policy = PleResidencyPolicy::RamResident;
        out.cache_budget_bytes = 0;
        out.reason = "no_ple_table";
        return out;
    }
    if (eff_avail == 0) {
        out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
        out.cache_budget_bytes = 0;
        out.reason = "ram_availability_unknown";
        return out;
    }
    const uint64_t req_with_ple = sat_add_u64_c(base_req, ple_table_bytes);
    const ZwaanPressureLevel pressure = host_mem.pressure_level();
    if (pressure == ZWAAN_PRESSURE_NORMAL &&
        eff_avail > req_with_ple &&
        (eff_avail - req_with_ple) >= out.os_reserve_bytes) {
        out.policy = PleResidencyPolicy::RamResident;
        out.cache_budget_bytes = 0;
        out.reason = "ram_rich_resident";
        return out;
    }

    const uint64_t hi = std::max(min_cache_bytes, max_cache_bytes);
    uint64_t budget = 0;
    if (out.spare_ram_bytes >= min_cache_bytes) {
        budget = std::clamp<uint64_t>(out.spare_ram_bytes / 16u, min_cache_bytes, hi);
    } else if (out.spare_ram_bytes > 0) {
        budget = std::min<uint64_t>(hi, out.spare_ram_bytes / 2u);
    }
    out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
    out.cache_budget_bytes = std::min<uint64_t>(budget, ple_table_bytes);
    out.reason = (out.spare_ram_bytes == 0)
        ? "oversubscribed_uncached"
        : ((pressure != ZWAAN_PRESSURE_NORMAL) ? "host_memory_pressure" : "ple_would_crowd_experts");
    return out;
}

void PleStorageTable::free_ram_head_locked() {
#if defined(_WIN32)
    if (ram_head_locked_ && !ram_head_buf_.empty()) {
        (void) VirtualUnlock(ram_head_buf_.data(), ram_head_buf_.size());
    }
#endif
    ram_head_locked_ = false;
    ram_head_rows_ = 0;
    ram_head_buf_.clear();
    ram_head_buf_.shrink_to_fit();
}

bool PleStorageTable::init_ram_head_locked(uint64_t head_bytes, bool try_vlock, std::string * err_out) {
    free_ram_head_locked();
    if (head_bytes == 0 || row_bytes_ == 0 || n_rows_ == 0) { return true; }
    const uint64_t rows = std::min<uint64_t>(n_rows_, head_bytes / row_bytes_);
    if (rows == 0) { return true; }
    uint64_t bytes = 0;
    if (!checked_mul_u64_c(rows, row_bytes_, bytes) ||
        bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        if (err_out) { *err_out = "Engram RAM-head size overflow"; }
        return false;
    }
    try {
        ram_head_buf_.assign(static_cast<size_t>(bytes), 0);
    } catch (const std::bad_alloc &) {
        ram_head_buf_.clear();
        if (err_out) { *err_out = "Engram RAM-head bad_alloc; degrading to SSD-tail"; }
        return false;
    }
    std::vector<PleReadRequest> reqs;
    std::string merr;
    if (!map_logical_range_to_requests(spans_, 0u, bytes, ram_head_buf_.data(), reqs, &merr)) {
        free_ram_head_locked();
        if (err_out) { *err_out = merr; }
        return false;
    }
    const PleReadBatchResult rr = io_.read_batch(reqs, &cancel_flag_);
    if (!rr.ok) {
        free_ram_head_locked();
        if (err_out) { *err_out = rr.error; }
        return false;
    }
#if defined(_WIN32)
    if (try_vlock && !ram_head_buf_.empty()) {
        // Opt-in VirtualLock: failure never crashes or blocks unlocked Tier 1 operation.
        ram_head_locked_ = (VirtualLock(ram_head_buf_.data(), ram_head_buf_.size()) != 0);
    }
#else
    (void) try_vlock;
#endif
    ram_head_rows_ = rows;
    disk_read_bytes_ += rr.disk_read_bytes;
    aligned_disk_bytes_ += rr.disk_read_bytes;
    return true;
}

bool PleStorageTable::init_cache_locked(uint64_t budget_bytes, std::string * err_out) {
    cap_rows_ = 0;
    used_rows_ = 0;
    clock_hand_ = 0;
    hash_mask_ = 0;
    arena_.clear();
    slot_to_row_.clear();
    ref_bits_.clear();
    hash_table_.clear();

    if (budget_bytes == 0 || row_bytes_ == 0 || n_rows_ == 0) {
        return true;
    }
    const uint64_t cap = fit_cap_rows_to_budget(budget_bytes, row_bytes_, n_rows_);
    if (cap == 0) {
        return true;
    }
    uint64_t arena_b = 0;
    uint64_t hcap = 0;
    if (!checked_mul_u64_c(cap, row_bytes_, arena_b)) {
        if (err_out) { *err_out = "PLE cache arena size overflow"; }
        return false;
    }
    (void) index_bytes_for_cap(cap, hcap);
    if (hcap == 0 || hcap > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        cap > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max() - 1u)) {
        if (err_out) { *err_out = "PLE cache index capacity out of range"; }
        return false;
    }

    try {
        arena_.assign(static_cast<size_t>(arena_b), 0);
        slot_to_row_.assign(static_cast<size_t>(cap), 0);
        ref_bits_.assign(static_cast<size_t>(cap), 0);
        hash_table_.assign(static_cast<size_t>(hcap), kEmptyHashSlot);
    } catch (const std::bad_alloc &) {
        arena_.clear(); slot_to_row_.clear(); ref_bits_.clear(); hash_table_.clear();
        if (err_out) { *err_out = "PLE cache allocation failed (bad_alloc)"; }
        return false;
    }
    cap_rows_ = cap;
    hash_mask_ = hcap - 1u;
    return true;
}

uint32_t PleStorageTable::cache_find_locked(uint64_t row_id) const {
    if (hash_table_.empty()) { return kEmptyHashSlot; }
    uint64_t idx = mix_row_id(row_id) & hash_mask_;
    for (;;) {
        const uint32_t slot = hash_table_[static_cast<size_t>(idx)];
        if (slot == kEmptyHashSlot) { return kEmptyHashSlot; }
        if (slot_to_row_[slot] == row_id) { return slot; }
        idx = (idx + 1u) & hash_mask_;
    }
}

void PleStorageTable::cache_hash_insert_locked(uint64_t row_id, uint32_t slot) {
    uint64_t idx = mix_row_id(row_id) & hash_mask_;
    while (hash_table_[static_cast<size_t>(idx)] != kEmptyHashSlot) {
        idx = (idx + 1u) & hash_mask_;
    }
    hash_table_[static_cast<size_t>(idx)] = slot;
}

void PleStorageTable::cache_hash_erase_locked(uint64_t row_id, uint32_t slot) {
    const uint64_t cap = hash_mask_ + 1u;
    uint64_t idx = mix_row_id(row_id) & hash_mask_;
    while (hash_table_[static_cast<size_t>(idx)] != slot) {
        if (hash_table_[static_cast<size_t>(idx)] == kEmptyHashSlot) { return; }
        idx = (idx + 1u) & hash_mask_;
    }
    uint64_t hole = idx;
    uint64_t scan = (hole + 1u) & hash_mask_;
    while (hash_table_[static_cast<size_t>(scan)] != kEmptyHashSlot) {
        const uint32_t s = hash_table_[static_cast<size_t>(scan)];
        const uint64_t home = mix_row_id(slot_to_row_[s]) & hash_mask_;
        const uint64_t dist_scan = (scan - home) & (cap - 1u);
        const uint64_t dist_hole = (hole - home) & (cap - 1u);
        if (dist_hole < dist_scan) {
            hash_table_[static_cast<size_t>(hole)] = s;
            hole = scan;
        }
        scan = (scan + 1u) & hash_mask_;
    }
    hash_table_[static_cast<size_t>(hole)] = kEmptyHashSlot;
}

void PleStorageTable::cache_insert_immediate_locked(uint64_t row_id, const uint8_t * raw_row) {
    if (cap_rows_ == 0 || !raw_row) { return; }
    const uint32_t existing = cache_find_locked(row_id);
    if (existing != kEmptyHashSlot) {
        ref_bits_[existing] = 1;
        return;
    }
    uint32_t slot = 0;
    if (used_rows_ < cap_rows_) {
        slot = static_cast<uint32_t>(used_rows_++);
    } else {
        for (;;) {
            if (ref_bits_[static_cast<size_t>(clock_hand_)] == 0) {
                slot = static_cast<uint32_t>(clock_hand_);
                clock_hand_ = (clock_hand_ + 1u) % cap_rows_;
                break;
            }
            ref_bits_[static_cast<size_t>(clock_hand_)] = 0;
            clock_hand_ = (clock_hand_ + 1u) % cap_rows_;
        }
        cache_hash_erase_locked(slot_to_row_[slot], slot);
        ++evictions_;
    }
    std::memcpy(arena_.data() + static_cast<size_t>(slot) * static_cast<size_t>(row_bytes_),
                raw_row, static_cast<size_t>(row_bytes_));
    slot_to_row_[slot] = row_id;
    ref_bits_[slot] = 1;
    cache_hash_insert_locked(row_id, slot);
}

void PleStorageTable::clear_cache() {
    std::lock_guard<std::mutex> lk(cache_mu_);
    used_rows_ = 0;
    clock_hand_ = 0;
    if (!ref_bits_.empty()) { std::fill(ref_bits_.begin(), ref_bits_.end(), 0); }
    if (!hash_table_.empty()) { std::fill(hash_table_.begin(), hash_table_.end(), kEmptyHashSlot); }
}

void PleStorageTable::apply_pressure(ZwaanPressureLevel level) {
    std::lock_guard<std::mutex> lk(cache_mu_);
    if (level == ZWAAN_PRESSURE_CRITICAL) {
        free_ram_head_locked();
        std::string ignored;
        (void) init_cache_locked(0u, &ignored);
        arena_.shrink_to_fit();
        slot_to_row_.shrink_to_fit();
        ref_bits_.shrink_to_fit();
        hash_table_.shrink_to_fit();
    } else if (level == ZWAAN_PRESSURE_ELEVATED) {
        const uint64_t shrunk = base_cache_budget_ / 2u;
        const uint64_t cur_bytes = static_cast<uint64_t>(arena_.size());
        if (cur_bytes > shrunk) {
            std::string ignored;
            if (!init_cache_locked(shrunk, &ignored)) {
                (void) init_cache_locked(0u, &ignored);
            }
            arena_.shrink_to_fit();
        }
    }
}

} // namespace zwaan::native
