// Zwaan PLE / N-gram Bounded Flat Open-Addressed Row Cache (Z6.5).
//
// Zero llama.cpp dependencies and zero ggml.h exposure.
// Uses immediate-admit CLOCK/LRU eviction (NO 2-hit/TinyLFU admission filter) over raw
// quantized rows, with backward-shift deletion (zero tombstone degradation over time)
// and a single persistent background prefetch coordinator for blk.0/blk.1 overlap.

#include "zwaan_ple_storage.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace zwaan::native {

namespace {

inline uint64_t now_us_ple() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
        ? std::numeric_limits<uint64_t>::max()
        : (a + b);
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

inline uint64_t mix_row_id(uint64_t x) {
    // SplitMix64 finalizer prevents prime-modulo PLE head clustering.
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
    if (!checked_mul_u64(out_hash_cap, sizeof(uint32_t), hb) ||
        !checked_mul_u64(cap_rows, sizeof(uint64_t) + sizeof(uint8_t), sb)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return sat_add_u64(hb, sb);
}

inline uint64_t fit_cap_rows_to_budget(uint64_t budget_bytes, uint64_t row_bytes, uint64_t max_rows) {
    if (row_bytes == 0 || max_rows == 0 || budget_bytes < row_bytes) {
        return 0;
    }
    // Lower bound overhead = 17 B/row (2x 4B hash + 8B slot_to_row + 1B ref_bit).
    const uint64_t est_stride = sat_add_u64(row_bytes, 17u);
    uint64_t hi = std::min<uint64_t>(max_rows, budget_bytes / row_bytes);
    uint64_t lo = std::min<uint64_t>(hi, budget_bytes / est_stride);
    if (lo == 0) {
        // Explicit tiny budgets must still respect arena + index <= budget_bytes.
        uint64_t hcap = 0;
        const uint64_t idx = index_bytes_for_cap(1, hcap);
        return (sat_add_u64(row_bytes, idx) <= budget_bytes) ? 1u : 0u;
    }
    auto fits = [&](uint64_t c) -> bool {
        uint64_t arena_b = 0, hcap = 0;
        if (!checked_mul_u64(c, row_bytes, arena_b)) { return false; }
        const uint64_t idx_b = index_bytes_for_cap(c, hcap);
        return sat_add_u64(arena_b, idx_b) <= budget_bytes;
    };
    if (!fits(lo)) {
        hi = lo;
        lo = 0;
    }
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo + 1u) / 2u);
        if (fits(mid)) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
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
    const uint64_t base_req = sat_add_u64(
        sat_add_u64(non_ple_host_bytes, moe_expert_host_bytes),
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
        out.cache_budget_bytes = 0; // Fail-safe uncached read-through when RAM is unknown.
        out.reason = "ram_availability_unknown";
        return out;
    }
    const uint64_t req_with_ple = sat_add_u64(base_req, ple_table_bytes);
    const ZwaanPressureLevel pressure = host_mem.pressure_level();
    if (pressure == ZWAAN_PRESSURE_NORMAL &&
        eff_avail > req_with_ple &&
        (eff_avail - req_with_ple) >= out.os_reserve_bytes) {
        out.policy = PleResidencyPolicy::RamResident;
        out.cache_budget_bytes = 0;
        out.reason = "ram_rich_resident";
        return out;
    }

    // Monotonic dynamic cache sizing: 0 when oversubscribed, spare/2 below min_cache,
    // clamp(spare/16, min_cache, max_cache) once spare >= min_cache.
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

PleStorageTable::~PleStorageTable() {
    close();
}

void PleStorageTable::stop_prefetch_thread() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (!pf_thread_started_) { return; }
        pf_stop_ = true;
        cancel_flag_.store(true, std::memory_order_release);
        pf_cv_.notify_all();
        to_join = std::move(pf_thread_);
        pf_thread_started_ = false;
        pf_active_ = false;
        pf_submitted_ = false;
        pf_done_ = false;
    }
    if (to_join.joinable()) {
        to_join.join();
    }
}

void PleStorageTable::start_prefetch_thread_locked() {
    if (pf_thread_started_) { return; }
    pf_stop_ = false;
    pf_thread_started_ = true;
    pf_thread_ = std::thread([this] { prefetch_loop(); });
}

void PleStorageTable::prefetch_loop() {
    for (;;) {
        std::vector<uint64_t> rows;
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            pf_cv_.wait(lk, [&] { return pf_stop_ || pf_submitted_; });
            if (pf_stop_) { return; }
            pf_submitted_ = false;
            rows = pf_rows_;
        }
        std::vector<uint8_t> out;
        std::string err;
        bool ok = false;
        uint64_t need = 0;
        if (!checked_mul_u64(static_cast<uint64_t>(rows.size()), row_bytes_, need) ||
            need > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            err = "PLE prefetch output size overflow";
        } else {
            try {
                out.resize(static_cast<size_t>(need));
                ok = gather_batch(rows.data(), rows.size(), out.data(), out.size(), false, &err);
            } catch (const std::bad_alloc &) {
                out.clear();
                err = "PLE prefetch buffer allocation failed";
            }
        }
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_buf_ = std::move(out);
            pf_ok_ = ok;
            pf_err_ = std::move(err);
            pf_done_ = true;
            pf_done_cv_.notify_all();
        }
    }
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
    if (!checked_mul_u64(cap, row_bytes_, arena_b)) {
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
    // Backward-shift deletion preserves linear-probing invariants with ZERO tombstones.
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
        // Immediate-admit CLOCK eviction (approximates LRU without 2-hit cold penalty).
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

void PleStorageTable::close() {
    stop_prefetch_thread();
    io_.close();
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        arena_.clear(); arena_.shrink_to_fit();
        slot_to_row_.clear(); slot_to_row_.shrink_to_fit();
        ref_bits_.clear(); ref_bits_.shrink_to_fit();
        hash_table_.clear(); hash_table_.shrink_to_fit();
        cap_rows_ = used_rows_ = clock_hand_ = hash_mask_ = 0;
    }
    mmap_ptr_ = nullptr;
    open_ = false;
    cancel_flag_.store(false, std::memory_order_release);
}

void PleStorageTable::clear_cache() {
    std::lock_guard<std::mutex> lk(cache_mu_);
    used_rows_ = 0;
    clock_hand_ = 0;
    if (!ref_bits_.empty()) { std::fill(ref_bits_.begin(), ref_bits_.end(), 0); }
    if (!hash_table_.empty()) { std::fill(hash_table_.begin(), hash_table_.end(), kEmptyHashSlot); }
}

void PleStorageTable::reset_stats() {
    std::lock_guard<std::mutex> lk(cache_mu_);
    hits_ = misses_ = unique_misses_ = batch_calls_ = 0;
    disk_read_bytes_ = logical_miss_bytes_ = evictions_ = 0;
    io_errors_ = io_wait_us_ = total_prefill_batch_us_ = prefill_batches_ = 0;
}

PleStorageStats PleStorageTable::stats() const {
    std::lock_guard<std::mutex> lk(cache_mu_);
    PleStorageStats s{};
    s.hits = hits_;
    s.misses = misses_;
    s.unique_misses = unique_misses_;
    s.batch_calls = batch_calls_;
    s.disk_read_bytes = disk_read_bytes_;
    s.logical_miss_bytes = logical_miss_bytes_;
    s.evictions = evictions_;
    s.io_errors = io_errors_;
    s.io_wait_us = io_wait_us_;
    s.total_prefill_batch_us = total_prefill_batch_us_;
    s.prefill_batches = prefill_batches_;
    s.cache_capacity_rows = cap_rows_;
    s.cache_used_rows = used_rows_;
    s.cache_arena_bytes = static_cast<uint64_t>(arena_.size());
    s.cache_index_bytes = static_cast<uint64_t>(
        hash_table_.size() * sizeof(uint32_t) +
        slot_to_row_.size() * sizeof(uint64_t) +
        ref_bits_.size() * sizeof(uint8_t));
    s.policy = decision_.policy;
    s.io_backend = (mmap_ptr_ != nullptr) ? PleIoBackendKind::MmapDirect : io_.backend_kind();
    return s;
}

bool PleStorageTable::open(
        const NativeGgufModel &         model,
        const TensorDesc &              desc,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg,
        std::string *                   err_out) {
    if (desc.shard_index >= model.shards().size()) {
        if (err_out) { *err_out = "PLE tensor shard_index out of range"; }
        return false;
    }
    if (desc.n_dims < 2 || desc.ne[0] <= 0 || desc.ne[1] <= 0) {
        if (err_out) { *err_out = "PLE tensor requires >= 2 positive dimensions"; }
        return false;
    }
    const uint64_t n_rows = static_cast<uint64_t>(desc.ne[1]);
    if (desc.nbytes == 0 || (desc.nbytes % n_rows) != 0) {
        if (err_out) { *err_out = "PLE tensor byte size not divisible by n_rows"; }
        return false;
    }
    const uint64_t row_bytes = desc.nbytes / n_rows;
    if (desc.quant.block_size > 0 && desc.quant.type_size > 0) {
        const uint64_t bs = static_cast<uint64_t>(desc.quant.block_size);
        const uint64_t row_dim = static_cast<uint64_t>(desc.ne[0]);
        if ((row_dim % bs) != 0) {
            if (err_out) { *err_out = "PLE tensor ne[0] not divisible by quant block_size"; }
            return false;
        }
        uint64_t expected_row = 0;
        if (!checked_mul_u64(row_dim / bs, static_cast<uint64_t>(desc.quant.type_size), expected_row) ||
            expected_row != row_bytes) {
            if (err_out) { *err_out = "PLE row byte mismatch against quant layout"; }
            return false;
        }
    }

    const ShardInfo & si = model.shards()[desc.shard_index];
    PleShardSpec spec{};
    spec.path = si.path;
    spec.file_size = si.file_size;
    spec.tensor_file_offset = desc.file_offset;
    spec.tensor_nbytes = desc.nbytes;
    spec.borrowed_fd = model.shard_fd(desc.shard_index);
    spec.mapped_ptr = cfg.allow_mmap_ram_resident ? model.tensor_data(desc) : nullptr;
    shard_index_ = desc.shard_index;
    return open_raw(spec, desc.file_offset, desc.nbytes, n_rows, row_bytes, host_mem, cfg, err_out);
}

bool PleStorageTable::open_raw(
        const PleShardSpec &            shard,
        uint64_t                        tensor_file_offset,
        uint64_t                        tensor_nbytes,
        uint64_t                        n_rows,
        uint64_t                        row_bytes,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg,
        std::string *                   err_out) {
    close();
    if (n_rows == 0 || row_bytes == 0 || tensor_nbytes == 0) {
        if (err_out) { *err_out = "PLE open_raw requires positive n_rows, row_bytes, tensor_nbytes"; }
        return false;
    }
    uint64_t expected_nbytes = 0;
    if (!checked_mul_u64(n_rows, row_bytes, expected_nbytes) || expected_nbytes != tensor_nbytes) {
        if (err_out) { *err_out = "PLE open_raw overflow or n_rows*row_bytes != tensor_nbytes"; }
        return false;
    }
    uint64_t end_off = 0;
    if (!checked_add_u64(tensor_file_offset, tensor_nbytes, end_off) || end_off > shard.file_size) {
        if (err_out) { *err_out = "PLE tensor range overflows or exceeds shard file size"; }
        return false;
    }

    PleResidencyDecision dec = select_ple_residency_policy(
        host_mem, tensor_nbytes, cfg.non_ple_host_bytes, cfg.moe_expert_host_bytes, cfg.cache_budget_bytes);

    PleShardSpec s = shard;
    s.tensor_file_offset = tensor_file_offset;
    s.tensor_nbytes = tensor_nbytes;

    // Open I/O reader unless directly serving from opt-in mmap RAM-resident mapping.
    const bool use_mmap_direct = (dec.policy == PleResidencyPolicy::RamResident &&
                                  cfg.allow_mmap_ram_resident &&
                                  shard.mapped_ptr != nullptr);
    if (!use_mmap_direct) {
        if (dec.policy == PleResidencyPolicy::RamResident) {
            dec.policy = PleResidencyPolicy::StorageBackedBoundedCache;
            dec.cache_budget_bytes = std::min<uint64_t>(tensor_nbytes, 512ULL << 20);
            dec.reason = "ram_resident_no_mmap_bounded_pread";
        }
        std::vector<PleShardSpec> one_shard{s};
        if (!io_.open(one_shard, cfg.io_backend, cfg.use_o_direct, cfg.drop_page_cache, cfg.io_workers, err_out)) {
            return false;
        }
    }

    tensor_file_offset_ = tensor_file_offset;
    tensor_nbytes_ = tensor_nbytes;
    n_rows_ = n_rows;
    row_bytes_ = row_bytes;
    max_batch_rows_ = cfg.max_batch_rows > 0 ? cfg.max_batch_rows : (1u << 20);
    decision_ = dec;
    mmap_ptr_ = use_mmap_direct ? shard.mapped_ptr : nullptr;

    if (!use_mmap_direct) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (!init_cache_locked(dec.cache_budget_bytes, err_out)) {
            io_.close();
            return false;
        }
    }

    reset_stats();
    open_ = true;
    return true;
}

bool PleStorageTable::gather_batch(
        const uint64_t * row_ids,
        size_t           count,
        uint8_t *        out_buf,
        size_t           out_bytes,
        bool             is_prefill,
        std::string *    err_out) {
    if (!open_) {
        if (err_out) { *err_out = "PLE storage table is not open"; }
        return false;
    }
    if (count == 0) {
        return true;
    }
    if (!row_ids || !out_buf) {
        if (err_out) { *err_out = "PLE gather_batch received null pointer"; }
        return false;
    }
    if (count > max_batch_rows_) {
        if (err_out) { *err_out = "PLE batch row count exceeds max_batch_rows guard"; }
        return false;
    }
    uint64_t need_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(count), row_bytes_, need_bytes) ||
        need_bytes > static_cast<uint64_t>(out_bytes)) {
        if (err_out) { *err_out = "PLE output buffer too small or size overflow"; }
        return false;
    }

    const uint64_t t_start = now_us_ple();
    const size_t rb = static_cast<size_t>(row_bytes_);

    // Strict bounds check before any lookup or I/O.
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] >= n_rows_) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            ++io_errors_;
            if (err_out) { *err_out = "PLE row_id out of bounds"; }
            return false;
        }
    }

    if (mmap_ptr_ != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(out_buf + i * rb, mmap_ptr_ + static_cast<size_t>(row_ids[i]) * rb, rb);
        }
        std::lock_guard<std::mutex> lk(cache_mu_);
        hits_ += static_cast<uint64_t>(count);
        ++batch_calls_;
        if (is_prefill) {
            ++prefill_batches_;
            total_prefill_batch_us_ += (now_us_ple() - t_start);
        }
        return true;
    }

    // Phase 1 (under lock): hit-check cache, copy hits directly, deduplicate unique misses.
    struct UniqueMiss {
        uint64_t row_id    = 0;
        size_t   first_pos = 0;
    };
    struct DupCopy {
        size_t src_pos = 0;
        size_t dst_pos = 0;
    };
    std::vector<UniqueMiss> unique_misses;
    std::vector<DupCopy> dup_copies;
    std::unordered_map<uint64_t, size_t> miss_first_pos;
    miss_first_pos.reserve(count);
    uint64_t hit_count = 0;
    uint64_t miss_count = 0;

    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (size_t i = 0; i < count; ++i) {
            const uint64_t rid = row_ids[i];
            const uint32_t slot = cache_find_locked(rid);
            if (slot != kEmptyHashSlot) {
                ref_bits_[slot] = 1;
                std::memcpy(out_buf + i * rb, arena_.data() + static_cast<size_t>(slot) * rb, rb);
                ++hit_count;
            } else {
                ++miss_count;
                auto [it, inserted] = miss_first_pos.emplace(rid, i);
                if (inserted) {
                    unique_misses.push_back(UniqueMiss{rid, i});
                } else {
                    dup_copies.push_back(DupCopy{it->second, i});
                }
            }
        }
        hits_ += hit_count;
        misses_ += miss_count;
        ++batch_calls_;
    }

    // Phase 2 (unlocked!): read each unique miss ONCE straight into its first output slot.
    if (!unique_misses.empty()) {
        std::vector<PleReadRequest> reqs;
        reqs.reserve(unique_misses.size());
        for (const auto & um : unique_misses) {
            uint64_t row_off = 0, file_off = 0;
            if (!checked_mul_u64(um.row_id, row_bytes_, row_off) ||
                !checked_add_u64(tensor_file_offset_, row_off, file_off)) {
                std::lock_guard<std::mutex> lk(cache_mu_);
                ++io_errors_;
                if (err_out) { *err_out = "PLE row byte offset overflow"; }
                return false;
            }
            reqs.push_back(PleReadRequest{0u, file_off, row_bytes_, out_buf + um.first_pos * rb});
        }
        const PleReadBatchResult rres = io_.read_batch(reqs, &cancel_flag_);
        if (!rres.ok) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            if (!rres.cancelled) {
                io_errors_ += std::max<uint64_t>(1, rres.io_errors);
            }
            io_wait_us_ += rres.io_wait_us;
            if (err_out) { *err_out = rres.error; }
            return false;
        }

        // Scatter-copy duplicates in-memory (no lock needed; disjoint dst slots in caller out_buf).
        for (const auto & dc : dup_copies) {
            std::memcpy(out_buf + dc.dst_pos * rb, out_buf + dc.src_pos * rb, rb);
        }

        // Phase 3 (under lock): immediate-admit fetched unique rows into CLOCK/LRU cache.
        std::lock_guard<std::mutex> lk(cache_mu_);
        unique_misses_ += static_cast<uint64_t>(unique_misses.size());
        logical_miss_bytes_ += static_cast<uint64_t>(unique_misses.size()) * row_bytes_;
        disk_read_bytes_ += rres.disk_read_bytes;
        io_wait_us_ += rres.io_wait_us;

        if (cap_rows_ > 0) {
            const size_t start = unique_misses.size() > cap_rows_
                ? (unique_misses.size() - static_cast<size_t>(cap_rows_))
                : 0u;
            for (size_t i = start; i < unique_misses.size(); ++i) {
                cache_insert_immediate_locked(unique_misses[i].row_id,
                                              out_buf + unique_misses[i].first_pos * rb);
            }
        }
    }

    if (is_prefill) {
        const uint64_t dt = now_us_ple() - t_start;
        std::lock_guard<std::mutex> lk(cache_mu_);
        ++prefill_batches_;
        total_prefill_batch_us_ += dt;
    }
    return true;
}

bool PleStorageTable::gather_batch_i32(
        const int32_t * row_ids,
        size_t          count,
        uint8_t *       out_buf,
        size_t          out_bytes,
        bool            is_prefill,
        std::string *   err_out) {
    if (count == 0) { return true; }
    if (!row_ids) {
        if (err_out) { *err_out = "PLE gather_batch_i32 received null row_ids"; }
        return false;
    }
    if (count > max_batch_rows_) {
        if (err_out) { *err_out = "PLE batch row count exceeds max_batch_rows guard"; }
        return false;
    }
    std::vector<uint64_t> u64(count);
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] < 0) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            ++io_errors_;
            if (err_out) { *err_out = "PLE gather_batch_i32 rejected negative row_id"; }
            return false;
        }
        u64[i] = static_cast<uint64_t>(row_ids[i]);
    }
    return gather_batch(u64.data(), count, out_buf, out_bytes, is_prefill, err_out);
}

bool PleStorageTable::prefetch_async(
        const uint64_t * row_ids,
        size_t           count,
        std::string *    err_out) {
    if (!open_) {
        if (err_out) { *err_out = "PLE storage table is not open"; }
        return false;
    }
    if (count == 0) {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (pf_active_) {
            if (err_out) { *err_out = "PLE prefetch already in flight"; }
            return false;
        }
        pf_active_ = true;
        pf_done_ = true;
        pf_ok_ = true;
        pf_err_.clear();
        pf_buf_.clear();
        return true;
    }
    if (!row_ids) {
        if (err_out) { *err_out = "PLE prefetch_async received null row_ids"; }
        return false;
    }
    if (count > max_batch_rows_) {
        if (err_out) { *err_out = "PLE prefetch count exceeds max_batch_rows guard"; }
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (pf_active_) {
            if (err_out) { *err_out = "PLE prefetch already in flight"; }
            return false;
        }
        start_prefetch_thread_locked();
        pf_rows_.assign(row_ids, row_ids + count);
        pf_active_ = true;
        pf_done_ = false;
        pf_ok_ = false;
        pf_err_.clear();
        pf_submitted_ = true;
    }
    pf_cv_.notify_one();
    return true;
}

bool PleStorageTable::prefetch_async_i32(
        const int32_t * row_ids,
        size_t          count,
        std::string *   err_out) {
    if (count == 0) {
        return prefetch_async(nullptr, 0, err_out);
    }
    if (!row_ids) {
        if (err_out) { *err_out = "PLE prefetch_async_i32 received null row_ids"; }
        return false;
    }
    if (count > max_batch_rows_) {
        if (err_out) { *err_out = "PLE prefetch count exceeds max_batch_rows guard"; }
        return false;
    }
    std::vector<uint64_t> u64(count);
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] < 0) {
            if (err_out) { *err_out = "PLE prefetch_async_i32 rejected negative row_id"; }
            return false;
        }
        u64[i] = static_cast<uint64_t>(row_ids[i]);
    }
    return prefetch_async(u64.data(), count, err_out);
}

bool PleStorageTable::wait_and_gather(
        uint8_t *     out_buf,
        size_t        out_bytes,
        std::string * err_out) {
    std::vector<uint8_t> buf;
    bool ok = false;
    std::string err;
    {
        std::unique_lock<std::mutex> lk(pf_mu_);
        if (!pf_active_) {
            if (err_out) { *err_out = "PLE wait_and_gather called without active prefetch"; }
            return false;
        }
        pf_done_cv_.wait(lk, [&] { return pf_done_ || pf_stop_; });
        ok = pf_ok_;
        err = std::move(pf_err_);
        buf = std::move(pf_buf_);
        pf_active_ = false;
        pf_done_ = false;
        pf_ok_ = false;
    }
    if (!ok) {
        if (err_out) { *err_out = err.empty() ? "PLE prefetch failed" : err; }
        return false;
    }
    if (!buf.empty()) {
        if (!out_buf || out_bytes < buf.size()) {
            if (err_out) { *err_out = "PLE wait_and_gather destination buffer too small"; }
            return false;
        }
        std::memcpy(out_buf, buf.data(), buf.size());
    }
    return true;
}

bool PleStorageTable::has_pending_prefetch() const {
    std::lock_guard<std::mutex> lk(pf_mu_);
    return pf_active_;
}

} // namespace zwaan::native
