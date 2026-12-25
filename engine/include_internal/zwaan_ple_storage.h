#pragma once
// Zwaan PLE / N-gram Storage-Backed Bounded Row Cache (Z6.5).
//
// Zero llama.cpp dependencies and zero ggml.h exposure.
// Model-agnostic for any large row-indexed quantized embedding table:
//   - Qwen4-35B-A3B: (128, 160003584) IQ4_NL (72 B/row, 10,986.57 MiB, shard 2)
//   - Gemma-4-E4B:   (10752, 262144) Q5_K   (7,392 B/row, 1,848.00 MiB, shard 0)
//   - Any future large row-indexed table across single or multi-shard GGUF files.
//
// Design grounded in Z6.5 measurements (scratch/z6-profiles/profile_report.md):
//   - NEVER defaults to mmap on bounded-RAM hosts (avoids 204 ms p95 stalls & 421 MiB bloat).
//   - Uses bounded multi-threaded sorted pread + POSIX_FADV_DONTNEED (optional O_DIRECT
//     w/ aligned straddle buffer on Linux; F_NOCACHE on macOS; OVERLAPPED on Win32).
//   - Immediate-admit CLOCK/LRU flat open-addressed table storing RAW quantized row bytes
//     (zero dequant bloat; 32 MiB 72B row cache beats 512 MiB 4K OS page cache).
//   - NO 2-hit / TinyLFU admission filter (penalizes cold uniques by -8..-9%).

#include "zwaan_admission.h"
#include "zwaan_gguf_loader.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace zwaan::native {

enum class PleStorageOverride : uint8_t {
    Auto         = 0,
    ForceStorage = 1,
    ForceRam     = 2,
};

inline PleStorageOverride parse_ple_storage_override_env() {
    const char * v = std::getenv("ZWAAN_PLE_STORAGE");
    if (!v || v[0] == '\0' || std::strcmp(v, "auto") == 0) {
        return PleStorageOverride::Auto;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "storage") == 0 || std::strcmp(v, "true") == 0) {
        return PleStorageOverride::ForceStorage;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "ram") == 0 || std::strcmp(v, "false") == 0) {
        return PleStorageOverride::ForceRam;
    }
    return PleStorageOverride::Auto;
}

inline uint64_t parse_ple_cache_mib_env() {
    const char * v = std::getenv("ZWAAN_PLE_CACHE_MIB");
    if (!v || v[0] == '\0') { return 0; }
    char * end = nullptr;
    const unsigned long long mib = std::strtoull(v, &end, 10);
    if (end == v || mib == 0) { return 0; }
    constexpr unsigned long long kMaxMib = (UINT64_MAX >> 20);
    return (mib > kMaxMib) ? (kMaxMib << 20) : (static_cast<uint64_t>(mib) << 20);
}

enum class PleResidencyPolicy : uint8_t {
    RamResident               = 0,
    StorageBackedBoundedCache = 1,
};

inline const char * ple_residency_policy_name(PleResidencyPolicy p) {
    switch (p) {
        case PleResidencyPolicy::RamResident:               return "ram_resident";
        case PleResidencyPolicy::StorageBackedBoundedCache: return "storage_backed_bounded_cache";
    }
    return "unknown";
}

enum class PleIoBackendKind : uint8_t {
    Auto                       = 0,
    PosixPreadMtSortedDontNeed = 1,
    PosixODirectMtSorted       = 2,
    DarwinPreadNoCache         = 3,
    Win32Overlapped            = 4,
    PortableFallback           = 5,
    MmapDirect                 = 6,
};

inline const char * ple_io_backend_name(PleIoBackendKind k) {
    switch (k) {
        case PleIoBackendKind::Auto:                       return "auto";
        case PleIoBackendKind::PosixPreadMtSortedDontNeed: return "posix_pread_mt_sorted_dontneed";
        case PleIoBackendKind::PosixODirectMtSorted:       return "posix_odirect_mt_sorted";
        case PleIoBackendKind::DarwinPreadNoCache:         return "darwin_pread_nocache";
        case PleIoBackendKind::Win32Overlapped:            return "win32_overlapped";
        case PleIoBackendKind::PortableFallback:           return "portable_fallback";
        case PleIoBackendKind::MmapDirect:                 return "mmap_direct";
    }
    return "unknown";
}

struct PleResidencyDecision {
    PleResidencyPolicy policy             = PleResidencyPolicy::StorageBackedBoundedCache;
    uint64_t           cache_budget_bytes = 0; // 0 when RamResident
    uint64_t           os_reserve_bytes   = 0;
    uint64_t           spare_ram_bytes    = 0;
    const char *       reason             = "uninitialized";
};

// Dynamic host/cgroup RAM policy selector (zero hardcoded machine thresholds).
// Selects RamResident only when keeping the full PLE table in RAM leaves at least
// `2 * dynamic_os_reserve_bytes` total margin above non-PLE host weights and MoE experts.
// Otherwise selects StorageBackedBoundedCache capped dynamically within [min_cache, max_cache].
PleResidencyDecision select_ple_residency_policy(
    const ZwaanHostMemorySnapshot & host_mem,
    uint64_t                        ple_table_bytes,
    uint64_t                        non_ple_host_bytes,
    uint64_t                        moe_expert_host_bytes,
    uint64_t                        explicit_cache_budget_bytes = 0,
    uint64_t                        min_cache_bytes             = 64ULL << 20,
    uint64_t                        max_cache_bytes             = 512ULL << 20);

struct PleTableConfig {
    uint64_t         cache_budget_bytes      = 0;     // 0 = auto from select_ple_residency_policy
    uint32_t         io_workers              = 0;     // 0 = auto clamp(phys_cores * 2, 2, 8)
    PleIoBackendKind io_backend              = PleIoBackendKind::Auto;
    bool             use_o_direct            = false; // optional Linux O_DIRECT w/ aligned straddle buffer
    bool             drop_page_cache         = true;  // POSIX_FADV_DONTNEED / Darwin F_NOCACHE
    bool             allow_mmap_ram_resident = false; // opt-in direct mmap serving when policy==RamResident
    uint64_t         max_batch_rows          = 1u << 20;
    uint64_t         non_ple_host_bytes      = 0;     // CPU-resident non-PLE dense/runtime bytes for policy math
    uint64_t         moe_expert_host_bytes   = 0;     // CPU-resident MoE expert bytes for policy math
};

struct PleShardSpec {
    std::string path;
    uint64_t    file_size           = 0;
    uint64_t    tensor_file_offset  = 0; // start of tensor inside shard (for interior-page fadvise clamping)
    uint64_t    tensor_nbytes       = 0;
    int         borrowed_fd         = -1; // optional fallback POSIX fd (not closed by reader)
    const uint8_t * mapped_ptr      = nullptr; // optional mmap base of tensor (used only if allow_mmap_ram_resident)
};

struct PleReadRequest {
    uint32_t  shard_index = 0;
    uint64_t  file_offset = 0; // absolute byte offset inside shard file
    uint64_t  length      = 0;
    uint8_t * dst         = nullptr;
};

struct PleReadBatchResult {
    bool        ok              = false;
    bool        cancelled       = false;
    uint64_t    disk_read_bytes = 0; // aligned OS/storage page bytes touched (coalesced)
    uint64_t    io_wait_us      = 0;
    uint64_t    io_errors       = 0;
    std::string error;
};

struct PleStorageStats {
    uint64_t           hits                   = 0;
    uint64_t           misses                 = 0;
    uint64_t           unique_misses          = 0;
    uint64_t           batch_calls            = 0;
    uint64_t           disk_read_bytes        = 0;
    uint64_t           logical_miss_bytes     = 0;
    uint64_t           evictions              = 0;
    uint64_t           io_errors              = 0;
    uint64_t           io_wait_us             = 0;
    uint64_t           total_prefill_batch_us = 0;
    uint64_t           prefill_batches        = 0;
    uint64_t           cache_capacity_rows    = 0;
    uint64_t           cache_used_rows        = 0;
    uint64_t           cache_arena_bytes      = 0;
    uint64_t           cache_index_bytes      = 0;
    PleResidencyPolicy policy                 = PleResidencyPolicy::StorageBackedBoundedCache;
    PleIoBackendKind   io_backend             = PleIoBackendKind::PortableFallback;

    double hit_rate() const {
        const uint64_t tot = hits + misses;
        return tot > 0 ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
    double read_amp() const {
        return logical_miss_bytes > 0
            ? static_cast<double>(disk_read_bytes) / static_cast<double>(logical_miss_bytes)
            : 0.0;
    }
    double avg_prefill_batch_us() const {
        return prefill_batches > 0
            ? static_cast<double>(total_prefill_batch_us) / static_cast<double>(prefill_batches)
            : 0.0;
    }
    uint64_t total_cache_bytes() const {
        return cache_arena_bytes + cache_index_bytes;
    }
};

struct PleMemoryFootprint {
    PleResidencyDecision decision;
    uint64_t             ple_table_bytes              = 0;
    uint64_t             non_ple_ram_bytes            = 0;
    uint64_t             moe_expert_ram_bytes         = 0;
    uint64_t             ram_required_resident_bytes  = 0;
    uint64_t             ram_required_storage_bytes   = 0;
    uint64_t             effective_ram_required_bytes = 0;
};

// Computes overflow-safe RAM requirements for both RamResident and StorageBackedBoundedCache modes.
PleMemoryFootprint compute_ple_memory_footprint(
    const ZwaanHostMemorySnapshot & host_mem,
    uint64_t                        ple_table_bytes,
    uint64_t                        non_ple_ram_bytes,
    uint64_t                        moe_expert_ram_bytes,
    uint64_t                        explicit_cache_budget_bytes = 0);

// Portable multi-threaded sorted positional I/O reader (implemented in zwaan_ple_io.cpp).
// Keeps persistent worker threads parked between batches (zero per-token thread spawn).
// Strictly fails closed on short/EOF/error reads — never fills destination buffers with zeros.
class PleIoReader {
public:
    PleIoReader();
    ~PleIoReader();

    PleIoReader(const PleIoReader &) = delete;
    PleIoReader & operator=(const PleIoReader &) = delete;

    bool open(
        const std::vector<PleShardSpec> & shards,
        PleIoBackendKind                  requested_backend,
        bool                              use_o_direct,
        bool                              drop_page_cache,
        uint32_t                          io_workers,
        std::string *                     err_out = nullptr);

    void close();

    bool             is_open() const { return open_; }
    PleIoBackendKind backend_kind() const { return backend_; }
    uint32_t         worker_count() const { return worker_count_; }

    // Sorts, coalesces overlapping same-page spans, dispatches across worker pool,
    // and enforces strict shard bounds + overflow guards on every request.
    PleReadBatchResult read_batch(
        std::vector<PleReadRequest> & requests,
        const std::atomic<bool> *     cancel_flag = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool                  open_         = false;
    PleIoBackendKind      backend_      = PleIoBackendKind::PortableFallback;
    uint32_t              worker_count_ = 0;
};

// Bounded, immediate-admit CLOCK/LRU row cache storing raw quantized rows.
// Thread safety: internal mutex guards hash index/arena metadata (never held across disk I/O).
// Decode lookahead: prefetch_async() submits work to one persistent background coordinator thread
// so Layer-1 PLE rows overlap with Layer-0 compute without spawning a thread per token.
class PleStorageTable {
public:
    PleStorageTable() = default;
    ~PleStorageTable();

    PleStorageTable(const PleStorageTable &) = delete;
    PleStorageTable & operator=(const PleStorageTable &) = delete;

    // Open directly from a NativeGgufModel tensor descriptor (single or multi-shard).
    bool open(
        const NativeGgufModel &         model,
        const TensorDesc &              desc,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg     = {},
        std::string *                   err_out = nullptr);

    // Open from an explicit raw shard specification (model-independent; useful for synthetic tests).
    bool open_raw(
        const PleShardSpec &            shard,
        uint64_t                        tensor_file_offset,
        uint64_t                        tensor_nbytes,
        uint64_t                        n_rows,
        uint64_t                        row_bytes,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg     = {},
        std::string *                   err_out = nullptr);

    void close();
    void clear_cache();
    void reset_stats();
    void cancel() { cancel_flag_.store(true, std::memory_order_release); }
    void reset_cancel() { cancel_flag_.store(false, std::memory_order_release); }

    bool             is_open() const { return open_; }
    uint64_t         n_rows() const { return n_rows_; }
    uint64_t         row_bytes() const { return row_bytes_; }
    uint64_t         table_bytes() const { return tensor_nbytes_; }
    uint32_t         shard_index() const { return shard_index_; }
    uint64_t         tensor_file_offset() const { return tensor_file_offset_; }
    PleResidencyDecision decision() const { return decision_; }
    PleIoBackendKind io_backend() const { return io_.backend_kind(); }
    PleStorageStats  stats() const;

    // Synchronous batched gather: copies raw quantized rows [count * row_bytes] into out_buf.
    // Deduplicates duplicate row IDs in-batch so each unique miss is fetched from storage ONCE.
    // Fails closed if any row_id >= n_rows, out_bytes < count * row_bytes, or any I/O error occurs.
    bool gather_batch(
        const uint64_t * row_ids,
        size_t           count,
        uint8_t *        out_buf,
        size_t           out_bytes,
        bool             is_prefill = false,
        std::string *    err_out    = nullptr);

    // Convenience overload for int32_t row indices produced by compute_qwen4_ple_rows().
    // Rejects any negative row index fail-closed.
    bool gather_batch_i32(
        const int32_t * row_ids,
        size_t          count,
        uint8_t *       out_buf,
        size_t          out_bytes,
        bool            is_prefill = false,
        std::string *   err_out    = nullptr);

    // Decode async lookahead: call before Layer 0 starts; overlaps Layer-1 PLE miss I/O
    // with Layer 0 attention+MoE. Only one prefetch may be in flight at a time.
    bool prefetch_async(
        const uint64_t * row_ids,
        size_t           count,
        std::string *    err_out = nullptr);

    bool prefetch_async_i32(
        const int32_t * row_ids,
        size_t          count,
        std::string *   err_out = nullptr);

    // Waits for in-flight prefetch_async() and copies [count * row_bytes] raw bytes to out_buf.
    // Fails closed if no prefetch is active, out_bytes is too small, or background I/O failed.
    bool wait_and_gather(
        uint8_t *     out_buf,
        size_t        out_bytes,
        std::string * err_out = nullptr);

    bool has_pending_prefetch() const;

private:
    static constexpr uint32_t kEmptyHashSlot = UINT32_MAX;

    bool init_cache_locked(uint64_t budget_bytes, std::string * err_out);
    uint32_t cache_find_locked(uint64_t row_id) const;
    void cache_hash_insert_locked(uint64_t row_id, uint32_t slot);
    void cache_hash_erase_locked(uint64_t row_id, uint32_t slot);
    void cache_insert_immediate_locked(uint64_t row_id, const uint8_t * raw_row);
    void start_prefetch_thread_locked();
    void stop_prefetch_thread();
    void prefetch_loop();

    bool                 open_               = false;
    uint32_t             shard_index_        = 0;
    uint64_t             tensor_file_offset_ = 0;
    uint64_t             tensor_nbytes_      = 0;
    uint64_t             n_rows_             = 0;
    uint64_t             row_bytes_          = 0;
    uint64_t             max_batch_rows_     = 1u << 20;
    const uint8_t *      mmap_ptr_           = nullptr;
    PleResidencyDecision decision_{};
    PleIoReader          io_;
    std::atomic<bool>    cancel_flag_{false};

    // Flat open-addressed CLOCK/LRU cache (guarded by cache_mu_, never held during disk I/O).
    mutable std::mutex    cache_mu_;
    uint64_t              cap_rows_     = 0;
    uint64_t              used_rows_    = 0;
    uint64_t              clock_hand_   = 0;
    uint64_t              hash_mask_    = 0;
    std::vector<uint8_t>  arena_;        // cap_rows_ * row_bytes_ raw quantized rows
    std::vector<uint64_t> slot_to_row_;  // [cap_rows_] row_id stored at arena slot
    std::vector<uint8_t>  ref_bits_;     // [cap_rows_] CLOCK reference bit
    std::vector<uint32_t> hash_table_;   // [index_cap] -> arena slot or kEmptyHashSlot

    // Telemetry (guarded by cache_mu_).
    uint64_t hits_                   = 0;
    uint64_t misses_                 = 0;
    uint64_t unique_misses_          = 0;
    uint64_t batch_calls_            = 0;
    uint64_t disk_read_bytes_        = 0;
    uint64_t logical_miss_bytes_     = 0;
    uint64_t evictions_              = 0;
    uint64_t io_errors_              = 0;
    uint64_t io_wait_us_             = 0;
    uint64_t total_prefill_batch_us_ = 0;
    uint64_t prefill_batches_        = 0;

    // Persistent single prefetch coordinator thread (avoids per-token thread spawn).
    mutable std::mutex      pf_mu_;
    std::condition_variable pf_cv_;
    std::condition_variable pf_done_cv_;
    std::thread             pf_thread_;
    bool                    pf_thread_started_ = false;
    bool                    pf_stop_           = false;
    bool                    pf_active_         = false;
    bool                    pf_submitted_      = false;
    bool                    pf_done_           = false;
    bool                    pf_ok_             = false;
    std::string             pf_err_;
    std::vector<uint64_t>   pf_rows_;
    std::vector<uint8_t>    pf_buf_;
};

} // namespace zwaan::native
