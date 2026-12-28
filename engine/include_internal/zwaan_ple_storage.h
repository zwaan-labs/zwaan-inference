#pragma once
// Zwaan PLE / Engram Storage-Backed Bounded Row Cache & Multi-Shard Registry (Z6.5 / Z10F C1b).
//
// Zero llama.cpp dependencies, zero ggml.h exposure, zero mandatory liburing dependency.
// Model-agnostic for any large row-indexed quantized embedding table:
//   - Embedded in main single/multi-shard GGUF, OR standalone external --ple/--engram GGUF.
//   - Joint 3-tier budget arbitration: Tier 0 VRAM hot-row (lowest priority after KV+EC),
//     Tier 1 RAM-head pin (commit/cgroup/zram/PSI/major-fault guarded), Tier 2 SSD-tail CLOCK cache.
//   - Immediate-admit CLOCK/LRU flat open-addressed table storing RAW quantized row bytes
//     (zero dequant bloat, backward-shift deletion, zero 2-hit/TinyLFU cold penalty).

#include "zwaan_admission.h"
#include "zwaan_gguf_loader.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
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
    PosixIoUring               = 7, // optional compile-flagged Linux shim w/ runtime probe + pread fallback
    Win32OverlappedNoBuffering = 8, // Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED w/ straddle bounce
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
        case PleIoBackendKind::PosixIoUring:               return "posix_io_uring";
        case PleIoBackendKind::Win32OverlappedNoBuffering: return "win32_overlapped_no_buffering";
    }
    return "unknown";
}

// Canonical PLE / Engram table tensor aliases (fail-closed matching across loader, residency, W4).
inline bool is_engram_table_tensor_name(const std::string & name) {
    return name == "per_layer_token_embd.weight" ||
           name == "engram_embd.weight" ||
           name == "gemma3n.per_layer_token_embd.weight";
}

struct PleResidencyDecision {
    PleResidencyPolicy policy             = PleResidencyPolicy::StorageBackedBoundedCache;
    uint64_t           cache_budget_bytes = 0; // 0 when RamResident
    uint64_t           os_reserve_bytes   = 0;
    uint64_t           spare_ram_bytes    = 0;
    const char *       reason             = "uninitialized";
};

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
    uint64_t         head_pin_bytes          = 0;     // Tier 1 RAM-head pin budget (commit/pressure guarded)
    uint64_t         vram_hot_bytes          = 0;     // Optional Tier 0 VRAM budget (tracked in policy/stats)
    uint32_t         io_workers              = 0;     // 0 = auto clamp(phys_cores * 2, 2, 8)
    PleIoBackendKind io_backend              = PleIoBackendKind::Auto;
    bool             use_o_direct            = false; // optional Linux O_DIRECT / Win32 NO_BUFFERING
    bool             drop_page_cache         = true;  // POSIX_FADV_DONTNEED / Darwin F_NOCACHE
    bool             allow_mmap_ram_resident = false; // opt-in direct mmap serving when policy==RamResident
    bool             virtual_lock_head       = false; // opt-in bounded page locking for Tier 1 head
    uint64_t         max_batch_rows          = 1u << 20;
    uint64_t         non_ple_host_bytes      = 0;
    uint64_t         moe_expert_host_bytes   = 0;
};

struct PleShardSpec {
    std::string     path;
    uint64_t        file_size          = 0;
    uint64_t        tensor_file_offset = 0; // start of tensor slice inside shard
    uint64_t        tensor_nbytes      = 0;
    int             borrowed_fd        = -1;
    const uint8_t * mapped_ptr         = nullptr;
};

// Maps a contiguous logical table byte span [logical_begin, logical_end) to a shard slice.
struct EngramShardSpan {
    uint64_t logical_begin = 0;
    uint64_t logical_end   = 0;
    uint32_t shard_index   = 0;
    uint64_t file_offset   = 0;
    uint64_t file_size     = 0;
};

// Metadata specification for embedded or standalone external --ple/--engram GGUF tables.
struct EngramTableSpec {
    uint32_t                     table_id          = 0;
    std::string                  tensor_name;
    std::string                  external_gguf_path;
    uint64_t                     n_rows            = 0;
    uint64_t                     row_bytes         = 0;
    int32_t                      quant_type_id     = -1; // -1 = accept any valid quant
    int32_t                      ngram_size        = 0;  // 0 = skip metadata check
    int32_t                      n_heads           = 0;  // 0 = skip metadata check
    int32_t                      head_dim          = 0;  // 0 = skip metadata check
    std::vector<int64_t>         head_offsets;
    std::vector<int64_t>         head_vocab_sizes;
    std::string                  token_map_digest;
    std::vector<EngramShardSpan> spans;
    std::vector<PleShardSpec>    shards;
};

// Pure-function joint VRAM + Host RAM 3-tier arbitration input/output (zwaan_engram_budget.cpp).
struct EngramTierInput {
    ZwaanHostMemorySnapshot host_mem{};
    uint64_t                free_vram_bytes             = 0;
    uint64_t                total_vram_bytes            = 0;
    uint64_t                non_ple_host_bytes          = 0;
    uint64_t                moe_expert_host_bytes       = 0;
    uint64_t                kv_host_reserve_bytes       = 0;
    uint64_t                vram_non_ec_required_bytes  = 0;
    uint64_t                expert_cache_demand_bytes   = 0;
    uint64_t                engram_table_bytes          = 0;
    uint64_t                ring_slab_bytes             = 0;
    uint64_t                explicit_head_bytes         = 0;
    uint64_t                explicit_cache_bytes        = 0;
    uint64_t                explicit_vram_bytes         = 0;
    uint64_t                min_cache_bytes             = 64ULL << 20;
    uint64_t                max_cache_bytes             = 512ULL << 20;
    uint64_t                min_vram_hot_bytes          = 16ULL << 20;
    uint64_t                major_faults_delta          = 0;
    uint64_t                major_faults_demote_thresh  = 1024;
    bool                    gpu_supports_raw_quant      = false;
    bool                    has_active_pressure_override = false;
    ZwaanPressureLevel      pressure_override           = ZWAAN_PRESSURE_NORMAL;
};

struct EngramTierPlan {
    PleResidencyPolicy policy                 = PleResidencyPolicy::StorageBackedBoundedCache;
    uint64_t           os_reserve_bytes       = 0;
    uint64_t           spare_ram_bytes        = 0;
    uint64_t           vram_expert_cache_bytes = 0;
    uint64_t           vram_engram_hot_bytes  = 0; // Tier 0 (strictly 0 unless surplus after KV+EC)
    uint64_t           ram_head_bytes         = 0; // Tier 1 (commit/cgroup/zram/PSI/swap guarded)
    uint64_t           ssd_cache_bytes        = 0; // Tier 2 (CLOCK/LRU row cache)
    uint64_t           ring_slab_bytes        = 0;
    bool               swap_blocked_tier1     = false;
    bool               major_fault_demoted    = false;
    const char *       reason                 = "uninitialized";
};

EngramTierPlan plan_joint_host_vram_tiers(const EngramTierInput & in);

// Validates sorted non-overlapping spans covering [0, total_bytes).
bool validate_engram_shard_spans(
    const std::vector<EngramShardSpan> & spans,
    const std::vector<PleShardSpec> &    shards,
    uint64_t                             total_bytes,
    std::string *                        err_out = nullptr);

struct PleReadRequest {
    uint32_t  shard_index = 0;
    uint64_t  file_offset = 0;
    uint64_t  length      = 0;
    uint8_t * dst         = nullptr;
};

// Maps a logical byte range [logical_offset, logical_offset + length) across 1+ shard spans.
bool map_logical_range_to_requests(
    const std::vector<EngramShardSpan> & spans,
    uint64_t                             logical_offset,
    uint64_t                             length,
    uint8_t *                            dst,
    std::vector<PleReadRequest> &        out_reqs,
    std::string *                        err_out = nullptr);

struct PleReadBatchResult {
    bool        ok              = false;
    bool        cancelled       = false;
    uint64_t    disk_read_bytes = 0;
    uint64_t    io_wait_us      = 0;
    uint64_t    io_errors       = 0;
    std::string error;
};

struct PleStorageStats {
    uint64_t           hits                   = 0;
    uint64_t           hits_vram              = 0;
    uint64_t           hits_ram_head          = 0;
    uint64_t           hits_ssd_cache         = 0;
    uint64_t           misses                 = 0;
    uint64_t           unique_misses          = 0;
    uint64_t           batch_calls            = 0;
    uint64_t           disk_read_bytes        = 0;
    uint64_t           aligned_disk_bytes     = 0;
    uint64_t           logical_miss_bytes     = 0;
    uint64_t           evictions              = 0;
    uint64_t           io_errors              = 0;
    uint64_t           io_wait_us             = 0;
    uint64_t           ticket_wait_stall_us   = 0;
    uint64_t           cancelled_tickets      = 0;
    uint64_t           total_prefill_batch_us = 0;
    uint64_t           prefill_batches        = 0;
    uint64_t           cache_capacity_rows    = 0;
    uint64_t           cache_used_rows        = 0;
    uint64_t           cache_arena_bytes      = 0;
    uint64_t           cache_index_bytes      = 0;
    uint64_t           ram_head_rows          = 0;
    uint64_t           ram_head_bytes         = 0;
    PleResidencyPolicy policy                 = PleResidencyPolicy::StorageBackedBoundedCache;
    PleIoBackendKind   io_backend             = PleIoBackendKind::PortableFallback;

    double hit_rate() const {
        const uint64_t tot = hits + misses;
        return tot > 0 ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
    double hit_rate_vram() const {
        const uint64_t tot = hits + misses;
        return tot > 0 ? static_cast<double>(hits_vram) / static_cast<double>(tot) : 0.0;
    }
    double hit_rate_ram_head() const {
        const uint64_t tot = hits + misses;
        return tot > 0 ? static_cast<double>(hits_ram_head) / static_cast<double>(tot) : 0.0;
    }
    double hit_rate_ssd_cache() const {
        const uint64_t tot = hits + misses;
        return tot > 0 ? static_cast<double>(hits_ssd_cache) / static_cast<double>(tot) : 0.0;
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
        return cache_arena_bytes + cache_index_bytes + ram_head_bytes;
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

PleMemoryFootprint compute_ple_memory_footprint(
    const ZwaanHostMemorySnapshot & host_mem,
    uint64_t                        ple_table_bytes,
    uint64_t                        non_ple_ram_bytes,
    uint64_t                        moe_expert_ram_bytes,
    uint64_t                        explicit_cache_budget_bytes = 0);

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

class PleStorageTable {
public:
    PleStorageTable() = default;
    ~PleStorageTable();

    PleStorageTable(const PleStorageTable &) = delete;
    PleStorageTable & operator=(const PleStorageTable &) = delete;

    bool open(
        const NativeGgufModel &         model,
        const TensorDesc &              desc,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg     = {},
        std::string *                   err_out = nullptr);

    bool open_raw(
        const PleShardSpec &            shard,
        uint64_t                        tensor_file_offset,
        uint64_t                        tensor_nbytes,
        uint64_t                        n_rows,
        uint64_t                        row_bytes,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg     = {},
        std::string *                   err_out = nullptr);

    bool open_raw_spans(
        const std::vector<PleShardSpec> &    shards,
        const std::vector<EngramShardSpan> & spans,
        uint64_t                             n_rows,
        uint64_t                             row_bytes,
        const ZwaanHostMemorySnapshot &      host_mem,
        const PleTableConfig &               cfg     = {},
        std::string *                        err_out = nullptr);

    // Opens a standalone external --ple/--engram GGUF read-only with strict metadata validation.
    bool open_external_gguf(
        const std::string &             path,
        const EngramTableSpec &         expected,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg     = {},
        std::string *                   err_out = nullptr);

    void close();
    void clear_cache();
    void reset_stats();
    void cancel() { cancel_flag_.store(true, std::memory_order_release); }
    void reset_cancel() { cancel_flag_.store(false, std::memory_order_release); }
    // Pressure-driven demotion: Elevated shrinks Tier 2; Critical clears Tier 2 and unlocked Tier 1 head.
    void apply_pressure(ZwaanPressureLevel level);
    void record_cancelled_ticket();
    void record_ticket_wait_stall(uint64_t us);

    bool             is_open() const { return open_; }
    uint64_t         n_rows() const { return n_rows_; }
    uint64_t         row_bytes() const { return row_bytes_; }
    uint64_t         table_bytes() const { return tensor_nbytes_; }
    uint32_t         shard_index() const { return shard_index_; }
    uint64_t         tensor_file_offset() const { return tensor_file_offset_; }
    size_t           span_count() const { return spans_.size(); }
    PleResidencyDecision decision() const { return decision_; }
    PleIoBackendKind io_backend() const { return io_.backend_kind(); }
    PleStorageStats  stats() const;

    bool gather_batch(
        const uint64_t *          row_ids,
        size_t                    count,
        uint8_t *                 out_buf,
        size_t                    out_bytes,
        bool                      is_prefill      = false,
        std::string *             err_out         = nullptr,
        const std::atomic<bool> * cancel_override = nullptr);

    bool gather_batch_i32(
        const int32_t * row_ids,
        size_t          count,
        uint8_t *       out_buf,
        size_t          out_bytes,
        bool            is_prefill = false,
        std::string *   err_out    = nullptr);

    bool prefetch_async(
        const uint64_t * row_ids,
        size_t           count,
        std::string *    err_out = nullptr);

    bool prefetch_async_i32(
        const int32_t * row_ids,
        size_t          count,
        std::string *   err_out = nullptr);

    bool wait_and_gather(
        uint8_t *     out_buf,
        size_t        out_bytes,
        std::string * err_out = nullptr);

    bool has_pending_prefetch() const;

private:
    static constexpr uint32_t kEmptyHashSlot = UINT32_MAX;

    bool init_cache_locked(uint64_t budget_bytes, std::string * err_out);
    bool init_ram_head_locked(uint64_t head_bytes, bool try_vlock, std::string * err_out);
    void free_ram_head_locked();
    uint32_t cache_find_locked(uint64_t row_id) const;
    void cache_hash_insert_locked(uint64_t row_id, uint32_t slot);
    void cache_hash_erase_locked(uint64_t row_id, uint32_t slot);
    void cache_insert_immediate_locked(uint64_t row_id, const uint8_t * raw_row);
    void start_prefetch_thread_locked();
    void stop_prefetch_thread();
    void prefetch_loop();

    bool                         open_               = false;
    uint32_t                     shard_index_        = 0;
    uint64_t                     tensor_file_offset_ = 0;
    uint64_t                     tensor_nbytes_      = 0;
    uint64_t                     n_rows_             = 0;
    uint64_t                     row_bytes_          = 0;
    uint64_t                     max_batch_rows_     = 1u << 20;
    uint64_t                     base_cache_budget_  = 0;
    const uint8_t *              mmap_ptr_           = nullptr;
    std::unique_ptr<NativeGgufModel> owned_ext_gguf_;
    std::vector<EngramShardSpan> spans_;
    PleResidencyDecision         decision_{};
    PleIoReader                  io_;
    std::atomic<bool>            cancel_flag_{false};

    mutable std::mutex    cache_mu_;
    // Tier 1 RAM-head pin (raw quantized rows [0, ram_head_rows_)).
    uint64_t              ram_head_rows_  = 0;
    bool                  ram_head_locked_ = false;
    std::vector<uint8_t>  ram_head_buf_;
    // Tier 2 CLOCK/LRU row cache.
    uint64_t              cap_rows_     = 0;
    uint64_t              used_rows_    = 0;
    uint64_t              clock_hand_   = 0;
    uint64_t              hash_mask_    = 0;
    std::vector<uint8_t>  arena_;
    std::vector<uint64_t> slot_to_row_;
    std::vector<uint8_t>  ref_bits_;
    std::vector<uint32_t> hash_table_;

    uint64_t hits_                   = 0;
    uint64_t hits_vram_              = 0;
    uint64_t hits_ram_head_          = 0;
    uint64_t hits_ssd_cache_         = 0;
    uint64_t misses_                 = 0;
    uint64_t unique_misses_          = 0;
    uint64_t batch_calls_            = 0;
    uint64_t disk_read_bytes_        = 0;
    uint64_t aligned_disk_bytes_     = 0;
    uint64_t logical_miss_bytes_     = 0;
    uint64_t evictions_              = 0;
    uint64_t io_errors_              = 0;
    uint64_t io_wait_us_             = 0;
    uint64_t ticket_wait_stall_us_   = 0;
    uint64_t cancelled_tickets_      = 0;
    uint64_t total_prefill_batch_us_ = 0;
    uint64_t prefill_batches_        = 0;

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

// Multi-table / multi-layer Engram registry with shared pressure hysteresis integration.
class EngramTableManager {
public:
    EngramTableManager() = default;
    ~EngramTableManager() { close_all(); }

    EngramTableManager(const EngramTableManager &) = delete;
    EngramTableManager & operator=(const EngramTableManager &) = delete;

    bool register_embedded(
        uint32_t                        table_id,
        const NativeGgufModel &         model,
        const TensorDesc &              desc,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg     = {},
        std::string *                   err_out = nullptr);

    bool register_external_gguf(
        uint32_t                        table_id,
        const std::string &             path,
        const EngramTableSpec &         expected,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg     = {},
        std::string *                   err_out = nullptr);

    bool register_raw_spans(
        uint32_t                             table_id,
        const std::vector<PleShardSpec> &    shards,
        const std::vector<EngramShardSpan> & spans,
        uint64_t                             n_rows,
        uint64_t                             row_bytes,
        const ZwaanHostMemorySnapshot &      host_mem,
        const PleTableConfig &               cfg     = {},
        std::string *                        err_out = nullptr);

    PleStorageTable *       table(uint32_t table_id);
    const PleStorageTable * table(uint32_t table_id) const;
    size_t                  table_count() const { return tables_.size(); }
    ZwaanPressureLevel      update_pressure(const ZwaanHostMemorySnapshot & snap, uint64_t now_ms);
    void                    close_all();

private:
    std::map<uint32_t, std::unique_ptr<PleStorageTable>> tables_;
    ZwaanPressureHysteresis                              hyst_{};
};

} // namespace zwaan::native
