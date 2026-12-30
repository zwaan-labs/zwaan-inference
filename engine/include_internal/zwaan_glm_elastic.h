#pragma once
// Zwaan Native GLM Tier-B/C Elastic KV <-> ExpertCache Coordinator (ZAEF R4-1).
//
// Opt-in experimental coordinator (disabled by default: enable_glm_elastic = false).
// Sits ABOVE existing ZwaanBufferPool, PagedKvCache, ExpertCache, and RecurrentStateStore
// without reimplementing those owners, patching GGML, or altering public C ABI.
//
// Guarantees:
//   - Single fixed-base slab allocated once from ZwaanBufferPool (zero dynamic address churn).
//   - Monotonic ABA-safe chunk generations (generation == 0 is always invalid).
//   - Per-stream fence tracking with optional ggml_backend_event_t synchronization.
//   - Non-borrowable KV reserve floor (kv_reserved_min_chunks).
//   - Bucketed hysteresis (borrow_quantum) driving graph_bucket_epoch for CUDA Graph safety.
//   - Transactional speculative-shadow isolation (commit / rollback freeze borrowing).
//   - Strict lock hierarchy: PagedKvCache::mu_ < ExpertCache::promo_mu_ < GlmElasticCoordinator::mu_.
//     NOTE: GlmReclaimCallback MUST NEVER call back into PagedKvCache.

#ifndef ZWAAN_GLM_EXTERNAL_ONLY
#include "zwaan_buffer_pool.h"
#include "ggml-backend.h"
#else
#include <cstddef>
#include <cstdint>
#include <string>
using ggml_backend_t             = struct ggml_backend_opaque *;
using ggml_backend_dev_t         = struct ggml_backend_opaque *;
using ggml_backend_buffer_t      = struct ggml_backend_opaque *;
using ggml_backend_buffer_type_t = struct ggml_backend_opaque *;
using ggml_backend_event_t       = struct ggml_backend_opaque *;
struct ggml_backend_dev_caps_ext { bool events = false; };
struct ggml_backend_dev_props { ggml_backend_dev_caps_ext caps{}; };
inline constexpr int GGML_BACKEND_BUFFER_USAGE_ANY = 0;
inline void ggml_backend_dev_get_props(ggml_backend_dev_t, ggml_backend_dev_props * p) { if (p) { p->caps.events = false; } }
inline ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t) { return nullptr; }
inline ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type() { return nullptr; }
inline void ggml_backend_buffer_set_usage(ggml_backend_buffer_t, int) {}
inline void ggml_backend_buffer_clear(ggml_backend_buffer_t, uint8_t) {}
inline ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t) { return nullptr; }
inline void ggml_backend_event_record(ggml_backend_event_t, ggml_backend_t) {}
inline void ggml_backend_event_synchronize(ggml_backend_event_t) {}
inline void ggml_backend_event_free(ggml_backend_event_t) {}
inline void ggml_backend_synchronize(ggml_backend_t) {}
namespace zwaan::native {
enum class BufferClass : uint8_t { ContextMutableGpu = 0, ContextMutableHost = 1 };
struct BufferHandle {
    ggml_backend_buffer_t buffer  = nullptr;
    void *                base    = nullptr;
    bool                  is_host = false;
    bool valid() const { return buffer != nullptr || base != nullptr; }
};
class ZwaanBufferPool {
public:
    BufferHandle acquire(BufferClass, ggml_backend_buffer_type_t, size_t, const char *, bool, std::string * err) {
        if (err) { *err = "external_only_mode"; }
        return {};
    }
    void release(const BufferHandle &, std::string *) {}
};
} // namespace zwaan::native
#endif

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace zwaan::native {

enum class GlmChunkState : uint8_t {
    Free                = 0,
    KvLivePrivate       = 1,
    KvSharedImmutable   = 2,
    SpecTxShadow        = 3,
    EcBorrowedReady     = 4,
    EcInUse             = 5,
    ReclaimingFenceWait = 6,
};

enum class GlmStatus : uint8_t {
    Ok                    = 0,
    ErrOutOfChunks        = 1,
    ErrLiveKvPinned       = 2,
    ErrSharedKvReferenced = 3,
    ErrMigratingBlock     = 4,
    ErrSpecTxActive       = 5,
    ErrFencePending       = 6,
    ErrStaleGeneration    = 7,
    ErrCrossStreamHazard  = 8,
    ErrInvalidTransition  = 9,
    ErrDoubleRelease      = 10,
    ErrBelowKvReserve     = 11,
    ErrInvalidArgument    = 12,
    ErrCancelled          = 13,
    ErrAllocFailed        = 14,
};

const char * glm_status_name(GlmStatus s);

struct GlmChunkHandle {
    uint32_t id         = std::numeric_limits<uint32_t>::max();
    uint32_t generation = 0;

    bool valid() const { return id != std::numeric_limits<uint32_t>::max() && generation != 0; }
    bool operator==(const GlmChunkHandle & o) const { return id == o.id && generation == o.generation; }
    bool operator!=(const GlmChunkHandle & o) const { return !(*this == o); }
};

struct GlmChunkMeta {
    GlmChunkState        state               = GlmChunkState::Free;
    uint32_t             generation          = 1;
    uint32_t             ref_count           = 0;
    uint32_t             exec_pins           = 0;
    bool                 mig_pending         = false;
    bool                 speculative_suffix  = false;
    int32_t              owner_id            = -1; // seq_id for KV, ec_group_id for EC
    uint64_t             tx_epoch            = 0;
    uint32_t             last_stream_id      = 0;
    uint64_t             pending_fence_seq   = 0;
    uint64_t             completed_fence_seq = 0;
    uint64_t             event_recorded_seq  = 0;
    uint32_t             fence_gen           = 0;
    bool                 fence_active        = false;
    bool                 event_pending       = false;
    bool                 event_sync_inflight = false;
    uint64_t             offset_bytes        = 0;
    ggml_backend_event_t fence_event         = nullptr;
};

struct GlmElasticConfig {
    bool     enabled                = false; // opt-in experimental; default OFF
    uint64_t chunk_bytes            = 0;     // 0 = auto-size from model geometry
    uint32_t n_chunks               = 0;
    uint32_t kv_reserved_min_chunks = 0;
    uint32_t borrow_quantum         = 4;
    uint64_t alignment              = 256;
    uint64_t max_slab_bytes         = 0;     // 0 = auto-size from free device/host budget
    double   max_kv_stride_overhead_frac = 0.20;
    double   max_ec_align_overhead_frac  = 0.15;
    bool     allow_host_slab_fallback    = false; // for CPU-only tests/validation
    // Test-only hooks (default off; never exposed on C ABI).
    bool     fail_fallback_pkv_alloc_for_test = false;
    uint64_t simulated_free_vram_bytes_for_test = 0;
};

struct GlmBipolarSlabConfig {
    uint64_t shared_region_bytes    = 0;   // [0, shared_region_bytes) shared KV (low->high) <-> EC (high->low)
    uint64_t tail_pad_bytes         = 0;   // safety pad for GGML MATRIX_ROW_PADDING init_tensor zeroing
    uint64_t scale_tail_bytes       = 0;   // optional contiguous EC down_scale tail after tail_pad_bytes
    uint64_t kv_block_bytes         = 0;   // exact interleaved KV block bytes (block_size * R_kv)
    uint32_t max_kv_blocks          = 0;
    uint32_t kv_reserved_min_blocks = 0;
    uint64_t ec_slot_bytes          = 0;   // exact AoS EC slot frame bytes (aligned to lcm(buf_align, ts...))
    uint32_t max_ec_slots           = 0;
    uint64_t ec_base_offset_bytes   = 0;   // shared_region_bytes - max_ec_slots * ec_slot_bytes
    uint32_t borrow_quantum         = 4;
    uint64_t alignment              = 256;
    bool     allow_host_slab_fallback = false;
};

// Test-only fault-injection knobs (all off by default; never exposed on C ABI).
struct GlmFaultConfig {
    bool    fail_slab_alloc      = false;
    int32_t fail_borrow_on_call  = -1; // >= 0 fails the Nth chunk inside borrow_for_expert_cache
    bool    force_fence_pending  = false;
    bool    force_reclaim_busy   = false;
};

struct GlmElasticStats {
    bool     initialized         = false;
    uint32_t total_chunks        = 0;
    uint32_t free_chunks         = 0;
    uint32_t kv_private_chunks   = 0;
    uint32_t kv_shared_chunks    = 0;
    uint32_t spec_shadow_chunks  = 0;
    uint32_t ec_borrowed_chunks  = 0;
    uint32_t ec_in_use_chunks    = 0;
    uint32_t reclaiming_chunks   = 0;
    uint32_t kv_reserved_min     = 0;
    uint32_t borrow_quantum      = 0;
    uint64_t graph_bucket_epoch  = 0;
    uint64_t active_tx_epoch     = 0;
    uint64_t slab_base_addr      = 0;
    uint64_t slab_total_bytes    = 0;
    uint64_t aligned_chunk_bytes = 0;
    uint64_t addr_changes        = 0;
    uint64_t dynamic_churn_bytes = 0;
    uint64_t elastic_resizes     = 0;
    uint64_t stw_fallbacks       = 0;
    uint64_t reclaim_callbacks   = 0;
    uint64_t alloc_failures      = 0;
    uint64_t cancellations       = 0;
    uint64_t last_resize_latency_us = 0;
    uint64_t max_resize_latency_us  = 0;
    bool     slab_is_host        = true;
    // Physical bipolar sharing & internal-vs-driver VRAM accounting (R4.1 Aşama A).
    bool     physical_sharing_active             = false;
    std::string admission_reason                 = "disabled";
    uint64_t kv_leased_bytes                     = 0;
    uint64_t ec_leased_bytes                     = 0;
    uint64_t kv_frontier_bytes                   = 0;
    uint64_t ec_frontier_bytes                   = 0;
    uint64_t kv_reserved_min_bytes               = 0;
    uint64_t internal_reclaimable_bytes          = 0;
    uint64_t internal_transferred_ec_to_kv_bytes = 0;
    uint64_t internal_transferred_kv_to_ec_bytes = 0;
    uint64_t driver_vram_returned_bytes          = 0; // Always 0 for fixed-base elastic reclaim
    uint64_t external_driver_vram_pressure_events = 0;
    uint64_t tail_pad_bytes                      = 0;
    uint64_t scale_tail_bytes                    = 0;
};

// Cooperative callback invoked when KV allocation hits Free == 0 (chunk mode) or ec_frontier (bipolar mode).
// Must NOT re-enter PagedKvCache (may lock ExpertCache::promo_mu_ and GlmElasticCoordinator::mu_).
using GlmReclaimCallback      = std::function<bool(uint32_t needed_chunks)>;
using GlmReclaimBytesCallback = std::function<bool(uint64_t needed_bytes)>;

class GlmElasticCoordinator {
public:
    static constexpr uint32_t kBipolarEcFlag = 0x80000000u;

    GlmElasticCoordinator() = default;
    ~GlmElasticCoordinator();

    GlmElasticCoordinator(const GlmElasticCoordinator &) = delete;
    GlmElasticCoordinator & operator=(const GlmElasticCoordinator &) = delete;

    // Allocates ONE fixed-base uniform chunk slab from `pool`.
    bool init(
        ZwaanBufferPool &        pool,
        ggml_backend_dev_t       gpu_dev,
        const GlmElasticConfig & cfg,
        std::string *            err_out = nullptr);

    // Allocates ONE fixed-base bipolar physical slab shared by PagedKvCache (low->high)
    // and ExpertCache (high->low) with exact non-overlapping byte frontiers.
    bool init_bipolar_slab(
        ZwaanBufferPool &            pool,
        ggml_backend_dev_t           gpu_dev,
        const GlmBipolarSlabConfig & bcfg,
        std::string *                err_out = nullptr);

    // Initializes uniform chunk coordinator over an externally owned slab (e.g. raw CUDA slab
    // in MB2 compute-sanitizer harness; never freed by destroy()).
    bool init_external_slab(
        void *                   external_base,
        uint64_t                 total_bytes,
        const GlmElasticConfig & cfg,
        std::string *            err_out = nullptr);

    void destroy();

    bool                  is_initialized() const { return initialized_.load(std::memory_order_acquire); }
    bool                  is_bipolar_physical() const { return bipolar_active_.load(std::memory_order_acquire); }
    uint64_t              slab_base_addr() const { return slab_base_addr_.load(std::memory_order_acquire); }
    ggml_backend_buffer_t slab_buffer() const;
    uint8_t *             slab_base_ptr() const;
    uint64_t              slab_total_bytes() const;
    uint64_t              aligned_chunk_bytes() const;
    uint64_t              scale_tail_offset_bytes() const;
    GlmBipolarSlabConfig  bipolar_config() const;
    uint64_t              chunk_offset(const GlmChunkHandle & h) const;
    uint64_t              graph_bucket_epoch() const { return graph_bucket_epoch_.load(std::memory_order_acquire); }
    uint64_t              active_tx_epoch() const;
    uint32_t              kv_reserved_min_chunks() const;
    bool                  is_cancelled() const { return cancelled_.load(std::memory_order_acquire); }

    void        cancel();
    void        reset_cancel();
    void        set_reclaim_callback(GlmReclaimCallback cb);
    void        set_reclaim_bytes_callback(GlmReclaimBytesCallback cb);
    void        set_admission_reason(const std::string & reason);
    std::string admission_reason() const;
    void        set_fault_config(const GlmFaultConfig & fc);
    void        record_elastic_resize_latency_us(uint64_t latency_us);
    std::vector<uint64_t> resize_latencies_us() const;
    void        record_stw_fallback();
    void        record_external_driver_vram_pressure();

    // KV chunk lifecycle (called by PagedKvCache hooks or directly by tests).
    GlmStatus alloc_kv_private(
        int32_t          seq_id,
        bool             is_spec_suffix,
        uint64_t         tx_epoch,
        GlmChunkHandle * out);
    GlmStatus acquire_kv_block_at(
        uint32_t         phys_slot,
        int32_t          seq_id,
        bool             is_spec_suffix,
        uint64_t         tx_epoch,
        GlmChunkHandle * out);
    GlmStatus promote_kv_shared(const GlmChunkHandle & h);
    GlmStatus add_kv_ref(const GlmChunkHandle & h);
    GlmStatus release_kv_ref(const GlmChunkHandle & h);
    GlmStatus set_migrating(const GlmChunkHandle & h, bool migrating);
    GlmStatus destroy_sequence_chunks(
        int32_t    seq_id,
        uint32_t * out_released = nullptr,
        uint32_t * out_deferred = nullptr);

    // Stream execution pinning & fence tracking (optional ggml_backend_event_t).
    GlmStatus pin_exec(const GlmChunkHandle & h, uint32_t stream_id, uint64_t fence_seq);
    GlmStatus unpin_exec(const GlmChunkHandle & h);
    GlmStatus record_stream_fence(
        const GlmChunkHandle & h,
        uint32_t               stream_id,
        uint64_t               fence_seq,
        ggml_backend_t         producer_stream);
    void      complete_fence(uint32_t stream_id, uint64_t fence_seq);
    uint32_t  poll_reclaim_fences(bool sync_pending = false);
    bool      is_chunk_fence_busy(const GlmChunkHandle & h) const;

    // Speculative transaction isolation (freezes EC borrowing while active).
    GlmStatus begin_spec_tx(
        uint64_t                      tx_epoch,
        uint32_t                      shadow_chunks,
        std::vector<GlmChunkHandle> * out);
    GlmStatus commit_spec_tx(uint64_t tx_epoch);
    GlmStatus rollback_spec_tx(uint64_t tx_epoch);

    // ExpertCache elastic borrowing / reclamation (transactional on borrow failure).
    GlmStatus borrow_for_expert_cache(
        uint32_t                      count,
        int32_t                       ec_group_id,
        std::vector<GlmChunkHandle> * out);
    GlmStatus borrow_ec_slots_bipolar(
        uint32_t                      count,
        int32_t                       ec_group_id,
        bool                          is_initial_lease,
        std::vector<GlmChunkHandle> * out);
    GlmStatus try_borrow_chunk(const GlmChunkHandle & h, int32_t ec_group_id);
    GlmStatus begin_reclaim_ec_chunk(const GlmChunkHandle & h, uint64_t fence_seq);
    GlmStatus finish_reclaim_after_fence(const GlmChunkHandle & h);

    GlmElasticStats stats() const;
    bool            check_invariants(std::string * err_out = nullptr) const;

private:
    bool           valid_live_handle_locked(const GlmChunkHandle & h) const;
    GlmChunkMeta * get_live_locked(const GlmChunkHandle & h);
    int32_t        find_free_index_locked() const;
    uint32_t       count_state_locked(GlmChunkState st) const;
    void           recycle_chunk_locked(GlmChunkMeta & c);
    void           update_graph_bucket_epoch_locked();
    void           recompute_bipolar_frontiers_locked();
    bool           check_bipolar_invariants_locked(std::string * err_out) const;
    void           populate_bipolar_stats_locked(GlmElasticStats & st) const;
    void           free_chunk_event_locked(GlmChunkMeta & c);
    void           reset_chunk_fence_locked(GlmChunkMeta & c);
    void           destroy_locked();
    template <typename Fn>
    void for_each_slot_locked(Fn && fn) {
        if (bipolar_active_.load(std::memory_order_acquire)) {
            for (auto & c : bipolar_kv_slots_) { fn(c); }
            for (auto & c : bipolar_ec_slots_) { fn(c); }
        } else {
            for (auto & c : chunks_) { fn(c); }
        }
    }

    mutable std::mutex       mu_;
    std::condition_variable  fence_sync_cv_;
    uint32_t                 active_event_syncs_  = 0;
    ZwaanBufferPool *        pool_                = nullptr;
    ggml_backend_dev_t       gpu_dev_             = nullptr;
    bool                     dev_supports_events_ = false;
    BufferHandle             slab_handle_{};
    void *                   external_base_       = nullptr;
    uint64_t                 external_total_bytes_ = 0;
    GlmElasticConfig         cfg_{};
    GlmBipolarSlabConfig     bcfg_{};
    GlmFaultConfig           fault_{};
    GlmReclaimCallback       reclaim_cb_;
    GlmReclaimBytesCallback  reclaim_bytes_cb_;
    std::string              admission_reason_    = "disabled";
    uint64_t                 aligned_chunk_bytes_ = 0;
    uint64_t                 active_tx_epoch_     = 0;
    uint64_t                 last_borrow_bucket_  = 0;
    uint64_t                 addr_changes_        = 0;
    uint64_t                 dynamic_churn_bytes_ = 0;
    uint64_t                 elastic_resizes_     = 0;
    uint64_t                 stw_fallbacks_       = 0;
    uint64_t                 reclaim_callbacks_   = 0;
    uint64_t                 alloc_failures_      = 0;
    uint64_t                 cancellations_       = 0;
    uint64_t                 last_resize_lat_us_  = 0;
    uint64_t                 max_resize_lat_us_   = 0;
    std::vector<uint64_t>    resize_latencies_us_;
    uint64_t                 kv_frontier_bytes_   = 0;
    uint64_t                 ec_frontier_bytes_   = 0;
    uint64_t                 kv_leased_bytes_     = 0;
    uint64_t                 ec_leased_bytes_     = 0;
    uint64_t                 transferred_ec_to_kv_bytes_ = 0;
    uint64_t                 transferred_kv_to_ec_bytes_ = 0;
    uint64_t                 external_vram_pressure_events_ = 0;
    int32_t                  borrow_calls_        = 0;
    std::vector<GlmChunkMeta> chunks_;
    std::vector<GlmChunkMeta> bipolar_kv_slots_;
    std::vector<GlmChunkMeta> bipolar_ec_slots_;
    std::vector<uint64_t>     stream_completed_seq_;
    std::atomic<bool>         initialized_{false};
    std::atomic<bool>         bipolar_active_{false};
    std::atomic<bool>         cancelled_{false};
    std::atomic<uint64_t>     graph_bucket_epoch_{0};
    std::atomic<uint64_t>     slab_base_addr_{0};
};

} // namespace zwaan::native
