#pragma once
// Zwaan Native Buffer Pool & Resource Ownership Layer (G2.4).
//
// Zero llama.cpp dependencies (wraps libggml-base backend buffers & events directly).
// Zero global singletons: every ModelWeightStore (immutable shared model weights) and
// ZwaanBufferPool (per-context mutable & temporary execution buffers) has explicit RAII ownership.
// GPU & pinned-host buffer reuse uses per-slot ggml_backend_event_t synchronization (no global
// device sync) and supports transactional partial-allocation rollback.

#include "zwaan_gguf_loader.h"
#include "ggml-backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace zwaan::native {

enum class BufferClass : uint8_t {
    FileMappedImmutable = 0, // Read-only mmap shard views (shared across contexts)
    ModelWeightGpu      = 1, // Immutable GPU weight buffers (shared across contexts)
    ModelWeightHost     = 2, // Immutable host/repacked weight buffers (shared across contexts)
    ContextMutableGpu   = 3, // Per-context mutable GPU state (KV, recurrent state)
    ContextMutableHost  = 4, // Per-context mutable host state (host KV, activation staging)
    PinnedHostStaging   = 5, // Pinned host DMA bounce buffers (stream/event reusable)
    TempExecGpu         = 6, // Transient GPU compute / P3 layer staging buffers (reusable)
    TempExecHost        = 7, // Transient host scratch / unrepack buffers (reusable)
    Count               = 8,
};

const char * buffer_class_name(BufferClass cls);
bool buffer_class_is_immutable(BufferClass cls);
bool buffer_class_is_reusable(BufferClass cls);

struct BufferHandle {
    uint64_t              id            = 0;
    BufferClass           cls           = BufferClass::TempExecHost;
    ggml_backend_buffer_t buffer        = nullptr; // nullptr for pure file-mapped views
    void *                base          = nullptr;
    size_t                requested     = 0;
    size_t                capacity      = 0;
    bool                  is_host       = true;
    bool                  is_immutable  = false;

    bool valid() const { return id != 0 && base != nullptr; }
};

struct BufferPoolStats {
    uint64_t total_alloc_requests  = 0;
    uint64_t backing_allocations   = 0;
    uint64_t pool_hits             = 0;
    uint64_t partial_rollbacks     = 0;
    uint64_t events_recorded       = 0;
    uint64_t events_waited_stream  = 0;
    uint64_t events_synced_host    = 0;
    uint64_t live_handles          = 0;
    uint64_t pooled_free_slots     = 0;
    uint64_t active_requested_bytes = 0;
    uint64_t active_capacity_bytes  = 0;
    uint64_t pooled_reserved_bytes  = 0;
    uint64_t peak_active_bytes      = 0;
    uint64_t peak_reserved_bytes    = 0;
    std::array<uint64_t, static_cast<size_t>(BufferClass::Count)> active_bytes_by_class{};

    double reuse_ratio() const {
        return total_alloc_requests > 0
            ? static_cast<double>(pool_hits) / static_cast<double>(total_alloc_requests)
            : 0.0;
    }

    // Internal fragmentation across currently active allocations (capacity slack / active capacity).
    double fragmentation_ratio() const {
        if (active_capacity_bytes == 0 || active_requested_bytes > active_capacity_bytes) { return 0.0; }
        return static_cast<double>(active_capacity_bytes - active_requested_bytes) /
               static_cast<double>(active_capacity_bytes);
    }

    // Idle pooled capacity fraction relative to total reserved pool bytes.
    double idle_overhead_ratio() const {
        const uint64_t total_cap = active_capacity_bytes + pooled_reserved_bytes;
        if (total_cap == 0) { return 0.0; }
        return static_cast<double>(pooled_reserved_bytes) / static_cast<double>(total_cap);
    }
};

struct BatchAllocSpec {
    BufferClass                cls             = BufferClass::TempExecHost;
    ggml_backend_buffer_type_t buft            = nullptr;
    size_t                     size_bytes      = 0;
    ggml_backend_t             consumer_stream = nullptr;
    bool                       host_access     = false;
    std::string                label;
};

// Shared immutable model weight ownership (one instance per loaded model; thread-safe read-only sharing).
class ModelWeightStore {
public:
    ModelWeightStore() = default;
    ~ModelWeightStore();

    ModelWeightStore(const ModelWeightStore &) = delete;
    ModelWeightStore & operator=(const ModelWeightStore &) = delete;

    // Register a read-only file-mapped shard from NativeGgufModel (non-owning view bound to model lifetime).
    // If `ggml_wrapper` is non-null (e.g. from ggml_backend_cpu_buffer_from_ptr), ModelWeightStore
    // frees the wrapper handle on release_all() without touching the underlying mmap memory.
    BufferHandle register_file_mapped_view(
        const void *          base,
        size_t                length,
        const std::string &   label        = {},
        ggml_backend_buffer_t ggml_wrapper = nullptr);

    // Register an externally owned host weight buffer (e.g. ZwaanBlockQ4_0x8 tiles) wrapped
    // via ggml_backend_cpu_buffer_from_ptr. Counted under ModelWeightHost (not file-mapped);
    // release()/release_all() frees only the GGML wrapper handle.
    BufferHandle register_host_weight_wrapper(
        void *                base,
        size_t                length,
        const std::string &   label,
        ggml_backend_buffer_t ggml_wrapper);

    // Allocate an immutable GPU or host model weight buffer via GGML backend buffer type.
    // Returns invalid handle (and sets err_out) on OOM or budget overflow.
    BufferHandle allocate_weight_buffer(
        BufferClass                cls,
        ggml_backend_buffer_type_t buft,
        size_t                     size_bytes,
        std::string *              err_out = nullptr);

    void set_budget_cap_bytes(uint64_t max_bytes) { budget_cap_bytes_ = max_bytes; }
    uint64_t gpu_weight_bytes() const { return gpu_bytes_; }
    uint64_t host_weight_bytes() const { return host_bytes_; }
    uint64_t file_mapped_bytes() const { return file_mapped_bytes_; }
    size_t   buffer_count() const { return entries_.size(); }

    void release(const BufferHandle & handle);
    void release_all();

private:
    struct Entry {
        uint64_t              id     = 0;
        BufferClass           cls    = BufferClass::FileMappedImmutable;
        ggml_backend_buffer_t buffer = nullptr;
        void *                base   = nullptr;
        size_t                size   = 0;
        std::string           label;
    };

    mutable std::mutex mu_;
    std::vector<Entry> entries_;
    uint64_t           next_id_           = 1;
    uint64_t           budget_cap_bytes_  = 0; // 0 = unlimited
    uint64_t           gpu_bytes_         = 0;
    uint64_t           host_bytes_        = 0;
    uint64_t           file_mapped_bytes_ = 0;
};

// Context-scoped mutable & reusable execution buffer pool (NO global singleton).
class ZwaanBufferPool {
public:
    explicit ZwaanBufferPool(uint64_t max_budget_bytes = 0);
    ~ZwaanBufferPool();

    ZwaanBufferPool(const ZwaanBufferPool &) = delete;
    ZwaanBufferPool & operator=(const ZwaanBufferPool &) = delete;

    // Acquire a mutable or temporary buffer. Reuses a compatible pooled slot when available,
    // inserting stream-side event waits (or slot-local host sync if host_access=true) to guarantee
    // outstanding DMA/compute completes before reuse without any global device synchronization.
    BufferHandle acquire(
        BufferClass                cls,
        ggml_backend_buffer_type_t buft,
        size_t                     size_bytes,
        ggml_backend_t             consumer_stream = nullptr,
        bool                       host_access     = false,
        std::string *              err_out         = nullptr);

    // Transactional batch acquire: either all N buffers succeed, or all partially acquired
    // buffers are rolled back immediately with zero leaks.
    bool acquire_batch(
        const std::vector<BatchAllocSpec> & specs,
        std::vector<BufferHandle> &         out_handles,
        std::string *                       err_out = nullptr);

    // Release a handle back to the pool (if reusable) or free it immediately (if context-mutable).
    // When `producer_stream != nullptr` and the buffer's device supports events, records a
    // slot-local completion event without stalling the host.
    void release(const BufferHandle & handle, ggml_backend_t producer_stream = nullptr);

    // Explicitly drain and free all idle cached slots (keeps currently active handles intact).
    void trim_idle();

    // Synchronize all slot-local pending events and free every buffer (active + idle).
    void destroy_all();

    void set_max_budget_bytes(uint64_t max_bytes);
    BufferPoolStats stats() const;

private:
    struct Slot {
        uint64_t                   id              = 0;
        BufferClass                cls             = BufferClass::TempExecHost;
        ggml_backend_buffer_type_t buft            = nullptr;
        ggml_backend_dev_t         dev             = nullptr;
        ggml_backend_buffer_t      buffer          = nullptr;
        ggml_backend_event_t       ready_event     = nullptr;
        bool                       event_pending   = false;
        size_t                     capacity        = 0;
        size_t                     requested       = 0;
        bool                       in_use          = false;
        bool                       is_host         = true;
    };

    void destroy_slot_resources(Slot & s);
    uint64_t total_backing_bytes_locked() const;

    mutable std::mutex mu_;
    std::vector<Slot>  slots_;
    uint64_t           next_id_          = 1;
    uint64_t           max_budget_bytes_ = 0;
    BufferPoolStats    stats_{};
};

} // namespace zwaan::native
