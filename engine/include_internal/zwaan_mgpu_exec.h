#pragma once
// Zwaan Native Multi-GPU Transactional Allocator & Backend Bundle (Z9.3).
//
// Enforces:
//   1. Strict per-device memory accounting (NEVER pools VRAM across devices)
//   2. Atomic batch allocation with full rollback on partial OOM
//   3. Generation-safe handle release (rejects double-free and stale handles)
//   4. Deterministic [gpu_0, ..., gpu_n-1, cpu] ggml_backend_sched_t ordering
//   5. Safe teardown order: cancel -> drain events -> free compute -> free weights -> free sched -> free backends

#include "ggml-backend.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_mgpu_topology.h"
#include "zwaan_mgpu_transfer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native {

struct MgpuDeviceAllocation {
    uint64_t              id         = 0;
    uint32_t              generation = 0;
    uint32_t              device_id  = 0;
    BufferClass           cls        = BufferClass::TempExecGpu;
    ggml_backend_buffer_t buffer     = nullptr;
    void *                mock_token = nullptr;
    uint64_t              size_bytes = 0;

    bool valid() const {
        return id != 0 && generation != 0 && (buffer != nullptr || mock_token != nullptr);
    }
};

struct MgpuAllocSpec {
    uint32_t                   device_id  = 0;
    BufferClass                cls        = BufferClass::TempExecGpu;
    ggml_backend_buffer_type_t buft       = nullptr;
    uint64_t                   size_bytes = 0;
    std::string                label;
};

struct MgpuAllocOps {
    void * ctx = nullptr;

    bool (*alloc_buffer)(
        void *                     ctx,
        uint32_t                   device_id,
        ggml_backend_buffer_type_t buft,
        uint64_t                   size_bytes,
        BufferClass                cls,
        ggml_backend_buffer_t *    out_buf,
        void **                    out_mock_token,
        uint64_t *                 out_actual_bytes) = nullptr;

    void (*free_buffer)(
        void *                ctx,
        uint32_t              device_id,
        ggml_backend_buffer_t buf,
        void *                mock_token,
        uint64_t              size_bytes) = nullptr;
};

MgpuAllocOps make_ggml_mgpu_alloc_ops();

struct MgpuDeviceMemAccounting {
    uint32_t device_id             = 0;
    uint64_t total_bytes           = 0;
    uint64_t reserve_bytes         = 0;
    uint64_t usable_bytes          = 0;
    uint64_t live_bytes            = 0;
    uint64_t peak_bytes            = 0;
    uint64_t live_allocations      = 0;
    uint64_t rollbacks             = 0;
    uint64_t rejected_double_free  = 0;
    uint64_t rejected_stale_handle = 0;
};

class MgpuMultiDeviceAllocator {
public:
    explicit MgpuMultiDeviceAllocator(
        const std::vector<MgpuDeviceInfo> & devices,
        MgpuAllocOps                        ops = make_ggml_mgpu_alloc_ops());
    ~MgpuMultiDeviceAllocator();

    MgpuMultiDeviceAllocator(const MgpuMultiDeviceAllocator &) = delete;
    MgpuMultiDeviceAllocator & operator=(const MgpuMultiDeviceAllocator &) = delete;

    MgpuError allocate(const MgpuAllocSpec & spec, MgpuDeviceAllocation * out_alloc);

    // Transactional batch allocation: if item k fails OOM or exceeds per-device usable_bytes,
    // rolls back ALL prior succeeded allocations in reverse order so live_bytes[d] returns to
    // its exact pre-batch value across every device.
    MgpuError allocate_batch(
        const std::vector<MgpuAllocSpec> &  specs,
        std::vector<MgpuDeviceAllocation> & out_allocs);

    // Generation-safe release rejecting double-free and stale handles cleanly.
    MgpuError release(const MgpuDeviceAllocation & alloc);

    void release_all();

    bool     accounting(uint32_t device_id, MgpuDeviceMemAccounting * out) const;
    uint64_t total_rollbacks() const;
    uint64_t total_rejected_double_frees() const;
    uint64_t total_rejected_stale_handles() const;
    uint64_t live_allocation_count() const;

private:
    struct LiveEntry {
        uint64_t              id         = 0;
        uint32_t              generation = 0;
        uint32_t              device_id  = 0;
        BufferClass           cls        = BufferClass::TempExecGpu;
        ggml_backend_buffer_t buffer     = nullptr;
        void *                mock_token = nullptr;
        uint64_t              size_bytes = 0;
    };

    MgpuError allocate_locked(const MgpuAllocSpec & spec, MgpuDeviceAllocation * out_alloc);
    void      free_entry_locked(const LiveEntry & entry);

    mutable std::mutex                                    mu_;
    MgpuAllocOps                                          ops_{};
    std::unordered_map<uint32_t, MgpuDeviceMemAccounting> accounts_;
    std::unordered_map<uint64_t, LiveEntry>               live_;
    uint64_t                                              next_id_              = 1;
    uint32_t                                              next_gen_             = 1;
    uint64_t                                              total_rollbacks_      = 0;
    uint64_t                                              total_double_frees_   = 0;
    uint64_t                                              total_stale_handles_  = 0;
};

struct MgpuBundleOps {
    void * ctx = nullptr;

    ggml_backend_t (*init_backend)(
        void * ctx, ggml_backend_dev_t dev, uint32_t device_id, bool is_cpu) = nullptr;
    void (*free_backend)(
        void * ctx, ggml_backend_t backend, uint32_t device_id, bool is_cpu) = nullptr;
    ggml_backend_sched_t (*sched_new)(
        void * ctx, ggml_backend_t * backends, int n_backends, size_t graph_size) = nullptr;
    void (*sched_free)(void * ctx, ggml_backend_sched_t sched) = nullptr;

    // Optional lifecycle hooks for teardown ordering and observability.
    void (*drain_events)(void * ctx) = nullptr;
    void (*free_compute_buffers)(void * ctx) = nullptr;
    void (*free_weight_buffers)(void * ctx) = nullptr;
    void (*on_teardown_step)(void * ctx, const char * step_name) = nullptr;
};

MgpuBundleOps make_ggml_mgpu_bundle_ops();

// Owns per-device ggml_backend_t streams + optional CPU backend and builds ggml_backend_sched_t
// in deterministic [gpu_0, ..., gpu_n-1, cpu] order with safe unload teardown semantics.
class MgpuBackendBundle {
public:
    MgpuBackendBundle() = default;
    ~MgpuBackendBundle();

    MgpuBackendBundle(const MgpuBackendBundle &) = delete;
    MgpuBackendBundle & operator=(const MgpuBackendBundle &) = delete;

    MgpuError init(
        const std::vector<MgpuDeviceInfo> & gpu_devices,
        bool                                include_cpu = true,
        size_t                              graph_size  = GGML_DEFAULT_GRAPH_SIZE,
        MgpuBundleOps                       ops         = make_ggml_mgpu_bundle_ops());

    // Optional borrowed collaborators drained/released in strict teardown order.
    void attach_transfer_engine(MgpuTransferEngine * engine) { transfer_engine_ = engine; }
    void attach_compute_allocator(MgpuMultiDeviceAllocator * alloc) { compute_alloc_ = alloc; }
    void attach_weight_allocator(MgpuMultiDeviceAllocator * alloc) { weight_alloc_ = alloc; }

    bool single_gpu_passthrough() const { return gpu_count_ <= 1; }
    size_t gpu_count() const { return gpu_count_; }
    size_t total_backend_count() const { return ordered_backends_.size(); }

    ggml_backend_t backend_for_device(uint32_t device_id) const;
    ggml_backend_t cpu_backend() const { return cpu_backend_; }
    ggml_backend_sched_t scheduler() const { return sched_; }
    const std::vector<ggml_backend_t> & ordered_backends() const { return ordered_backends_; }

    void cancel() { cancelled_.store(true, std::memory_order_release); }
    void reset_cancel() { cancelled_.store(false, std::memory_order_release); }
    bool is_cancelled() const { return cancelled_.load(std::memory_order_acquire); }
    const std::atomic<bool> & cancel_flag() const { return cancelled_; }

    // Safe idempotent teardown order:
    // cancel -> drain_events -> free_compute_buffers -> free_weight_buffers -> free_sched -> free_backends
    void teardown();

private:
    struct StreamEntry {
        uint32_t       device_id = 0;
        ggml_backend_t backend   = nullptr;
        bool           is_cpu    = false;
    };

    MgpuBundleOps              ops_{};
    std::vector<StreamEntry>   streams_;
    std::vector<ggml_backend_t> ordered_backends_;
    ggml_backend_t             cpu_backend_     = nullptr;
    ggml_backend_sched_t       sched_           = nullptr;
    size_t                     gpu_count_       = 0;
    bool                       initialized_     = false;
    std::atomic<bool>          cancelled_{false};
    MgpuTransferEngine *       transfer_engine_ = nullptr;
    MgpuMultiDeviceAllocator * compute_alloc_   = nullptr;
    MgpuMultiDeviceAllocator * weight_alloc_    = nullptr;
};

} // namespace zwaan::native
