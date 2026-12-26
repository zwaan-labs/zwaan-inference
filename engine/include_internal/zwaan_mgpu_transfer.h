#pragma once
// Zwaan Native Multi-GPU Transfer Engine & Host Staging Ring (Z9.3).
//
// Supports:
//   1. Direct P2P async transfer with event chaining (src_compute_done -> copy -> dst_compute_wait)
//   2. Double-buffered pinned-host ping-pong staging overlapping chunk i+1 D2H with chunk i H2D
//   3. Transparent pageable-host sync fallback when pinned allocation fails or device is UMA/CPU
//   4. Atomic mid-transfer cancellation with safe event draining before buffer deallocation
//
// Uses MgpuTransferOps seam so deterministic multi-GPU tests run without a physical 2nd GPU.

#include "ggml-backend.h"
#include "zwaan_mgpu_topology.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

enum class MgpuStatus : uint8_t {
    Ok                = 0,
    InvalidArgument   = 1,
    DeviceUnavailable = 2,
    OutOfMemory       = 3,
    TransferFailed    = 4,
    PeerUnavailable   = 5,
    Cancelled         = 6,
    SyncError         = 7,
    ContextInvalid    = 8,
};

const char * mgpu_status_name(MgpuStatus status);

struct MgpuError {
    MgpuStatus  status         = MgpuStatus::Ok;
    int32_t     device_id      = -1;
    int32_t     peer_device_id = -1;
    std::string message;

    bool ok() const { return status == MgpuStatus::Ok; }

    static MgpuError make_ok() { return {}; }
    static MgpuError make(MgpuStatus s, int32_t dev, int32_t peer, std::string msg) {
        MgpuError e;
        e.status         = s;
        e.device_id      = dev;
        e.peer_device_id = peer;
        e.message        = std::move(msg);
        return e;
    }
};

enum class MgpuTransferMode : uint8_t {
    DirectP2pAsync           = 0,
    PinnedHostDoubleBuffered = 1,
    PageableHostSyncFallback = 2,
};

const char * mgpu_transfer_mode_name(MgpuTransferMode mode);

struct MgpuHostBuffer {
    void * ptr        = nullptr;
    size_t size_bytes = 0;
    bool   is_pinned  = false;
    void * backing    = nullptr;
};

using MgpuEventHandle = void *;

struct MgpuTensorView {
    uint32_t             device_id  = 0;
    ggml_backend_t       stream     = nullptr;
    ggml_backend_dev_t   dev        = nullptr;
    struct ggml_tensor * tensor     = nullptr;
    void *               mock_data  = nullptr;
    size_t               offset     = 0;
    size_t               size_bytes = 0;
};

struct MgpuTransferTelemetry {
    uint64_t p2p_bytes             = 0;
    uint64_t pinned_staged_bytes   = 0;
    uint64_t pageable_staged_bytes = 0;
    uint64_t overlapped_chunks     = 0;
    uint64_t sync_fallbacks        = 0;
    uint64_t cancelled_transfers   = 0;
    uint64_t failed_transfers      = 0;
    uint64_t events_recorded       = 0;
    uint64_t events_waited         = 0;
    uint64_t events_synced         = 0;
};

struct MgpuTransferOps {
    void * ctx = nullptr;

    bool (*alloc_host_pinned)(
        void * ctx, ggml_backend_dev_t dev, uint32_t device_id, size_t size_bytes, MgpuHostBuffer * out) = nullptr;
    void (*free_host_pinned)(void * ctx, MgpuHostBuffer * buf) = nullptr;

    bool (*alloc_host_pageable)(
        void * ctx, size_t size_bytes, size_t alignment, MgpuHostBuffer * out) = nullptr;
    void (*free_host_pageable)(void * ctx, MgpuHostBuffer * buf) = nullptr;

    MgpuEventHandle (*event_new)(void * ctx, ggml_backend_dev_t dev, uint32_t device_id) = nullptr;
    void (*event_free)(void * ctx, MgpuEventHandle ev) = nullptr;
    bool (*event_record)(void * ctx, MgpuEventHandle ev, ggml_backend_t stream, uint32_t device_id) = nullptr;
    bool (*event_wait)(void * ctx, ggml_backend_t stream, uint32_t device_id, MgpuEventHandle ev) = nullptr;
    bool (*event_sync)(void * ctx, MgpuEventHandle ev) = nullptr;

    bool (*copy_p2p_async)(
        void * ctx, const MgpuTensorView & src, const MgpuTensorView & dst, size_t rel_offset, size_t nbytes) = nullptr;
    bool (*copy_d2h_async)(
        void * ctx, const MgpuTensorView & src, size_t rel_offset, void * host_dst, size_t nbytes, bool host_is_pinned) = nullptr;
    bool (*copy_h2d_async)(
        void * ctx, const void * host_src, const MgpuTensorView & dst, size_t rel_offset, size_t nbytes, bool host_is_pinned) = nullptr;
    bool (*sync_backend)(void * ctx, ggml_backend_t stream, uint32_t device_id) = nullptr;
};

// Default real-GGML implementation over ggml-backend.h (zero libllama dependency).
MgpuTransferOps make_ggml_mgpu_transfer_ops();

// Double-buffered (slots >= 2) host staging ring with pinned-first allocation and transparent
// fallback to aligned pageable buffers. Slot-local completion events avoid global device syncs.
class MgpuStagingRing {
public:
    struct Slot {
        MgpuHostBuffer  buf;
        MgpuEventHandle d2h_event   = nullptr;
        bool            d2h_pending = false;
        bool            d2h_waited  = false;
        MgpuEventHandle h2d_event   = nullptr;
        bool            h2d_pending = false;
    };

    MgpuStagingRing() = default;
    ~MgpuStagingRing();

    MgpuStagingRing(const MgpuStagingRing &) = delete;
    MgpuStagingRing & operator=(const MgpuStagingRing &) = delete;
    MgpuStagingRing(MgpuStagingRing && other) noexcept;
    MgpuStagingRing & operator=(MgpuStagingRing && other) noexcept;

    // Initializes >= 2 slots. Falls back cleanly to pageable aligned host buffers when
    // pinned allocation fails or when either endpoint is UMA/non-pinned.
    MgpuError init(
        const MgpuDeviceInfo &   src_device,
        const MgpuTransferOps &  ops,
        size_t                   num_slots,
        size_t                   slot_bytes,
        const MgpuDeviceInfo *   dst_device = nullptr);

    // Drains every pending slot event via event_sync BEFORE freeing any event or host buffer.
    void destroy(MgpuTransferTelemetry * telemetry = nullptr);

    bool   initialized() const { return !slots_.empty(); }
    bool   is_pinned() const { return is_pinned_; }
    bool   used_pageable_fallback() const { return used_pageable_fallback_; }
    size_t slot_count() const { return slots_.size(); }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t pending_event_count() const;

    Slot &       slot(size_t index) { return slots_[index]; }
    const Slot & slot(size_t index) const { return slots_[index]; }

private:
    void free_host_slot(MgpuHostBuffer & buf);

    MgpuTransferOps   ops_{};
    std::vector<Slot> slots_;
    size_t            slot_bytes_             = 0;
    bool              is_pinned_              = false;
    bool              used_pageable_fallback_ = false;
};

struct MgpuTransferOptions {
    size_t                    chunk_bytes  = 4u << 20; // 4 MiB default staging chunk
    size_t                    staging_slots = 2;
    const std::atomic<bool> * cancel_flag  = nullptr;
};

class MgpuTransferEngine {
public:
    explicit MgpuTransferEngine(MgpuTransferOps ops = make_ggml_mgpu_transfer_ops());
    ~MgpuTransferEngine();

    MgpuTransferEngine(const MgpuTransferEngine &) = delete;
    MgpuTransferEngine & operator=(const MgpuTransferEngine &) = delete;

    // Transfer src -> dst according to peer_matrix capability, falling back automatically from
    // unavailable P2P -> pinned double-buffered host staging -> pageable sync fallback.
    MgpuError transfer(
        const MgpuDeviceInfo &      src_dev,
        const MgpuDeviceInfo &      dst_dev,
        const MgpuTensorView &      src,
        const MgpuTensorView &      dst,
        const MgpuPeerMatrix &      peer_matrix,
        const MgpuTransferOptions & options   = {},
        MgpuTransferMode *          mode_used = nullptr);

    // Syncs and frees all pending async P2P events tracked by this engine.
    void drain();

    const MgpuTransferTelemetry & telemetry() const { return telemetry_; }
    void reset_telemetry() { telemetry_ = {}; }
    size_t pending_p2p_event_count() const { return pending_p2p_events_.size(); }

private:
    MgpuError transfer_p2p_async(
        const MgpuDeviceInfo & src_dev,
        const MgpuDeviceInfo & dst_dev,
        const MgpuTensorView & src,
        const MgpuTensorView & dst);

    MgpuError transfer_pinned_double_buffered(
        const MgpuDeviceInfo &      src_dev,
        const MgpuDeviceInfo &      dst_dev,
        const MgpuTensorView &      src,
        const MgpuTensorView &      dst,
        const MgpuTransferOptions & options,
        bool *                      fell_back_to_pageable);

    MgpuError transfer_pageable_sync(
        const MgpuDeviceInfo &      src_dev,
        const MgpuDeviceInfo &      dst_dev,
        const MgpuTensorView &      src,
        const MgpuTensorView &      dst,
        const MgpuTransferOptions & options);

    void track_or_free_event(MgpuEventHandle ev);

    MgpuTransferOps              ops_{};
    MgpuTransferTelemetry        telemetry_{};
    std::vector<MgpuEventHandle> pending_p2p_events_;
};

} // namespace zwaan::native
