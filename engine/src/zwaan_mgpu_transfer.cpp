// Zwaan Native Multi-GPU Transfer Engine & Host Staging Ring implementation (Z9.3).

#include "zwaan_mgpu_transfer.h"

#include <algorithm>
#include <cstdlib>
#include <utility>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace zwaan::native {

namespace {

bool is_cancelled(const std::atomic<bool> * flag) {
    return flag && flag->load(std::memory_order_acquire);
}

bool check_tensor_bounds(const MgpuTensorView & view, size_t rel_offset, size_t nbytes) {
    if (!view.tensor) { return false; }
    const size_t total = ggml_nbytes(view.tensor);
    if (view.offset > total) { return false; }
    const size_t rem_after_base = total - view.offset;
    if (rel_offset > rem_after_base) { return false; }
    return nbytes <= (rem_after_base - rel_offset);
}

bool ggml_alloc_host_pinned(
        void * ctx, ggml_backend_dev_t dev, uint32_t /*device_id*/, size_t size_bytes, MgpuHostBuffer * out) {
    (void) ctx;
    if (!dev || !out || size_bytes == 0) { return false; }
    ggml_backend_buffer_type_t buft = zwaan_backend_host_buffer_type(dev);
    if (!buft) { return false; }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size_bytes);
    if (!buf) { return false; }
    void * base = ggml_backend_buffer_get_base(buf);
    const size_t cap = ggml_backend_buffer_get_size(buf);
    if (!base || cap < size_bytes) {
        ggml_backend_buffer_free(buf);
        return false;
    }
    out->ptr        = base;
    out->size_bytes = cap;
    out->is_pinned  = true;
    out->backing    = buf;
    return true;
}

void ggml_free_host_pinned(void * ctx, MgpuHostBuffer * buf) {
    (void) ctx;
    if (!buf) { return; }
    if (buf->backing) {
        ggml_backend_buffer_free(static_cast<ggml_backend_buffer_t>(buf->backing));
    }
    *buf = {};
}

bool ggml_alloc_host_pageable(void * ctx, size_t size_bytes, size_t alignment, MgpuHostBuffer * out) {
    (void) ctx;
    if (!out || size_bytes == 0) { return false; }
    size_t align = std::max<size_t>(alignment, sizeof(void *));
    // Ensure power-of-two alignment for posix_memalign / _aligned_malloc.
    if ((align & (align - 1)) != 0) {
        size_t pow2 = sizeof(void *);
        while (pow2 < align) { pow2 <<= 1; }
        align = pow2;
    }
    void * ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(size_bytes, align);
    if (!ptr) { return false; }
#else
    if (posix_memalign(&ptr, align, size_bytes) != 0 || !ptr) { return false; }
#endif
    out->ptr        = ptr;
    out->size_bytes = size_bytes;
    out->is_pinned  = false;
    out->backing    = nullptr;
    return true;
}

void ggml_free_host_pageable(void * ctx, MgpuHostBuffer * buf) {
    (void) ctx;
    if (!buf) { return; }
    if (buf->ptr) {
#if defined(_WIN32)
        _aligned_free(buf->ptr);
#else
        std::free(buf->ptr);
#endif
    }
    *buf = {};
}

MgpuEventHandle ggml_event_new_fn(void * ctx, ggml_backend_dev_t dev, uint32_t /*device_id*/) {
    (void) ctx;
    if (!dev) { return nullptr; }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.events) { return nullptr; }
    return ggml_backend_event_new(dev);
}

void ggml_event_free_fn(void * ctx, MgpuEventHandle ev) {
    (void) ctx;
    if (ev) {
        ggml_backend_event_free(static_cast<ggml_backend_event_t>(ev));
    }
}

bool ggml_event_record_fn(void * ctx, MgpuEventHandle ev, ggml_backend_t stream, uint32_t /*device_id*/) {
    (void) ctx;
    if (!ev || !stream) { return false; }
    ggml_backend_event_record(static_cast<ggml_backend_event_t>(ev), stream);
    return true;
}

bool ggml_event_wait_fn(void * ctx, ggml_backend_t stream, uint32_t /*device_id*/, MgpuEventHandle ev) {
    (void) ctx;
    if (!ev || !stream) { return false; }
    ggml_backend_event_wait(stream, static_cast<ggml_backend_event_t>(ev));
    return true;
}

bool ggml_event_sync_fn(void * ctx, MgpuEventHandle ev) {
    (void) ctx;
    if (!ev) { return false; }
    ggml_backend_event_synchronize(static_cast<ggml_backend_event_t>(ev));
    return true;
}

bool ggml_copy_p2p_async_fn(
        void * ctx, const MgpuTensorView & src, const MgpuTensorView & dst, size_t rel_offset, size_t nbytes) {
    (void) ctx;
    if (!src.stream || !dst.stream || !src.tensor || !dst.tensor || nbytes == 0) { return false; }
    // ggml_backend_tensor_copy_async copies whole tensors without byte offsets.
    if (src.offset != 0 || dst.offset != 0 || rel_offset != 0) { return false; }
    if (nbytes != ggml_nbytes(src.tensor) || nbytes != ggml_nbytes(dst.tensor)) { return false; }
    ggml_backend_tensor_copy_async(src.stream, dst.stream, src.tensor, dst.tensor);
    return true;
}

bool ggml_copy_d2h_async_fn(
        void * ctx, const MgpuTensorView & src, size_t rel_offset, void * host_dst, size_t nbytes, bool host_is_pinned) {
    (void) ctx;
    if (!host_dst || nbytes == 0 || !check_tensor_bounds(src, rel_offset, nbytes)) { return false; }
    if (src.stream && host_is_pinned) {
        ggml_backend_tensor_get_async(src.stream, src.tensor, host_dst, src.offset + rel_offset, nbytes);
    } else {
        ggml_backend_tensor_get(src.tensor, host_dst, src.offset + rel_offset, nbytes);
    }
    return true;
}

bool ggml_copy_h2d_async_fn(
        void * ctx, const void * host_src, const MgpuTensorView & dst, size_t rel_offset, size_t nbytes, bool host_is_pinned) {
    (void) ctx;
    if (!host_src || nbytes == 0 || !check_tensor_bounds(dst, rel_offset, nbytes)) { return false; }
    if (dst.stream && host_is_pinned) {
        ggml_backend_tensor_set_async(dst.stream, dst.tensor, host_src, dst.offset + rel_offset, nbytes);
    } else {
        ggml_backend_tensor_set(dst.tensor, host_src, dst.offset + rel_offset, nbytes);
    }
    return true;
}

bool ggml_sync_backend_fn(void * ctx, ggml_backend_t stream, uint32_t /*device_id*/) {
    (void) ctx;
    if (!stream) { return false; }
    ggml_backend_synchronize(stream);
    return true;
}

} // namespace

const char * mgpu_status_name(MgpuStatus status) {
    switch (status) {
        case MgpuStatus::Ok:                return "ok";
        case MgpuStatus::InvalidArgument:   return "invalid_argument";
        case MgpuStatus::DeviceUnavailable: return "device_unavailable";
        case MgpuStatus::OutOfMemory:       return "out_of_memory";
        case MgpuStatus::TransferFailed:    return "transfer_failed";
        case MgpuStatus::PeerUnavailable:   return "peer_unavailable";
        case MgpuStatus::Cancelled:         return "cancelled";
        case MgpuStatus::SyncError:         return "sync_error";
        case MgpuStatus::ContextInvalid:    return "context_invalid";
        default:                            return "unknown";
    }
}

const char * mgpu_transfer_mode_name(MgpuTransferMode mode) {
    switch (mode) {
        case MgpuTransferMode::DirectP2pAsync:           return "direct_p2p_async";
        case MgpuTransferMode::PinnedHostDoubleBuffered: return "pinned_host_double_buffered";
        case MgpuTransferMode::PageableHostSyncFallback: return "pageable_host_sync_fallback";
        default:                                         return "unknown";
    }
}

MgpuTransferOps make_ggml_mgpu_transfer_ops() {
    MgpuTransferOps ops{};
    ops.alloc_host_pinned   = ggml_alloc_host_pinned;
    ops.free_host_pinned    = ggml_free_host_pinned;
    ops.alloc_host_pageable = ggml_alloc_host_pageable;
    ops.free_host_pageable  = ggml_free_host_pageable;
    ops.event_new           = ggml_event_new_fn;
    ops.event_free          = ggml_event_free_fn;
    ops.event_record        = ggml_event_record_fn;
    ops.event_wait          = ggml_event_wait_fn;
    ops.event_sync          = ggml_event_sync_fn;
    ops.copy_p2p_async      = ggml_copy_p2p_async_fn;
    ops.copy_d2h_async      = ggml_copy_d2h_async_fn;
    ops.copy_h2d_async      = ggml_copy_h2d_async_fn;
    ops.sync_backend        = ggml_sync_backend_fn;
    return ops;
}

/* ==================== MgpuStagingRing ==================== */

MgpuStagingRing::~MgpuStagingRing() {
    destroy(nullptr);
}

MgpuStagingRing::MgpuStagingRing(MgpuStagingRing && other) noexcept
    : ops_(other.ops_),
      slots_(std::move(other.slots_)),
      slot_bytes_(other.slot_bytes_),
      is_pinned_(other.is_pinned_),
      used_pageable_fallback_(other.used_pageable_fallback_) {
    other.ops_                    = {};
    other.slot_bytes_             = 0;
    other.is_pinned_              = false;
    other.used_pageable_fallback_ = false;
}

MgpuStagingRing & MgpuStagingRing::operator=(MgpuStagingRing && other) noexcept {
    if (this != &other) {
        destroy(nullptr);
        ops_                          = other.ops_;
        slots_                        = std::move(other.slots_);
        slot_bytes_                   = other.slot_bytes_;
        is_pinned_                    = other.is_pinned_;
        used_pageable_fallback_       = other.used_pageable_fallback_;
        other.ops_                    = {};
        other.slot_bytes_             = 0;
        other.is_pinned_              = false;
        other.used_pageable_fallback_ = false;
    }
    return *this;
}

void MgpuStagingRing::free_host_slot(MgpuHostBuffer & buf) {
    if (!buf.ptr && !buf.backing) { return; }
    if (buf.is_pinned) {
        if (ops_.free_host_pinned) { ops_.free_host_pinned(ops_.ctx, &buf); }
    } else {
        if (ops_.free_host_pageable) { ops_.free_host_pageable(ops_.ctx, &buf); }
    }
    buf = {};
}

MgpuError MgpuStagingRing::init(
        const MgpuDeviceInfo &   src_device,
        const MgpuTransferOps &  ops,
        size_t                   num_slots,
        size_t                   slot_bytes,
        const MgpuDeviceInfo *   dst_device) {
    destroy(nullptr);

    if (num_slots < 2 || slot_bytes == 0 || !ops.alloc_host_pageable || !ops.free_host_pageable) {
        return MgpuError::make(
            MgpuStatus::InvalidArgument,
            static_cast<int32_t>(src_device.device_id),
            dst_device ? static_cast<int32_t>(dst_device->device_id) : -1,
            "staging ring requires >= 2 slots, non-zero slot_bytes, and pageable allocator ops");
    }

    ops_        = ops;
    slot_bytes_ = slot_bytes;
    slots_.resize(num_slots);

    const bool dst_allows_pinned = !dst_device || (dst_device->supports_pinned_host && !dst_device->is_uma);
    const bool try_pinned = src_device.supports_pinned_host && !src_device.is_uma &&
                            dst_allows_pinned &&
                            ops_.alloc_host_pinned && ops_.free_host_pinned;

    bool pinned_ok = false;
    if (try_pinned) {
        pinned_ok = true;
        for (size_t i = 0; i < num_slots; ++i) {
            if (!ops_.alloc_host_pinned(ops_.ctx, src_device.dev, src_device.device_id, slot_bytes, &slots_[i].buf) ||
                !slots_[i].buf.ptr) {
                pinned_ok = false;
                break;
            }
            slots_[i].buf.is_pinned = true;
        }
        if (!pinned_ok) {
            for (auto & s : slots_) {
                free_host_slot(s.buf);
            }
        }
    }

    if (pinned_ok) {
        is_pinned_              = true;
        used_pageable_fallback_ = false;
    } else {
        is_pinned_              = false;
        used_pageable_fallback_ = true;
        for (size_t i = 0; i < num_slots; ++i) {
            if (!ops_.alloc_host_pageable(ops_.ctx, slot_bytes, 64, &slots_[i].buf) || !slots_[i].buf.ptr) {
                destroy(nullptr);
                return MgpuError::make(
                    MgpuStatus::OutOfMemory,
                    static_cast<int32_t>(src_device.device_id),
                    dst_device ? static_cast<int32_t>(dst_device->device_id) : -1,
                    "failed to allocate pageable host staging slot");
            }
            slots_[i].buf.is_pinned = false;
        }
    }

    if (ops_.event_new && ops_.event_free) {
        for (size_t i = 0; i < num_slots; ++i) {
            if (src_device.supports_events) {
                slots_[i].d2h_event = ops_.event_new(ops_.ctx, src_device.dev, src_device.device_id);
            }
            if (dst_device && dst_device->supports_events) {
                slots_[i].h2d_event = ops_.event_new(ops_.ctx, dst_device->dev, dst_device->device_id);
            }
        }
    }

    return MgpuError::make_ok();
}

size_t MgpuStagingRing::pending_event_count() const {
    size_t n = 0;
    for (const auto & s : slots_) {
        if (s.d2h_pending && s.d2h_event) { ++n; }
        if (s.h2d_pending && s.h2d_event) { ++n; }
    }
    return n;
}

void MgpuStagingRing::destroy(MgpuTransferTelemetry * telemetry) {
    // Pass 1: drain and free EVERY pending event before freeing any host buffer.
    auto sync_ev = [&](MgpuEventHandle ev, bool & pending, bool * waited = nullptr) {
        if (pending && ev) {
            if (ops_.event_sync) {
                ops_.event_sync(ops_.ctx, ev);
                if (telemetry) { telemetry->events_synced += 1; }
            }
            pending = false;
            if (waited) { *waited = false; }
        }
    };
    for (auto & s : slots_) {
        sync_ev(s.d2h_event, s.d2h_pending, &s.d2h_waited);
        sync_ev(s.h2d_event, s.h2d_pending);
    }
    for (auto & s : slots_) {
        if (ops_.event_free) {
            if (s.d2h_event) { ops_.event_free(ops_.ctx, s.d2h_event); }
            if (s.h2d_event) { ops_.event_free(ops_.ctx, s.h2d_event); }
        }
        s.d2h_event = nullptr;
        s.h2d_event = nullptr;
    }
    // Pass 2: release backing host buffers after all events have been drained.
    for (auto & s : slots_) { free_host_slot(s.buf); }
    slots_.clear();
    slot_bytes_ = 0;
    is_pinned_ = false;
    used_pageable_fallback_ = false;
}

/* ==================== MgpuTransferEngine ==================== */

MgpuTransferEngine::MgpuTransferEngine(MgpuTransferOps ops)
    : ops_(ops) {}

MgpuTransferEngine::~MgpuTransferEngine() {
    drain();
}

void MgpuTransferEngine::drain() {
    for (MgpuEventHandle ev : pending_p2p_events_) {
        if (!ev) { continue; }
        if (ops_.event_sync) {
            ops_.event_sync(ops_.ctx, ev);
            telemetry_.events_synced += 1;
        }
        if (ops_.event_free) {
            ops_.event_free(ops_.ctx, ev);
        }
    }
    pending_p2p_events_.clear();
}

void MgpuTransferEngine::track_or_free_event(MgpuEventHandle ev) {
    if (!ev) { return; }
    pending_p2p_events_.push_back(ev);
}

MgpuError MgpuTransferEngine::transfer_p2p_async(
        const MgpuDeviceInfo & src_dev,
        const MgpuDeviceInfo & dst_dev,
        const MgpuTensorView & src,
        const MgpuTensorView & dst) {
    const int32_t src_id = static_cast<int32_t>(src_dev.device_id);
    const int32_t dst_id = static_cast<int32_t>(dst_dev.device_id);

    if (!ops_.copy_p2p_async) {
        telemetry_.failed_transfers += 1;
        return MgpuError::make(MgpuStatus::TransferFailed, src_id, dst_id, "copy_p2p_async op missing");
    }

    const bool use_events = src_dev.supports_events && dst_dev.supports_events &&
                            ops_.event_new && ops_.event_free &&
                            ops_.event_record && ops_.event_wait;

    MgpuEventHandle src_done = nullptr, xfer_done = nullptr;
    auto fail_p2p = [&](MgpuStatus s, int32_t dev, int32_t peer, const char * msg) {
        track_or_free_event(src_done);
        track_or_free_event(xfer_done);
        telemetry_.failed_transfers += 1;
        return MgpuError::make(s, dev, peer, msg);
    };
    auto record_and_wait = [&](MgpuEventHandle & ev, const MgpuDeviceInfo & ev_dev,
                               ggml_backend_t rec_stream, uint32_t rec_dev,
                               int32_t err_dev, int32_t err_peer, const char * label) -> MgpuError {
        ev = ops_.event_new(ops_.ctx, ev_dev.dev, ev_dev.device_id);
        if (!ev) { return fail_p2p(MgpuStatus::SyncError, err_dev, err_peer, label); }
        if (!ops_.event_record(ops_.ctx, ev, rec_stream, rec_dev)) {
            ops_.event_free(ops_.ctx, ev);
            ev = nullptr;
            return fail_p2p(MgpuStatus::SyncError, err_dev, err_peer, label);
        }
        telemetry_.events_recorded += 1;
        if (!ops_.event_wait(ops_.ctx, dst.stream, dst_dev.device_id, ev)) {
            return fail_p2p(MgpuStatus::SyncError, dst_id, src_id, label);
        }
        telemetry_.events_waited += 1;
        return MgpuError::make_ok();
    };

    // Chain: src_compute_done -> copy -> dst_compute_wait.
    if (use_events) {
        MgpuError e = record_and_wait(src_done, src_dev, src.stream, src_dev.device_id,
                                      src_id, dst_id, "src_done event failed");
        if (!e.ok()) { return e; }
    }
    if (!ops_.copy_p2p_async(ops_.ctx, src, dst, 0, src.size_bytes)) {
        return fail_p2p(MgpuStatus::TransferFailed, src_id, dst_id, "direct P2P async copy failed");
    }
    if (use_events) {
        MgpuError e = record_and_wait(xfer_done, dst_dev, dst.stream, dst_dev.device_id,
                                      dst_id, src_id, "xfer_done event failed");
        if (!e.ok()) { return e; }
        track_or_free_event(src_done);
        track_or_free_event(xfer_done);
    }
    telemetry_.p2p_bytes += static_cast<uint64_t>(src.size_bytes);
    return MgpuError::make_ok();
}

MgpuError MgpuTransferEngine::transfer_pinned_double_buffered(
        const MgpuDeviceInfo & src_dev, const MgpuDeviceInfo & dst_dev,
        const MgpuTensorView & src, const MgpuTensorView & dst,
        const MgpuTransferOptions & options, bool * fell_back_to_pageable) {
    *fell_back_to_pageable = false;
    const int32_t src_id = static_cast<int32_t>(src_dev.device_id);
    const int32_t dst_id = static_cast<int32_t>(dst_dev.device_id);
    if (!ops_.copy_d2h_async || !ops_.copy_h2d_async) {
        telemetry_.failed_transfers += 1;
        return MgpuError::make(MgpuStatus::TransferFailed, src_id, dst_id, "missing D2H/H2D copy ops");
    }

    const size_t total = src.size_bytes;
    const size_t num_slots = std::max<size_t>(options.staging_slots, 2);
    const size_t chunk_sz = std::max<size_t>(1, std::min(options.chunk_bytes > 0 ? options.chunk_bytes : total, total));

    MgpuStagingRing ring;
    MgpuError init_err = ring.init(src_dev, ops_, num_slots, chunk_sz, &dst_dev);
    if (!init_err.ok()) { telemetry_.failed_transfers += 1; return init_err; }
    if (!ring.is_pinned()) {
        ring.destroy(&telemetry_);
        *fell_back_to_pageable = true;
        return MgpuError::make_ok();
    }

    const size_t num_chunks = (total + chunk_sz - 1) / chunk_sz;
    auto fail_ring = [&](MgpuStatus s, int32_t dev, int32_t peer, const char * msg) {
        ring.destroy(&telemetry_);
        if (s == MgpuStatus::Cancelled) { telemetry_.cancelled_transfers += 1; }
        else { telemetry_.failed_transfers += 1; }
        return MgpuError::make(s, dev, peer, msg);
    };
    auto record_or_sync = [&](MgpuEventHandle ev, bool & pending, ggml_backend_t stream,
                              uint32_t dev_u32, int32_t err_dev, int32_t err_peer, const char * msg) -> MgpuError {
        if (ev && ops_.event_record) {
            if (!ops_.event_record(ops_.ctx, ev, stream, dev_u32)) {
                return fail_ring(MgpuStatus::SyncError, err_dev, err_peer, msg);
            }
            telemetry_.events_recorded += 1;
            pending = true;
        } else if (ops_.sync_backend && stream) {
            if (!ops_.sync_backend(ops_.ctx, stream, dev_u32)) {
                return fail_ring(MgpuStatus::SyncError, err_dev, err_peer, msg);
            }
            telemetry_.sync_fallbacks += 1;
        }
        return MgpuError::make_ok();
    };
    auto issue_d2h = [&](size_t chunk_idx) -> MgpuError {
        auto & slot = ring.slot(chunk_idx % num_slots);
        if (slot.h2d_pending && slot.h2d_event) {
            if (!ops_.event_sync || !ops_.event_sync(ops_.ctx, slot.h2d_event)) {
                return fail_ring(MgpuStatus::SyncError, dst_id, src_id, "failed syncing slot h2d_event");
            }
            telemetry_.events_synced += 1;
            slot.h2d_pending = false;
        }
        // Drain slot's previous d2h_event before re-recording it on src stream.
        if (slot.d2h_pending && slot.d2h_event) {
            if (!ops_.event_sync || !ops_.event_sync(ops_.ctx, slot.d2h_event)) {
                return fail_ring(MgpuStatus::SyncError, src_id, dst_id, "failed syncing slot d2h_event");
            }
            telemetry_.events_synced += 1;
            slot.d2h_pending = false;
            slot.d2h_waited  = false;
        }
        const size_t off = chunk_idx * chunk_sz;
        const size_t len = std::min(chunk_sz, total - off);
        if (!ops_.copy_d2h_async(ops_.ctx, src, off, slot.buf.ptr, len, true)) {
            return fail_ring(MgpuStatus::TransferFailed, src_id, dst_id, "D2H staged copy failed");
        }
        slot.d2h_waited = false;
        return record_or_sync(slot.d2h_event, slot.d2h_pending, src.stream, src_dev.device_id,
                              src_id, dst_id, "failed recording slot d2h_event");
    };

    // Prelude: enqueue chunk 0 D2H into slot 0.
    if (is_cancelled(options.cancel_flag)) { return fail_ring(MgpuStatus::Cancelled, src_id, dst_id, "cancelled"); }
    if (MgpuError err = issue_d2h(0); !err.ok()) { return err; }

    for (size_t i = 0; i < num_chunks; ++i) {
        if (is_cancelled(options.cancel_flag)) { return fail_ring(MgpuStatus::Cancelled, src_id, dst_id, "cancelled"); }
        auto & cur = ring.slot(i % num_slots);
        if (cur.d2h_pending && !cur.d2h_waited && cur.d2h_event) {
            if (ops_.event_wait) {
                if (!ops_.event_wait(ops_.ctx, dst.stream, dst_dev.device_id, cur.d2h_event)) {
                    return fail_ring(MgpuStatus::SyncError, dst_id, src_id, "failed waiting slot d2h_event");
                }
                telemetry_.events_waited += 1;
                cur.d2h_waited = true; // Keep d2h_pending=true until event_sync drains it.
            } else if (ops_.event_sync) {
                if (!ops_.event_sync(ops_.ctx, cur.d2h_event)) {
                    return fail_ring(MgpuStatus::SyncError, src_id, dst_id, "failed syncing slot d2h_event");
                }
                telemetry_.events_synced += 1;
                telemetry_.sync_fallbacks += 1;
                cur.d2h_pending = false;
                cur.d2h_waited  = false;
            } else if (ops_.sync_backend && src.stream) {
                if (!ops_.sync_backend(ops_.ctx, src.stream, src_dev.device_id)) {
                    return fail_ring(MgpuStatus::SyncError, src_id, dst_id, "failed syncing source backend for d2h");
                }
                telemetry_.sync_fallbacks += 1;
                cur.d2h_pending = false;
                cur.d2h_waited  = false;
            } else {
                return fail_ring(MgpuStatus::SyncError, src_id, dst_id, "no event wait/sync or backend sync for d2h");
            }
        }
        const size_t off = i * chunk_sz;
        const size_t len = std::min(chunk_sz, total - off);
        if (!ops_.copy_h2d_async(ops_.ctx, cur.buf.ptr, dst, off, len, true)) {
            return fail_ring(MgpuStatus::TransferFailed, dst_id, src_id, "H2D staged copy failed");
        }
        if (MgpuError err = record_or_sync(cur.h2d_event, cur.h2d_pending, dst.stream, dst_dev.device_id,
                                           dst_id, src_id, "failed recording slot h2d_event"); !err.ok()) {
            return err;
        }
        telemetry_.pinned_staged_bytes += static_cast<uint64_t>(len);
        // Overlap chunk i+1 D2H into next slot while chunk i H2D runs on dst stream.
        if (i + 1 < num_chunks) {
            if (is_cancelled(options.cancel_flag)) { return fail_ring(MgpuStatus::Cancelled, src_id, dst_id, "cancelled"); }
            if (MgpuError err = issue_d2h(i + 1); !err.ok()) { return err; }
            telemetry_.overlapped_chunks += 1;
        }
    }
    ring.destroy(&telemetry_);
    return MgpuError::make_ok();
}

MgpuError MgpuTransferEngine::transfer_pageable_sync(
        const MgpuDeviceInfo & src_dev, const MgpuDeviceInfo & dst_dev,
        const MgpuTensorView & src, const MgpuTensorView & dst, const MgpuTransferOptions & options) {
    const int32_t src_id = static_cast<int32_t>(src_dev.device_id);
    const int32_t dst_id = static_cast<int32_t>(dst_dev.device_id);
    if (!ops_.alloc_host_pageable || !ops_.free_host_pageable || !ops_.copy_d2h_async || !ops_.copy_h2d_async) {
        telemetry_.failed_transfers += 1;
        return MgpuError::make(MgpuStatus::TransferFailed, src_id, dst_id, "missing pageable staging ops");
    }
    const size_t total = src.size_bytes;
    const size_t chunk_sz = std::max<size_t>(1, std::min(options.chunk_bytes > 0 ? options.chunk_bytes : total, total));
    MgpuHostBuffer bounce{};
    if (!ops_.alloc_host_pageable(ops_.ctx, chunk_sz, 64, &bounce) || !bounce.ptr) {
        telemetry_.failed_transfers += 1;
        return MgpuError::make(MgpuStatus::OutOfMemory, src_id, dst_id, "pageable bounce allocation failed");
    }
    telemetry_.sync_fallbacks += 1;
    auto fail_bounce = [&](MgpuStatus s, int32_t dev, int32_t peer, const char * msg) {
        ops_.free_host_pageable(ops_.ctx, &bounce);
        if (s == MgpuStatus::Cancelled) { telemetry_.cancelled_transfers += 1; }
        else { telemetry_.failed_transfers += 1; }
        return MgpuError::make(s, dev, peer, msg);
    };
    for (size_t off = 0; off < total; off += chunk_sz) {
        if (is_cancelled(options.cancel_flag)) { return fail_bounce(MgpuStatus::Cancelled, src_id, dst_id, "cancelled"); }
        const size_t len = std::min(chunk_sz, total - off);
        if (!ops_.copy_d2h_async(ops_.ctx, src, off, bounce.ptr, len, false)) {
            return fail_bounce(MgpuStatus::TransferFailed, src_id, dst_id, "pageable D2H copy failed");
        }
        if (ops_.sync_backend && src.stream && !ops_.sync_backend(ops_.ctx, src.stream, src_dev.device_id)) {
            return fail_bounce(MgpuStatus::SyncError, src_id, dst_id, "source backend sync failed");
        }
        if (!ops_.copy_h2d_async(ops_.ctx, bounce.ptr, dst, off, len, false)) {
            return fail_bounce(MgpuStatus::TransferFailed, dst_id, src_id, "pageable H2D copy failed");
        }
        if (ops_.sync_backend && dst.stream && !ops_.sync_backend(ops_.ctx, dst.stream, dst_dev.device_id)) {
            return fail_bounce(MgpuStatus::SyncError, dst_id, src_id, "destination backend sync failed");
        }
        telemetry_.pageable_staged_bytes += static_cast<uint64_t>(len);
    }
    ops_.free_host_pageable(ops_.ctx, &bounce);
    return MgpuError::make_ok();
}

MgpuError MgpuTransferEngine::transfer(
        const MgpuDeviceInfo &      src_dev,
        const MgpuDeviceInfo &      dst_dev,
        const MgpuTensorView &      src,
        const MgpuTensorView &      dst,
        const MgpuPeerMatrix &      peer_matrix,
        const MgpuTransferOptions & options,
        MgpuTransferMode *          mode_used) {
    const int32_t src_id = static_cast<int32_t>(src_dev.device_id);
    const int32_t dst_id = static_cast<int32_t>(dst_dev.device_id);

    if (src.size_bytes == 0 || src.size_bytes != dst.size_bytes) {
        return MgpuError::make(MgpuStatus::InvalidArgument, src_id, dst_id, "source/destination sizes must match and be > 0");
    }
    if (src_dev.device_id == dst_dev.device_id) {
        return MgpuError::make(MgpuStatus::InvalidArgument, src_id, dst_id, "source and destination device_id must differ");
    }
    if (is_cancelled(options.cancel_flag)) {
        telemetry_.cancelled_transfers += 1;
        return MgpuError::make(MgpuStatus::Cancelled, src_id, dst_id, "transfer cancelled before start");
    }
    if (!peer_matrix.contains_device(src_dev.device_id) || !peer_matrix.contains_device(dst_dev.device_id)) {
        telemetry_.failed_transfers += 1;
        return MgpuError::make(MgpuStatus::PeerUnavailable, src_id, dst_id, "device not registered in peer matrix");
    }

    const MgpuPeerCapability cap = peer_matrix.capability(src_dev.device_id, dst_dev.device_id);
    // ggml_backend_tensor_copy_async only supports full-tensor zero-offset copies; fall back to
    // staged/pageable transfer for sub-tensor or offset slices instead of failing P2P outright.
    const bool p2p_slice_ok =
        src.offset == 0 && dst.offset == 0 &&
        (!src.tensor || src.size_bytes == ggml_nbytes(src.tensor)) &&
        (!dst.tensor || dst.size_bytes == ggml_nbytes(dst.tensor));
    if (cap == MgpuPeerCapability::DirectP2pVerified && ops_.copy_p2p_async && p2p_slice_ok) {
        if (mode_used) { *mode_used = MgpuTransferMode::DirectP2pAsync; }
        return transfer_p2p_async(src_dev, dst_dev, src, dst);
    }

    if (cap == MgpuPeerCapability::HostPinnedStaged || cap == MgpuPeerCapability::DirectP2pVerified) {
        bool fell_back = false;
        MgpuError err = transfer_pinned_double_buffered(src_dev, dst_dev, src, dst, options, &fell_back);
        if (!fell_back) {
            if (mode_used) { *mode_used = MgpuTransferMode::PinnedHostDoubleBuffered; }
            return err;
        }
    }

    if (mode_used) { *mode_used = MgpuTransferMode::PageableHostSyncFallback; }
    return transfer_pageable_sync(src_dev, dst_dev, src, dst, options);
}

} // namespace zwaan::native
