// Zwaan Native GLM Tier-B/C Elastic KV <-> ExpertCache Coordinator (ZAEF R4-1).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml event APIs directly).

#include "zwaan_glm_elastic.h"

#include <algorithm>
#include <limits>

namespace zwaan::native {

namespace {

inline uint32_t next_glm_gen(uint32_t g) {
    const uint32_t ng = g + 1u;
    return ng == 0u ? 1u : ng;
}

inline bool checked_mul_u64_glm(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

} // namespace

const char * glm_status_name(GlmStatus s) {
    switch (s) {
        case GlmStatus::Ok:                    return "ok";
        case GlmStatus::ErrOutOfChunks:        return "out_of_chunks";
        case GlmStatus::ErrLiveKvPinned:       return "live_kv_pinned";
        case GlmStatus::ErrSharedKvReferenced: return "shared_kv_referenced";
        case GlmStatus::ErrMigratingBlock:     return "migrating_block";
        case GlmStatus::ErrSpecTxActive:       return "spec_tx_active";
        case GlmStatus::ErrFencePending:       return "fence_pending";
        case GlmStatus::ErrStaleGeneration:    return "stale_generation";
        case GlmStatus::ErrCrossStreamHazard:  return "cross_stream_hazard";
        case GlmStatus::ErrInvalidTransition:  return "invalid_transition";
        case GlmStatus::ErrDoubleRelease:      return "double_release";
        case GlmStatus::ErrBelowKvReserve:     return "below_kv_reserve";
        case GlmStatus::ErrInvalidArgument:    return "invalid_argument";
        case GlmStatus::ErrCancelled:          return "cancelled";
        case GlmStatus::ErrAllocFailed:        return "alloc_failed";
    }
    return "unknown";
}

GlmElasticCoordinator::~GlmElasticCoordinator() {
    destroy();
}

void GlmElasticCoordinator::reset_chunk_fence_locked(GlmChunkMeta & c) {
    c.last_stream_id      = 0;
    c.pending_fence_seq   = 0;
    c.completed_fence_seq = 0;
    c.event_recorded_seq  = 0;
    c.fence_gen           = 0;
    c.fence_active        = false;
    c.event_pending       = false;
}

void GlmElasticCoordinator::free_chunk_event_locked(GlmChunkMeta & c) {
    if (c.fence_event) {
        if (c.event_pending || c.pending_fence_seq > c.completed_fence_seq) {
            ggml_backend_event_synchronize(c.fence_event);
        }
        ggml_backend_event_free(c.fence_event);
        c.fence_event = nullptr;
    }
    c.event_pending = false;
    c.fence_active  = false;
}

void GlmElasticCoordinator::destroy_locked() {
    for_each_slot_locked([this](GlmChunkMeta & c) { free_chunk_event_locked(c); });
    if (pool_ && slab_handle_.valid()) {
        pool_->release(slab_handle_, nullptr);
    }
    slab_handle_          = {};
    external_base_        = nullptr;
    external_total_bytes_ = 0;
    pool_                 = nullptr;
    gpu_dev_              = nullptr;
    dev_supports_events_  = false;
    chunks_.clear();
    bipolar_kv_slots_.clear();
    bipolar_ec_slots_.clear();
    stream_completed_seq_.clear();
    aligned_chunk_bytes_ = 0;
    kv_frontier_bytes_   = 0;
    ec_frontier_bytes_   = 0;
    kv_leased_bytes_     = 0;
    ec_leased_bytes_     = 0;
    active_tx_epoch_     = 0;
    last_borrow_bucket_  = 0;
    borrow_calls_        = 0;
    resize_latencies_us_.clear();
    bipolar_active_.store(false, std::memory_order_release);
    initialized_.store(false, std::memory_order_release);
    slab_base_addr_.store(0, std::memory_order_release);
}

void GlmElasticCoordinator::destroy() {
    std::vector<ggml_backend_event_t> to_sync_and_free;
    {
        std::unique_lock<std::mutex> lk(mu_);
        fence_sync_cv_.wait(lk, [this] { return active_event_syncs_ == 0u; });
        for_each_slot_locked([&](GlmChunkMeta & c) {
            if (c.fence_event) {
                if (c.event_pending || c.pending_fence_seq > c.completed_fence_seq) {
                    to_sync_and_free.push_back(c.fence_event);
                } else {
                    ggml_backend_event_free(c.fence_event);
                }
                c.fence_event   = nullptr;
                c.event_pending = false;
                c.fence_active  = false;
            }
        });
    }
    for (ggml_backend_event_t ev : to_sync_and_free) {
        ggml_backend_event_synchronize(ev);
        ggml_backend_event_free(ev);
    }
    std::unique_lock<std::mutex> lk(mu_);
    fence_sync_cv_.wait(lk, [this] { return active_event_syncs_ == 0u; });
    destroy_locked();
}

bool GlmElasticCoordinator::init(
        ZwaanBufferPool &        pool,
        ggml_backend_dev_t       gpu_dev,
        const GlmElasticConfig & cfg,
        std::string *            err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();

    if (cfg.n_chunks == 0 || cfg.chunk_bytes == 0 || cfg.alignment == 0) {
        if (err_out) { *err_out = "invalid GLM elastic slab config (zero dimension)"; }
        return false;
    }
    if ((cfg.alignment & (cfg.alignment - 1u)) != 0u) {
        if (err_out) { *err_out = "GLM alignment must be a power of two"; }
        return false;
    }
    if (cfg.kv_reserved_min_chunks > cfg.n_chunks) {
        if (err_out) { *err_out = "kv_reserved_min_chunks exceeds n_chunks"; }
        return false;
    }
    if (cfg.chunk_bytes > std::numeric_limits<uint64_t>::max() - (cfg.alignment - 1u)) {
        if (err_out) { *err_out = "GLM chunk alignment overflow"; }
        return false;
    }
    const uint64_t aligned = (cfg.chunk_bytes + cfg.alignment - 1u) & ~(cfg.alignment - 1u);
    uint64_t total_bytes = 0;
    if (!checked_mul_u64_glm(aligned, static_cast<uint64_t>(cfg.n_chunks), total_bytes) ||
        total_bytes > std::numeric_limits<size_t>::max()) {
        if (err_out) { *err_out = "GLM slab byte size overflow"; }
        return false;
    }
    if (fault_.fail_slab_alloc) {
        alloc_failures_++;
        if (err_out) { *err_out = "injected GLM slab allocation failure"; }
        return false;
    }

    ggml_backend_buffer_type_t buft = nullptr;
    BufferClass bcls = BufferClass::ContextMutableGpu;
    if (gpu_dev) {
        buft = ggml_backend_dev_buffer_type(gpu_dev);
        bcls = BufferClass::ContextMutableGpu;
    } else if (cfg.allow_host_slab_fallback) {
        buft = ggml_backend_cpu_buffer_type();
        bcls = BufferClass::ContextMutableHost;
    }
    if (!buft) {
        alloc_failures_++;
        if (err_out) { *err_out = "no backend buffer type available for GLM elastic slab"; }
        return false;
    }

    std::string perr;
    BufferHandle h = pool.acquire(bcls, buft, static_cast<size_t>(total_bytes), nullptr, false, &perr);
    if (!h.valid()) {
        alloc_failures_++;
        if (err_out) { *err_out = "GLM slab acquire failed: " + perr; }
        return false;
    }

    pool_                = &pool;
    gpu_dev_             = gpu_dev;
    dev_supports_events_ = false;
    if (gpu_dev) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(gpu_dev, &props);
        dev_supports_events_ = props.caps.events;
    }
    slab_handle_         = h;
    cfg_                 = cfg;
    if (cfg_.borrow_quantum == 0) { cfg_.borrow_quantum = 1; }
    aligned_chunk_bytes_ = aligned;
    active_tx_epoch_     = 0;
    last_borrow_bucket_  = 0;
    addr_changes_        = 0;
    dynamic_churn_bytes_ = 0;
    borrow_calls_        = 0;
    cancelled_.store(false, std::memory_order_release);
    graph_bucket_epoch_.store(0, std::memory_order_release);
    slab_base_addr_.store(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h.base)), std::memory_order_release);

    chunks_.assign(cfg.n_chunks, GlmChunkMeta{});
    for (uint32_t i = 0; i < cfg.n_chunks; ++i) {
        chunks_[i].offset_bytes = static_cast<uint64_t>(i) * aligned_chunk_bytes_;
        chunks_[i].generation   = 1;
    }
    stream_completed_seq_.assign(8, 0);
    initialized_.store(true, std::memory_order_release);
    return true;
}

uint64_t GlmElasticCoordinator::slab_total_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (bipolar_active_.load(std::memory_order_acquire)) {
        return bcfg_.shared_region_bytes + bcfg_.tail_pad_bytes + bcfg_.scale_tail_bytes;
    }
    if (external_base_) { return external_total_bytes_; }
    return aligned_chunk_bytes_ * chunks_.size();
}

uint64_t GlmElasticCoordinator::aligned_chunk_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return aligned_chunk_bytes_;
}

uint64_t GlmElasticCoordinator::chunk_offset(const GlmChunkHandle & h) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_live_handle_locked(h)) { return 0; }
    if (bipolar_active_.load(std::memory_order_acquire)) {
        if ((h.id & kBipolarEcFlag) != 0u) {
            return bipolar_ec_slots_[h.id & ~kBipolarEcFlag].offset_bytes;
        }
        return bipolar_kv_slots_[h.id].offset_bytes;
    }
    return chunks_[h.id].offset_bytes;
}

uint64_t GlmElasticCoordinator::active_tx_epoch() const {
    std::lock_guard<std::mutex> lk(mu_);
    return active_tx_epoch_;
}

uint32_t GlmElasticCoordinator::kv_reserved_min_chunks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_.kv_reserved_min_chunks;
}

void GlmElasticCoordinator::cancel() {
    std::lock_guard<std::mutex> lk(mu_);
    cancelled_.store(true, std::memory_order_release);
    cancellations_++;
}

void GlmElasticCoordinator::reset_cancel() {
    cancelled_.store(false, std::memory_order_release);
}

void GlmElasticCoordinator::set_reclaim_callback(GlmReclaimCallback cb) {
    std::lock_guard<std::mutex> lk(mu_);
    reclaim_cb_ = std::move(cb);
}

void GlmElasticCoordinator::set_fault_config(const GlmFaultConfig & fc) {
    std::lock_guard<std::mutex> lk(mu_);
    fault_ = fc;
    borrow_calls_ = 0;
}

void GlmElasticCoordinator::record_elastic_resize_latency_us(uint64_t latency_us) {
    std::lock_guard<std::mutex> lk(mu_);
    elastic_resizes_++;
    last_resize_lat_us_ = latency_us;
    max_resize_lat_us_ = std::max(max_resize_lat_us_, latency_us);
    constexpr size_t kMaxResizeSamples = 4096u;
    if (resize_latencies_us_.size() < kMaxResizeSamples) {
        resize_latencies_us_.push_back(latency_us);
    } else {
        resize_latencies_us_[static_cast<size_t>((elastic_resizes_ - 1u) % kMaxResizeSamples)] = latency_us;
    }
}

std::vector<uint64_t> GlmElasticCoordinator::resize_latencies_us() const {
    std::lock_guard<std::mutex> lk(mu_);
    return resize_latencies_us_;
}

void GlmElasticCoordinator::record_stw_fallback() {
    std::lock_guard<std::mutex> lk(mu_);
    stw_fallbacks_++;
}

bool GlmElasticCoordinator::valid_live_handle_locked(const GlmChunkHandle & h) const {
    if (!h.valid()) { return false; }
    if (bipolar_active_.load(std::memory_order_acquire)) {
        if ((h.id & kBipolarEcFlag) != 0u) {
            const uint32_t idx = h.id & ~kBipolarEcFlag;
            return idx < bipolar_ec_slots_.size() && bipolar_ec_slots_[idx].generation == h.generation;
        }
        return h.id < bipolar_kv_slots_.size() && bipolar_kv_slots_[h.id].generation == h.generation;
    }
    return h.id < chunks_.size() && chunks_[h.id].generation == h.generation;
}

GlmChunkMeta * GlmElasticCoordinator::get_live_locked(const GlmChunkHandle & h) {
    if (!valid_live_handle_locked(h)) { return nullptr; }
    if (bipolar_active_.load(std::memory_order_acquire)) {
        if ((h.id & kBipolarEcFlag) != 0u) {
            return &bipolar_ec_slots_[h.id & ~kBipolarEcFlag];
        }
        return &bipolar_kv_slots_[h.id];
    }
    return &chunks_[h.id];
}

int32_t GlmElasticCoordinator::find_free_index_locked() const {
    for (size_t i = 0; i < chunks_.size(); ++i) {
        if (chunks_[i].state == GlmChunkState::Free &&
            chunks_[i].pending_fence_seq <= chunks_[i].completed_fence_seq) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

uint32_t GlmElasticCoordinator::count_state_locked(GlmChunkState st) const {
    uint32_t n = 0;
    for (const auto & c : chunks_) {
        if (c.state == st) { n++; }
    }
    return n;
}

void GlmElasticCoordinator::recycle_chunk_locked(GlmChunkMeta & c) {
    c.state               = GlmChunkState::Free;
    c.ref_count           = 0;
    c.exec_pins           = 0;
    c.mig_pending         = false;
    c.speculative_suffix  = false;
    c.owner_id            = -1;
    c.tx_epoch            = 0;
    // Clear retired fence metadata so future generations cannot inherit an old higher fence watermark.
    reset_chunk_fence_locked(c);
    c.generation          = next_glm_gen(c.generation);
    recompute_bipolar_frontiers_locked();
}

void GlmElasticCoordinator::update_graph_bucket_epoch_locked() {
    uint32_t ec_total = 0;
    if (bipolar_active_.load(std::memory_order_acquire)) {
        for (const auto & c : bipolar_ec_slots_) {
            if (c.state == GlmChunkState::EcBorrowedReady || c.state == GlmChunkState::EcInUse) {
                ec_total++;
            }
        }
    } else {
        ec_total = count_state_locked(GlmChunkState::EcBorrowedReady) +
                   count_state_locked(GlmChunkState::EcInUse);
    }
    const uint64_t q = static_cast<uint64_t>(std::max<uint32_t>(1u, cfg_.borrow_quantum));
    const uint64_t bucket = (ec_total == 0) ? 0u : ((static_cast<uint64_t>(ec_total) + q - 1u) / q);
    if (bucket != last_borrow_bucket_) {
        last_borrow_bucket_ = bucket;
        graph_bucket_epoch_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

GlmStatus GlmElasticCoordinator::alloc_kv_private(
        int32_t          seq_id,
        bool             is_spec_suffix,
        uint64_t         tx_epoch,
        GlmChunkHandle * out) {
    if (!out) { return GlmStatus::ErrInvalidArgument; }
    *out = {};
    if (cancelled_.load(std::memory_order_acquire)) { return GlmStatus::ErrCancelled; }
    if (is_spec_suffix && tx_epoch == 0) { return GlmStatus::ErrInvalidArgument; }

    for (int attempt = 0; attempt < 4; ++attempt) {
        GlmReclaimCallback cb;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!initialized_.load(std::memory_order_acquire)) { return GlmStatus::ErrInvalidTransition; }
            if (cancelled_.load(std::memory_order_acquire)) { return GlmStatus::ErrCancelled; }
            const int32_t idx = find_free_index_locked();
            if (idx >= 0) {
                auto & c = chunks_[static_cast<size_t>(idx)];
                c.state              = GlmChunkState::KvLivePrivate;
                c.ref_count          = 1;
                c.exec_pins          = 0;
                c.mig_pending        = false;
                c.speculative_suffix = is_spec_suffix;
                c.owner_id           = seq_id;
                c.tx_epoch           = is_spec_suffix ? tx_epoch : 0;
                reset_chunk_fence_locked(c);
                out->id              = static_cast<uint32_t>(idx);
                out->generation      = c.generation;
                return GlmStatus::Ok;
            }
            if (!reclaim_cb_ || fault_.force_reclaim_busy) {
                alloc_failures_++;
                return GlmStatus::ErrOutOfChunks;
            }
            cb = reclaim_cb_;
            reclaim_callbacks_++;
        }
        // Release mu_ BEFORE invoking cooperative reclaim callback (lock-order invariant).
        if (!cb(1u)) {
            std::lock_guard<std::mutex> lk(mu_);
            alloc_failures_++;
            return GlmStatus::ErrOutOfChunks;
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    alloc_failures_++;
    return GlmStatus::ErrOutOfChunks;
}

GlmStatus GlmElasticCoordinator::promote_kv_shared(const GlmChunkHandle & h) {
    std::lock_guard<std::mutex> lk(mu_);
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->state == GlmChunkState::KvSharedImmutable) { return GlmStatus::Ok; }
    if (c->state != GlmChunkState::KvLivePrivate || c->speculative_suffix) {
        return GlmStatus::ErrInvalidTransition;
    }
    if (c->mig_pending) { return GlmStatus::ErrMigratingBlock; }
    c->state = GlmChunkState::KvSharedImmutable;
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::add_kv_ref(const GlmChunkHandle & h) {
    std::lock_guard<std::mutex> lk(mu_);
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->state != GlmChunkState::KvSharedImmutable) {
        return GlmStatus::ErrInvalidTransition;
    }
    if (c->ref_count == std::numeric_limits<uint32_t>::max()) {
        return GlmStatus::ErrInvalidTransition;
    }
    c->ref_count += 1;
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::release_kv_ref(const GlmChunkHandle & h) {
    std::lock_guard<std::mutex> lk(mu_);
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->state != GlmChunkState::KvLivePrivate &&
        c->state != GlmChunkState::KvSharedImmutable) {
        return (c->state == GlmChunkState::Free) ? GlmStatus::ErrDoubleRelease : GlmStatus::ErrInvalidTransition;
    }
    if (c->ref_count == 0) { return GlmStatus::ErrDoubleRelease; }
    // Check pin/migration guards BEFORE decrementing ref_count so a rejected release is atomic.
    if (c->ref_count == 1) {
        if (c->exec_pins > 0) { return GlmStatus::ErrLiveKvPinned; }
        if (c->mig_pending)   { return GlmStatus::ErrMigratingBlock; }
    }
    c->ref_count -= 1;
    if (c->ref_count == 0) {
        if (c->event_pending || c->pending_fence_seq > c->completed_fence_seq || fault_.force_fence_pending) {
            c->state = GlmChunkState::ReclaimingFenceWait;
            return GlmStatus::Ok;
        }
        recycle_chunk_locked(*c);
    }
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::set_migrating(const GlmChunkHandle & h, bool migrating) {
    std::lock_guard<std::mutex> lk(mu_);
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->state != GlmChunkState::KvLivePrivate &&
        c->state != GlmChunkState::KvSharedImmutable) {
        return GlmStatus::ErrInvalidTransition;
    }
    c->mig_pending = migrating;
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::destroy_sequence_chunks(
        int32_t    seq_id,
        uint32_t * out_released,
        uint32_t * out_deferred) {
    std::lock_guard<std::mutex> lk(mu_);
    if (out_released) { *out_released = 0; }
    if (out_deferred) { *out_deferred = 0; }
    // Pre-check: never partially tear down if any private chunk for seq_id is pinned or migrating.
    bool blocked_pin = false;
    bool blocked_mig = false;
    for_each_slot_locked([&](const GlmChunkMeta & c) {
        if (c.state == GlmChunkState::KvLivePrivate && c.owner_id == seq_id) {
            if (c.exec_pins > 0) { blocked_pin = true; }
            if (c.mig_pending)   { blocked_mig = true; }
        }
    });
    if (blocked_pin) { return GlmStatus::ErrLiveKvPinned; }
    if (blocked_mig) { return GlmStatus::ErrMigratingBlock; }
    uint32_t rel = 0, def = 0;
    for_each_slot_locked([&](GlmChunkMeta & c) {
        if (c.state != GlmChunkState::KvLivePrivate || c.owner_id != seq_id) { return; }
        if (c.event_pending || c.pending_fence_seq > c.completed_fence_seq || fault_.force_fence_pending) {
            c.ref_count = 0;
            c.state     = GlmChunkState::ReclaimingFenceWait;
            def++;
        } else {
            recycle_chunk_locked(c);
            rel++;
        }
    });
    if (out_released) { *out_released = rel; }
    if (out_deferred) { *out_deferred = def; }
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::pin_exec(const GlmChunkHandle & h, uint32_t stream_id, uint64_t fence_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->state == GlmChunkState::Free || c->state == GlmChunkState::ReclaimingFenceWait) {
        return GlmStatus::ErrInvalidTransition;
    }
    const bool fence_busy = c->fence_active &&
        (c->pending_fence_seq > c->completed_fence_seq || c->event_pending);
    if (fence_busy && c->last_stream_id != stream_id) {
        return GlmStatus::ErrCrossStreamHazard;
    }
    if (!fence_busy && c->last_stream_id != stream_id) {
        c->pending_fence_seq   = 0;
        c->completed_fence_seq = 0;
    }
    if (c->state == GlmChunkState::EcBorrowedReady) {
        c->state = GlmChunkState::EcInUse;
    }
    c->exec_pins        += 1;
    c->last_stream_id    = stream_id;
    c->pending_fence_seq = std::max(c->pending_fence_seq, fence_seq);
    if (fence_seq > 0 || c->event_pending) {
        c->fence_gen    = c->generation;
        c->fence_active = true;
    }
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::unpin_exec(const GlmChunkHandle & h) {
    std::lock_guard<std::mutex> lk(mu_);
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->exec_pins == 0) { return GlmStatus::ErrDoubleRelease; }
    c->exec_pins -= 1;
    if (c->exec_pins == 0 && c->state == GlmChunkState::EcInUse) {
        c->state = GlmChunkState::EcBorrowedReady;
    }
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::borrow_for_expert_cache(
        uint32_t                      count,
        int32_t                       ec_group_id,
        std::vector<GlmChunkHandle> * out) {
    if (!out) { return GlmStatus::ErrInvalidArgument; }
    std::lock_guard<std::mutex> lk(mu_);
    if (cancelled_.load(std::memory_order_acquire)) { return GlmStatus::ErrCancelled; }
    if (count == 0) { out->clear(); return GlmStatus::Ok; }
    if (active_tx_epoch_ != 0) { return GlmStatus::ErrSpecTxActive; }

    const uint32_t live_kv = count_state_locked(GlmChunkState::KvLivePrivate) +
                             count_state_locked(GlmChunkState::KvSharedImmutable);
    const uint32_t free_n  = count_state_locked(GlmChunkState::Free);
    const uint32_t req_kv  = (live_kv >= cfg_.kv_reserved_min_chunks)
        ? 0u : (cfg_.kv_reserved_min_chunks - live_kv);
    if (free_n < count || (free_n - count) < req_kv) {
        return GlmStatus::ErrBelowKvReserve;
    }

    out->clear();
    out->reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t call_idx = borrow_calls_++;
        if (fault_.fail_borrow_on_call >= 0 && call_idx == fault_.fail_borrow_on_call) {
            // Transactional rollback: return all partially borrowed chunks cleanly.
            for (const auto & bh : *out) {
                if (GlmChunkMeta * bc = get_live_locked(bh)) { recycle_chunk_locked(*bc); }
            }
            out->clear();
            alloc_failures_++;
            return GlmStatus::ErrAllocFailed;
        }
        const int32_t idx = find_free_index_locked();
        if (idx < 0) {
            for (const auto & bh : *out) {
                if (GlmChunkMeta * bc = get_live_locked(bh)) { recycle_chunk_locked(*bc); }
            }
            out->clear();
            alloc_failures_++;
            return GlmStatus::ErrOutOfChunks;
        }
        auto & c = chunks_[static_cast<size_t>(idx)];
        c.state       = GlmChunkState::EcBorrowedReady;
        c.ref_count   = 1;
        c.exec_pins   = 0;
        c.mig_pending = false;
        c.owner_id    = ec_group_id;
        c.tx_epoch    = 0;
        reset_chunk_fence_locked(c);
        out->push_back({static_cast<uint32_t>(idx), c.generation});
    }
    update_graph_bucket_epoch_locked();
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::try_borrow_chunk(const GlmChunkHandle & h, int32_t ec_group_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cancelled_.load(std::memory_order_acquire)) { return GlmStatus::ErrCancelled; }
    if (active_tx_epoch_ != 0) { return GlmStatus::ErrSpecTxActive; }
    if (bipolar_active_.load(std::memory_order_acquire)) {
        return GlmStatus::ErrInvalidTransition;
    }
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->mig_pending) { return GlmStatus::ErrMigratingBlock; }
    if (c->exec_pins > 0) { return GlmStatus::ErrLiveKvPinned; }
    if (c->state == GlmChunkState::KvLivePrivate) { return GlmStatus::ErrLiveKvPinned; }
    if (c->state == GlmChunkState::KvSharedImmutable) {
        return (c->ref_count > 0) ? GlmStatus::ErrSharedKvReferenced : GlmStatus::ErrInvalidTransition;
    }
    if (c->state == GlmChunkState::SpecTxShadow) { return GlmStatus::ErrSpecTxActive; }
    if (c->event_pending || c->pending_fence_seq > c->completed_fence_seq || fault_.force_fence_pending) {
        return GlmStatus::ErrFencePending;
    }
    if (c->state != GlmChunkState::Free) { return GlmStatus::ErrInvalidTransition; }
    const uint32_t live_kv = count_state_locked(GlmChunkState::KvLivePrivate) +
                             count_state_locked(GlmChunkState::KvSharedImmutable);
    const uint32_t free_n  = count_state_locked(GlmChunkState::Free);
    const uint32_t req_kv  = (live_kv >= cfg_.kv_reserved_min_chunks)
        ? 0u : (cfg_.kv_reserved_min_chunks - live_kv);
    if (free_n == 0u || (free_n - 1u) < req_kv) {
        return GlmStatus::ErrBelowKvReserve;
    }
    c->state     = GlmChunkState::EcBorrowedReady;
    c->owner_id  = ec_group_id;
    c->ref_count = 1;
    reset_chunk_fence_locked(*c);
    update_graph_bucket_epoch_locked();
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::begin_reclaim_ec_chunk(const GlmChunkHandle & h, uint64_t fence_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->state == GlmChunkState::Free) { return GlmStatus::ErrDoubleRelease; }
    if (c->state == GlmChunkState::EcInUse || c->exec_pins > 0) {
        return GlmStatus::ErrLiveKvPinned;
    }
    if (c->state != GlmChunkState::EcBorrowedReady) {
        return GlmStatus::ErrInvalidTransition;
    }
    if (fence_seq > 0) {
        c->pending_fence_seq = std::max(c->pending_fence_seq, fence_seq);
        c->fence_gen         = c->generation;
        c->fence_active      = true;
    }
    c->state = GlmChunkState::ReclaimingFenceWait;
    update_graph_bucket_epoch_locked();
    return GlmStatus::Ok;
}

GlmStatus GlmElasticCoordinator::finish_reclaim_after_fence(const GlmChunkHandle & h) {
    std::lock_guard<std::mutex> lk(mu_);
    GlmChunkMeta * c = get_live_locked(h);
    if (!c) { return GlmStatus::ErrStaleGeneration; }
    if (c->state == GlmChunkState::Free) { return GlmStatus::ErrDoubleRelease; }
    if (c->state != GlmChunkState::ReclaimingFenceWait) {
        return GlmStatus::ErrInvalidTransition;
    }
    if (c->event_pending || c->pending_fence_seq > c->completed_fence_seq || fault_.force_fence_pending) {
        return GlmStatus::ErrFencePending;
    }
    recycle_chunk_locked(*c);
    update_graph_bucket_epoch_locked();
    return GlmStatus::Ok;
}

GlmElasticStats GlmElasticCoordinator::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    GlmElasticStats st{};
    st.initialized            = initialized_.load(std::memory_order_acquire);
    st.total_chunks           = static_cast<uint32_t>(chunks_.size());
    st.kv_reserved_min        = cfg_.kv_reserved_min_chunks;
    st.borrow_quantum         = cfg_.borrow_quantum;
    st.graph_bucket_epoch     = graph_bucket_epoch_.load(std::memory_order_acquire);
    st.active_tx_epoch        = active_tx_epoch_;
    st.slab_base_addr         = slab_base_addr_.load(std::memory_order_acquire);
    st.slab_total_bytes       = aligned_chunk_bytes_ * chunks_.size();
    st.aligned_chunk_bytes    = aligned_chunk_bytes_;
    st.addr_changes           = addr_changes_;
    st.dynamic_churn_bytes    = dynamic_churn_bytes_;
    st.elastic_resizes        = elastic_resizes_;
    st.stw_fallbacks          = stw_fallbacks_;
    st.reclaim_callbacks      = reclaim_callbacks_;
    st.alloc_failures         = alloc_failures_;
    st.cancellations          = cancellations_;
    st.last_resize_latency_us = last_resize_lat_us_;
    st.max_resize_latency_us  = max_resize_lat_us_;
    st.slab_is_host           = slab_handle_.valid() ? slab_handle_.is_host : (external_base_ == nullptr);
    st.admission_reason       = admission_reason_;
    st.driver_vram_returned_bytes = 0;
    st.external_driver_vram_pressure_events = external_vram_pressure_events_;
    if (bipolar_active_.load(std::memory_order_acquire)) {
        populate_bipolar_stats_locked(st);
        return st;
    }
    for (const auto & c : chunks_) {
        switch (c.state) {
            case GlmChunkState::Free:                st.free_chunks += 1; break;
            case GlmChunkState::KvLivePrivate:       st.kv_private_chunks += 1; break;
            case GlmChunkState::KvSharedImmutable:   st.kv_shared_chunks += 1; break;
            case GlmChunkState::SpecTxShadow:        st.spec_shadow_chunks += 1; break;
            case GlmChunkState::EcBorrowedReady:     st.ec_borrowed_chunks += 1; break;
            case GlmChunkState::EcInUse:             st.ec_in_use_chunks += 1; break;
            case GlmChunkState::ReclaimingFenceWait: st.reclaiming_chunks += 1; break;
        }
    }
    return st;
}

bool GlmElasticCoordinator::check_invariants(std::string * err_out) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (bipolar_active_.load(std::memory_order_acquire)) {
        if (!check_bipolar_invariants_locked(err_out)) { return false; }
    }
    for (size_t i = 0; i < chunks_.size(); ++i) {
        const auto & c = chunks_[i];
        if (c.generation == 0) {
            if (err_out) { *err_out = "chunk generation == 0 at idx " + std::to_string(i); }
            return false;
        }
        if (c.state == GlmChunkState::Free && (c.ref_count != 0 || c.exec_pins != 0 || c.mig_pending || c.fence_active || c.event_pending)) {
            if (err_out) { *err_out = "Free chunk holds live ref/pin/mig/fence at idx " + std::to_string(i); }
            return false;
        }
        if (c.state == GlmChunkState::EcInUse && c.exec_pins == 0) {
            if (err_out) { *err_out = "EcInUse chunk has exec_pins == 0 at idx " + std::to_string(i); }
            return false;
        }
        if (c.state == GlmChunkState::KvSharedImmutable && c.speculative_suffix) {
            if (err_out) { *err_out = "KvSharedImmutable chunk marked speculative at idx " + std::to_string(i); }
            return false;
        }
        if (aligned_chunk_bytes_ > 0 && c.offset_bytes != static_cast<uint64_t>(i) * aligned_chunk_bytes_) {
            if (err_out) { *err_out = "chunk offset drift at idx " + std::to_string(i); }
            return false;
        }
    }
    if (slab_handle_.valid() &&
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slab_handle_.base)) != slab_base_addr_.load(std::memory_order_acquire)) {
        if (err_out) { *err_out = "slab base pointer changed"; }
        return false;
    }
    return true;
}

} // namespace zwaan::native
