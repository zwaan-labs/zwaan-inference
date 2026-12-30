// Zwaan Native GLM Tier-B/C — Unified Bipolar Physical Slab Implementation (ZAEF R4.1 Aşama A).
// Single ggml_backend_buffer_t owned exclusively by GlmElasticCoordinator:
//   [0, kv_frontier_bytes)                     : PagedKvCache interleaved blocks (grows UP)
//   [kv_frontier_bytes, ec_frontier_bytes)     : Shared free headroom (zero-copy elastic)
//   [ec_frontier_bytes, shared_region_bytes)   : ExpertCache AoS reversed slots (grows DOWN)
//   [shared_region_bytes, +tail_pad_bytes)     : Quantized MATRIX_ROW_PADDING safety tail
//   [+tail_pad_bytes, +scale_tail_bytes)       : Contiguous EC down_scale metadata tail

#include "zwaan_glm_elastic.h"

#include <algorithm>
#include <limits>

namespace zwaan::native {

namespace {

inline bool checked_mul_u64_bp(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline bool checked_add_u64_bp(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

inline uint64_t align_up_u64_bp(uint64_t v, uint64_t a) {
    if (a <= 1u) { return v; }
    const uint64_t rem = v % a;
    if (rem == 0u) { return v; }
    const uint64_t pad = a - rem;
    return (v > std::numeric_limits<uint64_t>::max() - pad) ? std::numeric_limits<uint64_t>::max() : (v + pad);
}

} // namespace

bool GlmElasticCoordinator::init_bipolar_slab(
        ZwaanBufferPool &            pool,
        ggml_backend_dev_t           gpu_dev,
        const GlmBipolarSlabConfig & bcfg,
        std::string *                err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();

    if (bcfg.shared_region_bytes == 0 || bcfg.kv_block_bytes == 0 || bcfg.ec_slot_bytes == 0 ||
        bcfg.max_kv_blocks == 0 || bcfg.max_ec_slots == 0 || bcfg.alignment == 0) {
        admission_reason_ = "invalid_bipolar_config";
        if (err_out) { *err_out = "invalid bipolar GLM slab config (zero dimension)"; }
        return false;
    }
    if ((bcfg.alignment & (bcfg.alignment - 1u)) != 0u) {
        admission_reason_ = "invalid_bipolar_alignment";
        if (err_out) { *err_out = "bipolar GLM alignment must be a power of two"; }
        return false;
    }
    if (bcfg.kv_reserved_min_blocks > bcfg.max_kv_blocks) {
        admission_reason_ = "invalid_kv_reserve";
        if (err_out) { *err_out = "kv_reserved_min_blocks exceeds max_kv_blocks"; }
        return false;
    }
    uint64_t kv_span = 0, ec_span = 0, total_bytes = 0;
    if (!checked_mul_u64_bp(bcfg.kv_block_bytes, bcfg.max_kv_blocks, kv_span) ||
        !checked_mul_u64_bp(bcfg.ec_slot_bytes, bcfg.max_ec_slots, ec_span) ||
        kv_span > bcfg.shared_region_bytes ||
        ec_span > bcfg.shared_region_bytes ||
        bcfg.ec_base_offset_bytes != bcfg.shared_region_bytes - ec_span ||
        !checked_add_u64_bp(bcfg.shared_region_bytes, bcfg.tail_pad_bytes, total_bytes) ||
        !checked_add_u64_bp(total_bytes, bcfg.scale_tail_bytes, total_bytes) ||
        total_bytes > std::numeric_limits<size_t>::max()) {
        admission_reason_ = "bipolar_geometry_overflow";
        if (err_out) { *err_out = "bipolar GLM slab byte geometry mismatch or overflow"; }
        return false;
    }
    const uint64_t aligned_total = align_up_u64_bp(total_bytes, bcfg.alignment);
    if (aligned_total == std::numeric_limits<uint64_t>::max() ||
        aligned_total > std::numeric_limits<size_t>::max()) {
        admission_reason_ = "bipolar_geometry_overflow";
        if (err_out) { *err_out = "bipolar GLM slab aligned total overflow"; }
        return false;
    }
    if (fault_.fail_slab_alloc) {
        alloc_failures_++;
        admission_reason_ = "unified_slab_alloc_failed";
        if (err_out) { *err_out = "injected bipolar GLM slab allocation failure"; }
        return false;
    }

    ggml_backend_buffer_type_t buft = nullptr;
    BufferClass bcls = BufferClass::ContextMutableGpu;
    if (gpu_dev) {
        buft = ggml_backend_dev_buffer_type(gpu_dev);
        bcls = BufferClass::ContextMutableGpu;
    } else if (bcfg.allow_host_slab_fallback) {
        buft = ggml_backend_cpu_buffer_type();
        bcls = BufferClass::ContextMutableHost;
    }
    if (!buft) {
        alloc_failures_++;
        admission_reason_ = "no_backend_buft";
        if (err_out) { *err_out = "no backend buffer type available for bipolar GLM slab"; }
        return false;
    }

    std::string perr;
    BufferHandle h = pool.acquire(bcls, buft, static_cast<size_t>(aligned_total), nullptr, false, &perr);
    if (!h.valid()) {
        alloc_failures_++;
        admission_reason_ = "unified_slab_alloc_failed";
        if (err_out) { *err_out = "bipolar GLM slab acquire failed: " + perr; }
        return false;
    }
    // Keep usage ANY (never COMPUTE) so GGML matmul kernels do not zero neighbor padding bytes.
    if (h.buffer) {
        ggml_backend_buffer_set_usage(h.buffer, GGML_BACKEND_BUFFER_USAGE_ANY);
        ggml_backend_buffer_clear(h.buffer, 0);
    }

    pool_                        = &pool;
    gpu_dev_                     = gpu_dev;
    dev_supports_events_         = false;
    if (gpu_dev) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(gpu_dev, &props);
        dev_supports_events_ = props.caps.events;
    }
    slab_handle_                 = h;
    external_base_               = nullptr;
    external_total_bytes_        = 0;
    bcfg_                        = bcfg;
    if (bcfg_.borrow_quantum == 0) { bcfg_.borrow_quantum = 1; }
    cfg_.enabled                 = true;
    cfg_.borrow_quantum          = bcfg_.borrow_quantum;
    cfg_.alignment               = bcfg_.alignment;
    cfg_.kv_reserved_min_chunks  = bcfg_.kv_reserved_min_blocks;
    cfg_.allow_host_slab_fallback = bcfg_.allow_host_slab_fallback;
    aligned_chunk_bytes_         = bcfg_.kv_block_bytes;
    active_tx_epoch_             = 0;
    last_borrow_bucket_          = 0;
    addr_changes_                = 0;
    dynamic_churn_bytes_         = 0;
    borrow_calls_                = 0;
    kv_frontier_bytes_           = 0;
    ec_frontier_bytes_           = bcfg_.shared_region_bytes;
    kv_leased_bytes_             = 0;
    ec_leased_bytes_             = 0;
    transferred_ec_to_kv_bytes_  = 0;
    transferred_kv_to_ec_bytes_  = 0;
    external_vram_pressure_events_ = 0;
    admission_reason_            = "admitted_bipolar_physical";

    bipolar_kv_slots_.assign(bcfg_.max_kv_blocks, GlmChunkMeta{});
    for (uint32_t i = 0; i < bcfg_.max_kv_blocks; ++i) {
        bipolar_kv_slots_[i].offset_bytes = static_cast<uint64_t>(i) * bcfg_.kv_block_bytes;
        bipolar_kv_slots_[i].generation   = 1u;
    }
    bipolar_ec_slots_.assign(bcfg_.max_ec_slots, GlmChunkMeta{});
    for (uint32_t p = 0; p < bcfg_.max_ec_slots; ++p) {
        bipolar_ec_slots_[p].offset_bytes = bcfg_.ec_base_offset_bytes + static_cast<uint64_t>(p) * bcfg_.ec_slot_bytes;
        bipolar_ec_slots_[p].generation   = 1u;
    }
    chunks_.clear();
    stream_completed_seq_.assign(8, 0);
    cancelled_.store(false, std::memory_order_release);
    graph_bucket_epoch_.store(0, std::memory_order_release);
    slab_base_addr_.store(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h.base)), std::memory_order_release);
    bipolar_active_.store(true, std::memory_order_release);
    initialized_.store(true, std::memory_order_release);
    return true;
}

bool GlmElasticCoordinator::init_external_slab(
        void *                   external_base,
        uint64_t                 total_bytes,
        const GlmElasticConfig & cfg,
        std::string *            err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();

    if (!external_base || cfg.n_chunks == 0 || cfg.chunk_bytes == 0 || cfg.alignment == 0) {
        admission_reason_ = "invalid_external_slab_config";
        if (err_out) { *err_out = "invalid external GLM slab config"; }
        return false;
    }
    if ((cfg.alignment & (cfg.alignment - 1u)) != 0u) {
        admission_reason_ = "invalid_external_alignment";
        if (err_out) { *err_out = "GLM alignment must be a power of two"; }
        return false;
    }
    if (cfg.kv_reserved_min_chunks > cfg.n_chunks) {
        admission_reason_ = "invalid_kv_reserve";
        if (err_out) { *err_out = "kv_reserved_min_chunks exceeds n_chunks"; }
        return false;
    }
    const uint64_t aligned = align_up_u64_bp(cfg.chunk_bytes, cfg.alignment);
    uint64_t req_bytes = 0;
    if (aligned == std::numeric_limits<uint64_t>::max() ||
        !checked_mul_u64_bp(aligned, cfg.n_chunks, req_bytes) ||
        req_bytes > total_bytes) {
        admission_reason_ = "external_slab_too_small";
        if (err_out) { *err_out = "external GLM slab smaller than aligned n_chunks * chunk_bytes"; }
        return false;
    }
    pool_                 = nullptr;
    gpu_dev_              = nullptr;
    slab_handle_          = {};
    external_base_        = external_base;
    external_total_bytes_ = total_bytes;
    cfg_                  = cfg;
    if (cfg_.borrow_quantum == 0) { cfg_.borrow_quantum = 1; }
    aligned_chunk_bytes_  = aligned;
    active_tx_epoch_      = 0;
    last_borrow_bucket_   = 0;
    addr_changes_         = 0;
    dynamic_churn_bytes_  = 0;
    borrow_calls_         = 0;
    admission_reason_     = "external_slab_uniform";

    chunks_.assign(cfg.n_chunks, GlmChunkMeta{});
    for (uint32_t i = 0; i < cfg.n_chunks; ++i) {
        chunks_[i].offset_bytes = static_cast<uint64_t>(i) * aligned_chunk_bytes_;
        chunks_[i].generation   = 1u;
    }
    bipolar_kv_slots_.clear();
    bipolar_ec_slots_.clear();
    stream_completed_seq_.assign(8, 0);
    cancelled_.store(false, std::memory_order_release);
    graph_bucket_epoch_.store(0, std::memory_order_release);
    slab_base_addr_.store(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(external_base)), std::memory_order_release);
    bipolar_active_.store(false, std::memory_order_release);
    initialized_.store(true, std::memory_order_release);
    return true;
}

ggml_backend_buffer_t GlmElasticCoordinator::slab_buffer() const {
    std::lock_guard<std::mutex> lk(mu_);
    return slab_handle_.buffer;
}

uint8_t * GlmElasticCoordinator::slab_base_ptr() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (slab_handle_.valid()) { return static_cast<uint8_t *>(slab_handle_.base); }
    return static_cast<uint8_t *>(external_base_);
}

uint64_t GlmElasticCoordinator::scale_tail_offset_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bipolar_active_.load(std::memory_order_acquire)
        ? (bcfg_.shared_region_bytes + bcfg_.tail_pad_bytes)
        : 0u;
}

GlmBipolarSlabConfig GlmElasticCoordinator::bipolar_config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bcfg_;
}

void GlmElasticCoordinator::set_reclaim_bytes_callback(GlmReclaimBytesCallback cb) {
    std::lock_guard<std::mutex> lk(mu_);
    reclaim_bytes_cb_ = std::move(cb);
}

void GlmElasticCoordinator::set_admission_reason(const std::string & reason) {
    std::lock_guard<std::mutex> lk(mu_);
    admission_reason_ = reason;
}

std::string GlmElasticCoordinator::admission_reason() const {
    std::lock_guard<std::mutex> lk(mu_);
    return admission_reason_;
}

void GlmElasticCoordinator::record_external_driver_vram_pressure() {
    std::lock_guard<std::mutex> lk(mu_);
    external_vram_pressure_events_++;
}

void GlmElasticCoordinator::recompute_bipolar_frontiers_locked() {
    if (!bipolar_active_.load(std::memory_order_acquire)) { return; }
    uint64_t kv_hw = 0;
    uint64_t kv_bytes = 0;
    for (size_t i = 0; i < bipolar_kv_slots_.size(); ++i) {
        if (bipolar_kv_slots_[i].state != GlmChunkState::Free) {
            const uint64_t end_b = (static_cast<uint64_t>(i) + 1u) * bcfg_.kv_block_bytes;
            if (end_b > kv_hw) { kv_hw = end_b; }
            kv_bytes += bcfg_.kv_block_bytes;
        }
    }
    uint64_t ec_lw = bcfg_.shared_region_bytes;
    uint64_t ec_bytes = 0;
    for (size_t p = 0; p < bipolar_ec_slots_.size(); ++p) {
        if (bipolar_ec_slots_[p].state != GlmChunkState::Free) {
            const uint64_t start_b = bcfg_.ec_base_offset_bytes + static_cast<uint64_t>(p) * bcfg_.ec_slot_bytes;
            if (start_b < ec_lw) { ec_lw = start_b; }
            ec_bytes += bcfg_.ec_slot_bytes;
        }
    }
    kv_frontier_bytes_ = kv_hw;
    ec_frontier_bytes_ = ec_lw;
    kv_leased_bytes_   = kv_bytes;
    ec_leased_bytes_   = ec_bytes;
}

GlmStatus GlmElasticCoordinator::acquire_kv_block_at(
        uint32_t         phys_slot,
        int32_t          seq_id,
        bool             is_spec_suffix,
        uint64_t         tx_epoch,
        GlmChunkHandle * out) {
    if (!out) { return GlmStatus::ErrInvalidArgument; }
    *out = {};
    if (cancelled_.load(std::memory_order_acquire)) { return GlmStatus::ErrCancelled; }
    if (is_spec_suffix && tx_epoch == 0) { return GlmStatus::ErrInvalidArgument; }

    for (int attempt = 0; attempt < 4; ++attempt) {
        GlmReclaimBytesCallback cb;
        uint64_t deficit = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!initialized_.load(std::memory_order_acquire) || !bipolar_active_.load(std::memory_order_acquire)) {
                return GlmStatus::ErrInvalidTransition;
            }
            if (cancelled_.load(std::memory_order_acquire)) { return GlmStatus::ErrCancelled; }
            if (phys_slot >= bipolar_kv_slots_.size()) { return GlmStatus::ErrInvalidArgument; }
            GlmChunkMeta & c = bipolar_kv_slots_[phys_slot];
            if (c.state != GlmChunkState::Free) { return GlmStatus::ErrInvalidTransition; }

            const uint64_t kv_end = (static_cast<uint64_t>(phys_slot) + 1u) * bcfg_.kv_block_bytes;
            if (kv_end <= ec_frontier_bytes_) {
                const uint64_t prev_kv_hw = kv_frontier_bytes_;
                c.state              = GlmChunkState::KvLivePrivate;
                c.ref_count          = 1;
                c.exec_pins          = 0;
                c.mig_pending        = false;
                c.speculative_suffix = is_spec_suffix;
                c.owner_id           = seq_id;
                c.tx_epoch           = is_spec_suffix ? tx_epoch : 0;
                reset_chunk_fence_locked(c);
                recompute_bipolar_frontiers_locked();
                if (kv_frontier_bytes_ > prev_kv_hw && attempt > 0) {
                    transferred_ec_to_kv_bytes_ += (kv_frontier_bytes_ - prev_kv_hw);
                }
                out->id         = phys_slot;
                out->generation = c.generation;
                return GlmStatus::Ok;
            }
            deficit = kv_end - ec_frontier_bytes_;
            if (!reclaim_bytes_cb_ || fault_.force_reclaim_busy) {
                alloc_failures_++;
                return GlmStatus::ErrOutOfChunks;
            }
            cb = reclaim_bytes_cb_;
            reclaim_callbacks_++;
        }
        // Release mu_ BEFORE invoking cooperative reclaim callback (lock-order invariant).
        if (!cb(deficit)) {
            std::lock_guard<std::mutex> lk(mu_);
            alloc_failures_++;
            return GlmStatus::ErrOutOfChunks;
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    alloc_failures_++;
    return GlmStatus::ErrOutOfChunks;
}

GlmStatus GlmElasticCoordinator::borrow_ec_slots_bipolar(
        uint32_t                      count,
        int32_t                       ec_group_id,
        bool                          is_initial_lease,
        std::vector<GlmChunkHandle> * out) {
    if (!out) { return GlmStatus::ErrInvalidArgument; }
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_.load(std::memory_order_acquire) || !bipolar_active_.load(std::memory_order_acquire)) {
        return GlmStatus::ErrInvalidTransition;
    }
    if (cancelled_.load(std::memory_order_acquire)) { return GlmStatus::ErrCancelled; }
    if (count == 0) { out->clear(); return GlmStatus::Ok; }
    if (active_tx_epoch_ != 0) { return GlmStatus::ErrSpecTxActive; }

    // Count contiguous high-end leased/reclaiming EC slots from max_ec_slots-1 downward.
    uint32_t live_ec = 0;
    for (size_t i = bipolar_ec_slots_.size(); i > 0; --i) {
        if (bipolar_ec_slots_[i - 1].state != GlmChunkState::Free) {
            live_ec = static_cast<uint32_t>(bipolar_ec_slots_.size() - (i - 1));
        }
    }
    if (count > bcfg_.max_ec_slots - live_ec) {
        return GlmStatus::ErrOutOfChunks;
    }
    const uint32_t new_ec_total = live_ec + count;
    const uint64_t new_ec_frontier =
        bcfg_.ec_base_offset_bytes + static_cast<uint64_t>(bcfg_.max_ec_slots - new_ec_total) * bcfg_.ec_slot_bytes;
    const uint64_t reserve_floor = static_cast<uint64_t>(bcfg_.kv_reserved_min_blocks) * bcfg_.kv_block_bytes;
    const uint64_t min_floor = std::max(kv_frontier_bytes_, reserve_floor);
    if (new_ec_frontier < min_floor) {
        return GlmStatus::ErrBelowKvReserve;
    }

    out->clear();
    out->reserve(count);
    for (uint32_t k = 0; k < count; ++k) {
        const int32_t call_idx = borrow_calls_++;
        if (fault_.fail_borrow_on_call >= 0 && call_idx == fault_.fail_borrow_on_call) {
            for (const auto & bh : *out) {
                if (GlmChunkMeta * bc = get_live_locked(bh)) { recycle_chunk_locked(*bc); }
            }
            out->clear();
            recompute_bipolar_frontiers_locked();
            alloc_failures_++;
            return GlmStatus::ErrAllocFailed;
        }
        const uint32_t p = bcfg_.max_ec_slots - 1u - (live_ec + k);
        GlmChunkMeta & c = bipolar_ec_slots_[p];
        if (c.state != GlmChunkState::Free) {
            for (const auto & bh : *out) {
                if (GlmChunkMeta * bc = get_live_locked(bh)) { recycle_chunk_locked(*bc); }
            }
            out->clear();
            recompute_bipolar_frontiers_locked();
            return GlmStatus::ErrInvalidTransition;
        }
        c.state       = GlmChunkState::EcBorrowedReady;
        c.ref_count   = 1;
        c.exec_pins   = 0;
        c.mig_pending = false;
        c.owner_id    = ec_group_id;
        c.tx_epoch    = 0;
        reset_chunk_fence_locked(c);
        out->push_back({p | kBipolarEcFlag, c.generation});
    }
    const uint64_t prev_ec_lw = ec_frontier_bytes_;
    recompute_bipolar_frontiers_locked();
    if (!is_initial_lease && prev_ec_lw > ec_frontier_bytes_) {
        transferred_kv_to_ec_bytes_ += (prev_ec_lw - ec_frontier_bytes_);
    }
    update_graph_bucket_epoch_locked();
    return GlmStatus::Ok;
}

void GlmElasticCoordinator::populate_bipolar_stats_locked(GlmElasticStats & st) const {
    st.physical_sharing_active              = true;
    st.total_chunks                         = bcfg_.max_kv_blocks;
    st.kv_reserved_min                      = bcfg_.kv_reserved_min_blocks;
    st.slab_total_bytes                     = bcfg_.shared_region_bytes + bcfg_.tail_pad_bytes + bcfg_.scale_tail_bytes;
    st.aligned_chunk_bytes                  = bcfg_.kv_block_bytes;
    st.kv_leased_bytes                      = kv_leased_bytes_;
    st.ec_leased_bytes                      = ec_leased_bytes_;
    st.kv_frontier_bytes                    = kv_frontier_bytes_;
    st.ec_frontier_bytes                    = ec_frontier_bytes_;
    st.kv_reserved_min_bytes                = static_cast<uint64_t>(bcfg_.kv_reserved_min_blocks) * bcfg_.kv_block_bytes;
    st.internal_transferred_ec_to_kv_bytes  = transferred_ec_to_kv_bytes_;
    st.internal_transferred_kv_to_ec_bytes  = transferred_kv_to_ec_bytes_;
    st.driver_vram_returned_bytes           = 0;
    st.external_driver_vram_pressure_events = external_vram_pressure_events_;
    st.tail_pad_bytes                       = bcfg_.tail_pad_bytes;
    st.scale_tail_bytes                     = bcfg_.scale_tail_bytes;

    uint64_t unpinned_ec_bytes = 0;
    for (const auto & c : bipolar_kv_slots_) {
        switch (c.state) {
            case GlmChunkState::Free:                st.free_chunks += 1; break;
            case GlmChunkState::KvLivePrivate:       st.kv_private_chunks += 1; break;
            case GlmChunkState::KvSharedImmutable:   st.kv_shared_chunks += 1; break;
            case GlmChunkState::SpecTxShadow:        st.spec_shadow_chunks += 1; break;
            case GlmChunkState::ReclaimingFenceWait: st.reclaiming_chunks += 1; break;
            default: break;
        }
    }
    for (const auto & c : bipolar_ec_slots_) {
        switch (c.state) {
            case GlmChunkState::EcBorrowedReady:
                st.ec_borrowed_chunks += 1;
                if (c.exec_pins == 0) { unpinned_ec_bytes += bcfg_.ec_slot_bytes; }
                break;
            case GlmChunkState::EcInUse:
                st.ec_in_use_chunks += 1;
                break;
            case GlmChunkState::ReclaimingFenceWait:
                st.reclaiming_chunks += 1;
                break;
            default: break;
        }
    }
    const uint64_t shared_gap = (ec_frontier_bytes_ > kv_frontier_bytes_)
        ? (ec_frontier_bytes_ - kv_frontier_bytes_) : 0u;
    st.internal_reclaimable_bytes = shared_gap + unpinned_ec_bytes;
}

bool GlmElasticCoordinator::is_chunk_fence_busy(const GlmChunkHandle & h) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_live_handle_locked(h)) { return false; }
    const GlmChunkMeta * c = nullptr;
    if (bipolar_active_.load(std::memory_order_acquire)) {
        c = ((h.id & kBipolarEcFlag) != 0u)
            ? &bipolar_ec_slots_[h.id & ~kBipolarEcFlag]
            : &bipolar_kv_slots_[h.id];
    } else {
        c = &chunks_[h.id];
    }
    return c->event_pending || c->pending_fence_seq > c->completed_fence_seq ||
           c->fence_active || fault_.force_fence_pending;
}

bool GlmElasticCoordinator::check_bipolar_invariants_locked(std::string * err_out) const {
    if (kv_frontier_bytes_ > ec_frontier_bytes_) {
        if (err_out) { *err_out = "bipolar slab overlap: kv_frontier_bytes > ec_frontier_bytes"; }
        return false;
    }
    if (ec_frontier_bytes_ > bcfg_.shared_region_bytes) {
        if (err_out) { *err_out = "bipolar slab ec_frontier_bytes exceeds shared_region_bytes"; }
        return false;
    }
    for (size_t i = 0; i < bipolar_kv_slots_.size(); ++i) {
        const auto & c = bipolar_kv_slots_[i];
        if (c.generation == 0) {
            if (err_out) { *err_out = "KV slot generation == 0"; }
            return false;
        }
        if (c.state == GlmChunkState::Free && (c.ref_count != 0 || c.exec_pins != 0 || c.mig_pending || c.fence_active || c.event_pending)) {
            if (err_out) { *err_out = "Free KV slot retains ref/pin/mig/fence"; }
            return false;
        }
        if (c.state != GlmChunkState::Free && (static_cast<uint64_t>(i) + 1u) * bcfg_.kv_block_bytes > ec_frontier_bytes_) {
            if (err_out) { *err_out = "live KV slot crosses into EC frontier"; }
            return false;
        }
    }
    for (size_t p = 0; p < bipolar_ec_slots_.size(); ++p) {
        const auto & c = bipolar_ec_slots_[p];
        if (c.generation == 0) {
            if (err_out) { *err_out = "EC slot generation == 0"; }
            return false;
        }
        if (c.state == GlmChunkState::Free && (c.ref_count != 0 || c.exec_pins != 0 || c.mig_pending || c.fence_active || c.event_pending)) {
            if (err_out) { *err_out = "Free EC slot retains ref/pin/mig/fence"; }
            return false;
        }
        if (c.state == GlmChunkState::EcInUse && c.exec_pins == 0) {
            if (err_out) { *err_out = "EcInUse slot has exec_pins == 0"; }
            return false;
        }
    }
    return true;
}

} // namespace zwaan::native
