// Zwaan Native Buffer Pool & Resource Ownership Layer implementation (G2.4).
// Links ONLY against libggml-base (ZERO libllama dependency).

#include "zwaan_buffer_pool.h"

#include <algorithm>
#include <limits>

namespace zwaan::native {

const char * buffer_class_name(BufferClass cls) {
    switch (cls) {
        case BufferClass::FileMappedImmutable: return "file_mapped_immutable";
        case BufferClass::ModelWeightGpu:      return "model_weight_gpu";
        case BufferClass::ModelWeightHost:     return "model_weight_host";
        case BufferClass::ContextMutableGpu:   return "context_mutable_gpu";
        case BufferClass::ContextMutableHost:  return "context_mutable_host";
        case BufferClass::PinnedHostStaging:   return "pinned_host_staging";
        case BufferClass::TempExecGpu:         return "temp_exec_gpu";
        case BufferClass::TempExecHost:        return "temp_exec_host";
        default:                               return "unknown";
    }
}

bool buffer_class_is_immutable(BufferClass cls) {
    return cls == BufferClass::FileMappedImmutable
        || cls == BufferClass::ModelWeightGpu
        || cls == BufferClass::ModelWeightHost;
}

bool buffer_class_is_reusable(BufferClass cls) {
    return cls == BufferClass::PinnedHostStaging
        || cls == BufferClass::TempExecGpu
        || cls == BufferClass::TempExecHost;
}

/* ==================== ModelWeightStore (Immutable Shared Model Ownership) ==================== */

ModelWeightStore::~ModelWeightStore() {
    release_all();
}

BufferHandle ModelWeightStore::register_file_mapped_view(
        const void *          base,
        size_t                length,
        const std::string &   label,
        ggml_backend_buffer_t ggml_wrapper) {
    if (!base || length == 0) {
        if (ggml_wrapper) { ggml_backend_buffer_free(ggml_wrapper); }
        return {};
    }
    if (ggml_wrapper) {
        ggml_backend_buffer_set_usage(ggml_wrapper, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    std::lock_guard<std::mutex> lk(mu_);
    Entry e{};
    e.id     = next_id_++;
    e.cls    = BufferClass::FileMappedImmutable;
    e.buffer = ggml_wrapper;
    e.base   = const_cast<void *>(base);
    e.size   = length;
    e.label  = label;
    file_mapped_bytes_ += length;
    entries_.push_back(std::move(e));

    BufferHandle h{};
    h.id           = entries_.back().id;
    h.cls          = BufferClass::FileMappedImmutable;
    h.buffer       = ggml_wrapper;
    h.base         = const_cast<void *>(base);
    h.requested    = length;
    h.capacity     = length;
    h.is_host      = true;
    h.is_immutable = true;
    return h;
}

BufferHandle ModelWeightStore::register_host_weight_wrapper(
        void *                base,
        size_t                length,
        const std::string &   label,
        ggml_backend_buffer_t ggml_wrapper) {
    if (!base || length == 0 || !ggml_wrapper) {
        if (ggml_wrapper) { ggml_backend_buffer_free(ggml_wrapper); }
        return {};
    }
    ggml_backend_buffer_set_usage(ggml_wrapper, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::lock_guard<std::mutex> lk(mu_);
    Entry e{};
    e.id     = next_id_++;
    e.cls    = BufferClass::ModelWeightHost;
    e.buffer = ggml_wrapper;
    e.base   = base;
    e.size   = length;
    e.label  = label;
    host_bytes_ += length;
    entries_.push_back(std::move(e));

    BufferHandle h{};
    h.id           = entries_.back().id;
    h.cls          = BufferClass::ModelWeightHost;
    h.buffer       = ggml_wrapper;
    h.base         = base;
    h.requested    = length;
    h.capacity     = length;
    h.is_host      = true;
    h.is_immutable = true;
    return h;
}

BufferHandle ModelWeightStore::allocate_weight_buffer(
        BufferClass                cls,
        ggml_backend_buffer_type_t buft,
        size_t                     size_bytes,
        std::string *              err_out) {
    if (cls != BufferClass::ModelWeightGpu && cls != BufferClass::ModelWeightHost) {
        if (err_out) { *err_out = "ModelWeightStore accepts only ModelWeightGpu or ModelWeightHost"; }
        return {};
    }
    if (!buft || size_bytes == 0) {
        if (err_out) { *err_out = "invalid buffer type or zero size"; }
        return {};
    }
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t allocated = gpu_bytes_ + host_bytes_;
    if (budget_cap_bytes_ > 0 && (size_bytes > budget_cap_bytes_ || allocated > budget_cap_bytes_ - size_bytes)) {
        if (err_out) {
            *err_out = "ModelWeightStore budget cap exceeded (" + std::to_string(allocated) +
                       " + " + std::to_string(size_bytes) + " > " + std::to_string(budget_cap_bytes_) + ")";
        }
        return {};
    }

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size_bytes);
    if (!buf) {
        if (err_out) { *err_out = "ggml_backend_buft_alloc_buffer failed for " + std::to_string(size_bytes) + " bytes"; }
        return {};
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    void * base = ggml_backend_buffer_get_base(buf);
    const size_t cap = ggml_backend_buffer_get_size(buf);
    const bool is_host = ggml_backend_buffer_is_host(buf);

    Entry e{};
    e.id     = next_id_++;
    e.cls    = cls;
    e.buffer = buf;
    e.base   = base;
    e.size   = cap;
    if (cls == BufferClass::ModelWeightGpu) {
        gpu_bytes_ += cap;
    } else {
        host_bytes_ += cap;
    }
    entries_.push_back(std::move(e));

    BufferHandle h{};
    h.id           = entries_.back().id;
    h.cls          = cls;
    h.buffer       = buf;
    h.base         = base;
    h.requested    = size_bytes;
    h.capacity     = cap;
    h.is_host      = is_host;
    h.is_immutable = true;
    return h;
}

void ModelWeightStore::release(const BufferHandle & handle) {
    if (!handle.valid()) { return; }
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->id != handle.id) { continue; }
        if (it->cls == BufferClass::ModelWeightGpu && gpu_bytes_ >= it->size) {
            gpu_bytes_ -= it->size;
        } else if (it->cls == BufferClass::ModelWeightHost && host_bytes_ >= it->size) {
            host_bytes_ -= it->size;
        } else if (it->cls == BufferClass::FileMappedImmutable && file_mapped_bytes_ >= it->size) {
            file_mapped_bytes_ -= it->size;
        }
        if (it->buffer) {
            ggml_backend_buffer_free(it->buffer);
            it->buffer = nullptr;
        }
        it->base = nullptr;
        entries_.erase(it);
        return;
    }
}

void ModelWeightStore::release_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & e : entries_) {
        if (e.buffer) {
            ggml_backend_buffer_free(e.buffer);
            e.buffer = nullptr;
        }
        e.base = nullptr;
    }
    entries_.clear();
    gpu_bytes_         = 0;
    host_bytes_        = 0;
    file_mapped_bytes_ = 0;
}

/* ==================== ZwaanBufferPool (Context-Scoped Mutable / Reusable Pool) ==================== */

ZwaanBufferPool::ZwaanBufferPool(uint64_t max_budget_bytes)
    : max_budget_bytes_(max_budget_bytes) {}

ZwaanBufferPool::~ZwaanBufferPool() {
    destroy_all();
}

void ZwaanBufferPool::set_max_budget_bytes(uint64_t max_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    max_budget_bytes_ = max_bytes;
}

uint64_t ZwaanBufferPool::total_backing_bytes_locked() const {
    return stats_.active_capacity_bytes + stats_.pooled_reserved_bytes;
}

void ZwaanBufferPool::destroy_slot_resources(Slot & s) {
    if (s.ready_event) {
        if (s.event_pending) {
            ggml_backend_event_synchronize(s.ready_event);
            s.event_pending = false;
            stats_.events_synced_host += 1;
        }
        ggml_backend_event_free(s.ready_event);
        s.ready_event = nullptr;
    }
    if (s.buffer) {
        ggml_backend_buffer_free(s.buffer);
        s.buffer = nullptr;
    }
    s.capacity  = 0;
    s.requested = 0;
    s.in_use    = false;
}

BufferHandle ZwaanBufferPool::acquire(
        BufferClass                cls,
        ggml_backend_buffer_type_t buft,
        size_t                     size_bytes,
        ggml_backend_t             consumer_stream,
        bool                       host_access,
        std::string *              err_out) {
    if (buffer_class_is_immutable(cls)) {
        if (err_out) { *err_out = "immutable model weights belong in ModelWeightStore, not ZwaanBufferPool"; }
        return {};
    }
    if (!buft || size_bytes == 0) {
        if (err_out) { *err_out = "invalid buffer type or zero size"; }
        return {};
    }

    std::lock_guard<std::mutex> lk(mu_);
    stats_.total_alloc_requests += 1;

    // Step 1: Best-fit reuse search for reusable classes (bounded slack <= max(2x, +64 KiB) to control fragmentation).
    if (buffer_class_is_reusable(cls)) {
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        constexpr size_t kSlack = size_t(64) << 10;
        const size_t twice = (size_bytes > kMaxSz / 2u) ? kMaxSz : (size_bytes * 2u);
        const size_t plus64 = (size_bytes > kMaxSz - kSlack) ? kMaxSz : (size_bytes + kSlack);
        const size_t max_acceptable = std::max(twice, plus64);
        size_t best_idx = std::numeric_limits<size_t>::max();
        size_t best_cap = std::numeric_limits<size_t>::max();

        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot & s = slots_[i];
            if (!s.in_use && s.buffer && s.cls == cls && s.buft == buft &&
                s.capacity >= size_bytes && s.capacity <= max_acceptable && s.capacity < best_cap) {
                best_idx = i;
                best_cap = s.capacity;
            }
        }

        if (best_idx != std::numeric_limits<size_t>::max()) {
            Slot & s = slots_[best_idx];
            // Safe GPU/DMA reuse gate: ensure prior producer stream finished without any global device sync.
            if (s.event_pending && s.ready_event) {
                if (consumer_stream && !host_access) {
                    ggml_backend_event_wait(consumer_stream, s.ready_event);
                    stats_.events_waited_stream += 1;
                } else {
                    ggml_backend_event_synchronize(s.ready_event);
                    stats_.events_synced_host += 1;
                }
                s.event_pending = false;
            }

            s.in_use    = true;
            s.requested = size_bytes;
            s.id        = next_id_++;

            stats_.pool_hits += 1;
            stats_.pooled_free_slots -= 1;
            stats_.pooled_reserved_bytes -= s.capacity;
            stats_.live_handles += 1;
            stats_.active_requested_bytes += size_bytes;
            stats_.active_capacity_bytes += s.capacity;
            stats_.active_bytes_by_class[static_cast<size_t>(cls)] += s.capacity;
            stats_.peak_active_bytes = std::max(stats_.peak_active_bytes, stats_.active_capacity_bytes);

            BufferHandle h{};
            h.id           = s.id;
            h.cls          = s.cls;
            h.buffer       = s.buffer;
            h.base         = ggml_backend_buffer_get_base(s.buffer);
            h.requested    = size_bytes;
            h.capacity     = s.capacity;
            h.is_host      = s.is_host;
            h.is_immutable = false;
            return h;
        }
    }

    // Step 2: Check budget cap; if idle cached slots would push us over cap, trim idle slots first!
    if (max_budget_bytes_ > 0) {
        const uint64_t cur_before = total_backing_bytes_locked();
        if ((size_bytes > max_budget_bytes_ || cur_before > max_budget_bytes_ - size_bytes) &&
            stats_.pooled_free_slots > 0) {
            for (auto it = slots_.begin(); it != slots_.end();) {
                if (!it->in_use) {
                    stats_.pooled_free_slots -= 1;
                    stats_.pooled_reserved_bytes -= it->capacity;
                    destroy_slot_resources(*it);
                    it = slots_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        const uint64_t cur = total_backing_bytes_locked();
        if (size_bytes > max_budget_bytes_ || cur > max_budget_bytes_ - size_bytes) {
            if (err_out) {
                *err_out = "ZwaanBufferPool budget cap exceeded (" + std::to_string(cur) +
                           " + " + std::to_string(size_bytes) + " > " + std::to_string(max_budget_bytes_) + ")";
            }
            return {};
        }
    }

    // Step 3: Allocate fresh backing buffer from GGML backend buffer type.
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 64u);
    if (size_bytes > std::numeric_limits<size_t>::max() - (align - 1u)) {
        if (err_out) { *err_out = "ZwaanBufferPool allocation size overflow"; }
        return {};
    }
    const size_t alloc_size = (size_bytes + align - 1u) & ~(align - 1u);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, alloc_size);
    if (!buf) {
        if (err_out) {
            *err_out = "ggml_backend_buft_alloc_buffer failed for " + std::to_string(alloc_size) +
                       " bytes (" + buffer_class_name(cls) + ")";
        }
        return {};
    }
    const size_t actual_cap = ggml_backend_buffer_get_size(buf);
    if (max_budget_bytes_ > 0) {
        const uint64_t cur_after = total_backing_bytes_locked();
        if (actual_cap > max_budget_bytes_ || cur_after > max_budget_bytes_ - actual_cap) {
            ggml_backend_buffer_free(buf);
            if (err_out) {
                *err_out = "ZwaanBufferPool post-alloc capacity exceeds budget cap (" +
                           std::to_string(cur_after) + " + " + std::to_string(actual_cap) +
                           " > " + std::to_string(max_budget_bytes_) + ")";
            }
            return {};
        }
    }
    if (cls == BufferClass::TempExecGpu || cls == BufferClass::TempExecHost) {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    } else {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_ANY);
    }

    Slot s{};
    s.id        = next_id_++;
    s.cls       = cls;
    s.buft      = buft;
    s.dev       = ggml_backend_buft_get_device(buft);
    s.buffer    = buf;
    s.capacity  = ggml_backend_buffer_get_size(buf);
    s.requested = size_bytes;
    s.in_use    = true;
    s.is_host   = ggml_backend_buffer_is_host(buf);

    stats_.backing_allocations += 1;
    stats_.live_handles += 1;
    stats_.active_requested_bytes += size_bytes;
    stats_.active_capacity_bytes += s.capacity;
    stats_.active_bytes_by_class[static_cast<size_t>(cls)] += s.capacity;
    stats_.peak_active_bytes   = std::max(stats_.peak_active_bytes, stats_.active_capacity_bytes);
    stats_.peak_reserved_bytes = std::max(stats_.peak_reserved_bytes, total_backing_bytes_locked());

    BufferHandle h{};
    h.id           = s.id;
    h.cls          = s.cls;
    h.buffer       = s.buffer;
    h.base         = ggml_backend_buffer_get_base(s.buffer);
    h.requested    = size_bytes;
    h.capacity     = s.capacity;
    h.is_host      = s.is_host;
    h.is_immutable = false;

    slots_.push_back(std::move(s));
    return h;
}

bool ZwaanBufferPool::acquire_batch(
        const std::vector<BatchAllocSpec> & specs,
        std::vector<BufferHandle> &         out_handles,
        std::string *                       err_out) {
    out_handles.clear();
    out_handles.reserve(specs.size());

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto & sp = specs[i];
        std::string item_err;
        BufferHandle h = acquire(sp.cls, sp.buft, sp.size_bytes, sp.consumer_stream, sp.host_access, &item_err);
        if (!h.valid()) {
            // Deterministic transactional rollback of every previously acquired handle in this batch.
            for (auto it = out_handles.rbegin(); it != out_handles.rend(); ++it) {
                release(*it, nullptr);
            }
            out_handles.clear();
            {
                std::lock_guard<std::mutex> lk(mu_);
                stats_.partial_rollbacks += 1;
            }
            if (err_out) {
                *err_out = "acquire_batch failed at item " + std::to_string(i) +
                           (sp.label.empty() ? "" : " (" + sp.label + ")") + ": " + item_err;
            }
            return false;
        }
        out_handles.push_back(h);
    }
    return true;
}

void ZwaanBufferPool::release(const BufferHandle & handle, ggml_backend_t producer_stream) {
    if (!handle.valid()) { return; }
    std::lock_guard<std::mutex> lk(mu_);

    for (auto it = slots_.begin(); it != slots_.end(); ++it) {
        if (it->id != handle.id || !it->in_use) { continue; }

        stats_.live_handles -= 1;
        stats_.active_requested_bytes -= it->requested;
        stats_.active_capacity_bytes  -= it->capacity;
        stats_.active_bytes_by_class[static_cast<size_t>(it->cls)] -= it->capacity;
        it->in_use    = false;
        it->requested = 0;

        if (buffer_class_is_reusable(it->cls)) {
            // Record stream-local completion fence if producer_stream is provided (no host stall).
            if (producer_stream) {
                ggml_backend_dev_t ev_dev = ggml_backend_get_device(producer_stream);
                if (!it->ready_event && ev_dev) {
                    ggml_backend_dev_props props{};
                    ggml_backend_dev_get_props(ev_dev, &props);
                    if (props.caps.events) {
                        it->ready_event = ggml_backend_event_new(ev_dev);
                    }
                }
                if (it->ready_event) {
                    ggml_backend_event_record(it->ready_event, producer_stream);
                    it->event_pending = true;
                    stats_.events_recorded += 1;
                } else {
                    // Backend has no event primitive: sync only that specific stream.
                    ggml_backend_synchronize(producer_stream);
                    stats_.events_synced_host += 1;
                }
            }
            stats_.pooled_free_slots += 1;
            stats_.pooled_reserved_bytes += it->capacity;
            stats_.peak_reserved_bytes = std::max(stats_.peak_reserved_bytes, total_backing_bytes_locked());
        } else {
            // Context-mutable buffers are freed immediately upon release after ensuring stream completion.
            if (producer_stream) {
                ggml_backend_synchronize(producer_stream);
                stats_.events_synced_host += 1;
            }
            destroy_slot_resources(*it);
            slots_.erase(it);
        }
        return;
    }
}

void ZwaanBufferPool::trim_idle() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = slots_.begin(); it != slots_.end();) {
        if (!it->in_use) {
            stats_.pooled_free_slots -= 1;
            stats_.pooled_reserved_bytes -= it->capacity;
            destroy_slot_resources(*it);
            it = slots_.erase(it);
        } else {
            ++it;
        }
    }
}

void ZwaanBufferPool::destroy_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & s : slots_) {
        destroy_slot_resources(s);
    }
    slots_.clear();
    stats_.live_handles           = 0;
    stats_.pooled_free_slots      = 0;
    stats_.active_requested_bytes = 0;
    stats_.active_capacity_bytes  = 0;
    stats_.pooled_reserved_bytes  = 0;
    stats_.active_bytes_by_class.fill(0);
}

BufferPoolStats ZwaanBufferPool::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

} // namespace zwaan::native
