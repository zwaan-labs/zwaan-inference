// Zwaan Native Multi-GPU Transactional Allocator & Backend Bundle implementation (Z9.3).

#include "zwaan_mgpu_exec.h"

#include <algorithm>
#include <utility>

namespace zwaan::native {

namespace {

bool ggml_alloc_buffer_fn(
        void *                     ctx,
        uint32_t                   /*device_id*/,
        ggml_backend_buffer_type_t buft,
        uint64_t                   size_bytes,
        BufferClass                cls,
        ggml_backend_buffer_t *    out_buf,
        void **                    out_mock_token,
        uint64_t *                 out_actual_bytes) {
    (void) ctx;
    if (!buft || size_bytes == 0 || !out_buf || !out_mock_token || !out_actual_bytes) {
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, static_cast<size_t>(size_bytes));
    if (!buf) { return false; }
    if (buffer_class_is_immutable(cls)) {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    } else if (cls == BufferClass::TempExecGpu || cls == BufferClass::TempExecHost) {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    } else {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_ANY);
    }
    *out_buf          = buf;
    *out_mock_token   = nullptr;
    *out_actual_bytes = static_cast<uint64_t>(ggml_backend_buffer_get_size(buf));
    return true;
}

void ggml_free_buffer_fn(
        void *                ctx,
        uint32_t              /*device_id*/,
        ggml_backend_buffer_t buf,
        void *                /*mock_token*/,
        uint64_t              /*size_bytes*/) {
    (void) ctx;
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}

ggml_backend_t ggml_init_backend_fn(
        void * ctx, ggml_backend_dev_t dev, uint32_t /*device_id*/, bool is_cpu) {
    (void) ctx;
    if (dev) {
        return ggml_backend_dev_init(dev, nullptr);
    }
    if (is_cpu) {
        return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    return nullptr;
}

void ggml_free_backend_fn(
        void * ctx, ggml_backend_t backend, uint32_t /*device_id*/, bool /*is_cpu*/) {
    (void) ctx;
    if (backend) {
        ggml_backend_free(backend);
    }
}

ggml_backend_sched_t ggml_sched_new_fn(
        void * ctx, ggml_backend_t * backends, int n_backends, size_t graph_size) {
    (void) ctx;
    if (!backends || n_backends <= 0) { return nullptr; }
    return ggml_backend_sched_new(backends, nullptr, n_backends, graph_size, /*parallel=*/false, /*op_offload=*/true);
}

void ggml_sched_free_fn(void * ctx, ggml_backend_sched_t sched) {
    (void) ctx;
    if (sched) {
        ggml_backend_sched_free(sched);
    }
}

} // namespace

MgpuAllocOps make_ggml_mgpu_alloc_ops() {
    MgpuAllocOps ops{};
    ops.alloc_buffer = ggml_alloc_buffer_fn;
    ops.free_buffer  = ggml_free_buffer_fn;
    return ops;
}

MgpuBundleOps make_ggml_mgpu_bundle_ops() {
    MgpuBundleOps ops{};
    ops.init_backend = ggml_init_backend_fn;
    ops.free_backend = ggml_free_backend_fn;
    ops.sched_new    = ggml_sched_new_fn;
    ops.sched_free   = ggml_sched_free_fn;
    return ops;
}

/* ==================== MgpuMultiDeviceAllocator ==================== */

MgpuMultiDeviceAllocator::MgpuMultiDeviceAllocator(
        const std::vector<MgpuDeviceInfo> & devices,
        MgpuAllocOps                        ops)
    : ops_(ops) {
    for (const auto & d : devices) {
        MgpuDeviceMemAccounting acct{};
        acct.device_id     = d.device_id;
        acct.total_bytes   = d.total_mem;
        acct.reserve_bytes = d.local_reserve_bytes;
        acct.usable_bytes  = d.usable_bytes();
        accounts_[d.device_id] = acct;
    }
}

MgpuMultiDeviceAllocator::~MgpuMultiDeviceAllocator() {
    release_all();
}

void MgpuMultiDeviceAllocator::free_entry_locked(const LiveEntry & entry) {
    if (ops_.free_buffer && (entry.buffer || entry.mock_token)) {
        ops_.free_buffer(ops_.ctx, entry.device_id, entry.buffer, entry.mock_token, entry.size_bytes);
    }
    auto it = accounts_.find(entry.device_id);
    if (it != accounts_.end()) {
        if (it->second.live_bytes >= entry.size_bytes) {
            it->second.live_bytes -= entry.size_bytes;
        } else {
            it->second.live_bytes = 0;
        }
        if (it->second.live_allocations > 0) {
            it->second.live_allocations -= 1;
        }
    }
}

MgpuError MgpuMultiDeviceAllocator::allocate_locked(
        const MgpuAllocSpec & spec, MgpuDeviceAllocation * out_alloc) {
    if (!out_alloc) {
        return MgpuError::make(MgpuStatus::InvalidArgument, static_cast<int32_t>(spec.device_id), -1, "null out_alloc");
    }
    *out_alloc = {};

    const int32_t dev_id = static_cast<int32_t>(spec.device_id);
    if (spec.size_bytes == 0) {
        return MgpuError::make(MgpuStatus::InvalidArgument, dev_id, -1, "allocation size must be > 0");
    }
    if (!ops_.alloc_buffer || !ops_.free_buffer) {
        return MgpuError::make(MgpuStatus::ContextInvalid, dev_id, -1, "allocator ops not configured");
    }

    auto ait = accounts_.find(spec.device_id);
    if (ait == accounts_.end()) {
        return MgpuError::make(MgpuStatus::DeviceUnavailable, dev_id, -1, "unknown device_id");
    }
    MgpuDeviceMemAccounting & acct = ait->second;

    // Strict per-device budget gate (never pools VRAM across devices).
    if (spec.size_bytes > acct.usable_bytes || acct.live_bytes > acct.usable_bytes - spec.size_bytes) {
        return MgpuError::make(
            MgpuStatus::OutOfMemory,
            dev_id,
            -1,
            "device " + std::to_string(spec.device_id) + " OOM: live=" + std::to_string(acct.live_bytes) +
                " + req=" + std::to_string(spec.size_bytes) + " > usable=" + std::to_string(acct.usable_bytes));
    }

    ggml_backend_buffer_t buf          = nullptr;
    void *                mock_token   = nullptr;
    uint64_t              actual_bytes = 0;
    if (!ops_.alloc_buffer(ops_.ctx, spec.device_id, spec.buft, spec.size_bytes, spec.cls,
                           &buf, &mock_token, &actual_bytes) ||
        (!buf && !mock_token)) {
        return MgpuError::make(
            MgpuStatus::OutOfMemory,
            dev_id,
            -1,
            "device " + std::to_string(spec.device_id) + " backend allocation failed for " +
                std::to_string(spec.size_bytes) + " bytes");
    }
    if (actual_bytes == 0) {
        actual_bytes = spec.size_bytes;
    }

    // Re-check aligned backing size against strict per-device usable budget.
    if (actual_bytes > acct.usable_bytes || acct.live_bytes > acct.usable_bytes - actual_bytes) {
        ops_.free_buffer(ops_.ctx, spec.device_id, buf, mock_token, actual_bytes);
        return MgpuError::make(
            MgpuStatus::OutOfMemory,
            dev_id,
            -1,
            "device " + std::to_string(spec.device_id) + " aligned backing exceeds usable budget");
    }

    const uint64_t id  = next_id_++;
    const uint32_t gen = next_gen_++;
    if (next_gen_ == 0) { next_gen_ = 1; }

    LiveEntry entry{};
    entry.id         = id;
    entry.generation = gen;
    entry.device_id  = spec.device_id;
    entry.cls        = spec.cls;
    entry.buffer     = buf;
    entry.mock_token = mock_token;
    entry.size_bytes = actual_bytes;
    live_.emplace(id, entry);

    acct.live_bytes       += actual_bytes;
    acct.live_allocations += 1;
    acct.peak_bytes        = std::max(acct.peak_bytes, acct.live_bytes);

    out_alloc->id         = id;
    out_alloc->generation = gen;
    out_alloc->device_id  = spec.device_id;
    out_alloc->cls        = spec.cls;
    out_alloc->buffer     = buf;
    out_alloc->mock_token = mock_token;
    out_alloc->size_bytes = actual_bytes;
    return MgpuError::make_ok();
}

MgpuError MgpuMultiDeviceAllocator::allocate(
        const MgpuAllocSpec & spec, MgpuDeviceAllocation * out_alloc) {
    std::lock_guard<std::mutex> lk(mu_);
    return allocate_locked(spec, out_alloc);
}

MgpuError MgpuMultiDeviceAllocator::allocate_batch(
        const std::vector<MgpuAllocSpec> &  specs,
        std::vector<MgpuDeviceAllocation> & out_allocs) {
    out_allocs.clear();
    std::vector<MgpuDeviceAllocation> acquired;
    acquired.reserve(specs.size());

    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < specs.size(); ++i) {
        MgpuDeviceAllocation alloc{};
        MgpuError err = allocate_locked(specs[i], &alloc);
        if (!err.ok()) {
            // Roll back every previously succeeded allocation in reverse order.
            for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
                auto lit = live_.find(it->id);
                if (lit != live_.end()) {
                    const LiveEntry entry = lit->second;
                    live_.erase(lit);
                    free_entry_locked(entry);
                }
            }
            total_rollbacks_ += 1;
            auto ait = accounts_.find(specs[i].device_id);
            if (ait != accounts_.end()) {
                ait->second.rollbacks += 1;
            }
            return err;
        }
        acquired.push_back(alloc);
    }

    out_allocs = std::move(acquired);
    return MgpuError::make_ok();
}

MgpuError MgpuMultiDeviceAllocator::release(const MgpuDeviceAllocation & alloc) {
    const int32_t dev_id = static_cast<int32_t>(alloc.device_id);
    if (!alloc.valid()) {
        return MgpuError::make(MgpuStatus::InvalidArgument, dev_id, -1, "invalid allocation handle");
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto lit = live_.find(alloc.id);
    if (lit == live_.end()) {
        if (alloc.id < next_id_) {
            total_double_frees_ += 1;
            auto ait = accounts_.find(alloc.device_id);
            if (ait != accounts_.end()) {
                ait->second.rejected_double_free += 1;
            }
            return MgpuError::make(MgpuStatus::InvalidArgument, dev_id, -1, "double-free rejected");
        }
        total_stale_handles_ += 1;
        auto ait = accounts_.find(alloc.device_id);
        if (ait != accounts_.end()) {
            ait->second.rejected_stale_handle += 1;
        }
        return MgpuError::make(MgpuStatus::InvalidArgument, dev_id, -1, "unknown allocation handle rejected");
    }

    if (lit->second.generation != alloc.generation || lit->second.device_id != alloc.device_id) {
        total_stale_handles_ += 1;
        auto ait = accounts_.find(lit->second.device_id);
        if (ait != accounts_.end()) {
            ait->second.rejected_stale_handle += 1;
        }
        return MgpuError::make(MgpuStatus::InvalidArgument, dev_id, -1, "stale generation or mismatched device handle rejected");
    }

    const LiveEntry entry = lit->second;
    live_.erase(lit);
    free_entry_locked(entry);
    return MgpuError::make_ok();
}

void MgpuMultiDeviceAllocator::release_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & kv : live_) {
        free_entry_locked(kv.second);
    }
    live_.clear();
}

bool MgpuMultiDeviceAllocator::accounting(uint32_t device_id, MgpuDeviceMemAccounting * out) const {
    if (!out) { return false; }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = accounts_.find(device_id);
    if (it == accounts_.end()) { return false; }
    *out = it->second;
    return true;
}

uint64_t MgpuMultiDeviceAllocator::total_rollbacks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_rollbacks_;
}

uint64_t MgpuMultiDeviceAllocator::total_rejected_double_frees() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_double_frees_;
}

uint64_t MgpuMultiDeviceAllocator::total_rejected_stale_handles() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_stale_handles_;
}

uint64_t MgpuMultiDeviceAllocator::live_allocation_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint64_t>(live_.size());
}

/* ==================== MgpuBackendBundle ==================== */

MgpuBackendBundle::~MgpuBackendBundle() {
    teardown();
}

MgpuError MgpuBackendBundle::init(
        const std::vector<MgpuDeviceInfo> & gpu_devices,
        bool                                include_cpu,
        size_t                              graph_size,
        MgpuBundleOps                       ops) {
    teardown();

    if (!ops.init_backend || !ops.free_backend || !ops.sched_new || !ops.sched_free) {
        return MgpuError::make(MgpuStatus::InvalidArgument, -1, -1, "bundle ops incomplete");
    }

    ops_ = ops;
    cancelled_.store(false, std::memory_order_release);
    streams_.reserve(gpu_devices.size() + (include_cpu ? 1u : 0u));
    ordered_backends_.reserve(gpu_devices.size() + (include_cpu ? 1u : 0u));

    // Deterministic order: [gpu_0, ..., gpu_n-1, cpu].
    for (const auto & dev : gpu_devices) {
        ggml_backend_t be = ops_.init_backend(ops_.ctx, dev.dev, dev.device_id, /*is_cpu=*/false);
        if (!be) {
            const uint32_t failed_id = dev.device_id;
            teardown();
            return MgpuError::make(
                MgpuStatus::DeviceUnavailable,
                static_cast<int32_t>(failed_id),
                -1,
                "failed to initialize backend stream for GPU " + std::to_string(failed_id));
        }
        streams_.push_back({dev.device_id, be, false});
        ordered_backends_.push_back(be);
    }
    gpu_count_ = gpu_devices.size();

    if (include_cpu) {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_t cpu_be = ops_.init_backend(ops_.ctx, cpu_dev, UINT32_MAX, /*is_cpu=*/true);
        if (!cpu_be) {
            teardown();
            return MgpuError::make(MgpuStatus::DeviceUnavailable, -1, -1, "failed to initialize CPU backend stream");
        }
        cpu_backend_ = cpu_be;
        streams_.push_back({UINT32_MAX, cpu_be, true});
        ordered_backends_.push_back(cpu_be);
    }

    if (!ordered_backends_.empty()) {
        sched_ = ops_.sched_new(ops_.ctx, ordered_backends_.data(),
                                static_cast<int>(ordered_backends_.size()), graph_size);
        if (!sched_) {
            teardown();
            return MgpuError::make(MgpuStatus::ContextInvalid, -1, -1, "failed to create ggml_backend_sched");
        }
    }

    initialized_ = true;
    return MgpuError::make_ok();
}

ggml_backend_t MgpuBackendBundle::backend_for_device(uint32_t device_id) const {
    for (const auto & s : streams_) {
        if (!s.is_cpu && s.device_id == device_id) {
            return s.backend;
        }
    }
    return nullptr;
}

void MgpuBackendBundle::teardown() {
    if (!initialized_ && streams_.empty() && !sched_) {
        return;
    }

    auto notify = [&](const char * step) {
        if (ops_.on_teardown_step) {
            ops_.on_teardown_step(ops_.ctx, step);
        }
    };

    // Strict safe unload order:
    // 1. cancel -> 2. drain/wait pending events -> 3. free compute buffers ->
    // 4. free weight buffers -> 5. free sched -> 6. free backends.
    cancelled_.store(true, std::memory_order_release);
    notify("cancel");

    if (transfer_engine_) { transfer_engine_->drain(); }
    if (ops_.drain_events) { ops_.drain_events(ops_.ctx); }
    notify("drain_events");

    if (compute_alloc_) { compute_alloc_->release_all(); }
    if (ops_.free_compute_buffers) { ops_.free_compute_buffers(ops_.ctx); }
    notify("free_compute_buffers");

    if (weight_alloc_) { weight_alloc_->release_all(); }
    if (ops_.free_weight_buffers) { ops_.free_weight_buffers(ops_.ctx); }
    notify("free_weight_buffers");

    if (sched_) {
        if (ops_.sched_free) { ops_.sched_free(ops_.ctx, sched_); }
        sched_ = nullptr;
    }
    notify("free_sched");

    for (auto it = streams_.rbegin(); it != streams_.rend(); ++it) {
        if (it->backend && ops_.free_backend) {
            ops_.free_backend(ops_.ctx, it->backend, it->device_id, it->is_cpu);
        }
        it->backend = nullptr;
    }
    streams_.clear();
    ordered_backends_.clear();
    cpu_backend_ = nullptr;
    gpu_count_   = 0;
    initialized_ = false;
    notify("free_backends");
}

} // namespace zwaan::native
