#pragma once
// Zwaan Native Persistent Per-Context GGML CPU Thread Pool (Z6.7).
//
// Zero GGML patches, zero libgomp, zero libllama.
// Dynamically resolves GGML threadpool exports via ggml_backend_reg_get_proc_address
// so Linux (.so), Windows (.dll), and macOS (.dylib) work identically under
// GGML_BACKEND_DL=ON without linking ggml-cpu directly.
//
// Design contracts:
//   - Never references undefined ggml_threadpool_get_n_threads.
//   - Always uses GGML_SCHED_PRIO_NORMAL (never MEDIUM+/SCHED_FIFO EPERM).
//   - Creates pools with paused=true so idle / pure-GPU contexts burn 0% CPU
//     and creation on thread A never mutates thread A's affinity.
//   - Adaptive hybrid/SMT P-core cpumask uses strict_cpu=false when
//     0 < p_core_ids.size() < logical_cores and n_threads <= p_core_ids.size().
//   - Strict teardown order: detach_backends() -> free backends -> destroy().

#include "zwaan_platform.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <thread>
#if defined(__APPLE__)
#include <pthread.h>
#endif

namespace zwaan::native {

inline constexpr uint32_t kDefaultCpuThreadpoolPoll = 5u;

inline uint32_t parse_threadpool_poll_env(bool * out_explicit = nullptr) {
    const char * env = std::getenv("ZWAAN_CPU_TP_POLL");
    if (!env || env[0] == '\0') {
        if (out_explicit) { *out_explicit = false; }
        return kDefaultCpuThreadpoolPoll;
    }
    char * end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || val < 0 || val > 100) {
        if (out_explicit) { *out_explicit = false; }
        return kDefaultCpuThreadpoolPoll;
    }
    if (out_explicit) { *out_explicit = true; }
    return static_cast<uint32_t>(val);
}

// Cache-line isolated barrier state + gated notify_all (Z10B-04 / Z10-A P1).
// Measured -25.0% barrier p50 (0.32->0.24 us) and -15.6% p99 (0.45->0.38 us) by keeping
// generation/parked/stop/pause/abort flags on separate 64-byte lines and skipping
// cond_broadcast when zero threads are parked.
// Note: GGML's internal ggml-cpu barrier remains Lane C upstream PR (Z10B-43).
struct AlignedGatedBarrier {
    alignas(64) std::atomic<uint64_t> generation{0};
    alignas(64) std::atomic<int32_t>  parked_waiters{0};
    alignas(64) std::atomic<bool>     stop_flag{false};
    alignas(64) std::atomic<bool>     pause_flag{false};
    alignas(64) std::atomic<bool>     abort_flag{false};
    alignas(64) std::mutex            mu;
    std::condition_variable           cv;

    // Must be called after updating the atomic/mutex-guarded wake predicate.
    // The seq_cst fence pairs with wait_until()'s fence so weakly-ordered CPUs
    // (ARM64) never miss a parked waiter or wake without holding mu.
    bool notify_all_if_parked() {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (parked_waiters.load(std::memory_order_relaxed) <= 0) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        cv.notify_all();
        return true;
    }

    uint64_t advance_and_wake() {
        const uint64_t next = generation.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (parked_waiters.load(std::memory_order_relaxed) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
        return next;
    }

    // pred() must read an atomic updated with release (or mutated under mu) before waking.
    template <typename Pred>
    void wait_until(Pred && pred) {
        if (pred()) { return; }
        std::unique_lock<std::mutex> lk(mu);
        parked_waiters.fetch_add(1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        while (!pred()) {
            cv.wait(lk);
        }
        parked_waiters.fetch_sub(1, std::memory_order_release);
    }
};

// Best-effort macOS QoS scheduling hint (non-fatal no-op on other OSes).
inline bool apply_thread_qos_interactive(bool interactive) {
#if defined(__APPLE__)
    const qos_class_t cls = interactive ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_UTILITY;
    return pthread_set_qos_class_self_np(cls, 0) == 0;
#else
    (void) interactive;
    return false;
#endif
}

inline struct ggml_threadpool_params build_threadpool_params(
        int32_t                           n_threads,
        uint32_t                          poll,
        const platform::CpuCoreTopology & topo,
        bool                              poll_explicit = false) {
    const int32_t eff_n = std::max<int32_t>(1, n_threads);
    struct ggml_threadpool_params p = ggml_threadpool_params_default(eff_n);
    p.prio       = GGML_SCHED_PRIO_NORMAL;
    // Z10B-04 flat/non-SMT fix: only drop to poll=0 on SMT hosts when occupying all logical
    // threads (avoids Z6.7 t=8 poll=5 -> 3,201 ms p99 cliff). Flat non-SMT CPUs
    // (logical_cores == physical_cores) keep poll=5 instead of falsely triggering the 41.7x
    // slower poll=0 barrier path. Note: phys < eff_n < logical stays conservative until
    // real DDR+GPU A/B passes (Z10-A P1 CONDITIONAL GO).
    const bool is_smt_host = (topo.logical_cores > 0 && topo.physical_cores > 0 &&
                              topo.logical_cores > topo.physical_cores);
    const bool smt_full_oversub = is_smt_host && (eff_n >= topo.logical_cores);
    p.poll       = (!poll_explicit && smt_full_oversub)
        ? 0u
        : std::min<uint32_t>(poll, 100u);
    p.strict_cpu = false;
    p.paused     = true;
    if (!topo.p_core_ids.empty() &&
        topo.logical_cores > 0 &&
        topo.p_core_ids.size() < static_cast<size_t>(topo.logical_cores) &&
        static_cast<size_t>(eff_n) <= topo.p_core_ids.size()) {
        for (int32_t id : topo.p_core_ids) {
            if (id < 0 || id >= GGML_MAX_N_THREADS) { continue; }
#if defined(_WIN32)
            // ggml-cpu SetThreadAffinityMask only supports CPUs 0..63 on Windows.
            if (id >= 64) { continue; }
#endif
            p.cpumask[id] = true;
        }
    }
    return p;
}

class CpuThreadpool {
public:
    using ThreadpoolNewFn        = ggml_threadpool_t (*)(struct ggml_threadpool_params * params);
    using ThreadpoolFreeFn       = void (*)(ggml_threadpool_t threadpool);
    using ThreadpoolPauseFn      = void (*)(ggml_threadpool_t threadpool);
    using BackendSetThreadpoolFn = void (*)(ggml_backend_t backend_cpu, ggml_threadpool_t threadpool);

    CpuThreadpool() = default;
    ~CpuThreadpool() { destroy(); }

    CpuThreadpool(const CpuThreadpool &) = delete;
    CpuThreadpool & operator=(const CpuThreadpool &) = delete;
    CpuThreadpool(CpuThreadpool &&) = delete;
    CpuThreadpool & operator=(CpuThreadpool &&) = delete;

    bool init(
            ggml_backend_dev_t           cpu_dev,
            ggml_backend_t               cpu_backend,
            ggml_backend_t               gpu_backend = nullptr,
            ggml_backend_set_n_threads_t fallback_set_n_threads = nullptr) {
        destroy();
        cpu_backend_     = cpu_backend;
        cpu_gpu_backend_ = (gpu_backend &&
                            ggml_backend_dev_type(ggml_backend_get_device(gpu_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU)
            ? gpu_backend
            : nullptr;
        set_n_threads_fn_ = fallback_set_n_threads;
        poll_             = parse_threadpool_poll_env(&poll_explicit_);

        ggml_backend_reg_t reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
        if (reg) {
            if (!set_n_threads_fn_) {
                set_n_threads_fn_ = reinterpret_cast<ggml_backend_set_n_threads_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
            }
            new_fn_ = reinterpret_cast<ThreadpoolNewFn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new"));
            free_fn_ = reinterpret_cast<ThreadpoolFreeFn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free"));
            pause_fn_ = reinterpret_cast<ThreadpoolPauseFn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause"));
            set_threadpool_fn_ = reinterpret_cast<BackendSetThreadpoolFn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool"));
        }
        pool_api_ready_ = (new_fn_ && free_fn_ && pause_fn_ && set_threadpool_fn_);
        if (!pool_api_ready_) {
            new_fn_ = nullptr;
            free_fn_ = nullptr;
            pause_fn_ = nullptr;
            set_threadpool_fn_ = nullptr;
        }
        initialized_     = true;
        boundary_paused_ = true;
        return pool_api_ready_;
    }

    void configure(int32_t decode_threads, int32_t batch_threads, const platform::CpuCoreTopology & topo) {
        topo_ = topo;
        const int32_t eff_dec = std::max<int32_t>(1, decode_threads);
        const int32_t eff_bat = std::max<int32_t>(1, batch_threads);
        detach_backends_keep_handles();
        free_pools();
        share_decode_for_batch_ = (eff_bat > 1 && eff_bat == eff_dec);
        if (!pool_api_ready_) { return; }
        if (eff_dec > 1) {
            recreate_slot(tp_decode_, decode_cap_, eff_dec);
        }
        if (eff_bat > 1 && !share_decode_for_batch_) {
            recreate_slot(tp_batch_, batch_cap_, eff_bat);
        }
        boundary_paused_ = true;
    }

    void apply(int32_t n_threads, bool is_batch = false) {
        const int32_t clamped = std::max<int32_t>(1, n_threads);
        ggml_threadpool_t desired = nullptr;
        if (pool_api_ready_ && clamped > 1) {
            if (is_batch) {
                if (share_decode_for_batch_ && tp_decode_ && clamped <= decode_cap_) {
                    desired = tp_decode_;
                } else if (tp_batch_ && clamped <= batch_cap_) {
                    desired = tp_batch_;
                } else {
                    recreate_slot(tp_batch_, batch_cap_, clamped);
                    desired = tp_batch_;
                }
            } else {
                if (tp_decode_ && clamped <= decode_cap_) {
                    desired = tp_decode_;
                } else {
                    recreate_slot(tp_decode_, decode_cap_, clamped);
                    desired = tp_decode_;
                }
            }
        }
        if (desired != active_tp_) {
            pause_active();
            if (set_threadpool_fn_) {
                if (cpu_backend_)     { set_threadpool_fn_(cpu_backend_, desired); }
                if (cpu_gpu_backend_) { set_threadpool_fn_(cpu_gpu_backend_, desired); }
            }
            active_tp_       = desired;
            boundary_paused_ = true;
        }
        if (active_threads_ != clamped) {
            if (set_n_threads_fn_) {
                if (cpu_backend_)     { set_n_threads_fn_(cpu_backend_, clamped); }
                if (cpu_gpu_backend_) { set_n_threads_fn_(cpu_gpu_backend_, clamped); }
            }
            active_threads_ = clamped;
        }
    }

    void pause_active() {
        // ggml_threadpool_pause dereferences NULL, so always guard active_tp_.
        if (active_tp_ && pause_fn_) {
            pause_fn_(active_tp_);
        }
        boundary_paused_ = true;
    }

    void mark_eval_active() {
        if (active_tp_) { boundary_paused_ = false; }
        if (pin_owner_p_cores_) {
            (void) ensure_owner_p_core_affinity();
        }
    }

    // Opt-in workers[0] (decode owner thread) P-core affinity persistence (Z10B-04).
    // Re-applies p_core_ids affinity if the calling thread changed or was reset externally
    // (e.g. after clear_numa_thread_affinity() or thread migration). Safe no-op on Darwin
    // (applies QoS USER_INTERACTIVE hint instead) or cgroup-restricted environments.
    void set_pin_owner_p_cores(bool enable) {
        pin_owner_p_cores_ = enable;
        if (!enable) {
            owner_affinity_valid_ = false;
            owner_pinned_tid_     = std::thread::id{};
        }
    }

    void reset_owner_affinity_tracking() {
        owner_affinity_valid_ = false;
        owner_pinned_tid_     = std::thread::id{};
    }

    bool ensure_owner_p_core_affinity(bool force_recheck = false) {
        const std::thread::id self = std::this_thread::get_id();
        if (!force_recheck && owner_affinity_valid_ && owner_pinned_tid_ == self) {
            return true;
        }
        bool pinned = false;
        if (!topo_.p_core_ids.empty() &&
            topo_.logical_cores > 0 &&
            topo_.p_core_ids.size() < static_cast<size_t>(topo_.logical_cores)) {
            pinned = platform::set_current_thread_affinity(topo_.p_core_ids);
        } else if (!topo_.p_core_ids.empty()) {
            pinned = platform::pin_current_thread_to_p_cores();
        }
#if defined(__APPLE__)
        if (!pinned) {
            pinned = apply_thread_qos_interactive(true);
        }
#endif
        owner_pinned_tid_     = self;
        owner_affinity_valid_ = pinned;
        if (pinned) { ++owner_affinity_apply_count_; }
        return pinned;
    }

    // Call BEFORE freeing cpu_backend_ / gpu_backend_ in ~Qwen2Runner().
    void detach_backends() {
        pause_pool(tp_batch_);
        pause_pool(tp_decode_);
        if (set_threadpool_fn_) {
            if (cpu_backend_)     { set_threadpool_fn_(cpu_backend_, nullptr); }
            if (cpu_gpu_backend_) { set_threadpool_fn_(cpu_gpu_backend_, nullptr); }
        }
        active_tp_       = nullptr;
        cpu_backend_     = nullptr;
        cpu_gpu_backend_ = nullptr;
        boundary_paused_ = true;
    }

    // Frees worker pools (call AFTER backends are freed when using strict teardown order).
    void destroy() {
        if (cpu_backend_ || cpu_gpu_backend_) {
            detach_backends();
        }
        free_pools();
        new_fn_                 = nullptr;
        free_fn_                = nullptr;
        pause_fn_               = nullptr;
        set_threadpool_fn_      = nullptr;
        set_n_threads_fn_       = nullptr;
        pool_api_ready_         = false;
        initialized_            = false;
        share_decode_for_batch_ = false;
        active_threads_         = 0;
        boundary_paused_        = true;
    }

    bool              initialized() const { return initialized_; }
    bool              available() const { return pool_api_ready_; }
    uint32_t          poll() const { return poll_; }
    ggml_threadpool_t active_pool() const { return active_tp_; }
    ggml_threadpool_t decode_pool() const { return tp_decode_; }
    ggml_threadpool_t batch_pool() const { return tp_batch_; }
    int32_t           decode_cap() const { return decode_cap_; }
    int32_t           batch_cap() const { return batch_cap_; }
    int32_t           active_threads() const { return active_threads_; }
    bool              boundary_paused() const { return boundary_paused_; }
    bool              pin_owner_p_cores() const { return pin_owner_p_cores_; }
    uint64_t          owner_affinity_apply_count() const { return owner_affinity_apply_count_; }
    AlignedGatedBarrier & sync_state() { return sync_state_; }
    ggml_backend_set_n_threads_t set_n_threads_fn() const { return set_n_threads_fn_; }

private:
    void pause_pool(ggml_threadpool_t tp) const {
        if (tp && pause_fn_) { pause_fn_(tp); }
    }

    void detach_backends_keep_handles() {
        pause_pool(tp_batch_);
        pause_pool(tp_decode_);
        if (set_threadpool_fn_) {
            if (cpu_backend_)     { set_threadpool_fn_(cpu_backend_, nullptr); }
            if (cpu_gpu_backend_) { set_threadpool_fn_(cpu_gpu_backend_, nullptr); }
        }
        active_tp_ = nullptr;
    }

    void free_pools() {
        if (tp_batch_) {
            pause_pool(tp_batch_);
            if (free_fn_) { free_fn_(tp_batch_); }
            tp_batch_  = nullptr;
            batch_cap_ = 0;
        }
        if (tp_decode_) {
            pause_pool(tp_decode_);
            if (free_fn_) { free_fn_(tp_decode_); }
            tp_decode_  = nullptr;
            decode_cap_ = 0;
        }
        active_tp_ = nullptr;
    }

    void recreate_slot(ggml_threadpool_t & slot, int32_t & cap, int32_t target_threads) {
        if (slot) {
            if (active_tp_ == slot) { detach_backends_keep_handles(); }
            pause_pool(slot);
            if (free_fn_) { free_fn_(slot); }
            slot = nullptr;
            cap  = 0;
        }
        if (!new_fn_ || target_threads <= 1) { return; }
        struct ggml_threadpool_params p = build_threadpool_params(target_threads, poll_, topo_, poll_explicit_);
        slot = new_fn_(&p);
        if (slot) { cap = target_threads; }
    }

    ggml_backend_t               cpu_backend_            = nullptr;
    ggml_backend_t               cpu_gpu_backend_        = nullptr;
    ThreadpoolNewFn              new_fn_                 = nullptr;
    ThreadpoolFreeFn             free_fn_                = nullptr;
    ThreadpoolPauseFn            pause_fn_               = nullptr;
    BackendSetThreadpoolFn       set_threadpool_fn_      = nullptr;
    ggml_backend_set_n_threads_t set_n_threads_fn_       = nullptr;
    ggml_threadpool_t            tp_decode_              = nullptr;
    ggml_threadpool_t            tp_batch_               = nullptr;
    ggml_threadpool_t            active_tp_              = nullptr;
    int32_t                      decode_cap_             = 0;
    int32_t                      batch_cap_              = 0;
    int32_t                      active_threads_         = 0;
    uint32_t                     poll_                   = kDefaultCpuThreadpoolPoll;
    bool                         poll_explicit_          = false;
    platform::CpuCoreTopology    topo_{};
    alignas(64) AlignedGatedBarrier sync_state_{};
    alignas(64) bool              initialized_                = false;
    bool                          pool_api_ready_             = false;
    bool                          share_decode_for_batch_     = false;
    bool                          boundary_paused_            = true;
    bool                          pin_owner_p_cores_          = false;
    bool                          owner_affinity_valid_       = false;
    std::thread::id               owner_pinned_tid_{};
    uint64_t                      owner_affinity_apply_count_ = 0;
};

// Outer eval-boundary RAII guard ONLY (never place per-layer inside split loops).
class ScopedThreadpoolPause {
public:
    explicit ScopedThreadpoolPause(CpuThreadpool & pool) : pool_(pool) {
        pool_.mark_eval_active();
    }
    ~ScopedThreadpoolPause() {
        pool_.pause_active();
    }

    ScopedThreadpoolPause(const ScopedThreadpoolPause &) = delete;
    ScopedThreadpoolPause & operator=(const ScopedThreadpoolPause &) = delete;

private:
    CpuThreadpool & pool_;
};

} // namespace zwaan::native
