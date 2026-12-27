#pragma once
// Zwaan Native Dynamic/Static Expert Residency Cache & Runtime Budget Admission (Z6.2).
//
// Zero llama.cpp dependencies (pure libggml backend + event APIs + C++17 stdlib).
// Stores cached routed MoE experts in ONE contiguous device-side SoA arena:
//   - fused:    [arena_gate_up, arena_down, (optional arena_down_scale)]
//   - separate: [arena_gate, arena_up, arena_down, (optional arena_down_scale)]
//
// Explicit per-slot ownership lifecycle:
//   Free -> Promoting -> Ready -> InUse -> Evicting -> Free
//
// Never reads CPU_REPACK scrambled buffers for H2D promotion: always copies raw GGUF
// quantized expert slices directly from NativeGgufModel (mmap or pread fallback).
// Dynamic LRU and uncached Markov decode prefetch remain disabled/rejected on PCIe Gen3 x4.

#include "zwaan_admission.h"
#include "zwaan_expert_cache_meta.h"
#include "zwaan_routing_trace.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace zwaan::native {

enum class ExpertCacheMode : uint8_t {
    Off    = 0,
    Static = 1, // Global static pinning from ARGETRC v1 calibration trace
    Lfu    = 2, // Low-churn decayed LFU with hysteresis & background DMA promoter
};

enum class ExpertSlotState : uint8_t {
    Free      = 0,
    Promoting = 1,
    Ready     = 2,
    InUse     = 3,
    Evicting  = 4,
};

inline const char * expert_cache_mode_name(ExpertCacheMode m) {
    switch (m) {
        case ExpertCacheMode::Off:    return "off";
        case ExpertCacheMode::Static: return "static";
        case ExpertCacheMode::Lfu:    return "lfu";
    }
    return "unknown";
}

inline const char * expert_slot_state_name(ExpertSlotState s) {
    switch (s) {
        case ExpertSlotState::Free:      return "Free";
        case ExpertSlotState::Promoting: return "Promoting";
        case ExpertSlotState::Ready:     return "Ready";
        case ExpertSlotState::InUse:     return "InUse";
        case ExpertSlotState::Evicting:  return "Evicting";
    }
    return "Unknown";
}

inline constexpr double kDefaultExpertCacheAllocOverheadFrac = 0.02;

// Non-blocking single-decode-thread ownership guard.
// Enforces at most one active decode/mutation thread at a time while supporting:
//   - sequential thread migration (Thread A completes -> Thread B enters with acquire/release sync)
//   - same-thread re-entrancy (e.g., eval_batch -> eval_ubatch, enforce_vram_reserve -> resize_slots)
// Concurrent overlapping entry from a second thread fails closed without touching non-atomic state.
class SingleThreadOwner {
public:
    class ScopedGuard {
    public:
        explicit ScopedGuard(SingleThreadOwner & owner)
            : owner_(&owner), acquired_(owner.try_acquire()) {}
        ~ScopedGuard() {
            if (acquired_ && owner_) { owner_->release(); }
        }
        ScopedGuard(const ScopedGuard &) = delete;
        ScopedGuard & operator=(const ScopedGuard &) = delete;
        bool acquired() const { return acquired_; }
        explicit operator bool() const { return acquired_; }
    private:
        SingleThreadOwner * owner_    = nullptr;
        bool                acquired_ = false;
    };

    bool try_acquire() {
        const std::thread::id self = std::this_thread::get_id();
        if (owner_tid_.load(std::memory_order_relaxed) == self) {
            depth_++;
            return true;
        }
        std::thread::id expected{};
        if (owner_tid_.compare_exchange_strong(
                expected, self, std::memory_order_acq_rel, std::memory_order_acquire)) {
            depth_ = 1;
            return true;
        }
        violations_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    void release() {
        if (depth_ > 1) {
            depth_--;
            return;
        }
        depth_ = 0;
        owner_tid_.store(std::thread::id{}, std::memory_order_release);
    }

    uint64_t violations() const { return violations_.load(std::memory_order_relaxed); }

private:
    std::atomic<std::thread::id> owner_tid_{};
    uint32_t                     depth_ = 0;
    std::atomic<uint64_t>        violations_{0};
};

// Pure runtime VRAM admission calculation for the global expert cache.
// Never uses hardcoded device VRAM sizes or fixed slot counts.
struct ExpertCacheBudgetInput {
    uint64_t           free_vram_bytes         = 0;    // Live free VRAM AFTER model, KV, and active sched workspace
    uint64_t           total_vram_bytes        = 0;    // Total device VRAM (for telemetry / safety bounds)
    uint64_t           extra_ws_reserved_bytes = 0;    // Additional worst-case workspace delta (e.g. oo=1 - oo=0)
    uint64_t           kv_growth_reserve_bytes = 0;    // Reserved headroom for future KV/context growth
    uint64_t           device_staging_bytes    = 0;    // Device-side staging buffer bytes (0 for pinned-host DMA)
    uint64_t           vram_reserve_bytes      = 256ULL << 20;
    uint64_t           single_expert_bytes     = 0;    // Exact SoA bytes per slot (aligned)
    uint32_t           total_model_experts     = 0;    // n_moe_layers * n_experts
    uint32_t           max_slots_cap           = 0;    // Optional caller cap (0 = budget-limited)
    double             alloc_overhead_frac     = kDefaultExpertCacheAllocOverheadFrac; // Allocator fragmentation allowance (aligned with ExpertCacheConfig)
    ZwaanPressureLevel host_pressure           = ZWAAN_PRESSURE_NORMAL;
};

struct ExpertCacheBudget {
    uint64_t     gross_available_bytes = 0;
    uint64_t     net_available_bytes   = 0;
    uint64_t     reserved_total_bytes  = 0;
    uint32_t     admitted_slots        = 0;
    const char * reason                = "disabled";
};

inline ExpertCacheBudget compute_expert_cache_budget(const ExpertCacheBudgetInput & in) {
    ExpertCacheBudget out{};
    if (in.host_pressure == ZWAAN_PRESSURE_CRITICAL) {
        out.reason = "host_pressure_critical";
        return out;
    }
    if (in.single_expert_bytes == 0 || in.total_model_experts == 0) {
        out.reason = "no_uniform_experts";
        return out;
    }
    auto add_sat = [](uint64_t a, uint64_t b) -> uint64_t {
        return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max() : (a + b);
    };
    uint64_t reserved = in.extra_ws_reserved_bytes;
    reserved = add_sat(reserved, in.kv_growth_reserve_bytes);
    reserved = add_sat(reserved, in.device_staging_bytes);
    reserved = add_sat(reserved, in.vram_reserve_bytes);
    out.reserved_total_bytes = reserved;
    if (reserved == std::numeric_limits<uint64_t>::max() || in.free_vram_bytes <= reserved) {
        out.reason = "insufficient_vram";
        return out;
    }
    const uint64_t gross = in.free_vram_bytes - reserved;
    out.gross_available_bytes = gross;
    const double ov = std::clamp(in.alloc_overhead_frac, 0.0, 0.50);
    const uint64_t net = static_cast<uint64_t>(std::floor(static_cast<double>(gross) * (1.0 - ov)));
    out.net_available_bytes = net;
    uint64_t slots = net / in.single_expert_bytes;
    if (slots == 0) {
        out.reason = "below_one_slot";
        return out;
    }
    slots = std::min<uint64_t>(slots, in.total_model_experts);
    if (in.max_slots_cap > 0) {
        slots = std::min<uint64_t>(slots, in.max_slots_cap);
    }
    out.admitted_slots = static_cast<uint32_t>(slots);
    out.reason = (in.max_slots_cap > 0 && out.admitted_slots == in.max_slots_cap) ? "capped_by_user" : "admitted";
    return out;
}

// Pure calculation for reactive mid-run VRAM reserve protection.
// When an external GPU client arrives after admission and drives live free VRAM below
// reserve_bytes, computes a reduced slot target freeing deficit + hysteresis_bytes
// (down to 0 for clean CPU-MoE fallback). Returns current_slots unchanged if healthy.
inline uint32_t compute_vram_pressure_target_slots(
        uint64_t free_vram_bytes,
        uint64_t reserve_bytes,
        uint64_t hysteresis_bytes,
        uint64_t single_expert_bytes,
        uint32_t current_slots) {
    if (current_slots == 0 || single_expert_bytes == 0 || reserve_bytes == 0 ||
        free_vram_bytes >= reserve_bytes) {
        return current_slots;
    }
    const uint64_t deficit = reserve_bytes - free_vram_bytes;
    const uint64_t release_target =
        (deficit > std::numeric_limits<uint64_t>::max() - hysteresis_bytes)
            ? std::numeric_limits<uint64_t>::max()
            : (deficit + hysteresis_bytes);
    const uint64_t drop_slots =
        (release_target > std::numeric_limits<uint64_t>::max() - (single_expert_bytes - 1u))
            ? static_cast<uint64_t>(current_slots)
            : ((release_target + single_expert_bytes - 1u) / single_expert_bytes);
    return (drop_slots >= static_cast<uint64_t>(current_slots))
               ? 0u
               : static_cast<uint32_t>(static_cast<uint64_t>(current_slots) - drop_slots);
}

// Separated host-pressure evaluation for ExpertCache (allocates GPU VRAM + small pinned host
// staging buffer, NOT multi-GiB anonymous RAM like CPU_REPACK).
// Fails closed (CRITICAL) on any genuine host memory crisis: active PSI stalling, low effective
// available RAM / cgroup ceiling, high physical zram RAM consumption, Windows commit exhaustion,
// macOS Darwin critical pressure, or swap exhaustion when RAM headroom is tight.
// Does NOT falsely reject solely because a small fallback disk swapfile or virtual zram slots
// hold cold desktop pages while available RAM is ample and PSI shows no memory stalling.
inline ZwaanPressureLevel evaluate_expert_cache_host_pressure(
        const ZwaanHostMemorySnapshot & hsnap,
        uint64_t                        staging_bytes) {
    const size_t eff_avail = hsnap.effective_available_bytes();
    const size_t reserve   = hsnap.dynamic_os_reserve_bytes();
    const size_t stage_floor = static_cast<size_t>(
        std::min<uint64_t>(staging_bytes > (UINT64_MAX / 16u) ? UINT64_MAX : (staging_bytes * 16u),
                           static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
    const size_t min_avail_crit = std::max<size_t>(reserve, stage_floor);
    const size_t ample_ram_floor = std::max<size_t>(reserve * 2u, static_cast<size_t>(2ULL << 30));

    const bool psi_crit    = hsnap.psi_available && (hsnap.psi_full_avg10 >= 10.0 || hsnap.psi_some_avg10 >= 35.0);
    const bool psi_elev    = hsnap.psi_available && (hsnap.psi_full_avg10 >= 5.0 || hsnap.psi_some_avg10 >= 15.0);
    const bool ram_crit    = (eff_avail > 0 && eff_avail < min_avail_crit) ||
                             (eff_avail == 0 && hsnap.cgroup_limit_bytes > 0);
    const bool zram_ram_crit = hsnap.mem_total_bytes > 0 && hsnap.zram_compr_bytes > (hsnap.mem_total_bytes / 4u);
    const bool commit_crit = hsnap.win_commit_limit_bytes > 0 && hsnap.win_commit_avail_bytes < min_avail_crit;
    const bool commit_elev = hsnap.win_commit_limit_bytes > 0 && hsnap.win_commit_avail_bytes < (min_avail_crit * 7u) / 4u;
    const bool darwin_crit = hsnap.darwin_pressure_level >= 4;
    const bool darwin_elev = hsnap.darwin_pressure_level == 2;

    bool swap_exhausted = false;
    if (hsnap.swap_breakdown_available) {
        const bool disk_low = hsnap.disk_swap_total_bytes > 0 &&
                              hsnap.disk_swap_free_bytes < (hsnap.disk_swap_total_bytes / 8u);
        const bool zram_low = hsnap.zram_swap_total_bytes > 0 &&
                              hsnap.zram_swap_free_bytes < std::min<size_t>(size_t(256) << 20, hsnap.zram_swap_total_bytes / 16u);
        swap_exhausted = disk_low || zram_low;
    } else {
        swap_exhausted = hsnap.swap_total_bytes > 0 && hsnap.swap_free_bytes < (hsnap.swap_total_bytes / 8u);
    }

    const bool ample_ram = (eff_avail >= ample_ram_floor);
    const bool swap_crit = swap_exhausted && (!ample_ram || (!hsnap.psi_available && eff_avail == 0));

    if (psi_crit || ram_crit || zram_ram_crit || commit_crit || darwin_crit || swap_crit) {
        return ZWAAN_PRESSURE_CRITICAL;
    }
    if (psi_elev || swap_exhausted || commit_elev || darwin_elev ||
        (eff_avail > 0 && eff_avail < (min_avail_crit * 7u) / 4u)) {
        return ZWAAN_PRESSURE_ELEVATED;
    }
    return ZWAAN_PRESSURE_NORMAL;
}

struct ArgetrcProfile {
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    uint32_t max_k = 0;
    uint64_t decode_records = 0;
    std::string model_fingerprint;
    std::vector<uint64_t> counts; // [layer * n_experts + expert_id]
    std::vector<std::pair<uint16_t, uint16_t>> ranked_global; // descending by count, deterministic tie-break
};

// Pure ARGETRC v1 parser (validates magic, header, record size, dimensions, and optional fingerprint prefix).
bool load_argetrc_v1_profile(
    const std::string & path,
    uint32_t            expected_layers,
    uint32_t            expected_experts,
    const std::string & expected_fingerprint, // empty skips fingerprint check
    ArgetrcProfile &    out,
    std::string *       err_out = nullptr);

struct ExpertCacheConfig {
    ExpertCacheMode mode                 = ExpertCacheMode::Off;
    std::string     profile_path;            // ARGETRC v1 calibration trace
    std::string     expected_fingerprint;    // Optional SHA-256 prefix or model fingerprint
    uint32_t        max_slots_cap        = 0;
    uint64_t        extra_ws_reserved_bytes = 0;
    uint64_t        kv_growth_reserve_bytes = 0;
    uint64_t        vram_reserve_bytes   = 256ULL << 20;
    double          alloc_overhead_frac  = kDefaultExpertCacheAllocOverheadFrac;
    // Phase D low-churn decayed LFU parameters.
    double          lfu_decay            = 0.995;
    double          lfu_hysteresis       = 1.15;
    double          lfu_min_admit_score  = 1.5;
    uint32_t        lfu_cooldown_tokens  = 8;
    uint32_t        lfu_max_promos_per_tok = 2;
    bool            lfu_warm_start       = true; // Seed from static profile if provided
    // Z10B-01 (P2): rotating fair-RR layer promotion window (eliminates L0-L5 starvation).
    bool            lfu_fair_layer_rr    = true;
    uint32_t        lfu_fair_window_mult = 3u;
    // Z10B-01b (D-02): opt-in meta-adaptive policy controller (default OFF until live A/B passes).
    bool            meta_controller_enabled = false;
    MetaCacheOverrides meta_overrides{};
    // Z10B-32: opt-in zero-eviction shadow prefetch slots reserved at tail of arena (0 = OFF).
    uint32_t        shadow_scratch_slots = 0u;
    // Phase C overlap toggle (kept separate so static serial vs overlapped can be isolated).
    bool            overlap_cpu_gpu      = false;
    // Failure/fallback injection for unit/robustness tests only.
    bool            fail_next_promo_for_test = false;
    bool            force_null_events_for_test = false;
};

struct ExpertCacheStats {
    bool            active               = false;
    ExpertCacheMode mode                 = ExpertCacheMode::Off;
    const char *    status_reason        = "disabled";
    uint32_t        capacity_slots       = 0;
    uint32_t        resident_slots       = 0;
    uint32_t        pinned_on_load       = 0;
    uint64_t        arena_vram_bytes     = 0;
    uint64_t        staging_host_bytes   = 0;
    uint64_t        single_expert_bytes  = 0;
    uint64_t        gross_budget_bytes   = 0;
    uint64_t        net_budget_bytes     = 0;
    double          load_pin_ms          = 0.0;
    uint64_t        hits                 = 0;
    uint64_t        misses               = 0;
    uint64_t        all_k_hit_layers     = 0;
    uint64_t        partial_hit_layers   = 0;
    uint64_t        zero_hit_layers      = 0;
    uint64_t        promotions_enqueued  = 0;
    uint64_t        promotions_completed = 0;
    uint64_t        promotions_failed    = 0;
    uint64_t        promotions_skipped_busy = 0;
    uint64_t        evictions            = 0;
    uint64_t        promo_bytes          = 0;
    uint64_t        promo_dma_us         = 0;
    uint64_t        promo_wait_evict_us  = 0;
    uint64_t        null_event_sync_fallbacks = 0;
    uint64_t        vram_pressure_shrinks = 0;
    uint64_t        owner_violations     = 0;
    uint64_t        tokens_observed      = 0;
    double hit_rate() const {
        const uint64_t tot = hits + misses;
        return tot > 0 ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
    double promos_per_tok() const {
        return tokens_observed > 0 ? static_cast<double>(promotions_completed) / static_cast<double>(tokens_observed) : 0.0;
    }
};

struct ExpertArenaTensors {
    ggml_tensor * gate_up    = nullptr; // non-null if fused
    ggml_tensor * gate       = nullptr; // non-null if split
    ggml_tensor * up         = nullptr; // non-null if split
    ggml_tensor * down       = nullptr;
    ggml_tensor * down_scale = nullptr; // optional F32 [capacity]
    bool          fused      = false;
    uint32_t      capacity   = 0;
};

struct LayerRawExpertDesc {
    const TensorDesc * gate_up    = nullptr;
    const TensorDesc * gate       = nullptr;
    const TensorDesc * up         = nullptr;
    const TensorDesc * down       = nullptr;
    const TensorDesc * down_scale = nullptr;
    uint64_t           gu_stride  = 0;
    uint64_t           g_stride   = 0;
    uint64_t           u_stride   = 0;
    uint64_t           d_stride   = 0;
    uint64_t           ds_stride  = 0;
    bool               valid      = false;
};

// Thread-ownership contract:
//   - At most ONE decode/mutation thread may execute decode or arena-lifecycle methods
//     (init, resize_slots, enforce_vram_reserve, begin_decode_step, lookup_and_acquire,
//     release_acquired_slots, observe_layer_decode) at a time.
//   - Sequential thread migration (Thread A completes -> Thread B resumes) is supported.
//   - Concurrent overlapping decode/mutation calls fail closed and increment owner_violations().
//   - Cross-thread control/telemetry calls (cancel_promotions, reset_cancel, is_cancelled,
//     active, capacity, arena_generation, stats, owner_violations) remain safe concurrently.
class ExpertCache {
public:
    using ScopedDecodeOwner = SingleThreadOwner::ScopedGuard;

    ExpertCache() = default;
    ~ExpertCache();

    ExpertCache(const ExpertCache &) = delete;
    ExpertCache & operator=(const ExpertCache &) = delete;

    // Acquires re-entrant single-decode-thread ownership for a multi-call decode step.
    ScopedDecodeOwner acquire_decode_owner() { return ScopedDecodeOwner(decode_owner_); }
    uint64_t          owner_violations() const { return decode_owner_.violations(); }

    // Initializes arena, validates uniform expert shapes across all MoE layers, optionally pins
    // static global experts from profile_path, and starts background promoter thread in Lfu mode.
    // Fails closed cleanly (active()==false, returns true if safe fallback) unless allocation crashes.
    bool init(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            compute_backend,
        const ExpertCacheConfig & cfg,
        std::string *             err_out = nullptr);

    void destroy();
    void reset_stats();

    // Drains async promoter, syncs compute+transfer streams, and resizes GPU arena safely.
    // Preserves hottest Ready experts when shrinking; passes new_slots == 0 to release arena.
    bool resize_slots(uint32_t new_slots, std::string * err_out = nullptr);

    // Runtime VRAM reserve guard: probes live GPU free memory and shrinks/releases the
    // arena via resize_slots() if free VRAM falls below cfg_.vram_reserve_bytes mid-run
    // (e.g., when an external GPU process launches after admission). Returns true if shrunk.
    bool enforce_vram_reserve(std::string * err_out = nullptr);

    // O(1) lock-free lookup during decode. Returns slot index >= 0 if Ready/InUse, else -1.
    // Also increments refcount and moves Ready -> InUse when `acquire` is true.
    int32_t lookup_and_acquire(int32_t layer, int32_t expert_id, bool acquire = true);

    // Marks slots used in the current compute launch as InUse -> Ready after recording
    // each slot's owned compute-stream use event (or setting needs_compute_sync fallback
    // when event creation was unavailable). Pass gpu_work_submitted=false on pre-launch error.
    void release_acquired_slots(
        const int32_t *      slots,
        int32_t              n_slots,
        ggml_backend_event_t use_event,
        uint64_t             step,
        bool                 gpu_work_submitted = true);

    // Records routing hits/misses for telemetry and (in Lfu mode) updates decayed frequencies
    // and schedules at most lfu_max_promos_per_tok background promotions with hysteresis.
    void observe_layer_decode(
        int32_t         layer,
        const int32_t * topk_ids,
        int32_t         k,
        int32_t         n_hits,
        uint64_t        step);

    // Call once per decoded token (step) in Lfu mode to decay scores and reset per-token promo cap.
    void begin_decode_step(uint64_t step);

    // Blocks until all queued promotions finish (used by tests, reset, resize, destroy).
    void flush_promotions();

    // Cancel / resume pending promotions without stalling device compute.
    void cancel_promotions() { cancel_flag_.store(true, std::memory_order_release); }
    void reset_cancel() { cancel_flag_.store(false, std::memory_order_release); }
    bool is_cancelled() const { return cancel_flag_.load(std::memory_order_acquire); }
    void set_fail_next_promo_for_test(bool v) { fail_next_promo_.store(v, std::memory_order_release); }
    void set_force_null_events_for_test(bool v) { force_null_events_for_test_ = v; }

    bool               active() const { return active_.load(std::memory_order_acquire); }
    bool               fused_gate_up() const { return arena_.fused; }
    uint32_t           capacity() const { return capacity_slots_.load(std::memory_order_acquire); }
    uint32_t           resident_slots() const { return resident_slots_.load(std::memory_order_acquire); }
    uint32_t           total_model_experts() const { return n_layers_ * n_experts_; }
    uint64_t           arena_generation() const { return arena_generation_.load(std::memory_order_acquire); }
    uint32_t           n_layers() const { return n_layers_; }
    uint32_t           n_experts() const { return n_experts_; }
    uint64_t           vram_reserve_bytes() const { return cfg_.vram_reserve_bytes; }
    // Synchronously fills Free VRAM slots (no eviction) when capacity >= total_model_experts().
    // Flushes background promoter before using xfer_backend_. Returns number of slots newly populated.
    uint32_t try_fill_free_slots_for_prefill(
        int32_t         layer,
        const int32_t * expert_ids,
        int32_t         n_ids,
        uint64_t        step);
    // Z10B-32: opt-in zero-eviction shadow prefetch into reserved tail slots (no eviction).
    int32_t  try_stage_shadow_expert(int32_t layer, int32_t expert_id, uint64_t step);
    uint32_t main_capacity() const {
        const uint32_t cap = capacity_slots_.load(std::memory_order_acquire);
        const uint32_t sh  = std::min(shadow_slots_, cap);
        return cap - sh;
    }
    uint32_t shadow_capacity() const { return std::min(shadow_slots_, capacity_slots_.load(std::memory_order_acquire)); }
    ExpertCachePolicy active_meta_policy() const { return meta_ctrl_.current_policy(); }
    ExpertCacheControlParams active_meta_params() const { return meta_ctrl_.current_params(); }
    MetaPolicyDecision update_meta_controller(const MetaCacheSignals & sig);
    ExpertArenaTensors arena() const { return arena_; }
    ExpertCacheStats   stats() const;
    ExpertSlotState    slot_state(uint32_t slot) const;
    uint32_t           slot_refcount(uint32_t slot) const;

private:
    struct SlotEntry {
        std::atomic<uint8_t>  state{static_cast<uint8_t>(ExpertSlotState::Free)};
        std::atomic<uint32_t> refcount{0};
        std::atomic<bool>     use_pending{false};
        std::atomic<bool>     needs_compute_sync{false};
        int32_t               layer          = -1;
        int32_t               expert_id      = -1;
        uint64_t              last_use_step  = 0;
        uint64_t              last_promo_step = 0;
        ggml_backend_event_t  use_event      = nullptr; // owned per-slot compute-stream event
        ggml_backend_event_t  last_use_event = nullptr; // optional caller fallback event
        ggml_backend_event_t  ready_event    = nullptr; // owned transfer-stream event
    };

    struct PromoJob {
        uint32_t slot      = 0;
        int32_t  layer     = 0;
        int32_t  expert_id = 0;
        int32_t  old_layer = -1;
        int32_t  old_exp   = -1;
        uint64_t step      = 0;
    };

    bool allocate_arena(uint32_t slots, std::string * err_out);
    void free_arena();
    bool copy_expert_sync_on_backend(
        ggml_backend_t  be,
        uint32_t        slot,
        int32_t         layer,
        int32_t         expert_id,
        uint8_t *       stage_ptr,
        size_t          stage_cap,
        uint64_t &      bytes_out,
        std::string *   err_out,
        bool            sync_after = true);
    bool read_raw_slice(
        const TensorDesc & td,
        uint64_t           offset_in_tensor,
        uint64_t           nbytes,
        uint8_t *          dst) const;
    void start_promoter();
    void stop_promoter();
    void promoter_loop();
    float decayed_lfu_score_mut(size_t idx, uint64_t step);
    void maybe_schedule_lfu_promo(int32_t layer, int32_t expert_id, uint64_t step);

    const NativeWeightModel * model_           = nullptr;
    ggml_backend_dev_t        gpu_dev_         = nullptr;
    ggml_backend_t            compute_backend_ = nullptr;
    ggml_backend_t            xfer_backend_    = nullptr;
    bool                      owns_xfer_be_    = false;
    ggml_backend_buffer_t     arena_buf_       = nullptr;
    ggml_context *            arena_ctx_       = nullptr;
    ExpertArenaTensors        arena_{};
    ggml_backend_buffer_t     stage_buf_       = nullptr;
    uint8_t *                 stage_ptr_       = nullptr;
    size_t                    stage_cap_       = 0;
    std::vector<uint8_t>      stage_fallback_;

    ExpertCacheConfig         cfg_{};
    SingleThreadOwner         decode_owner_;
    std::atomic<bool>         active_{false};
    std::atomic<uint32_t>     capacity_slots_{0};
    std::atomic<uint64_t>     arena_vram_bytes_{0};
    uint32_t                  n_layers_        = 0;
    uint32_t                  n_experts_       = 0;
    uint64_t                  gu_bytes_        = 0;
    uint64_t                  g_bytes_         = 0;
    uint64_t                  u_bytes_         = 0;
    uint64_t                  d_bytes_         = 0;
    uint64_t                  ds_bytes_        = 0;
    uint64_t                  slot_bytes_      = 0;
    std::vector<LayerRawExpertDesc> raw_descs_;
    std::unique_ptr<SlotEntry[]>    slots_;
    size_t                          slots_count_ = 0;
    std::unique_ptr<std::atomic<int32_t>[]> lookup_; // [n_layers * n_experts] -> slot or -1

    // Host-side decayed LFU tracking (accessed only on decode thread).
    std::vector<float>        lfu_scores_;
    std::vector<uint32_t>     lfu_last_decay_step_;
    uint64_t                  cur_step_        = 0;
    uint32_t                  promos_this_step_ = 0;
    uint32_t                  victim_scan_cursor_ = 0;
    uint32_t                  shadow_slots_    = 0;
    uint32_t                  shadow_cursor_   = 0;
    MetaAdaptiveExpertController meta_ctrl_{};

    // Background promoter state.
    std::mutex                promo_mu_;
    std::condition_variable   promo_cv_;
    std::condition_variable   promo_done_cv_;
    std::deque<PromoJob>      promo_q_;
    std::vector<uint8_t>      in_flight_promo_; // [n_layers * n_experts] guarded by promo_mu_
    uint32_t                  promo_inflight_  = 0;
    bool                      stop_promoter_   = false;
    std::thread               promoter_thread_;
    std::atomic<bool>         cancel_flag_{false};
    std::atomic<bool>         fail_next_promo_{false};
    bool                      force_null_events_for_test_ = false;
    std::atomic<uint64_t>     arena_generation_{0};

    // Telemetry (atomic where touched by promoter or cross-thread observers).
    std::atomic<const char *> status_reason_{"disabled"};
    uint32_t                  pinned_on_load_  = 0;
    uint64_t                  gross_budget_    = 0;
    uint64_t                  net_budget_      = 0;
    double                    load_pin_ms_     = 0.0;
    std::atomic<uint64_t>     hits_{0};
    std::atomic<uint64_t>     misses_{0};
    std::atomic<uint64_t>     all_k_hits_{0};
    std::atomic<uint64_t>     partial_hits_{0};
    std::atomic<uint64_t>     zero_hits_{0};
    std::atomic<uint64_t>     promos_enq_{0};
    std::atomic<uint64_t>     promos_done_{0};
    std::atomic<uint64_t>     promos_fail_{0};
    std::atomic<uint64_t>     promos_busy_{0};
    std::atomic<uint64_t>     evictions_{0};
    std::atomic<uint64_t>     promo_bytes_{0};
    std::atomic<uint64_t>     promo_dma_us_{0};
    std::atomic<uint64_t>     promo_wait_evict_us_{0};
    std::atomic<uint64_t>     null_event_sync_fallbacks_{0};
    std::atomic<uint64_t>     vram_pressure_shrinks_{0};
    std::atomic<uint64_t>     tokens_obs_{0};
    std::atomic<uint32_t>     resident_slots_{0};
};

} // namespace zwaan::native
