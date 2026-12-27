#pragma once
// Zwaan D-11 Sequence-Aware Resource Boundary Contract (zwaan.d11_boundary.v1).
//
// Zero competing controllers: ZwaanSequenceTracker is embedded directly inside
// ResidencyController (model-scoped owner, zero global singletons, zero heap allocs)
// and mirrors Rust rust/crates/zwaan-core/src/adaptive_control/sequence.rs 1:1.
//
// OS safety invariants:
// - Zero OS cache drops, swap disabling, sysctl/power/turbo edits, or foreign PID kills.
// - Zero UMA double-counting: discrete VRAM fields stay std::nullopt on UMA or CPU-only.
// - Unmeasurable signals stay std::nullopt (never coerced to 0); std::optional(0) means exhausted.

#include "zwaan_admission.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace zwaan_d11_boundary {
inline constexpr const char * kBoundaryCheckSchemaVersion = "zwaan.d11_boundary.v1";
inline constexpr const char * kUnobservedIntervalsCaveat =
    "A sampled measurement is not proof that a resource floor was continuously maintained.";
inline constexpr uint64_t kDefaultReclaimTimeoutMs     = 5000u;
inline constexpr double   kHighFragmentationThreshold  = 0.35;
inline constexpr uint64_t kDefaultDeferBaseMs          = 250u;
inline constexpr uint64_t kDefaultDeferCriticalMs      = 1000u;
} // namespace zwaan_d11_boundary

// Matches Rust #[repr(u8)] BoundaryEventKind 1:1.
enum class ZwaanBoundaryEventKind : uint8_t {
    PreModelLoad     = 0,
    PostModelLoad    = 1,
    PreModelUnload   = 2,
    PostModelUnload  = 3,
    PreLargeAlloc    = 4,
    PreAsyncTransfer = 5,
    PostReclaim      = 6,
    PreWorkloadAdmit = 7,
};

// Matches Rust #[repr(u8)] SequenceAdmissionAction 1:1.
enum class ZwaanSequenceAction : uint8_t {
    ProceedNormal          = 0,
    LowerMemoryStrategy    = 1,
    TrimOptionalCaches     = 2,
    DeferAdmission         = 3,
    ReclaimEngineResources = 4,
    RejectWithDiagnostics  = 5,
};

// Matches Rust #[repr(u8)] SequenceDiagnosticCode 1:1.
enum class ZwaanSequenceReason : uint8_t {
    None                        = 0,
    ResidualPressure            = 1,
    NegativeMemoryTrend         = 2,
    SwapOrCompressedTrend       = 3,
    HighFragmentation           = 4,
    PendingAsyncInFlight        = 5,
    ImmediateTightReclaimable   = 6,
    ImmediateTightCacheTrimmable = 7,
    ImmediateTightLowerStrategy = 8,
    RecoveryTimeoutExceeded     = 9,
    ExceedsPostReclaimCapacity  = 10,
    HardFloorBreached           = 11,
    ExplicitBoundConflict       = 12,
};

inline const char * zwaan_boundary_event_name(ZwaanBoundaryEventKind ev) {
    switch (ev) {
        case ZwaanBoundaryEventKind::PreModelLoad:     return "pre_model_load";
        case ZwaanBoundaryEventKind::PostModelLoad:    return "post_model_load";
        case ZwaanBoundaryEventKind::PreModelUnload:   return "pre_model_unload";
        case ZwaanBoundaryEventKind::PostModelUnload:  return "post_model_unload";
        case ZwaanBoundaryEventKind::PreLargeAlloc:    return "pre_large_alloc";
        case ZwaanBoundaryEventKind::PreAsyncTransfer: return "pre_async_transfer";
        case ZwaanBoundaryEventKind::PostReclaim:      return "post_reclaim";
        case ZwaanBoundaryEventKind::PreWorkloadAdmit: return "pre_workload_admit";
    }
    return "pre_workload_admit";
}

inline bool zwaan_boundary_is_admission_gate(ZwaanBoundaryEventKind ev) {
    return ev == ZwaanBoundaryEventKind::PreModelLoad
        || ev == ZwaanBoundaryEventKind::PreLargeAlloc
        || ev == ZwaanBoundaryEventKind::PreAsyncTransfer
        || ev == ZwaanBoundaryEventKind::PreWorkloadAdmit;
}

inline const char * zwaan_sequence_action_name(ZwaanSequenceAction action) {
    switch (action) {
        case ZwaanSequenceAction::ProceedNormal:          return "proceed_normal";
        case ZwaanSequenceAction::LowerMemoryStrategy:    return "lower_memory_strategy";
        case ZwaanSequenceAction::TrimOptionalCaches:     return "trim_optional_caches";
        case ZwaanSequenceAction::DeferAdmission:         return "defer_admission";
        case ZwaanSequenceAction::ReclaimEngineResources: return "reclaim_engine_resources";
        case ZwaanSequenceAction::RejectWithDiagnostics:  return "reject_with_diagnostics";
    }
    return "reject_with_diagnostics";
}

inline bool zwaan_sequence_action_admits_immediately(ZwaanSequenceAction action) {
    return action == ZwaanSequenceAction::ProceedNormal
        || action == ZwaanSequenceAction::LowerMemoryStrategy;
}

inline const char * zwaan_sequence_reason_message(ZwaanSequenceReason reason) {
    switch (reason) {
        case ZwaanSequenceReason::None:
            return "sufficient immediate headroom above safety floors";
        case ZwaanSequenceReason::ResidualPressure:
            return "residual memory pressure from prior workload has not cleared";
        case ZwaanSequenceReason::NegativeMemoryTrend:
            return "RAM or discrete VRAM headroom is trending downward; select lower-memory strategy";
        case ZwaanSequenceReason::SwapOrCompressedTrend:
            return "swap or compressed-memory usage is rising; select lower-memory strategy";
        case ZwaanSequenceReason::HighFragmentation:
            return "allocator fragmentation reduces usable headroom; select lower-memory strategy";
        case ZwaanSequenceReason::PendingAsyncInFlight:
            return "in-flight async transfers or pending allocations reserve immediate headroom; defer admission";
        case ZwaanSequenceReason::ImmediateTightReclaimable:
            return "immediate headroom is insufficient; reclaim engine-owned resources before admission";
        case ZwaanSequenceReason::ImmediateTightCacheTrimmable:
            return "immediate headroom is insufficient; trim optional engine caches before admission";
        case ZwaanSequenceReason::ImmediateTightLowerStrategy:
            return "headroom is elevated or tight; run with a lower-memory execution strategy";
        case ZwaanSequenceReason::RecoveryTimeoutExceeded:
            return "natural resource recovery exceeded reclaim timeout; aborting admission without OS mutations";
        case ZwaanSequenceReason::ExceedsPostReclaimCapacity:
            return "predicted workload peak exceeds expected post-reclamation capacity above safety floors";
        case ZwaanSequenceReason::HardFloorBreached:
            return "configured hard safety floor breached with insufficient reclaimable engine memory";
        case ZwaanSequenceReason::ExplicitBoundConflict:
            return "explicit user bounds conflict with hard safety invariants";
    }
    return "unknown boundary diagnostic";
}

inline uint64_t zwaan_sequence_monotonic_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

struct ZwaanBoundaryObservation {
    uint64_t                timestamp_ms          = 0;
    bool                    is_unified_memory     = false;
    bool                    has_discrete_vram     = false;
    std::optional<uint64_t> host_available_bytes  = std::nullopt;
    std::optional<uint64_t> cgroup_available_bytes = std::nullopt;
    std::optional<uint64_t> host_floor_bytes      = std::nullopt;
    std::optional<uint64_t> vram_free_bytes       = std::nullopt;
    std::optional<uint64_t> vram_floor_bytes      = std::nullopt;
    std::optional<uint64_t> swap_total_bytes      = std::nullopt;
    std::optional<uint64_t> swap_free_bytes       = std::nullopt;
    std::optional<uint64_t> swap_delta_bytes      = std::nullopt;
    std::optional<uint64_t> zram_compressed_bytes = std::nullopt;

    static ZwaanBoundaryObservation from_host_snapshot(
            const ZwaanHostMemorySnapshot & snap,
            uint64_t                        ts_ms,
            bool                            unified_memory = false,
            bool                            discrete_vram  = false,
            std::optional<uint64_t>         vram_free      = std::nullopt,
            std::optional<uint64_t>         vram_floor     = std::nullopt,
            size_t                          explicit_host_reserve_bytes = 0) {
        ZwaanBoundaryObservation obs{};
        obs.timestamp_ms      = ts_ms;
        obs.is_unified_memory = unified_memory;
        obs.has_discrete_vram = discrete_vram && !unified_memory;

        if (snap.mem_available_bytes > 0) {
            obs.host_available_bytes = static_cast<uint64_t>(snap.mem_available_bytes);
        }
        if (snap.cgroup_limit_bytes > 0) {
            const uint64_t lim = static_cast<uint64_t>(snap.cgroup_limit_bytes);
            const uint64_t cur = static_cast<uint64_t>(snap.cgroup_current_bytes);
            const uint64_t cg_free = (lim > cur) ? (lim - cur) : 0u;
            const uint64_t inact = static_cast<uint64_t>(snap.cgroup_inactive_file_bytes);
            const uint64_t sum = (cg_free <= std::numeric_limits<uint64_t>::max() - inact)
                ? (cg_free + inact) : std::numeric_limits<uint64_t>::max();
            obs.cgroup_available_bytes = std::min(lim, sum);
        }
        if (obs.host_available_bytes.has_value() || obs.cgroup_available_bytes.has_value() ||
            explicit_host_reserve_bytes > 0) {
            obs.host_floor_bytes = static_cast<uint64_t>(snap.dynamic_os_reserve_bytes(explicit_host_reserve_bytes));
        }
        if (obs.has_discrete_vram) {
            obs.vram_free_bytes  = vram_free;
            obs.vram_floor_bytes = vram_floor;
        }
        if (snap.swap_total_bytes > 0) {
            obs.swap_total_bytes = static_cast<uint64_t>(snap.swap_total_bytes);
            obs.swap_free_bytes  = static_cast<uint64_t>(snap.swap_free_bytes);
        }
        if (snap.swap_breakdown_available) {
            obs.zram_compressed_bytes = static_cast<uint64_t>(snap.zram_compr_bytes);
        }
        return obs;
    }

    std::optional<uint64_t> effective_host_available() const {
        if (host_available_bytes.has_value() && cgroup_available_bytes.has_value()) {
            return std::min(*host_available_bytes, *cgroup_available_bytes);
        }
        if (host_available_bytes.has_value()) { return host_available_bytes; }
        return cgroup_available_bytes;
    }
};

struct ZwaanSequenceResourceContext {
    ZwaanPressureLevel      residual_pressure_band               = ZWAAN_PRESSURE_NORMAL;
    std::optional<uint64_t> residual_swap_delta_bytes            = std::nullopt;
    std::optional<uint64_t> residual_pressure_age_ms             = std::nullopt;
    std::optional<int64_t>  ram_avail_trend_bytes_per_s          = std::nullopt;
    std::optional<int64_t>  vram_free_trend_bytes_per_s          = std::nullopt;
    std::optional<int64_t>  swap_used_trend_bytes_per_s          = std::nullopt;
    std::optional<int64_t>  compressed_mem_used_trend_bytes_per_s = std::nullopt;
    uint64_t                load_count                           = 0;
    uint64_t                unload_count                         = 0;
    uint64_t                failed_alloc_count                   = 0;
    uint64_t                cancel_count                         = 0;
    uint32_t                consecutive_cold_loads               = 0;
    std::optional<uint64_t> last_unload_timestamp_ms             = std::nullopt;
    std::optional<uint64_t> last_model_id_hash                   = std::nullopt;
    std::optional<uint64_t> next_model_id_hash                   = std::nullopt;
    std::optional<double>   allocator_fragmentation_ratio        = std::nullopt;
    std::optional<uint64_t> file_backed_bytes                    = std::nullopt;
    std::optional<uint64_t> anon_bytes                           = std::nullopt;
    std::optional<uint64_t> zram_compressed_bytes                = std::nullopt;
    uint64_t                outstanding_async_transfer_bytes     = 0;
    uint64_t                outstanding_pending_alloc_bytes      = 0;
    uint32_t                outstanding_async_ops                = 0;
    std::optional<uint64_t> last_reclaim_latency_ms              = std::nullopt;
    std::optional<uint64_t> last_recovery_latency_ms             = std::nullopt;
    uint64_t                reclaim_timeout_ms                   = 0;
    std::optional<uint64_t> next_workload_peak_host_bytes        = std::nullopt;
    std::optional<uint64_t> next_workload_peak_vram_bytes        = std::nullopt;
    uint64_t                optional_cache_host_bytes            = 0;
    uint64_t                optional_cache_vram_bytes            = 0;
    uint64_t                reclaimable_engine_host_bytes        = 0;
    uint64_t                reclaimable_engine_vram_bytes        = 0;
};

struct ZwaanCapacityBreakdown {
    std::optional<uint64_t> immediate_host_bytes             = std::nullopt;
    std::optional<uint64_t> post_reclaim_expected_host_bytes = std::nullopt;
    std::optional<uint64_t> immediate_vram_bytes             = std::nullopt;
    std::optional<uint64_t> post_reclaim_expected_vram_bytes = std::nullopt;
    std::optional<uint64_t> host_floor_bytes                 = std::nullopt;
    std::optional<uint64_t> vram_floor_bytes                 = std::nullopt;
    std::optional<uint64_t> required_host_bytes              = std::nullopt;
    std::optional<uint64_t> required_vram_bytes              = std::nullopt;
};

struct ZwaanSequenceBoundaryDecision {
    ZwaanBoundaryEventKind event                           = ZwaanBoundaryEventKind::PreWorkloadAdmit;
    uint64_t               timestamp_ms                    = 0;
    ZwaanSequenceAction    action                          = ZwaanSequenceAction::ProceedNormal;
    ZwaanSequenceReason    reason                          = ZwaanSequenceReason::None;
    ZwaanPressureLevel     pressure_band                   = ZWAAN_PRESSURE_NORMAL;
    ZwaanCapacityBreakdown capacity                        = {};
    uint64_t               suggested_trim_cache_host_bytes = 0;
    uint64_t               suggested_trim_cache_vram_bytes = 0;
    uint64_t               suggested_reclaim_host_bytes    = 0;
    uint64_t               suggested_reclaim_vram_bytes    = 0;
    uint64_t               suggested_defer_ms              = 0;
    bool                   predicted_floor_violation       = false;
    bool                   observed_floor_violation        = false;
    bool                   enforced_limit_active           = false;
    bool                   watchdog_intervention           = false;
    uint64_t               eval_duration_ns                = 0;
    bool                   os_safe_only                    = true;
};

struct ZwaanSequenceLifecycleEvent {
    ZwaanBoundaryEventKind  event         = ZwaanBoundaryEventKind::PreWorkloadAdmit;
    uint64_t                timestamp_ms  = 0;
    std::optional<uint64_t> model_id_hash = std::nullopt;
    bool                    cold_load     = false;
    std::optional<uint64_t> latency_ms    = std::nullopt;
    bool                    failed_alloc  = false;
    bool                    cancelled     = false;
};

struct ZwaanRecoveryOutcomeCounts {
    uint64_t succeeded     = 0;
    uint64_t timed_out     = 0;
    uint64_t failed        = 0;
    uint64_t not_attempted = 0;
};

struct ZwaanBoundaryAuditCounters {
    // 8 explicit observed-vs-enforced D-11 distinctions:
    std::optional<uint64_t>    configured_host_floor_bytes = std::nullopt;
    std::optional<uint64_t>    configured_vram_floor_bytes = std::nullopt;
    uint64_t                   predicted_violations        = 0;
    uint64_t                   observed_violations         = 0;
    uint64_t                   enforced_admission_limits   = 0;
    uint64_t                   watchdog_interventions      = 0;
    uint64_t                   aborted_workloads           = 0;
    ZwaanRecoveryOutcomeCounts recovery_outcomes           = {};
    uint64_t                   unobserved_interval_count   = 0;
    uint64_t                   max_unobserved_interval_ms  = 0;
    uint64_t                   total_unobserved_interval_ms = 0;
    const char *               unobserved_intervals_caveat = zwaan_d11_boundary::kUnobservedIntervalsCaveat;
    uint64_t                   total_boundary_checks       = 0;
    uint64_t                   last_eval_duration_ns       = 0;
    uint64_t                   max_eval_duration_ns        = 0;
    uint64_t                   total_eval_duration_ns      = 0;
    uint64_t                   max_detection_latency_ms    = 0;
};

namespace zwaan_d11_detail {
inline uint64_t sat_add(uint64_t a, uint64_t b) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a <= kMax - b) ? (a + b) : kMax;
}
inline uint64_t sat_sub(uint64_t a, uint64_t b) { return (a > b) ? (a - b) : 0u; }
inline uint64_t deficit(std::optional<uint64_t> req, std::optional<uint64_t> avail) {
    return (req.has_value() && avail.has_value()) ? sat_sub(*req, *avail) : 0u;
}
inline std::optional<int64_t> rate_bytes_per_s(
        std::optional<uint64_t> prev, std::optional<uint64_t> curr, uint64_t dt_ms) {
    if (!prev.has_value() || !curr.has_value() || dt_ms == 0) { return std::nullopt; }
    constexpr int64_t kLo = std::numeric_limits<int64_t>::min() + 1;
    constexpr int64_t kHi = std::numeric_limits<int64_t>::max();
#if defined(__SIZEOF_INT128__)
    const __int128 delta = (static_cast<__int128>(*curr) - static_cast<__int128>(*prev)) * 1000 / static_cast<__int128>(dt_ms);
    if (delta < static_cast<__int128>(kLo)) { return kLo; }
    if (delta > static_cast<__int128>(kHi)) { return kHi; }
    return static_cast<int64_t>(delta);
#else
    const double delta = (static_cast<double>(*curr) - static_cast<double>(*prev)) * 1000.0 / static_cast<double>(dt_ms);
    if (delta <= static_cast<double>(kLo)) { return kLo; }
    if (delta >= static_cast<double>(kHi)) { return kHi; }
    return static_cast<int64_t>(delta);
#endif
}
inline uint64_t scale_for_fragmentation(uint64_t bytes, std::optional<double> frag_ratio) {
    double frag_keep = 1.0;
    if (frag_ratio.has_value() && std::isfinite(*frag_ratio)) {
        frag_keep = 1.0 - (std::clamp(*frag_ratio, 0.0, 1.0) * 0.5);
    }
    const double v = std::floor(static_cast<double>(bytes) * frag_keep);
    if (!(v > 0.0)) { return 0u; }
    constexpr double kMaxU64 = static_cast<double>(std::numeric_limits<uint64_t>::max());
    return v >= kMaxU64 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(v);
}
inline ZwaanCapacityBreakdown compute_capacity(
        const ZwaanBoundaryObservation & obs, const ZwaanSequenceResourceContext & ctx) {
    ZwaanCapacityBreakdown cap{};
    const uint64_t inflight = sat_add(ctx.outstanding_async_transfer_bytes, ctx.outstanding_pending_alloc_bytes);
    auto scale = [&](uint64_t bytes) -> uint64_t {
        return scale_for_fragmentation(bytes, ctx.allocator_fragmentation_ratio);
    };
    if (const auto eff_host = obs.effective_host_available(); eff_host.has_value()) {
        const uint64_t imm = sat_sub(sat_sub(*eff_host, obs.host_floor_bytes.value_or(0u)), inflight);
        cap.immediate_host_bytes = imm;
        cap.post_reclaim_expected_host_bytes = sat_add(
            sat_add(imm, scale(ctx.optional_cache_host_bytes)),
            scale(ctx.reclaimable_engine_host_bytes));
    }
    cap.host_floor_bytes    = obs.host_floor_bytes;
    cap.required_host_bytes = ctx.next_workload_peak_host_bytes;
    if (!obs.is_unified_memory && obs.has_discrete_vram) {
        if (obs.vram_free_bytes.has_value()) {
            const uint64_t imm = sat_sub(*obs.vram_free_bytes, obs.vram_floor_bytes.value_or(0u));
            cap.immediate_vram_bytes = imm;
            cap.post_reclaim_expected_vram_bytes = sat_add(
                sat_add(imm, scale(ctx.optional_cache_vram_bytes)),
                scale(ctx.reclaimable_engine_vram_bytes));
        }
        cap.vram_floor_bytes    = obs.vram_floor_bytes;
        cap.required_vram_bytes = ctx.next_workload_peak_vram_bytes;
    }
    return cap;
}
} // namespace zwaan_d11_detail

class ZwaanSequenceTracker {
public:
    void update_from_observation(const ZwaanBoundaryObservation & obs, ZwaanPressureLevel band) {
        const auto host_avail = obs.effective_host_available();
        const std::optional<uint64_t> vram_free =
            (obs.is_unified_memory || !obs.has_discrete_vram) ? std::nullopt : obs.vram_free_bytes;
        std::optional<uint64_t> swap_used = std::nullopt;
        if (obs.swap_total_bytes.has_value() && obs.swap_free_bytes.has_value()) {
            swap_used = zwaan_d11_detail::sat_sub(*obs.swap_total_bytes, *obs.swap_free_bytes);
        }
        if (last_obs_timestamp_ms_.has_value()) {
            const uint64_t dt_ms = zwaan_d11_detail::sat_sub(obs.timestamp_ms, *last_obs_timestamp_ms_);
            if (dt_ms > 0) {
                unobserved_interval_count_ = zwaan_d11_detail::sat_add(unobserved_interval_count_, 1u);
                max_unobserved_interval_ms_ = std::max(max_unobserved_interval_ms_, dt_ms);
                total_unobserved_interval_ms_ = zwaan_d11_detail::sat_add(total_unobserved_interval_ms_, dt_ms);
                ram_avail_trend_bytes_per_s_ = zwaan_d11_detail::rate_bytes_per_s(last_host_avail_bytes_, host_avail, dt_ms);
                vram_free_trend_bytes_per_s_ = zwaan_d11_detail::rate_bytes_per_s(last_vram_free_bytes_, vram_free, dt_ms);
                swap_used_trend_bytes_per_s_ = zwaan_d11_detail::rate_bytes_per_s(last_swap_used_bytes_, swap_used, dt_ms);
                if (obs.zram_compressed_bytes.has_value()) {
                    compressed_mem_used_trend_bytes_per_s_ = zwaan_d11_detail::rate_bytes_per_s(
                        last_zram_compr_bytes_, obs.zram_compressed_bytes, dt_ms);
                }
            }
        }
        last_obs_timestamp_ms_ = obs.timestamp_ms;
        last_host_avail_bytes_ = host_avail;
        last_vram_free_bytes_  = vram_free;
        last_swap_used_bytes_  = swap_used;
        if (obs.zram_compressed_bytes.has_value()) { last_zram_compr_bytes_ = obs.zram_compressed_bytes; }
        residual_pressure_band_ = band;
        if (obs.swap_delta_bytes.has_value()) { residual_swap_delta_bytes_ = obs.swap_delta_bytes; }
    }

    void record_compressed_mem_bytes(uint64_t timestamp_ms, uint64_t zram_compr_bytes) {
        if (last_obs_timestamp_ms_.has_value()) {
            const uint64_t dt_ms = zwaan_d11_detail::sat_sub(timestamp_ms, *last_obs_timestamp_ms_);
            if (dt_ms > 0) {
                compressed_mem_used_trend_bytes_per_s_ = zwaan_d11_detail::rate_bytes_per_s(
                    last_zram_compr_bytes_, zram_compr_bytes, dt_ms);
            }
        }
        last_zram_compr_bytes_ = zram_compr_bytes;
    }

    void record_lifecycle_event(const ZwaanSequenceLifecycleEvent & ev) {
        switch (ev.event) {
            case ZwaanBoundaryEventKind::PostModelLoad:
                if (ev.failed_alloc) {
                    failed_alloc_count_ = zwaan_d11_detail::sat_add(failed_alloc_count_, 1u);
                } else {
                    load_count_ = zwaan_d11_detail::sat_add(load_count_, 1u);
                    consecutive_cold_loads_ = ev.cold_load
                        ? (consecutive_cold_loads_ == UINT32_MAX ? UINT32_MAX : consecutive_cold_loads_ + 1u) : 0u;
                    if (ev.model_id_hash.has_value()) { last_model_id_hash_ = ev.model_id_hash; }
                }
                break;
            case ZwaanBoundaryEventKind::PostModelUnload:
                unload_count_ = zwaan_d11_detail::sat_add(unload_count_, 1u);
                last_unload_timestamp_ms_ = ev.timestamp_ms;
                if (ev.latency_ms.has_value()) { last_reclaim_latency_ms_ = ev.latency_ms; }
                break;
            case ZwaanBoundaryEventKind::PostReclaim:
                if (ev.latency_ms.has_value()) {
                    last_reclaim_latency_ms_  = ev.latency_ms;
                    last_recovery_latency_ms_ = ev.latency_ms;
                }
                break;
            default:
                if (ev.failed_alloc) {
                    failed_alloc_count_ = zwaan_d11_detail::sat_add(failed_alloc_count_, 1u);
                }
                break;
        }
        if (ev.cancelled) { cancel_count_ = zwaan_d11_detail::sat_add(cancel_count_, 1u); }
    }

    void record_recovery_outcome(bool attempted, bool succeeded, bool timed_out) {
        if (!attempted) {
            recovery_outcomes_.not_attempted = zwaan_d11_detail::sat_add(recovery_outcomes_.not_attempted, 1u);
        } else if (timed_out) {
            recovery_outcomes_.timed_out = zwaan_d11_detail::sat_add(recovery_outcomes_.timed_out, 1u);
        } else if (succeeded) {
            recovery_outcomes_.succeeded = zwaan_d11_detail::sat_add(recovery_outcomes_.succeeded, 1u);
        } else {
            recovery_outcomes_.failed = zwaan_d11_detail::sat_add(recovery_outcomes_.failed, 1u);
        }
    }

    ZwaanSequenceResourceContext enrich_context(const ZwaanSequenceResourceContext & raw) const {
        ZwaanSequenceResourceContext out = raw;
        if (static_cast<int>(out.residual_pressure_band) < static_cast<int>(residual_pressure_band_)) {
            out.residual_pressure_band = residual_pressure_band_;
        }
        if (!out.residual_swap_delta_bytes.has_value()) { out.residual_swap_delta_bytes = residual_swap_delta_bytes_; }
        if (!out.ram_avail_trend_bytes_per_s.has_value()) { out.ram_avail_trend_bytes_per_s = ram_avail_trend_bytes_per_s_; }
        if (!out.vram_free_trend_bytes_per_s.has_value()) { out.vram_free_trend_bytes_per_s = vram_free_trend_bytes_per_s_; }
        if (!out.swap_used_trend_bytes_per_s.has_value()) { out.swap_used_trend_bytes_per_s = swap_used_trend_bytes_per_s_; }
        if (!out.compressed_mem_used_trend_bytes_per_s.has_value()) {
            out.compressed_mem_used_trend_bytes_per_s = compressed_mem_used_trend_bytes_per_s_;
        }
        out.load_count = std::max(out.load_count, load_count_);
        out.unload_count = std::max(out.unload_count, unload_count_);
        out.failed_alloc_count = std::max(out.failed_alloc_count, failed_alloc_count_);
        out.cancel_count = std::max(out.cancel_count, cancel_count_);
        out.consecutive_cold_loads = std::max(out.consecutive_cold_loads, consecutive_cold_loads_);
        if (!out.last_unload_timestamp_ms.has_value()) { out.last_unload_timestamp_ms = last_unload_timestamp_ms_; }
        if (!out.last_model_id_hash.has_value()) { out.last_model_id_hash = last_model_id_hash_; }
        if (!out.last_reclaim_latency_ms.has_value()) { out.last_reclaim_latency_ms = last_reclaim_latency_ms_; }
        if (!out.last_recovery_latency_ms.has_value()) { out.last_recovery_latency_ms = last_recovery_latency_ms_; }
        if (out.reclaim_timeout_ms == 0) { out.reclaim_timeout_ms = zwaan_d11_boundary::kDefaultReclaimTimeoutMs; }
        return out;
    }

    ZwaanSequenceBoundaryDecision evaluate_boundary(
            ZwaanBoundaryEventKind               event,
            const ZwaanBoundaryObservation &     obs,
            const ZwaanSequenceResourceContext & raw_ctx,
            ZwaanPressureLevel                   pressure_band,
            bool                                 hard_floor_breach = false,
            bool                                 explicit_bound_conflict = false) {
        const auto t0 = std::chrono::steady_clock::now();
        const ZwaanSequenceResourceContext ctx = enrich_context(raw_ctx);
        const ZwaanCapacityBreakdown cap = zwaan_d11_detail::compute_capacity(obs, ctx);
        const uint64_t inflight = zwaan_d11_detail::sat_add(
            ctx.outstanding_async_transfer_bytes, ctx.outstanding_pending_alloc_bytes);

        const auto eff_host = obs.effective_host_available();
        const bool host_live_breach = cap.immediate_host_bytes.has_value()
            && eff_host.has_value() && obs.host_floor_bytes.has_value() && (*eff_host < *obs.host_floor_bytes);
        const bool vram_live_breach = !obs.is_unified_memory && obs.has_discrete_vram
            && obs.vram_free_bytes.has_value() && obs.vram_floor_bytes.has_value()
            && (*obs.vram_free_bytes < *obs.vram_floor_bytes);
        const bool observed_violation = hard_floor_breach || host_live_breach || vram_live_breach;

        const uint64_t host_short = zwaan_d11_detail::deficit(cap.required_host_bytes, cap.immediate_host_bytes);
        const uint64_t vram_short = zwaan_d11_detail::deficit(cap.required_vram_bytes, cap.immediate_vram_bytes);
        const uint64_t host_post_short = zwaan_d11_detail::deficit(cap.required_host_bytes, cap.post_reclaim_expected_host_bytes);
        const uint64_t vram_post_short = zwaan_d11_detail::deficit(cap.required_vram_bytes, cap.post_reclaim_expected_vram_bytes);
        const bool predicted_violation = (host_short > 0) || (vram_short > 0);

        const bool neg_trend = (ctx.ram_avail_trend_bytes_per_s.has_value() && *ctx.ram_avail_trend_bytes_per_s < 0)
            || (!obs.is_unified_memory && obs.has_discrete_vram
                && ctx.vram_free_trend_bytes_per_s.has_value() && *ctx.vram_free_trend_bytes_per_s < 0);
        const bool swap_or_zram_rising =
            (ctx.swap_used_trend_bytes_per_s.has_value() && *ctx.swap_used_trend_bytes_per_s > 0) ||
            (ctx.compressed_mem_used_trend_bytes_per_s.has_value() && *ctx.compressed_mem_used_trend_bytes_per_s > 0);
        const bool high_frag = ctx.allocator_fragmentation_ratio.has_value()
            && std::isfinite(*ctx.allocator_fragmentation_ratio)
            && (*ctx.allocator_fragmentation_ratio >= zwaan_d11_boundary::kHighFragmentationThreshold);
        const bool recovery_timed_out = ctx.last_recovery_latency_ms.has_value()
            && (*ctx.last_recovery_latency_ms > ctx.reclaim_timeout_ms);
        const ZwaanPressureLevel effective_band =
            (static_cast<int>(ctx.residual_pressure_band) > static_cast<int>(pressure_band))
                ? ctx.residual_pressure_band : pressure_band;

        ZwaanSequenceBoundaryDecision d{};
        d.event = event;
        d.timestamp_ms = obs.timestamp_ms;
        d.pressure_band = effective_band;
        d.capacity = cap;
        d.predicted_floor_violation = predicted_violation;
        d.observed_floor_violation  = observed_violation;
        d.os_safe_only = true;

        if (explicit_bound_conflict) {
            d.action = ZwaanSequenceAction::RejectWithDiagnostics;
            d.reason = ZwaanSequenceReason::ExplicitBoundConflict;
        } else if (zwaan_boundary_is_admission_gate(event) && recovery_timed_out && effective_band != ZWAAN_PRESSURE_NORMAL) {
            d.action = ZwaanSequenceAction::RejectWithDiagnostics;
            d.reason = ZwaanSequenceReason::RecoveryTimeoutExceeded;
        } else if (host_post_short > 0 || vram_post_short > 0) {
            d.action = ZwaanSequenceAction::RejectWithDiagnostics;
            d.reason = ZwaanSequenceReason::ExceedsPostReclaimCapacity;
        } else if (observed_violation) {
            const bool can_reclaim = ctx.reclaimable_engine_host_bytes > 0 || ctx.optional_cache_host_bytes > 0
                || (!obs.is_unified_memory && (ctx.reclaimable_engine_vram_bytes > 0 || ctx.optional_cache_vram_bytes > 0));
            if (can_reclaim && !recovery_timed_out) {
                d.suggested_trim_cache_host_bytes = ctx.optional_cache_host_bytes;
                d.suggested_reclaim_host_bytes    = ctx.reclaimable_engine_host_bytes;
                if (!obs.is_unified_memory && obs.has_discrete_vram) {
                    d.suggested_trim_cache_vram_bytes = ctx.optional_cache_vram_bytes;
                    d.suggested_reclaim_vram_bytes    = ctx.reclaimable_engine_vram_bytes;
                }
                d.action = ZwaanSequenceAction::ReclaimEngineResources;
                d.reason = ZwaanSequenceReason::HardFloorBreached;
            } else {
                d.action = ZwaanSequenceAction::RejectWithDiagnostics;
                d.reason = ZwaanSequenceReason::HardFloorBreached;
            }
        } else if (zwaan_boundary_is_admission_gate(event) && inflight > 0 && predicted_violation) {
            d.suggested_defer_ms = (effective_band == ZWAAN_PRESSURE_CRITICAL)
                ? zwaan_d11_boundary::kDefaultDeferCriticalMs : zwaan_d11_boundary::kDefaultDeferBaseMs;
            d.action = ZwaanSequenceAction::DeferAdmission;
            d.reason = ZwaanSequenceReason::PendingAsyncInFlight;
        } else if (predicted_violation) {
            const uint64_t eff_opt_host = zwaan_d11_detail::scale_for_fragmentation(
                ctx.optional_cache_host_bytes, ctx.allocator_fragmentation_ratio);
            const uint64_t eff_opt_vram = zwaan_d11_detail::scale_for_fragmentation(
                ctx.optional_cache_vram_bytes, ctx.allocator_fragmentation_ratio);
            const bool cache_covers_host = (host_short <= eff_opt_host);
            const bool cache_covers_vram = obs.is_unified_memory || !obs.has_discrete_vram
                || (vram_short <= eff_opt_vram);
            if (cache_covers_host && cache_covers_vram) {
                d.suggested_trim_cache_host_bytes = host_short;
                d.suggested_trim_cache_vram_bytes = (obs.is_unified_memory || !obs.has_discrete_vram) ? 0u : vram_short;
                d.action = ZwaanSequenceAction::TrimOptionalCaches;
                d.reason = ZwaanSequenceReason::ImmediateTightCacheTrimmable;
            } else {
                d.suggested_trim_cache_host_bytes = std::min(host_short, eff_opt_host);
                d.suggested_reclaim_host_bytes    = zwaan_d11_detail::sat_sub(host_short, d.suggested_trim_cache_host_bytes);
                if (!obs.is_unified_memory && obs.has_discrete_vram) {
                    d.suggested_trim_cache_vram_bytes = std::min(vram_short, eff_opt_vram);
                    d.suggested_reclaim_vram_bytes    = zwaan_d11_detail::sat_sub(vram_short, d.suggested_trim_cache_vram_bytes);
                }
                d.action = ZwaanSequenceAction::ReclaimEngineResources;
                d.reason = ZwaanSequenceReason::ImmediateTightReclaimable;
            }
        } else if (zwaan_boundary_is_admission_gate(event) && effective_band == ZWAAN_PRESSURE_CRITICAL) {
            d.suggested_defer_ms = zwaan_d11_boundary::kDefaultDeferCriticalMs;
            d.action = ZwaanSequenceAction::DeferAdmission;
            d.reason = ZwaanSequenceReason::ResidualPressure;
        } else if (effective_band == ZWAAN_PRESSURE_ELEVATED) {
            d.action = ZwaanSequenceAction::LowerMemoryStrategy;
            d.reason = ZwaanSequenceReason::ImmediateTightLowerStrategy;
        } else if (swap_or_zram_rising) {
            d.action = ZwaanSequenceAction::LowerMemoryStrategy;
            d.reason = ZwaanSequenceReason::SwapOrCompressedTrend;
        } else if (neg_trend) {
            d.action = ZwaanSequenceAction::LowerMemoryStrategy;
            d.reason = ZwaanSequenceReason::NegativeMemoryTrend;
        } else if (high_frag) {
            d.action = ZwaanSequenceAction::LowerMemoryStrategy;
            d.reason = ZwaanSequenceReason::HighFragmentation;
        } else {
            d.action = ZwaanSequenceAction::ProceedNormal;
            d.reason = ZwaanSequenceReason::None;
        }

        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        d.eval_duration_ns = ns > 0 ? static_cast<uint64_t>(ns) : 0u;
        d.enforced_limit_active = (d.action != ZwaanSequenceAction::ProceedNormal);
        d.watchdog_intervention = (d.reason == ZwaanSequenceReason::HardFloorBreached
            || d.reason == ZwaanSequenceReason::RecoveryTimeoutExceeded
            || d.reason == ZwaanSequenceReason::ExceedsPostReclaimCapacity
            || d.reason == ZwaanSequenceReason::ExplicitBoundConflict);

        last_configured_host_floor_ = obs.host_floor_bytes;
        last_configured_vram_floor_ = cap.vram_floor_bytes;
        total_boundary_checks_ = zwaan_d11_detail::sat_add(total_boundary_checks_, 1u);
        last_eval_duration_ns_ = d.eval_duration_ns;
        max_eval_duration_ns_  = std::max(max_eval_duration_ns_, d.eval_duration_ns);
        total_eval_duration_ns_ = zwaan_d11_detail::sat_add(total_eval_duration_ns_, d.eval_duration_ns);
        if (predicted_violation) { predicted_violations_ = zwaan_d11_detail::sat_add(predicted_violations_, 1u); }
        if (observed_violation)  { observed_violations_  = zwaan_d11_detail::sat_add(observed_violations_, 1u); }
        if (d.enforced_limit_active) { enforced_admission_limits_ = zwaan_d11_detail::sat_add(enforced_admission_limits_, 1u); }
        if (d.watchdog_intervention) { watchdog_interventions_ = zwaan_d11_detail::sat_add(watchdog_interventions_, 1u); }
        if (d.action == ZwaanSequenceAction::RejectWithDiagnostics) {
            aborted_workloads_ = zwaan_d11_detail::sat_add(aborted_workloads_, 1u);
        }
        if (observed_violation || predicted_violation) {
            const uint64_t det_ms = last_obs_timestamp_ms_.has_value()
                ? zwaan_d11_detail::sat_sub(obs.timestamp_ms, *last_obs_timestamp_ms_) : 0u;
            max_detection_latency_ms_ = std::max(max_detection_latency_ms_, det_ms);
        }
        return d;
    }

    std::optional<uint64_t> mean_eval_duration_ns() const {
        if (total_boundary_checks_ == 0) { return std::nullopt; }
        return total_eval_duration_ns_ / total_boundary_checks_;
    }

    ZwaanBoundaryAuditCounters audit_counters() const {
        ZwaanBoundaryAuditCounters a{};
        a.configured_host_floor_bytes  = last_configured_host_floor_;
        a.configured_vram_floor_bytes  = last_configured_vram_floor_;
        a.predicted_violations         = predicted_violations_;
        a.observed_violations          = observed_violations_;
        a.enforced_admission_limits    = enforced_admission_limits_;
        a.watchdog_interventions       = watchdog_interventions_;
        a.aborted_workloads            = aborted_workloads_;
        a.recovery_outcomes            = recovery_outcomes_;
        a.unobserved_interval_count    = unobserved_interval_count_;
        a.max_unobserved_interval_ms   = max_unobserved_interval_ms_;
        a.total_unobserved_interval_ms = total_unobserved_interval_ms_;
        a.unobserved_intervals_caveat  = zwaan_d11_boundary::kUnobservedIntervalsCaveat;
        a.total_boundary_checks        = total_boundary_checks_;
        a.last_eval_duration_ns        = last_eval_duration_ns_;
        a.max_eval_duration_ns         = max_eval_duration_ns_;
        a.total_eval_duration_ns       = total_eval_duration_ns_;
        a.max_detection_latency_ms     = max_detection_latency_ms_;
        return a;
    }

    uint64_t load_count() const { return load_count_; }
    uint64_t unload_count() const { return unload_count_; }
    uint64_t failed_alloc_count() const { return failed_alloc_count_; }
    uint64_t cancel_count() const { return cancel_count_; }
    uint32_t consecutive_cold_loads() const { return consecutive_cold_loads_; }
    std::optional<uint64_t> last_reclaim_latency_ms() const { return last_reclaim_latency_ms_; }
    std::optional<uint64_t> last_recovery_latency_ms() const { return last_recovery_latency_ms_; }

private:
    std::optional<uint64_t>    last_obs_timestamp_ms_                = std::nullopt;
    std::optional<uint64_t>    last_host_avail_bytes_                = std::nullopt;
    std::optional<uint64_t>    last_vram_free_bytes_                 = std::nullopt;
    std::optional<uint64_t>    last_swap_used_bytes_                 = std::nullopt;
    std::optional<uint64_t>    last_zram_compr_bytes_                = std::nullopt;
    std::optional<int64_t>     ram_avail_trend_bytes_per_s_          = std::nullopt;
    std::optional<int64_t>     vram_free_trend_bytes_per_s_          = std::nullopt;
    std::optional<int64_t>     swap_used_trend_bytes_per_s_          = std::nullopt;
    std::optional<int64_t>     compressed_mem_used_trend_bytes_per_s_ = std::nullopt;
    ZwaanPressureLevel         residual_pressure_band_               = ZWAAN_PRESSURE_NORMAL;
    std::optional<uint64_t>    residual_swap_delta_bytes_            = std::nullopt;
    uint64_t                   load_count_                           = 0;
    uint64_t                   unload_count_                         = 0;
    uint64_t                   failed_alloc_count_                   = 0;
    uint64_t                   cancel_count_                         = 0;
    uint32_t                   consecutive_cold_loads_               = 0;
    std::optional<uint64_t>    last_unload_timestamp_ms_             = std::nullopt;
    std::optional<uint64_t>    last_model_id_hash_                   = std::nullopt;
    std::optional<uint64_t>    last_reclaim_latency_ms_              = std::nullopt;
    std::optional<uint64_t>    last_recovery_latency_ms_             = std::nullopt;
    std::optional<uint64_t>    last_configured_host_floor_           = std::nullopt;
    std::optional<uint64_t>    last_configured_vram_floor_           = std::nullopt;
    uint64_t                   predicted_violations_                 = 0;
    uint64_t                   observed_violations_                  = 0;
    uint64_t                   enforced_admission_limits_            = 0;
    uint64_t                   watchdog_interventions_               = 0;
    uint64_t                   aborted_workloads_                    = 0;
    ZwaanRecoveryOutcomeCounts recovery_outcomes_                    = {};
    uint64_t                   unobserved_interval_count_            = 0;
    uint64_t                   max_unobserved_interval_ms_           = 0;
    uint64_t                   total_unobserved_interval_ms_         = 0;
    uint64_t                   total_boundary_checks_                = 0;
    uint64_t                   last_eval_duration_ns_                = 0;
    uint64_t                   max_eval_duration_ns_                 = 0;
    uint64_t                   total_eval_duration_ns_               = 0;
    uint64_t                   max_detection_latency_ms_             = 0;
};
