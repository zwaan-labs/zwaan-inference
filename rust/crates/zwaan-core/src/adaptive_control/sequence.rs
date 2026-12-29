//! D-11 sequence-aware adaptive resource management extending `ClosedLoopController` (Z10B-05b).
//!
//! Zero competing controllers: `SequenceTracker` lives inside `ClosedLoopController` and shares
//! the canonical pressure thresholds from `controller.rs` / `engine/include_internal/zwaan_admission.h`.
//!
//! OS safety invariants:
//! - Zero OS cache drops, swap disabling, `sysctl`/power/turbo edits, or foreign PID kills.
//! - Zero UMA double-counting: discrete VRAM capacities stay `None` on UMA or CPU-only hosts.
//! - Unmeasurable signals stay `None` (never coerced to `0`), while `Some(0)` means exhausted.
//! - Schema `zwaan.d11_boundary.v1` enums (`#[repr(u8)]`) mirror C++ `zwaan_admission.h` 1:1.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::scheduler::PressureBand;

use super::RuntimeControlObservation;

pub const BOUNDARY_CHECK_SCHEMA_VERSION: &str = "zwaan.d11_boundary.v1";
pub const DEFAULT_RECLAIM_TIMEOUT_MS: u64 = 5_000;
pub const HIGH_FRAGMENTATION_THRESHOLD: f64 = 0.35;
pub const DEFAULT_DEFER_BASE_MS: u64 = 250;
pub const DEFAULT_DEFER_CRITICAL_MS: u64 = 1_000;

/// Event-driven boundary where sequence-aware checks execute alongside periodic telemetry.
/// `#[repr(u8)]` matches C++ `ZwaanBoundaryEventKind` 1:1.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryEventKind {
    PreModelLoad = 0,
    PostModelLoad = 1,
    PreModelUnload = 2,
    PostModelUnload = 3,
    PreLargeAlloc = 4,
    PreAsyncTransfer = 5,
    PostReclaim = 6,
    #[default]
    PreWorkloadAdmit = 7,
}

impl BoundaryEventKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PreModelLoad => "pre_model_load",
            Self::PostModelLoad => "post_model_load",
            Self::PreModelUnload => "pre_model_unload",
            Self::PostModelUnload => "post_model_unload",
            Self::PreLargeAlloc => "pre_large_alloc",
            Self::PreAsyncTransfer => "pre_async_transfer",
            Self::PostReclaim => "post_reclaim",
            Self::PreWorkloadAdmit => "pre_workload_admit",
        }
    }

    pub fn is_admission_gate(self) -> bool {
        matches!(
            self,
            Self::PreModelLoad
                | Self::PreLargeAlloc
                | Self::PreAsyncTransfer
                | Self::PreWorkloadAdmit
        )
    }
}

/// Six OS-safe sequence-aware controller actions (D-11 §2).
/// `#[repr(u8)]` matches C++ `ZwaanSequenceAction` 1:1.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SequenceAdmissionAction {
    #[default]
    ProceedNormal = 0,
    LowerMemoryStrategy = 1,
    TrimOptionalCaches = 2,
    DeferAdmission = 3,
    ReclaimEngineResources = 4,
    RejectWithDiagnostics = 5,
}

impl SequenceAdmissionAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ProceedNormal => "proceed_normal",
            Self::LowerMemoryStrategy => "lower_memory_strategy",
            Self::TrimOptionalCaches => "trim_optional_caches",
            Self::DeferAdmission => "defer_admission",
            Self::ReclaimEngineResources => "reclaim_engine_resources",
            Self::RejectWithDiagnostics => "reject_with_diagnostics",
        }
    }

    pub fn admits_immediately(self) -> bool {
        matches!(self, Self::ProceedNormal | Self::LowerMemoryStrategy)
    }
}

/// Actionable diagnostic code paired with every boundary decision.
/// `#[repr(u8)]` matches C++ `ZwaanSequenceReason` 1:1.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SequenceDiagnosticCode {
    #[default]
    None = 0,
    ResidualPressure = 1,
    NegativeMemoryTrend = 2,
    SwapOrCompressedTrend = 3,
    HighFragmentation = 4,
    PendingAsyncInFlight = 5,
    ImmediateTightReclaimable = 6,
    ImmediateTightCacheTrimmable = 7,
    ImmediateTightLowerStrategy = 8,
    RecoveryTimeoutExceeded = 9,
    ExceedsPostReclaimCapacity = 10,
    HardFloorBreached = 11,
    ExplicitBoundConflict = 12,
}

impl SequenceDiagnosticCode {
    pub fn diagnostic_message(self) -> &'static str {
        match self {
            Self::None => "sufficient immediate headroom above safety floors",
            Self::ResidualPressure => "residual memory pressure from prior workload has not cleared",
            Self::NegativeMemoryTrend => "RAM or discrete VRAM headroom is trending downward; select lower-memory strategy",
            Self::SwapOrCompressedTrend => "swap or compressed-memory usage is rising; select lower-memory strategy",
            Self::HighFragmentation => "allocator fragmentation reduces usable headroom; select lower-memory strategy",
            Self::PendingAsyncInFlight => "in-flight async transfers or pending allocations reserve immediate headroom; defer admission",
            Self::ImmediateTightReclaimable => "immediate headroom is insufficient; reclaim engine-owned resources before admission",
            Self::ImmediateTightCacheTrimmable => "immediate headroom is insufficient; trim optional engine caches before admission",
            Self::ImmediateTightLowerStrategy => "headroom is elevated or tight; run with a lower-memory execution strategy",
            Self::RecoveryTimeoutExceeded => "natural resource recovery exceeded reclaim timeout; aborting admission without OS mutations",
            Self::ExceedsPostReclaimCapacity => "predicted workload peak exceeds expected post-reclamation capacity above safety floors",
            Self::HardFloorBreached => "configured hard safety floor breached with insufficient reclaimable engine memory",
            Self::ExplicitBoundConflict => "explicit user bounds conflict with hard safety invariants",
        }
    }
}

/// All 8 D-11 sequence factors captured at a boundary check (zero heap allocations).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SequenceResourceContext {
    // 1. Residual memory pressure from previous workloads.
    pub residual_pressure_band: PressureBand,
    pub residual_swap_delta_bytes: Option<u64>,
    pub residual_pressure_age_ms: Option<u64>,
    // 2. RAM, VRAM, swap, and compressed-memory trends (bytes/sec; explicit sign semantics).
    pub ram_avail_trend_bytes_per_s: Option<i64>,
    pub vram_free_trend_bytes_per_s: Option<i64>,
    pub swap_used_trend_bytes_per_s: Option<i64>,
    pub compressed_mem_used_trend_bytes_per_s: Option<i64>,
    // 3. Model loading and unloading history.
    pub load_count: u64,
    pub unload_count: u64,
    pub failed_alloc_count: u64,
    pub cancel_count: u64,
    pub consecutive_cold_loads: u32,
    pub last_unload_timestamp_ms: Option<u64>,
    pub last_model_id_hash: Option<u64>,
    pub next_model_id_hash: Option<u64>,
    // 4. Allocator fragmentation (0.0..=1.0; `None` when unmeasurable).
    pub allocator_fragmentation_ratio: Option<f64>,
    // 5. File-backed versus anonymous memory residency (plus actual zram compressed RAM).
    pub file_backed_bytes: Option<u64>,
    pub anon_bytes: Option<u64>,
    pub zram_compressed_bytes: Option<u64>,
    // 6. Outstanding asynchronous transfers and pending allocations.
    pub outstanding_async_transfer_bytes: u64,
    pub outstanding_pending_alloc_bytes: u64,
    pub outstanding_async_ops: u32,
    // 7. Resource reclamation and recovery latency.
    pub last_reclaim_latency_ms: Option<u64>,
    pub last_recovery_latency_ms: Option<u64>,
    pub reclaim_timeout_ms: u64,
    // 8. Predicted peak resource requirements + engine-owned reclaimable pools.
    pub next_workload_peak_host_bytes: Option<u64>,
    pub next_workload_peak_vram_bytes: Option<u64>,
    pub optional_cache_host_bytes: u64,
    pub optional_cache_vram_bytes: u64,
    pub reclaimable_engine_host_bytes: u64,
    pub reclaimable_engine_vram_bytes: u64,
}

/// Immediate vs post-reclamation expected capacity above configured safety floors (D-11 §1).
/// Discrete VRAM fields stay `None` on UMA or CPU-only hosts (zero double-counting).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapacityBreakdown {
    pub immediate_host_bytes: Option<u64>,
    pub post_reclaim_expected_host_bytes: Option<u64>,
    pub immediate_vram_bytes: Option<u64>,
    pub post_reclaim_expected_vram_bytes: Option<u64>,
    pub host_floor_bytes: Option<u64>,
    pub vram_floor_bytes: Option<u64>,
    pub required_host_bytes: Option<u64>,
    pub required_vram_bytes: Option<u64>,
}

/// Result of an event-driven D-11 boundary evaluation (observed vs enforced kept explicit).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequenceBoundaryDecision {
    pub event: BoundaryEventKind,
    pub timestamp_ms: u64,
    pub action: SequenceAdmissionAction,
    pub reason: SequenceDiagnosticCode,
    pub pressure_band: PressureBand,
    pub capacity: CapacityBreakdown,
    pub suggested_trim_cache_host_bytes: u64,
    pub suggested_trim_cache_vram_bytes: u64,
    pub suggested_reclaim_host_bytes: u64,
    pub suggested_reclaim_vram_bytes: u64,
    pub suggested_defer_ms: u64,
    pub predicted_floor_violation: bool,
    pub observed_floor_violation: bool,
    pub enforced_limit_active: bool,
    pub watchdog_intervention: bool,
    pub eval_duration_ns: u64,
    /// Invariant flag: always `true` (never drops OS caches, disables swap, edits sysctl, or kills foreign PIDs).
    pub os_safe_only: bool,
}

/// Lifecycle transition input recorded into `SequenceTracker`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequenceLifecycleEvent {
    pub event: BoundaryEventKind,
    pub timestamp_ms: u64,
    pub model_id_hash: Option<u64>,
    pub cold_load: bool,
    pub latency_ms: Option<u64>,
    pub failed_alloc: bool,
    pub cancelled: bool,
}

/// Zero-allocation history/trend state embedded directly inside `ClosedLoopController`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequenceTracker {
    last_obs_timestamp_ms: Option<u64>,
    last_host_avail_bytes: Option<u64>,
    last_vram_free_bytes: Option<u64>,
    last_swap_used_bytes: Option<u64>,
    last_zram_compr_bytes: Option<u64>,
    pub ram_avail_trend_bytes_per_s: Option<i64>,
    pub vram_free_trend_bytes_per_s: Option<i64>,
    pub swap_used_trend_bytes_per_s: Option<i64>,
    pub compressed_mem_used_trend_bytes_per_s: Option<i64>,
    pub residual_pressure_band: PressureBand,
    pub residual_swap_delta_bytes: Option<u64>,
    pub load_count: u64,
    pub unload_count: u64,
    pub failed_alloc_count: u64,
    pub cancel_count: u64,
    pub consecutive_cold_loads: u32,
    pub last_unload_timestamp_ms: Option<u64>,
    pub last_model_id_hash: Option<u64>,
    pub last_reclaim_latency_ms: Option<u64>,
    pub last_recovery_latency_ms: Option<u64>,
    pub unobserved_interval_count: u64,
    pub max_unobserved_interval_ms: u64,
    pub total_unobserved_interval_ms: u64,
    pub total_boundary_checks: u64,
    pub last_eval_duration_ns: u64,
    pub max_eval_duration_ns: u64,
    pub total_eval_duration_ns: u64,
    pub last_detection_latency_ms: Option<u64>,
    pub max_detection_latency_ms: u64,
}

impl SequenceTracker {
    /// Update rolling memory trends and unobserved sampling interval gaps from one observation.
    pub fn update_from_observation(&mut self, obs: &RuntimeControlObservation, band: PressureBand) {
        let host_avail = effective_host_available(obs);
        let vram_free = if obs.is_unified_memory || !obs.has_discrete_vram {
            None
        } else {
            obs.vram_free_bytes
        };
        let swap_used = obs
            .pressure
            .linux_swap_total_bytes
            .zip(obs.pressure.linux_swap_free_bytes)
            .map(|(tot, free)| tot.saturating_sub(free));

        if let Some(prev_ts) = self.last_obs_timestamp_ms {
            let dt_ms = obs.timestamp_ms.saturating_sub(prev_ts);
            if dt_ms > 0 {
                self.unobserved_interval_count = self.unobserved_interval_count.saturating_add(1);
                self.max_unobserved_interval_ms = self.max_unobserved_interval_ms.max(dt_ms);
                self.total_unobserved_interval_ms =
                    self.total_unobserved_interval_ms.saturating_add(dt_ms);
                self.ram_avail_trend_bytes_per_s =
                    rate_bytes_per_s(self.last_host_avail_bytes, host_avail, dt_ms);
                self.vram_free_trend_bytes_per_s =
                    rate_bytes_per_s(self.last_vram_free_bytes, vram_free, dt_ms);
                self.swap_used_trend_bytes_per_s =
                    rate_bytes_per_s(self.last_swap_used_bytes, swap_used, dt_ms);
            }
        }

        self.last_obs_timestamp_ms = Some(obs.timestamp_ms);
        self.last_host_avail_bytes = host_avail;
        self.last_vram_free_bytes = vram_free;
        self.last_swap_used_bytes = swap_used;
        self.residual_pressure_band = band;
        if let Some(d) = obs.pressure.linux_swap_delta_bytes {
            self.residual_swap_delta_bytes = Some(d);
        }
    }

    /// Update compressed-memory (zram) trend when measured separately from `/proc/meminfo`.
    pub fn record_compressed_mem_bytes(&mut self, timestamp_ms: u64, zram_compr_bytes: u64) {
        if let Some(prev_ts) = self.last_obs_timestamp_ms {
            let dt_ms = timestamp_ms.saturating_sub(prev_ts);
            if dt_ms > 0 {
                self.compressed_mem_used_trend_bytes_per_s =
                    rate_bytes_per_s(self.last_zram_compr_bytes, Some(zram_compr_bytes), dt_ms);
            }
        }
        self.last_zram_compr_bytes = Some(zram_compr_bytes);
    }

    /// Record load/unload/cancel/alloc-failure/reclaim lifecycle history into the tracker.
    pub fn record_lifecycle_event(&mut self, ev: SequenceLifecycleEvent) {
        match ev.event {
            BoundaryEventKind::PostModelLoad => {
                if ev.failed_alloc {
                    self.failed_alloc_count = self.failed_alloc_count.saturating_add(1);
                } else {
                    self.load_count = self.load_count.saturating_add(1);
                    if ev.cold_load {
                        self.consecutive_cold_loads = self.consecutive_cold_loads.saturating_add(1);
                    } else {
                        self.consecutive_cold_loads = 0;
                    }
                    if ev.model_id_hash.is_some() {
                        self.last_model_id_hash = ev.model_id_hash;
                    }
                }
            }
            BoundaryEventKind::PostModelUnload => {
                self.unload_count = self.unload_count.saturating_add(1);
                self.last_unload_timestamp_ms = Some(ev.timestamp_ms);
                if let Some(lat) = ev.latency_ms {
                    self.last_reclaim_latency_ms = Some(lat);
                }
            }
            BoundaryEventKind::PostReclaim => {
                if let Some(lat) = ev.latency_ms {
                    self.last_reclaim_latency_ms = Some(lat);
                    self.last_recovery_latency_ms = Some(lat);
                }
            }
            _ => {
                if ev.failed_alloc {
                    self.failed_alloc_count = self.failed_alloc_count.saturating_add(1);
                }
            }
        }
        if ev.cancelled {
            self.cancel_count = self.cancel_count.saturating_add(1);
        }
    }

    /// Fill missing context history/trend fields from tracked state without overriding caller inputs.
    pub fn enrich_context(&self, ctx: &SequenceResourceContext) -> SequenceResourceContext {
        let mut out = *ctx;
        if (out.residual_pressure_band as u8) < (self.residual_pressure_band as u8) {
            out.residual_pressure_band = self.residual_pressure_band;
        }
        out.residual_swap_delta_bytes = out
            .residual_swap_delta_bytes
            .or(self.residual_swap_delta_bytes);
        out.ram_avail_trend_bytes_per_s = out
            .ram_avail_trend_bytes_per_s
            .or(self.ram_avail_trend_bytes_per_s);
        out.vram_free_trend_bytes_per_s = out
            .vram_free_trend_bytes_per_s
            .or(self.vram_free_trend_bytes_per_s);
        out.swap_used_trend_bytes_per_s = out
            .swap_used_trend_bytes_per_s
            .or(self.swap_used_trend_bytes_per_s);
        out.compressed_mem_used_trend_bytes_per_s = out
            .compressed_mem_used_trend_bytes_per_s
            .or(self.compressed_mem_used_trend_bytes_per_s);
        out.load_count = out.load_count.max(self.load_count);
        out.unload_count = out.unload_count.max(self.unload_count);
        out.failed_alloc_count = out.failed_alloc_count.max(self.failed_alloc_count);
        out.cancel_count = out.cancel_count.max(self.cancel_count);
        out.consecutive_cold_loads = out.consecutive_cold_loads.max(self.consecutive_cold_loads);
        out.last_unload_timestamp_ms = out
            .last_unload_timestamp_ms
            .or(self.last_unload_timestamp_ms);
        out.last_model_id_hash = out.last_model_id_hash.or(self.last_model_id_hash);
        out.last_reclaim_latency_ms = out.last_reclaim_latency_ms.or(self.last_reclaim_latency_ms);
        out.last_recovery_latency_ms = out
            .last_recovery_latency_ms
            .or(self.last_recovery_latency_ms);
        if out.reclaim_timeout_ms == 0 {
            out.reclaim_timeout_ms = DEFAULT_RECLAIM_TIMEOUT_MS;
        }
        out
    }

    /// Evaluate a single event-driven boundary check and record monitoring overhead + detection latency.
    pub(crate) fn evaluate_boundary(
        &mut self,
        event: BoundaryEventKind,
        obs: &RuntimeControlObservation,
        raw_ctx: &SequenceResourceContext,
        pressure_band: PressureBand,
        hard_floor_breach: bool,
        explicit_bound_conflict: bool,
    ) -> SequenceBoundaryDecision {
        let t0 = Instant::now();
        let ctx = self.enrich_context(raw_ctx);
        let cap = compute_capacity_breakdown(obs, &ctx);
        let inflight = ctx
            .outstanding_async_transfer_bytes
            .saturating_add(ctx.outstanding_pending_alloc_bytes);

        let host_live_breach = cap.immediate_host_bytes.is_some()
            && effective_host_available(obs)
                .zip(obs.host_floor_bytes)
                .is_some_and(|(a, f)| a < f);
        let vram_live_breach = !obs.is_unified_memory
            && obs.has_discrete_vram
            && obs
                .vram_free_bytes
                .zip(obs.vram_floor_bytes)
                .is_some_and(|(a, f)| a < f);
        let observed_floor_violation = hard_floor_breach || host_live_breach || vram_live_breach;

        let host_short = deficit(cap.required_host_bytes, cap.immediate_host_bytes);
        let vram_short = deficit(cap.required_vram_bytes, cap.immediate_vram_bytes);
        let host_post_short = deficit(
            cap.required_host_bytes,
            cap.post_reclaim_expected_host_bytes,
        );
        let vram_post_short = deficit(
            cap.required_vram_bytes,
            cap.post_reclaim_expected_vram_bytes,
        );
        let predicted_floor_violation = host_short > 0 || vram_short > 0;

        let neg_trend = ctx.ram_avail_trend_bytes_per_s.is_some_and(|t| t < 0)
            || (!obs.is_unified_memory
                && obs.has_discrete_vram
                && ctx.vram_free_trend_bytes_per_s.is_some_and(|t| t < 0));
        let swap_or_zram_rising = ctx.swap_used_trend_bytes_per_s.is_some_and(|t| t > 0)
            || ctx
                .compressed_mem_used_trend_bytes_per_s
                .is_some_and(|t| t > 0);
        let high_frag = ctx
            .allocator_fragmentation_ratio
            .filter(|f| f.is_finite())
            .is_some_and(|f| f >= HIGH_FRAGMENTATION_THRESHOLD);
        let recovery_timed_out = ctx
            .last_recovery_latency_ms
            .is_some_and(|lat| lat > ctx.reclaim_timeout_ms);
        let effective_band = if (ctx.residual_pressure_band as u8) > (pressure_band as u8) {
            ctx.residual_pressure_band
        } else {
            pressure_band
        };

        let mut suggested_trim_cache_host = 0u64;
        let mut suggested_trim_cache_vram = 0u64;
        let mut suggested_reclaim_host = 0u64;
        let mut suggested_reclaim_vram = 0u64;
        let mut suggested_defer_ms = 0u64;

        let (action, reason) = if explicit_bound_conflict {
            (
                SequenceAdmissionAction::RejectWithDiagnostics,
                SequenceDiagnosticCode::ExplicitBoundConflict,
            )
        } else if event.is_admission_gate()
            && recovery_timed_out
            && effective_band != PressureBand::Normal
        {
            (
                SequenceAdmissionAction::RejectWithDiagnostics,
                SequenceDiagnosticCode::RecoveryTimeoutExceeded,
            )
        } else if host_post_short > 0 || vram_post_short > 0 {
            (
                SequenceAdmissionAction::RejectWithDiagnostics,
                SequenceDiagnosticCode::ExceedsPostReclaimCapacity,
            )
        } else if observed_floor_violation {
            let can_reclaim = ctx.reclaimable_engine_host_bytes > 0
                || ctx.optional_cache_host_bytes > 0
                || (!obs.is_unified_memory
                    && (ctx.reclaimable_engine_vram_bytes > 0
                        || ctx.optional_cache_vram_bytes > 0));
            if can_reclaim && !recovery_timed_out {
                suggested_trim_cache_host = ctx.optional_cache_host_bytes;
                suggested_reclaim_host = ctx.reclaimable_engine_host_bytes;
                if !obs.is_unified_memory && obs.has_discrete_vram {
                    suggested_trim_cache_vram = ctx.optional_cache_vram_bytes;
                    suggested_reclaim_vram = ctx.reclaimable_engine_vram_bytes;
                }
                (
                    SequenceAdmissionAction::ReclaimEngineResources,
                    SequenceDiagnosticCode::HardFloorBreached,
                )
            } else {
                (
                    SequenceAdmissionAction::RejectWithDiagnostics,
                    SequenceDiagnosticCode::HardFloorBreached,
                )
            }
        } else if event.is_admission_gate() && inflight > 0 && predicted_floor_violation {
            suggested_defer_ms = if effective_band == PressureBand::Critical {
                DEFAULT_DEFER_CRITICAL_MS
            } else {
                DEFAULT_DEFER_BASE_MS
            };
            (
                SequenceAdmissionAction::DeferAdmission,
                SequenceDiagnosticCode::PendingAsyncInFlight,
            )
        } else if predicted_floor_violation {
            let eff_opt_host = scale_for_fragmentation(
                ctx.optional_cache_host_bytes,
                ctx.allocator_fragmentation_ratio,
            );
            let eff_opt_vram = scale_for_fragmentation(
                ctx.optional_cache_vram_bytes,
                ctx.allocator_fragmentation_ratio,
            );
            let cache_covers_host = host_short <= eff_opt_host;
            let cache_covers_vram =
                obs.is_unified_memory || !obs.has_discrete_vram || vram_short <= eff_opt_vram;
            if cache_covers_host && cache_covers_vram {
                suggested_trim_cache_host = host_short;
                suggested_trim_cache_vram = if obs.is_unified_memory || !obs.has_discrete_vram {
                    0
                } else {
                    vram_short
                };
                (
                    SequenceAdmissionAction::TrimOptionalCaches,
                    SequenceDiagnosticCode::ImmediateTightCacheTrimmable,
                )
            } else {
                suggested_trim_cache_host = host_short.min(eff_opt_host);
                suggested_reclaim_host = host_short.saturating_sub(suggested_trim_cache_host);
                if !obs.is_unified_memory && obs.has_discrete_vram {
                    suggested_trim_cache_vram = vram_short.min(eff_opt_vram);
                    suggested_reclaim_vram = vram_short.saturating_sub(suggested_trim_cache_vram);
                }
                (
                    SequenceAdmissionAction::ReclaimEngineResources,
                    SequenceDiagnosticCode::ImmediateTightReclaimable,
                )
            }
        } else if event.is_admission_gate() && effective_band == PressureBand::Critical {
            suggested_defer_ms = DEFAULT_DEFER_CRITICAL_MS;
            (
                SequenceAdmissionAction::DeferAdmission,
                SequenceDiagnosticCode::ResidualPressure,
            )
        } else if effective_band == PressureBand::Elevated {
            (
                SequenceAdmissionAction::LowerMemoryStrategy,
                SequenceDiagnosticCode::ImmediateTightLowerStrategy,
            )
        } else if swap_or_zram_rising {
            (
                SequenceAdmissionAction::LowerMemoryStrategy,
                SequenceDiagnosticCode::SwapOrCompressedTrend,
            )
        } else if neg_trend {
            (
                SequenceAdmissionAction::LowerMemoryStrategy,
                SequenceDiagnosticCode::NegativeMemoryTrend,
            )
        } else if high_frag {
            (
                SequenceAdmissionAction::LowerMemoryStrategy,
                SequenceDiagnosticCode::HighFragmentation,
            )
        } else {
            (
                SequenceAdmissionAction::ProceedNormal,
                SequenceDiagnosticCode::None,
            )
        };

        let eval_duration_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.total_boundary_checks = self.total_boundary_checks.saturating_add(1);
        self.last_eval_duration_ns = eval_duration_ns;
        self.max_eval_duration_ns = self.max_eval_duration_ns.max(eval_duration_ns);
        self.total_eval_duration_ns = self.total_eval_duration_ns.saturating_add(eval_duration_ns);

        if observed_floor_violation || predicted_floor_violation {
            let det_ms = self
                .last_obs_timestamp_ms
                .map_or(0, |prev| obs.timestamp_ms.saturating_sub(prev));
            self.last_detection_latency_ms = Some(det_ms);
            self.max_detection_latency_ms = self.max_detection_latency_ms.max(det_ms);
        }

        let enforced_limit_active = action != SequenceAdmissionAction::ProceedNormal;
        let watchdog_intervention = matches!(
            reason,
            SequenceDiagnosticCode::HardFloorBreached
                | SequenceDiagnosticCode::RecoveryTimeoutExceeded
                | SequenceDiagnosticCode::ExceedsPostReclaimCapacity
                | SequenceDiagnosticCode::ExplicitBoundConflict
        );

        SequenceBoundaryDecision {
            event,
            timestamp_ms: obs.timestamp_ms,
            action,
            reason,
            pressure_band: effective_band,
            capacity: cap,
            suggested_trim_cache_host_bytes: suggested_trim_cache_host,
            suggested_trim_cache_vram_bytes: suggested_trim_cache_vram,
            suggested_reclaim_host_bytes: suggested_reclaim_host,
            suggested_reclaim_vram_bytes: suggested_reclaim_vram,
            suggested_defer_ms,
            predicted_floor_violation,
            observed_floor_violation,
            enforced_limit_active,
            watchdog_intervention,
            eval_duration_ns,
            os_safe_only: true,
        }
    }

    pub fn mean_eval_duration_ns(&self) -> Option<u64> {
        (self.total_boundary_checks > 0)
            .then(|| self.total_eval_duration_ns / self.total_boundary_checks)
    }
}

fn scale_for_fragmentation(bytes: u64, frag_ratio: Option<f64>) -> u64 {
    let frag_keep = frag_ratio
        .filter(|f| f.is_finite())
        .map_or(1.0, |f| 1.0 - (f.clamp(0.0, 1.0) * 0.5));
    ((bytes as f64) * frag_keep).floor().max(0.0) as u64
}

fn compute_capacity_breakdown(
    obs: &RuntimeControlObservation,
    ctx: &SequenceResourceContext,
) -> CapacityBreakdown {
    let inflight = ctx
        .outstanding_async_transfer_bytes
        .saturating_add(ctx.outstanding_pending_alloc_bytes);
    let scale = |bytes: u64| scale_for_fragmentation(bytes, ctx.allocator_fragmentation_ratio);

    let immediate_host_bytes = effective_host_available(obs).map(|avail| {
        let floor = obs.host_floor_bytes.unwrap_or(0);
        avail.saturating_sub(floor).saturating_sub(inflight)
    });
    let post_reclaim_expected_host_bytes = immediate_host_bytes.map(|imm| {
        imm.saturating_add(scale(ctx.optional_cache_host_bytes))
            .saturating_add(scale(ctx.reclaimable_engine_host_bytes))
    });

    let (
        immediate_vram_bytes,
        post_reclaim_expected_vram_bytes,
        vram_floor_bytes,
        required_vram_bytes,
    ) = if obs.is_unified_memory || !obs.has_discrete_vram {
        (None, None, None, None)
    } else {
        let imm = obs.vram_free_bytes.map(|free| {
            let floor = obs.vram_floor_bytes.unwrap_or(0);
            free.saturating_sub(floor)
        });
        let post = imm.map(|i| {
            i.saturating_add(scale(ctx.optional_cache_vram_bytes))
                .saturating_add(scale(ctx.reclaimable_engine_vram_bytes))
        });
        (
            imm,
            post,
            obs.vram_floor_bytes,
            ctx.next_workload_peak_vram_bytes,
        )
    };

    CapacityBreakdown {
        immediate_host_bytes,
        post_reclaim_expected_host_bytes,
        immediate_vram_bytes,
        post_reclaim_expected_vram_bytes,
        host_floor_bytes: obs.host_floor_bytes,
        vram_floor_bytes,
        required_host_bytes: ctx.next_workload_peak_host_bytes,
        required_vram_bytes,
    }
}

fn effective_host_available(obs: &RuntimeControlObservation) -> Option<u64> {
    match (obs.host_available_bytes, obs.cgroup_available_bytes) {
        (Some(h), Some(c)) => Some(h.min(c)),
        (Some(h), None) => Some(h),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

fn deficit(required: Option<u64>, available: Option<u64>) -> u64 {
    match (required, available) {
        (Some(req), Some(avail)) => req.saturating_sub(avail),
        _ => 0,
    }
}

fn rate_bytes_per_s(prev: Option<u64>, curr: Option<u64>, dt_ms: u64) -> Option<i64> {
    let (p, c) = (prev?, curr?);
    if dt_ms == 0 {
        return None;
    }
    let delta = (c as i128 - p as i128) * 1000 / (dt_ms as i128);
    Some(delta.clamp((i64::MIN + 1) as i128, i64::MAX as i128) as i64)
}

#[cfg(test)]
#[path = "sequence_tests.rs"]
mod sequence_tests;
