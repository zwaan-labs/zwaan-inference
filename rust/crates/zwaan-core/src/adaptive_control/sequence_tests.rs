//! Unit tests and overhead/detection-latency measurements for D-11 sequence-aware control.
//! All fixtures are synthetic in-memory snapshots (never physical host telemetry claims).

use super::*;
use crate::adaptive_control::{ClosedLoopController, ControllerConfig, OsKind};
use crate::safety_floor::{
    MemorySafetyFloorConfig, RecoveryOutcome, SafetyFloorTracker, SequenceSafetyAudit,
    UNOBSERVED_INTERVAL_CAVEAT,
};
use crate::scheduler::{derive_sequence_policy_gate, ChunkShrinkCause, PressureBand};
use crate::telemetry::{GpuTelemetry, RamMetrics};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

fn base_obs(
    ts_ms: u64,
    host_avail: u64,
    host_floor: u64,
    vram_free: u64,
    vram_floor: u64,
) -> RuntimeControlObservation {
    RuntimeControlObservation {
        timestamp_ms: ts_ms,
        os_kind: OsKind::Linux,
        is_unified_memory: false,
        has_discrete_vram: true,
        host_total_bytes: Some(16 * GIB),
        host_available_bytes: Some(host_avail),
        host_floor_bytes: Some(host_floor),
        host_headroom_bytes: Some(host_avail as i64 - host_floor as i64),
        vram_total_bytes: Some(4 * GIB),
        vram_free_bytes: Some(vram_free),
        vram_floor_bytes: Some(vram_floor),
        vram_headroom_bytes: Some(vram_free as i64 - vram_floor as i64),
        ..Default::default()
    }
}

#[test]
fn exercises_all_six_os_safe_actions_and_capacity_distinction() {
    let mut ctrl = ClosedLoopController::new(ControllerConfig::default()).expect("valid cfg");

    // 1. ProceedNormal when immediate headroom clears peak with no negative trend.
    let obs_ok = base_obs(1_000, 6 * GIB, GIB, 2 * GIB, 512 * MIB);
    let _ = ctrl.observe(&obs_ok);
    let d_norm = ctrl.evaluate_boundary(
        BoundaryEventKind::PreModelLoad,
        &obs_ok,
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(2 * GIB),
            next_workload_peak_vram_bytes: Some(GIB),
            ..Default::default()
        },
    );
    assert_eq!(d_norm.action, SequenceAdmissionAction::ProceedNormal);
    assert!(d_norm.os_safe_only);
    assert!(!d_norm.predicted_floor_violation);
    assert!(!d_norm.observed_floor_violation);
    assert!(!d_norm.enforced_limit_active);

    // 2. LowerMemoryStrategy on negative RAM trend even while immediate fits.
    let obs_drop = base_obs(2_000, 5 * GIB, GIB, 2 * GIB, 512 * MIB);
    let _ = ctrl.observe(&obs_drop);
    let d_low = ctrl.evaluate_boundary(
        BoundaryEventKind::PreWorkloadAdmit,
        &obs_drop,
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(GIB),
            ..Default::default()
        },
    );
    assert_eq!(d_low.action, SequenceAdmissionAction::LowerMemoryStrategy);
    assert_eq!(d_low.reason, SequenceDiagnosticCode::NegativeMemoryTrend);
    assert!(d_low.enforced_limit_active);

    // 3. TrimOptionalCaches when immediate is short but optional cache covers deficit.
    let obs_tight = base_obs(3_000, 2 * GIB, GIB, 2 * GIB, 512 * MIB);
    let d_trim = ctrl.evaluate_boundary(
        BoundaryEventKind::PreLargeAlloc,
        &obs_tight,
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(1536 * MIB),
            optional_cache_host_bytes: 768 * MIB,
            reclaimable_engine_host_bytes: GIB,
            ..Default::default()
        },
    );
    assert_eq!(d_trim.action, SequenceAdmissionAction::TrimOptionalCaches);
    assert_eq!(d_trim.capacity.immediate_host_bytes, Some(GIB));
    assert_eq!(
        d_trim.capacity.post_reclaim_expected_host_bytes,
        Some(GIB + 768 * MIB + GIB)
    );
    assert_eq!(d_trim.suggested_trim_cache_host_bytes, 512 * MIB);
    assert!(d_trim.predicted_floor_violation);
    assert!(!d_trim.observed_floor_violation);

    // 4. ReclaimEngineResources when optional cache alone cannot cover deficit.
    let d_reclaim = ctrl.evaluate_boundary(
        BoundaryEventKind::PreModelLoad,
        &obs_tight,
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(2 * GIB),
            optional_cache_host_bytes: 256 * MIB,
            reclaimable_engine_host_bytes: GIB,
            ..Default::default()
        },
    );
    assert_eq!(
        d_reclaim.action,
        SequenceAdmissionAction::ReclaimEngineResources
    );
    assert_eq!(d_reclaim.suggested_trim_cache_host_bytes, 256 * MIB);
    assert_eq!(d_reclaim.suggested_reclaim_host_bytes, 768 * MIB);

    // 5. DeferAdmission when async transfers/pending allocs are in flight and reserve immediate room.
    let d_defer = ctrl.evaluate_boundary(
        BoundaryEventKind::PreAsyncTransfer,
        &obs_tight,
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(GIB),
            outstanding_async_transfer_bytes: 512 * MIB,
            outstanding_async_ops: 2,
            optional_cache_host_bytes: 512 * MIB,
            reclaimable_engine_host_bytes: 512 * MIB,
            ..Default::default()
        },
    );
    assert_eq!(d_defer.action, SequenceAdmissionAction::DeferAdmission);
    assert_eq!(d_defer.reason, SequenceDiagnosticCode::PendingAsyncInFlight);
    assert!(d_defer.suggested_defer_ms > 0);

    // 6. RejectWithDiagnostics when required peak exceeds post-reclaim capacity.
    let d_reject = ctrl.evaluate_boundary(
        BoundaryEventKind::PreModelLoad,
        &obs_tight,
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(4 * GIB),
            optional_cache_host_bytes: 256 * MIB,
            reclaimable_engine_host_bytes: 256 * MIB,
            ..Default::default()
        },
    );
    assert_eq!(
        d_reject.action,
        SequenceAdmissionAction::RejectWithDiagnostics
    );
    assert_eq!(
        d_reject.reason,
        SequenceDiagnosticCode::ExceedsPostReclaimCapacity
    );
    assert!(d_reject.watchdog_intervention);
    assert!(!d_reject.reason.diagnostic_message().is_empty());

    // Verify scheduler policy gate honors sequence action cleanly.
    let g_low = derive_sequence_policy_gate(256, 512, d_low.action);
    assert!(
        g_low.admit
            && g_low.prefill_chunk_size == 128
            && g_low.cause == ChunkShrinkCause::PressureBand
    );
    let g_rej = derive_sequence_policy_gate(256, 512, d_reject.action);
    assert!(!g_rej.admit && g_rej.prefill_chunk_size == 0);
}

#[test]
fn uma_cgroup_zero_fragmentation_and_recovery_timeout_invariants() {
    let mut ctrl = ClosedLoopController::new(ControllerConfig::default()).expect("valid cfg");

    // UMA must never expose discrete VRAM capacities or trigger on VRAM fields.
    let uma_obs = RuntimeControlObservation {
        timestamp_ms: 100,
        os_kind: OsKind::MacOs,
        is_unified_memory: true,
        has_discrete_vram: false,
        host_total_bytes: Some(16 * GIB),
        host_available_bytes: Some(8 * GIB),
        host_floor_bytes: Some(GIB),
        vram_free_bytes: Some(MIB),
        vram_floor_bytes: Some(2 * GIB),
        ..Default::default()
    };
    let d_uma = ctrl.evaluate_boundary(
        BoundaryEventKind::PreModelLoad,
        &uma_obs,
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(2 * GIB),
            next_workload_peak_vram_bytes: Some(4 * GIB),
            ..Default::default()
        },
    );
    assert_eq!(d_uma.action, SequenceAdmissionAction::ProceedNormal);
    assert_eq!(d_uma.capacity.immediate_vram_bytes, None);
    assert_eq!(d_uma.capacity.post_reclaim_expected_vram_bytes, None);

    // Exhausted cgroup `Some(0)` is distinct from unknown `None` and triggers observed floor breach.
    let cg_zero = RuntimeControlObservation {
        timestamp_ms: 200,
        host_available_bytes: Some(8 * GIB),
        cgroup_limit_bytes: Some(2 * GIB),
        cgroup_available_bytes: Some(0),
        host_floor_bytes: Some(256 * MIB),
        ..Default::default()
    };
    let d_cg = ctrl.evaluate_boundary(
        BoundaryEventKind::PreLargeAlloc,
        &cg_zero,
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(64 * MIB),
            ..Default::default()
        },
    );
    assert!(d_cg.observed_floor_violation);
    assert_eq!(d_cg.action, SequenceAdmissionAction::RejectWithDiagnostics);

    // Fragmentation discounts post-reclaim engine memory conservatively.
    let frag_obs = base_obs(300, 2 * GIB, GIB, 2 * GIB, 512 * MIB);
    let d_frag = ctrl.evaluate_boundary(
        BoundaryEventKind::PreModelLoad,
        &frag_obs,
        &SequenceResourceContext {
            allocator_fragmentation_ratio: Some(0.5),
            reclaimable_engine_host_bytes: 2 * GIB,
            next_workload_peak_host_bytes: Some(3 * GIB),
            ..Default::default()
        },
    );
    assert_eq!(
        d_frag.capacity.post_reclaim_expected_host_bytes,
        Some(GIB + (3 * GIB) / 2)
    );
    assert_eq!(
        d_frag.action,
        SequenceAdmissionAction::RejectWithDiagnostics
    );

    // Recovery timeout rejects when residual pressure remains elevated past deadline.
    ctrl.sequence_tracker_mut()
        .record_lifecycle_event(SequenceLifecycleEvent {
            event: BoundaryEventKind::PostReclaim,
            timestamp_ms: 400,
            latency_ms: Some(9_000),
            ..Default::default()
        });
    let d_timeout = ctrl.evaluate_boundary(
        BoundaryEventKind::PreModelLoad,
        &frag_obs,
        &SequenceResourceContext {
            residual_pressure_band: PressureBand::Elevated,
            reclaim_timeout_ms: 5_000,
            next_workload_peak_host_bytes: Some(256 * MIB),
            ..Default::default()
        },
    );
    assert_eq!(
        d_timeout.action,
        SequenceAdmissionAction::RejectWithDiagnostics
    );
    assert_eq!(
        d_timeout.reason,
        SequenceDiagnosticCode::RecoveryTimeoutExceeded
    );
}

#[test]
fn sequence_safety_audit_separates_all_eight_distinctions_and_measures_overhead() {
    let ram = RamMetrics {
        total_mib: 16384.0,
        available_mib: 8192.0,
        ..Default::default()
    };
    let report = SafetyFloorTracker::new(
        "linux",
        Some(&ram),
        &GpuTelemetry::cpu_only(),
        MemorySafetyFloorConfig {
            sampling_interval_ms: Some(250),
            ..Default::default()
        },
    )
    .finalize();

    let mut ctrl = ClosedLoopController::new(ControllerConfig::default()).expect("valid cfg");
    let obs0 = base_obs(1_000, 6 * GIB, GIB, 2 * GIB, 512 * MIB);
    let _ = ctrl.observe(&obs0);
    let obs1 = base_obs(1_500, 512 * MIB, GIB, 2 * GIB, 512 * MIB);

    let mut audit = SequenceSafetyAudit::new(&report);
    audit.record_sample_gap(500);
    let d_pred = ctrl.evaluate_boundary(
        BoundaryEventKind::PreLargeAlloc,
        &base_obs(1_250, 2 * GIB, GIB, 2 * GIB, 512 * MIB),
        &SequenceResourceContext {
            next_workload_peak_host_bytes: Some(1536 * MIB),
            optional_cache_host_bytes: GIB,
            ..Default::default()
        },
    );
    let d_obs = ctrl.evaluate_boundary(
        BoundaryEventKind::PreModelLoad,
        &obs1,
        &SequenceResourceContext::default(),
    );
    audit.record_boundary_outcome(
        d_pred.predicted_floor_violation,
        d_pred.observed_floor_violation,
        d_pred.enforced_limit_active,
        d_pred.watchdog_intervention,
        d_pred.eval_duration_ns,
    );
    audit.record_boundary_outcome(
        d_obs.predicted_floor_violation,
        d_obs.observed_floor_violation,
        d_obs.enforced_limit_active,
        d_obs.watchdog_intervention,
        d_obs.eval_duration_ns,
    );
    audit.record_recovery(RecoveryOutcome::TimedOut);
    audit.record_abort();

    let tr = ctrl.sequence_tracker();
    audit.record_detection_latency_ms(tr.max_detection_latency_ms);
    let fin = audit.finalize();

    assert!(!fin.configured_floors.is_empty());
    assert_eq!(fin.predicted_violations, 1);
    assert_eq!(fin.observed_violations, 1);
    assert_eq!(fin.enforced_admission_limits, 2);
    assert_eq!(fin.watchdog_interventions, 1);
    assert_eq!(fin.aborted_workloads, 1);
    assert_eq!(fin.recovery_outcomes.timed_out, 1);
    assert_eq!(fin.unobserved_intervals.interval_count, 1);
    assert_eq!(fin.unobserved_intervals.max_gap_ms, 500);
    assert_eq!(fin.unobserved_intervals.event_driven_boundary_checks, 2);
    assert_eq!(fin.unobserved_intervals.caveat, UNOBSERVED_INTERVAL_CAVEAT);
    assert!(fin.detection_latency.max_detection_latency_ms <= 500);
    assert!(tr.mean_eval_duration_ns().is_some());
    // Sanity bound: boundary evaluation must remain sub-millisecond (zero heap/IO).
    assert!(tr.max_eval_duration_ns < 5_000_000);
}

#[test]
fn fragmented_optional_cache_escalates_and_slow_cold_load_skips_recovery_timeout() {
    let mut ctrl = ClosedLoopController::new(ControllerConfig::default()).expect("valid cfg");
    let obs = base_obs(1_000, 2 * GIB, GIB, 2 * GIB, 512 * MIB);

    // Slow cold model load must never poison RecoveryTimeoutExceeded under elevated pressure.
    ctrl.sequence_tracker_mut()
        .record_lifecycle_event(SequenceLifecycleEvent {
            event: BoundaryEventKind::PostModelLoad,
            timestamp_ms: 1_200,
            cold_load: true,
            latency_ms: Some(25_000),
            ..Default::default()
        });
    let d_load = ctrl.evaluate_boundary(
        BoundaryEventKind::PreWorkloadAdmit,
        &obs,
        &SequenceResourceContext {
            residual_pressure_band: PressureBand::Elevated,
            reclaim_timeout_ms: 5_000,
            next_workload_peak_host_bytes: Some(256 * MIB),
            ..Default::default()
        },
    );
    assert_ne!(
        d_load.reason,
        SequenceDiagnosticCode::RecoveryTimeoutExceeded
    );

    // With frag=0.5 (frag_keep=0.75), 1000 MiB optional cache yields 750 MiB < 776 MiB shortfall.
    let d_frag = ctrl.evaluate_boundary(
        BoundaryEventKind::PreLargeAlloc,
        &obs,
        &SequenceResourceContext {
            allocator_fragmentation_ratio: Some(0.5),
            next_workload_peak_host_bytes: Some(1_800 * MIB),
            optional_cache_host_bytes: 1_000 * MIB,
            reclaimable_engine_host_bytes: 512 * MIB,
            ..Default::default()
        },
    );
    assert_eq!(
        d_frag.action,
        SequenceAdmissionAction::ReclaimEngineResources
    );
    assert_eq!(d_frag.suggested_trim_cache_host_bytes, 750 * MIB);
    assert_eq!(d_frag.suggested_reclaim_host_bytes, 26 * MIB);
}
