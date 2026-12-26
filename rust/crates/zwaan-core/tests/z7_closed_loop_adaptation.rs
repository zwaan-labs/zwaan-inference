//! Z7.5 closed-loop resource adaptation validation suite.
//!
//! IMPORTANT: Every hardware/OS profile in this file is a **synthetic_test** fixture constructed
//! in memory to verify hysteresis, anti-oscillation, cross-OS signal separation, UMA hygiene,
//! explicit-override precedence, cache quantization/cooldown, ring wrapping, and end-to-end
//! `ClosedLoopController -> SafetyFloorHeadroom -> Scheduler` integration.
//! None of the results below are physical GPU benchmarks or OS telemetry measurements.

use std::sync::Arc;

#[path = "common/z7_adaptive_mock.rs"]
mod mock;
use mock::AdaptiveMockEngine;

use zwaan_core::adaptive_control::{
    ClosedLoopController, ControllerConfig, ExplicitControlBounds, HardFloorBreachReason, OsKind,
    PercentileSummary, RuntimeControlExtras, RuntimeControlObservation, TriggerSignal,
};
use zwaan_core::engine::SamplingExParams;
use zwaan_core::hw_discovery::gpu::GpuBackendKind;
use zwaan_core::safety_floor::{MemorySafetyFloorConfig, SafetyFloorTracker};
use zwaan_core::scheduler::{
    DecisionReason, PressureBand, RequestSpec, SafetyFloorHeadroom, Scheduler, SchedulerConfig,
    SchedulerEvent, SchedulerSnapshot, SyncChannelSink,
};
use zwaan_core::telemetry::{
    parse_proc_io_read_bytes, parse_proc_stat_majflt, CpuFeatures, GpuTelemetry, HostTelemetry,
    RamMetrics,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

fn synthetic_cpu() -> CpuFeatures {
    CpuFeatures {
        logical_cores: 16,
        physical_cores_est: 8,
        avx2: true,
        avx512f: false,
        avx512vnni: false,
        neon: false,
        supports_repack_q4_0: true,
        model_name: "synthetic_cpu".into(),
    }
}

fn synthetic_ram(
    total_mib: f64,
    avail_mib: f64,
    swap_tot_mib: f64,
    swap_free_mib: f64,
) -> RamMetrics {
    RamMetrics {
        total_mib,
        available_mib: avail_mib,
        used_mib: (total_mib - avail_mib).max(0.0),
        total_gib: total_mib / 1024.0,
        used_gib: (total_mib - avail_mib).max(0.0) / 1024.0,
        swap_total_mib: swap_tot_mib,
        swap_free_mib,
        ..Default::default()
    }
}

fn synthetic_obs(timestamp_ms: u64, host_avail: u64, host_floor: u64) -> RuntimeControlObservation {
    RuntimeControlObservation {
        timestamp_ms,
        os_kind: OsKind::Linux,
        is_unified_memory: false,
        has_discrete_vram: true,
        host_total_bytes: Some(16 * GIB),
        host_available_bytes: Some(host_avail),
        host_floor_bytes: Some(host_floor),
        host_headroom_bytes: Some(host_avail as i64 - host_floor as i64),
        vram_total_bytes: Some(4 * GIB),
        vram_free_bytes: Some(1024 * MIB),
        vram_floor_bytes: Some(256 * MIB),
        vram_headroom_bytes: Some(768 * MIB as i64),
        ..Default::default()
    }
}

fn req_spec(prompt_len: usize, max_tokens: u32) -> RequestSpec {
    RequestSpec::new(
        (1..=prompt_len as i32).collect(),
        SamplingExParams::default(),
        max_tokens,
    )
}

#[test]
fn synthetic_test_hysteresis_prevents_oscillation_and_recovers_one_band_at_a_time() {
    let cfg = ControllerConfig {
        base_max_active_seqs: 8,
        base_prefill_chunk_size: 256,
        base_max_batch_tokens: 512,
        base_n_ubatch: 512,
        critical_to_elevated_dwell_ms: 5_000,
        elevated_to_normal_dwell_ms: 3_000,
        min_healthy_samples_to_recover: 3,
        ..Default::default()
    };
    let mut ctrl = ClosedLoopController::new(cfg).expect("valid config");

    // 1. Healthy baseline at t=0 -> Normal.
    let mut obs = synthetic_obs(0, 4 * GIB, 512 * MIB);
    obs.pressure.psi_some_avg10 = Some(2.0);
    obs.pressure.psi_full_avg10 = Some(0.5);
    let a0 = ctrl.observe(&obs);
    assert_eq!(a0.pressure_band, PressureBand::Normal);
    assert!(a0.admit_new_requests);
    assert_eq!(a0.admission_concurrency_cap, 8);
    assert_eq!(a0.prefill_chunk_size, 256);

    // 2. Immediate shed-fast escalation into Elevated on PSI some=16.0 (>= 15.0).
    obs.timestamp_ms = 100;
    obs.pressure.psi_some_avg10 = Some(16.0);
    let a1 = ctrl.observe(&obs);
    assert_eq!(a1.pressure_band, PressureBand::Elevated);
    assert_eq!(a1.trigger_signal, TriggerSignal::LinuxPsiSome);
    assert!(a1.admit_new_requests);
    assert_eq!(a1.admission_concurrency_cap, 4);
    assert!(a1.prefill_chunk_size < 256);
    assert!(a1.cache_budget.retention_frozen);

    // 3. Sawtooth PSI oscillating strictly inside the deadband (10.5..=14.5) must NOT flap back to Normal.
    for i in 0..20 {
        obs.timestamp_ms = 1_000 + i * 500;
        obs.pressure.psi_some_avg10 = Some(if i % 2 == 0 { 10.5 } else { 14.5 });
        let a = ctrl.observe(&obs);
        assert_eq!(
            a.pressure_band,
            PressureBand::Elevated,
            "sawtooth inside hysteresis gap must stay Elevated at t={}",
            obs.timestamp_ms
        );
    }
    assert_eq!(
        ctrl.transitions().len(),
        1,
        "zero flapping transitions allowed"
    );

    // 4. Hard spike enters Critical immediately (shed fast, zero dwell).
    obs.timestamp_ms = 12_000;
    obs.pressure.psi_full_avg10 = Some(18.0);
    obs.vram_free_bytes = Some(200 * MIB); // < 256 MiB floor
    obs.vram_headroom_bytes = Some(-56 * MIB as i64);
    let ac = ctrl.observe(&obs);
    assert_eq!(ac.pressure_band, PressureBand::Critical);
    assert!(!ac.admit_new_requests);
    assert!(ac.hard_floor_breach);
    assert_eq!(
        ac.hard_floor_reason,
        HardFloorBreachReason::VramFloorBreached
    );
    assert_eq!(ac.admission_concurrency_cap, 0);
    assert!(!ac.batch_ubatch_guidance.allow_mixed_batch);

    // 5. Recovery to fully healthy readings must NOT jump directly Critical -> Normal,
    //    and must satisfy BOTH dwell duration (5000ms) and consecutive healthy streak (3).
    obs.pressure.psi_some_avg10 = Some(1.0);
    obs.pressure.psi_full_avg10 = Some(0.2);
    obs.vram_free_bytes = Some(1024 * MIB);
    obs.vram_headroom_bytes = Some(768 * MIB as i64);
    for t in [12_500u64, 13_000, 14_000, 16_999] {
        obs.timestamp_ms = t;
        let a = ctrl.observe(&obs);
        assert_eq!(
            a.pressure_band,
            PressureBand::Critical,
            "must hold Critical until dwell expires at t={t}"
        );
        assert!(!a.admit_new_requests);
    }
    // Dwell reached (17_000 - 12_000 == 5_000), healthy streak is now 5 >= 3 -> step down ONE band to Elevated!
    obs.timestamp_ms = 17_000;
    let ae = ctrl.observe(&obs);
    assert_eq!(ae.pressure_band, PressureBand::Elevated);
    assert!(ae.admit_new_requests);
    assert_eq!(ae.admission_concurrency_cap, 4);
    assert!(!ae.hard_floor_breach);

    // 6. Step down Elevated -> Normal requires its own fresh dwell (3000ms) AND 3 healthy samples.
    obs.timestamp_ms = 19_999;
    assert_eq!(ctrl.observe(&obs).pressure_band, PressureBand::Elevated);
    obs.timestamp_ms = 20_100; // dwell expired (3100ms), only 2nd consecutive healthy sample
    assert_eq!(ctrl.observe(&obs).pressure_band, PressureBand::Elevated);
    obs.timestamp_ms = 20_200; // 3rd consecutive healthy sample + dwell satisfied -> Normal!
    let an = ctrl.observe(&obs);
    assert_eq!(an.pressure_band, PressureBand::Normal);
    assert_eq!(an.admission_concurrency_cap, 8);
    assert_eq!(an.prefill_chunk_size, 256);
    assert!(!an.cache_budget.retention_frozen);
}

#[test]
fn synthetic_test_cross_os_signals_and_uma_zero_double_counting() {
    // --- Linux: PSI + swap + majflt + disk_read_bytes + cgroup v2 saturated zero ---
    assert_eq!(
        parse_proc_stat_majflt("1234 (my (weird) proc) S 1 1 1 0 -1 0 100 0 42 0 10 20"),
        Some(42)
    );
    assert_eq!(
        parse_proc_io_read_bytes("rchar: 100\nread_bytes: 8192\nwrite_bytes: 4096\n"),
        Some(8192)
    );

    let mut r_lin = synthetic_ram(32_768.0, 16_384.0, 4_096.0, 2_048.0);
    r_lin.cgroup_limit_mib = Some(4_096.0);
    r_lin.cgroup_available_mib = Some(0.0); // saturated cgroup zero != unknown None!
    r_lin.psi_some_avg10 = Some(17.5);
    r_lin.psi_full_avg10 = Some(6.0);
    r_lin.major_page_faults = Some(128);
    r_lin.disk_read_bytes = Some(65_536);

    let g_disc = GpuTelemetry::simulated(4_096.0, GpuBackendKind::Cuda, false);
    let rep_lin = SafetyFloorTracker::new(
        "linux",
        Some(&r_lin),
        &g_disc,
        MemorySafetyFloorConfig {
            vram_reserve_bytes: Some(256 * MIB),
            ..Default::default()
        },
    )
    .finalize();
    let host_lin = HostTelemetry {
        gpu: g_disc,
        ram: Some(r_lin),
        cpu: synthetic_cpu(),
    };
    let extras_lin = RuntimeControlExtras {
        expert_cache_hit_rate: Some(0.82),
        transfer_throughput_bytes_per_s: Some(12.5e9),
        cpu_step_ms: Some(4.2),
        gpu_step_ms: Some(8.7),
        ttft_ms: PercentileSummary {
            p50: Some(30.0),
            p95: Some(55.0),
            p99: Some(80.0),
        },
        linux_swap_delta_bytes: Some(300 * MIB),
        major_page_faults_delta: Some(80),
        ..Default::default()
    };
    let obs_lin =
        RuntimeControlObservation::from_sources(100, &rep_lin, &host_lin, None, Some(&extras_lin));
    assert_eq!(obs_lin.os_kind, OsKind::Linux);
    assert_eq!(obs_lin.cgroup_available_bytes, Some(0));
    assert_eq!(obs_lin.host_available_bytes, Some(0));
    assert!(obs_lin.host_headroom_bytes.unwrap() < 0);
    assert_eq!(obs_lin.pressure.psi_some_avg10, Some(17.5));
    assert_eq!(obs_lin.pressure.psi_full_avg10, Some(6.0));
    assert_eq!(obs_lin.pressure.major_page_faults, Some(128));
    assert_eq!(obs_lin.pressure.major_page_faults_delta, Some(80));
    assert_eq!(obs_lin.pressure.disk_read_bytes, Some(65_536));
    assert_eq!(obs_lin.pressure.linux_swap_total_bytes, Some(4_096 * MIB));
    assert_eq!(obs_lin.pressure.linux_swap_delta_bytes, Some(300 * MIB));
    assert_eq!(obs_lin.pressure.win_commit_total_bytes, None);
    assert_eq!(obs_lin.pressure.macos_memorystatus_level, None);

    let mut ctrl_lin = ClosedLoopController::new(ControllerConfig::default()).unwrap();
    let act_lin = ctrl_lin.observe(&obs_lin);
    assert_eq!(act_lin.pressure_band, PressureBand::Critical);
    assert!(!act_lin.admit_new_requests);
    assert_eq!(
        act_lin.hard_floor_reason,
        HardFloorBreachReason::HostFloorBreached
    );

    // --- Windows: commit limit/avail strictly separate from Linux swap; PSI/majflt stay None ---
    let mut r_win = synthetic_ram(16_384.0, 8_192.0, 8_192.0, 4_096.0);
    r_win.win_commit_total_mib = Some(24_576.0);
    r_win.win_commit_avail_mib = Some(512.0);
    let rep_win = SafetyFloorTracker::new(
        "windows",
        Some(&r_win),
        &GpuTelemetry::cpu_only(),
        MemorySafetyFloorConfig {
            win_commit_floor_bytes: Some(1_024 * MIB),
            ..Default::default()
        },
    )
    .finalize();
    let host_win = HostTelemetry {
        gpu: GpuTelemetry::cpu_only(),
        ram: Some(r_win),
        cpu: synthetic_cpu(),
    };
    let obs_win = RuntimeControlObservation::from_sources(100, &rep_win, &host_win, None, None);
    assert_eq!(obs_win.os_kind, OsKind::Windows);
    assert_eq!(obs_win.pressure.linux_swap_total_bytes, None);
    assert_eq!(obs_win.pressure.linux_swap_free_bytes, None);
    assert_eq!(obs_win.pressure.psi_some_avg10, None);
    assert_eq!(obs_win.pressure.psi_full_avg10, None);
    assert_eq!(obs_win.pressure.major_page_faults, None);
    assert_eq!(obs_win.pressure.win_commit_total_bytes, Some(24_576 * MIB));
    assert_eq!(obs_win.pressure.win_commit_avail_bytes, Some(512 * MIB));
    assert_eq!(
        obs_win.pressure.win_commit_headroom_bytes,
        Some(-(512 * MIB as i64))
    );

    let mut ctrl_win = ClosedLoopController::new(ControllerConfig::default()).unwrap();
    let act_win = ctrl_win.observe(&obs_win);
    assert_eq!(act_win.pressure_band, PressureBand::Critical);
    assert_eq!(
        act_win.hard_floor_reason,
        HardFloorBreachReason::WinCommitFloorBreached
    );
    assert!(!act_win.admit_new_requests);

    // --- macOS + UMA (Apple Silicon / iGPU): memorystatus 1/2/4, zero discrete VRAM floor/double-count ---
    let mut r_mac = synthetic_ram(24_576.0, 12_288.0, 0.0, 0.0);
    r_mac.memorystatus_pressure_level = Some(1);
    let g_uma = GpuTelemetry::simulated(16_384.0, GpuBackendKind::Metal, true);
    let rep_mac = SafetyFloorTracker::new(
        "macos",
        Some(&r_mac),
        &g_uma,
        MemorySafetyFloorConfig {
            // Even if caller supplies a discrete VRAM reserve, UMA MUST ignore it.
            vram_reserve_bytes: Some(20_000 * MIB),
            ..Default::default()
        },
    )
    .finalize();
    let host_mac = HostTelemetry {
        gpu: g_uma,
        ram: Some(r_mac),
        cpu: synthetic_cpu(),
    };
    let obs_mac_ok = RuntimeControlObservation::from_sources(0, &rep_mac, &host_mac, None, None);
    assert_eq!(obs_mac_ok.os_kind, OsKind::MacOs);
    assert!(obs_mac_ok.is_unified_memory);
    assert!(!obs_mac_ok.has_discrete_vram);
    assert_eq!(obs_mac_ok.vram_total_bytes, None);
    assert_eq!(obs_mac_ok.vram_free_bytes, None);
    assert_eq!(obs_mac_ok.vram_floor_bytes, None);
    assert_eq!(obs_mac_ok.vram_headroom_bytes, None);
    assert_eq!(obs_mac_ok.pressure.linux_swap_total_bytes, None);
    assert_eq!(obs_mac_ok.pressure.psi_some_avg10, None);
    assert_eq!(obs_mac_ok.pressure.macos_memorystatus_level, Some(1));

    let mut ctrl_mac = ClosedLoopController::new(ControllerConfig {
        explicit_bounds: ExplicitControlBounds {
            // Discrete VRAM reserve must NOT trigger a false breach on UMA.
            vram_reserve_bytes: Some(64 * MIB),
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let am1 = ctrl_mac.observe(&obs_mac_ok);
    assert_eq!(am1.pressure_band, PressureBand::Normal);
    assert!(am1.admit_new_requests);
    assert_eq!(am1.headroom_snapshot.vram_headroom_bytes, None);
    assert!(am1.headroom_snapshot.is_unified_memory);
    assert!(!am1.headroom_snapshot.has_discrete_vram);

    // macOS warn=2 -> Elevated
    let mut obs_mac_warn = obs_mac_ok;
    obs_mac_warn.timestamp_ms = 100;
    obs_mac_warn.pressure.macos_memorystatus_level = Some(2);
    let am2 = ctrl_mac.observe(&obs_mac_warn);
    assert_eq!(am2.pressure_band, PressureBand::Elevated);
    assert_eq!(am2.trigger_signal, TriggerSignal::MacOsMemoryStatus);
    assert!(am2.admit_new_requests);

    // macOS critical=4 -> Critical fail-closed pause
    let mut obs_mac_crit = obs_mac_ok;
    obs_mac_crit.timestamp_ms = 200;
    obs_mac_crit.pressure.macos_memorystatus_level = Some(4);
    let am4 = ctrl_mac.observe(&obs_mac_crit);
    assert_eq!(am4.pressure_band, PressureBand::Critical);
    assert_eq!(
        am4.hard_floor_reason,
        HardFloorBreachReason::MacOsMemoryCritical
    );
    assert!(!am4.admit_new_requests);
}

#[test]
fn synthetic_test_explicit_override_precedence_and_fail_closed_hard_floor_breach() {
    let explicit = ExplicitControlBounds {
        num_ctx: Some(4096),
        n_gpu_layers: Some(28),
        kv_cache_type_explicit: true,
        threads: Some(6),
        ram_reserve_bytes: Some(128 * MIB), // breaches 512 MiB dynamic floor!
        vram_reserve_bytes: Some(512 * MIB),
        ..Default::default()
    };
    let mut ctrl = ClosedLoopController::new(ControllerConfig {
        explicit_bounds: explicit,
        ..Default::default()
    })
    .unwrap();

    // Plenty of live RAM, yet explicit ram_reserve (128 MiB) < dynamic floor (512 MiB) -> fail closed!
    let obs = synthetic_obs(0, 12 * GIB, 512 * MIB);
    let act = ctrl.observe(&obs);
    assert!(act.hard_floor_breach);
    assert_eq!(
        act.hard_floor_reason,
        HardFloorBreachReason::ExplicitRamReserveBelowFloor
    );
    assert_eq!(act.pressure_band, PressureBand::Critical);
    assert!(!act.admit_new_requests);
    assert_eq!(act.preserved_explicit_bounds, explicit);
    assert_eq!(act.preserved_explicit_bounds.num_ctx, Some(4096));
    assert_eq!(act.preserved_explicit_bounds.n_gpu_layers, Some(28));
    assert!(act.preserved_explicit_bounds.kv_cache_type_explicit);
    assert_eq!(act.preserved_explicit_bounds.threads, Some(6));
    assert_eq!(
        act.preserved_explicit_bounds.ram_reserve_bytes,
        Some(128 * MIB)
    );

    // Also test explicit prefill_chunk_size > max_batch_tokens conflict -> fail closed, zero rewrite.
    let bad_batch = ExplicitControlBounds {
        prefill_chunk_size: Some(512),
        max_batch_tokens: Some(256),
        n_ubatch: Some(512),
        ..Default::default()
    };
    let mut ctrl2 = ClosedLoopController::new(ControllerConfig {
        explicit_bounds: bad_batch,
        ..Default::default()
    })
    .unwrap();
    let act2 = ctrl2.observe(&obs);
    assert!(act2.hard_floor_breach);
    assert_eq!(
        act2.hard_floor_reason,
        HardFloorBreachReason::ExplicitBoundConflict
    );
    assert!(!act2.admit_new_requests);
    assert_eq!(act2.preserved_explicit_bounds.prefill_chunk_size, Some(512));
    assert_eq!(act2.preserved_explicit_bounds.max_batch_tokens, Some(256));
}

#[test]
fn synthetic_test_cache_quantization_cooldown_and_transition_ring_wrap() {
    let cfg = ControllerConfig {
        base_expert_cache_budget_bytes: 512 * MIB,
        base_prefix_cache_max_blocks: 96,
        expert_cache_quantum_bytes: 64 * MIB,
        prefix_block_quantum: 16,
        cache_cooldown_ms: 2_000,
        elevated_to_normal_dwell_ms: 1_000,
        critical_to_elevated_dwell_ms: 1_000,
        min_healthy_samples_to_recover: 1,
        ..Default::default()
    };
    let mut ctrl = ClosedLoopController::<4>::with_ring_capacity(cfg).unwrap();

    // Normal baseline: configured ceiling preserved, zero spurious transition logged.
    let mut obs = synthetic_obs(0, 8 * GIB, 512 * MIB);
    let a0 = ctrl.observe(&obs);
    assert_eq!(a0.cache_budget.expert_cache_budget_bytes, 512 * MIB);
    assert_eq!(a0.cache_budget.prefix_cache_max_blocks, 96);
    assert!(!a0.cache_budget.cache_update_applied);
    assert!(ctrl.transitions().is_empty());

    // Enter Elevated at t=100 -> quantized budget shrinks immediately (first update, no prior cooldown).
    obs.timestamp_ms = 100;
    obs.host_available_bytes = Some(600 * MIB);
    obs.host_headroom_bytes = Some(88 * MIB as i64); // <= 25% of 512 MiB
    let a1 = ctrl.observe(&obs);
    assert_eq!(a1.pressure_band, PressureBand::Elevated);
    assert!(a1.cache_budget.cache_update_applied);
    assert_eq!(a1.cache_budget.expert_cache_budget_bytes, 256 * MIB);
    assert_eq!(a1.cache_budget.prefix_cache_max_blocks, 48);
    assert_eq!(a1.cache_budget.reclaim_target_bytes, 256 * MIB);

    // Recover to Normal at t=1_200 (< 100 + 2_000 cooldown): band recovers, cache growth held back by cooldown!
    obs.timestamp_ms = 1_200;
    obs.host_available_bytes = Some(8 * GIB);
    obs.host_headroom_bytes = Some(8 * GIB as i64 - 512 * MIB as i64);
    let a2 = ctrl.observe(&obs);
    assert_eq!(a2.pressure_band, PressureBand::Normal);
    assert!(!a2.cache_budget.cache_update_applied);
    assert_eq!(a2.cache_budget.expert_cache_budget_bytes, 256 * MIB);

    // Emergency transition into Critical at t=1_300 MUST bypass cooldown and shed cache immediately!
    obs.timestamp_ms = 1_300;
    obs.host_available_bytes = Some(400 * MIB);
    obs.host_headroom_bytes = Some(-(112 * MIB as i64));
    let a3 = ctrl.observe(&obs);
    assert_eq!(a3.pressure_band, PressureBand::Critical);
    assert!(a3.cache_budget.cache_update_applied);
    assert_eq!(a3.cache_budget.expert_cache_budget_bytes, 128 * MIB);
    assert_eq!(a3.cache_budget.prefix_cache_max_blocks, 0);

    // Force several more transitions to verify fixed-capacity ring (cap=4) wraps cleanly.
    obs.timestamp_ms = 2_400;
    obs.host_available_bytes = Some(8 * GIB);
    obs.host_headroom_bytes = Some(8 * GIB as i64 - 512 * MIB as i64);
    let _ = ctrl.observe(&obs); // Critical -> Elevated (seq 4)
    obs.timestamp_ms = 3_500;
    let a_norm = ctrl.observe(&obs); // Elevated -> Normal (seq 5, wraps oldest!)
    assert_eq!(a_norm.pressure_band, PressureBand::Normal);
    assert!(a_norm.cache_budget.cache_update_applied); // cooldown elapsed (3_500 - 1_300 >= 2_000)
    assert_eq!(a_norm.cache_budget.expert_cache_budget_bytes, 512 * MIB);
    assert_eq!(a_norm.cache_budget.prefix_cache_max_blocks, 96);

    let ring = ctrl.transitions();
    assert_eq!(ring.capacity(), 4);
    assert_eq!(ring.len(), 4);
    assert!(ring.total_recorded() >= 5);
    assert_eq!(ring.dropped_count(), ring.total_recorded() - 4);
    let seqs: Vec<u64> = ring.iter_oldest_first().map(|r| r.seq).collect();
    assert_eq!(seqs.len(), 4);
    for pair in seqs.windows(2) {
        assert_eq!(pair[1], pair[0] + 1);
    }
    assert_eq!(ring.latest().unwrap().seq, ring.total_recorded());
}

#[test]
fn synthetic_test_end_to_end_controller_headroom_scheduler_loop() {
    let engine = AdaptiveMockEngine::new(2048, 512, 4, false);
    let scfg = SchedulerConfig {
        max_active_seqs: 4,
        max_batch_tokens: 512,
        prefill_chunk_size: 128,
        enable_mixed_batch: true,
        ..Default::default()
    };
    let mut sched = Scheduler::new(engine, scfg).expect("scheduler init");
    let headroom = Arc::new(SafetyFloorHeadroom::new());
    sched.set_safety_floor_headroom(Arc::clone(&headroom));

    let mut ctrl = ClosedLoopController::new(ControllerConfig {
        base_max_active_seqs: 4,
        base_prefill_chunk_size: 128,
        base_max_batch_tokens: 512,
        base_n_ubatch: 512,
        critical_to_elevated_dwell_ms: 5_000,
        elevated_to_normal_dwell_ms: 3_000,
        min_healthy_samples_to_recover: 2,
        ..Default::default()
    })
    .unwrap();

    // 1. Healthy start: publish headroom and admit request #1.
    let mut obs = synthetic_obs(0, 8 * GIB, 512 * MIB);
    let act0 = ctrl.observe(&obs);
    ctrl.publish_headroom(&headroom, &act0);

    let (sink1, rx1) = SyncChannelSink::channel(64);
    let _r1 = sched.submit(req_spec(4, 3), Box::new(sink1)).unwrap();
    assert!(sched.step()); // admits r1 & prefills -> decodes token 1
    assert_eq!(sched.active_count(), 1);

    // 2. Sudden VRAM floor breach -> controller enters Critical and publishes via seqlock.
    obs.timestamp_ms = 100;
    obs.vram_free_bytes = Some(128 * MIB);
    obs.vram_headroom_bytes = Some(-(128 * MIB as i64));
    let act_crit = ctrl.observe(&obs);
    assert_eq!(act_crit.pressure_band, PressureBand::Critical);
    assert!(!act_crit.admit_new_requests);
    ctrl.publish_headroom(&headroom, &act_crit);

    // Submit request #2 while Critical: MUST stay queued (paused), while active request #1 keeps completing!
    let (sink2, rx2) = SyncChannelSink::channel(64);
    let _r2 = sched.submit(req_spec(4, 2), Box::new(sink2)).unwrap();
    let mut r1_done = false;
    for _ in 0..8 {
        sched.step();
        while let Ok(ev) = rx1.try_recv() {
            if matches!(ev, SchedulerEvent::Completed(_)) {
                r1_done = true;
            }
        }
    }
    assert!(
        r1_done,
        "active request #1 must finish without being dropped under Critical"
    );
    let snap_crit: SchedulerSnapshot = sched.snapshot();
    assert_eq!(
        snap_crit.queued_reqs, 1,
        "request #2 must stay paused under Critical"
    );
    assert_eq!(snap_crit.active_reqs, 0);
    assert!(
        snap_crit
            .decision_counters
            .get(DecisionReason::SafetyFloorThrottle)
            > 0
    );

    // 3. VRAM recovers, but dwell has NOT expired yet -> request #2 stays paused.
    obs.vram_free_bytes = Some(1024 * MIB);
    obs.vram_headroom_bytes = Some(768 * MIB as i64);
    obs.timestamp_ms = 2_000;
    let act_hold = ctrl.observe(&obs);
    assert_eq!(act_hold.pressure_band, PressureBand::Critical);
    ctrl.publish_headroom(&headroom, &act_hold);
    sched.step();
    assert_eq!(sched.queued_count(), 1);

    // 4. Dwell expires (5_100 - 100 >= 5_000) + 2nd healthy sample -> Critical -> Elevated; admission resumes!
    obs.timestamp_ms = 5_100;
    let act_rec = ctrl.observe(&obs);
    assert_eq!(act_rec.pressure_band, PressureBand::Elevated);
    assert!(act_rec.admit_new_requests);
    ctrl.publish_headroom(&headroom, &act_rec);

    let mut r2_done = false;
    for _ in 0..8 {
        sched.step();
        while let Ok(ev) = rx2.try_recv() {
            if matches!(ev, SchedulerEvent::Completed(_)) {
                r2_done = true;
            }
        }
    }
    assert!(
        r2_done,
        "request #2 must admit and complete once dwell-gated recovery completes"
    );
    assert_eq!(sched.queued_count(), 0);
}
