//! Z7.3 hardware-adaptive scheduler & continuous batching validation suite.
//!
//! IMPORTANT: Every hardware profile in this file is a **synthetic_test** fixture constructed in
//! memory to verify policy invariants, bounds, fairness, preemption safety, and UMA hygiene.
//! None of the outputs below are physical GPU benchmarks or roofline measurements.

use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[path = "common/z7_adaptive_mock.rs"]
mod mock;
use mock::AdaptiveMockEngine;

use zwaan_core::engine::SamplingExParams;
use zwaan_core::scheduler::{
    compute_dynamic_prefill_chunk, derive_adaptive_policy, select_preemption_victim,
    AdmissionController, AdmissionError, ChunkShrinkCause, ComputeTier, DecisionReason, EventSink,
    HardwarePolicyInput, PreemptionCandidate, PreemptionDecision, PreemptionMode, PreemptionPolicy,
    PressureBand, PushResult, RequestId, RequestSpec, RequestState, RequestStats, ResourceBudget,
    SafetyFloorHeadroom, SafetyFloorHeadroomSnapshot, Scheduler, SchedulerConfig, SchedulerEvent,
    SchedulerOverrides, SchedulerSnapshot, SeqSlot, SloTargets, StepTelemetry, SyncChannelSink,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

fn spec(prompt_len: usize, max_tokens: u32) -> RequestSpec {
    let toks: Vec<i32> = (1..=prompt_len as i32).collect();
    RequestSpec::new(toks, SamplingExParams::default(), max_tokens)
}

fn drain_events(
    rx: &std::sync::mpsc::Receiver<SchedulerEvent>,
    tokens: &mut Vec<(i32, usize)>,
    terminals: &mut Vec<SchedulerEvent>,
) {
    while let Ok(ev) = rx.try_recv() {
        match ev {
            SchedulerEvent::Token {
                token_id,
                step_index,
                ..
            } => tokens.push((token_id, step_index)),
            other => terminals.push(other),
        }
    }
}

fn synthetic_discrete_profile(total_gib: u64, cu: u32, model_gib: u64) -> HardwarePolicyInput {
    HardwarePolicyInput {
        backend_name: "cuda".into(),
        physical_cores: 16,
        logical_cores: 32,
        gpu_compute_units: Some(cu),
        is_unified_memory: false,
        has_discrete_vram: true,
        gpu_free_vram_bytes: Some(total_gib * GIB - 256 * MIB),
        gpu_total_vram_bytes: Some(total_gib * GIB),
        host_available_bytes: Some(32 * GIB),
        host_total_bytes: Some(64 * GIB),
        model_weight_gpu_bytes: model_gib * GIB,
        compute_workspace_gpu_bytes: 256 * MIB,
        kv_row_bytes_all_layers: 128 * 1024, // 128 KiB/token synthetic
        n_ctx: 4096,
        target_context_len: 1024,
        n_seq_max: 64,
        ..Default::default()
    }
}

#[test]
fn synthetic_hardware_matrix_scales_without_hardcoded_gpu_names_or_uma_double_count() {
    // CPU-only synthetic profile.
    let cpu_in = HardwarePolicyInput {
        backend_name: "cpu".into(),
        physical_cores: 8,
        logical_cores: 16,
        host_available_bytes: Some(12 * GIB),
        host_total_bytes: Some(16 * GIB),
        model_weight_host_bytes: 4 * GIB,
        compute_workspace_cpu_bytes: 256 * MIB,
        kv_row_bytes_all_layers: 128 * 1024,
        n_ctx: 4096,
        target_context_len: 1024,
        n_seq_max: 64,
        ..Default::default()
    };
    let cpu_pol = derive_adaptive_policy(&cpu_in).expect("cpu policy");
    assert_eq!(cpu_pol.compute_tier, ComputeTier::CpuOnly);
    assert!(cpu_pol.vram_floor_bytes.is_none());
    assert!((1..=4).contains(&cpu_pol.config.max_active_seqs));
    assert!((64..=128).contains(&cpu_pol.config.prefill_chunk_size));

    // 4 GB discrete laptop synthetic profile: stays conservative.
    let d4 = derive_adaptive_policy(&synthetic_discrete_profile(4, 20, 2)).expect("4gb policy");
    assert_eq!(d4.compute_tier, ComputeTier::ConstrainedDiscrete);
    assert!(d4.vram_floor_bytes.is_some());
    assert!((1..=4).contains(&d4.config.max_active_seqs));
    assert!((64..=128).contains(&d4.config.prefill_chunk_size));
    assert!(d4.config.conservative_output_reservation);

    // 8 / 12 / 16 / 24 / 48 / 80 GB discrete synthetic profiles scale monotonically.
    let d8 = derive_adaptive_policy(&synthetic_discrete_profile(8, 28, 3)).expect("8gb");
    let d12 = derive_adaptive_policy(&synthetic_discrete_profile(12, 36, 4)).expect("12gb");
    let d16 = derive_adaptive_policy(&synthetic_discrete_profile(16, 48, 4)).expect("16gb");
    let d24 = derive_adaptive_policy(&synthetic_discrete_profile(24, 80, 6)).expect("24gb");
    let d48 = derive_adaptive_policy(&synthetic_discrete_profile(48, 108, 10)).expect("48gb");
    let d80 = derive_adaptive_policy(&synthetic_discrete_profile(80, 132, 14)).expect("80gb");

    assert!(d8.config.max_active_seqs >= d4.config.max_active_seqs);
    assert!(d12.config.max_active_seqs >= d8.config.max_active_seqs);
    assert!(d16.config.max_active_seqs >= d12.config.max_active_seqs);
    assert!(d24.config.max_active_seqs >= d16.config.max_active_seqs);
    assert!(d48.config.max_active_seqs >= d24.config.max_active_seqs);
    assert!(d80.config.max_active_seqs >= d48.config.max_active_seqs);
    assert!(
        d24.config.max_active_seqs > 4,
        "24 GB GPU must not be capped at 4 seqs"
    );
    assert!(
        d80.config.max_active_seqs >= 32,
        "80 GB GPU must scale cleanly without single-request cap; got {}",
        d80.config.max_active_seqs
    );
    assert!(d80.recommended_n_ubatch >= d24.recommended_n_ubatch);
    assert!(d80.config.prefill_chunk_size > d4.config.prefill_chunk_size);

    // UMA unified memory synthetic profile: MUST NEVER sum free_ram + free_vram!
    let uma_in = HardwarePolicyInput {
        backend_name: "metal".into(),
        physical_cores: 12,
        logical_cores: 12,
        is_unified_memory: true,
        has_discrete_vram: false,
        host_available_bytes: Some(16 * GIB),
        gpu_free_vram_bytes: Some(12 * GIB), // driver working-set cap on same RAM pool
        host_total_bytes: Some(24 * GIB),
        model_weight_gpu_bytes: 4 * GIB,
        kv_row_bytes_all_layers: 128 * 1024,
        n_ctx: 4096,
        target_context_len: 1024,
        n_seq_max: 64,
        ..Default::default()
    };
    let uma_pol = derive_adaptive_policy(&uma_in).expect("uma policy");
    assert_eq!(uma_pol.compute_tier, ComputeTier::UnifiedMemory);
    assert!(uma_pol.vram_floor_bytes.is_none());
    assert!(
        uma_pol.effective_pool_bytes < 12 * GIB,
        "UMA pool must use single shared pool (min of host/gpu minus floor), never host+gpu sum; got {}",
        uma_pol.effective_pool_bytes
    );

    // Hybrid CPU/GPU synthetic profile: PCIe transfer cost shrinks chunk & host state caps seqs.
    let mut hybrid_in = synthetic_discrete_profile(16, 48, 4);
    hybrid_in.expert_cache_gpu_bytes = 2 * GIB;
    hybrid_in.recurrent_state_gpu_bytes = 512 * MIB;
    hybrid_in.recurrent_state_host_bytes = 12 * GIB;
    hybrid_in.host_available_bytes = Some(26 * GIB);
    hybrid_in.pcie_link_bw_gbs = Some(6.0);
    hybrid_in.pcie_transfer_cost_weight = 1.5;
    let hybrid_pol = derive_adaptive_policy(&hybrid_in).expect("hybrid policy");
    assert!(hybrid_pol.pcie_penalty_factor > 1.0);
    assert!(hybrid_pol.config.prefill_chunk_size < d16.config.prefill_chunk_size);
    assert!(
        hybrid_pol.config.max_active_seqs <= 2,
        "host-side recurrent state headroom must bound hybrid concurrency; got {}",
        hybrid_pol.config.max_active_seqs
    );
}

#[test]
fn explicit_overrides_win_and_conflicting_bounds_fail_closed() {
    let mut input = synthetic_discrete_profile(4, 20, 2);
    input.overrides = SchedulerOverrides {
        max_active_seqs: Some(3),
        n_ubatch: Some(512),
        max_batch_tokens: Some(256),
        prefill_chunk_size: Some(64),
        enable_mixed_batch: Some(false),
        conservative_output_reservation: Some(true),
        ..Default::default()
    };
    let pol = derive_adaptive_policy(&input).expect("valid explicit overrides");
    assert_eq!(pol.config.max_active_seqs, 3);
    assert_eq!(pol.recommended_n_ubatch, 512);
    assert_eq!(pol.config.max_batch_tokens, 256);
    assert_eq!(pol.config.prefill_chunk_size, 64);
    assert!(!pol.config.enable_mixed_batch);
    assert!(pol.applied_overrides.max_active_seqs);
    assert!(pol.applied_overrides.prefill_chunk_size);

    // Conflicting chunk > batch must error instead of silently clamping.
    let mut bad = input.clone();
    bad.overrides.prefill_chunk_size = Some(300);
    assert!(derive_adaptive_policy(&bad).is_err());

    // Conflicting batch > n_ubatch must error instead of silently clamping.
    let mut bad2 = input.clone();
    bad2.overrides.max_batch_tokens = Some(1024);
    assert!(derive_adaptive_policy(&bad2).is_err());

    // Explicit preemption on unverified hybrid/recurrent model must fail closed.
    let mut hyb = synthetic_discrete_profile(24, 80, 4);
    hyb.is_hybrid_recurrent = true;
    hyb.hybrid_checkpoint_verified = false;
    hyb.overrides.preemption_enabled = Some(true);
    assert!(derive_adaptive_policy(&hyb).is_err());

    // Tight ITL SLO shrinks auto prefill chunk without overriding explicit user setting.
    let mut slo_in = synthetic_discrete_profile(48, 108, 10);
    let base_auto = derive_adaptive_policy(&slo_in).expect("base");
    slo_in.slo = SloTargets {
        target_ttft_ms: None,
        target_itl_ms: Some(15.0),
    };
    let tight_auto = derive_adaptive_policy(&slo_in).expect("tight");
    assert!(tight_auto.config.prefill_chunk_size < base_auto.config.prefill_chunk_size);
}

#[test]
fn admission_budget_fragmentation_and_lock_free_safety_floor_throttling() {
    let budget = ResourceBudget {
        model_weight_gpu_bytes: 2 * GIB,
        kv_reserved_gpu_bytes: 512 * MIB,
        compute_workspace_gpu_bytes: 256 * MIB,
        expert_cache_gpu_bytes: GIB,
        recurrent_state_gpu_bytes: 256 * MIB,
        recurrent_state_host_bytes: 512 * MIB,
        gpu_memory_budget_bytes: 3 * GIB, // below 4 GiB total GPU floor incl. expert+recurrent
        host_memory_budget_bytes: 256 * MIB,
        kv_row_bytes_all_layers: 1024,
        n_ctx: 256,
        n_seq_max: 4,
        kv_token_capacity: 100,
        kv_fragmentation_overhead_ratio: 0.20, // usable = 80 tokens
        ..Default::default()
    };
    let mut adm = AdmissionController::new(budget.clone(), 4, true);
    assert_eq!(adm.effective_kv_token_capacity(), 80);
    // 81 > 80 usable even though 81 <= 100 raw capacity.
    assert!(matches!(
        adm.validate_request_permanently_admissible(60, 21, 0.0, 1.0, 0.0, 1.0),
        Err(AdmissionError::MemoryBudgetExceeded { .. })
    ));
    // GPU floor including expert_cache + recurrent_state rejects request exceeding budget.
    assert!(matches!(
        adm.validate_request_permanently_admissible(20, 10, 0.0, 1.0, 0.0, 1.0),
        Err(AdmissionError::MemoryBudgetExceeded { tier, .. }) if tier == "gpu_budget"
    ));

    // Attach lock-free SafetyFloorHeadroom and verify transient throttling holds request in queue.
    let headroom = Arc::new(SafetyFloorHeadroom::new());
    headroom.update_from_floors(
        PressureBand::Critical,
        Some(GIB),
        Some(256 * MIB),
        Some(2 * GIB),
        Some(256 * MIB),
        None,
        None,
        false,
        true,
    );
    adm.set_safety_floor_headroom(Arc::clone(&headroom));
    assert_eq!(
        adm.admission_block_reason(10, 10),
        Some(DecisionReason::SafetyFloorThrottle)
    );

    // UMA invariant: negative discrete VRAM field MUST be ignored when is_unified_memory == true.
    headroom.update(SafetyFloorHeadroomSnapshot {
        pressure_band: PressureBand::Normal,
        host_headroom_bytes: Some(512 * MIB as i64),
        vram_headroom_bytes: Some(-(128 * MIB as i64)),
        swap_headroom_bytes: None,
        is_unified_memory: true,
        has_discrete_vram: true,
        update_seq: 0,
    });
    assert!(headroom.allows_admission());
    assert!(headroom.snapshot().vram_headroom_bytes.is_none());

    // Multi-thread lock-free update/read sanity check.
    let writer_hd = Arc::clone(&headroom);
    let writer = thread::spawn(move || {
        for i in 0..200u64 {
            writer_hd.update_from_floors(
                if i % 2 == 0 {
                    PressureBand::Elevated
                } else {
                    PressureBand::Normal
                },
                Some(2 * GIB),
                Some(256 * MIB),
                Some(2 * GIB),
                Some(256 * MIB),
                None,
                None,
                false,
                true,
            );
        }
    });
    for _ in 0..200 {
        let _ = headroom.snapshot();
    }
    writer.join().expect("atomic headroom writer");

    // End-to-end scheduler queues valid request while throttled, then admits when cleared.
    let eng = AdaptiveMockEngine::new(256, 64, 2, false);
    let cfg = SchedulerConfig {
        max_active_seqs: 2,
        max_batch_tokens: 64,
        prefill_chunk_size: 32,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("sched");
    let sf = Arc::new(SafetyFloorHeadroom::new());
    sf.update_from_floors(
        PressureBand::Critical,
        Some(512 * MIB),
        Some(GIB), // negative host headroom
        Some(2 * GIB),
        Some(256 * MIB),
        None,
        None,
        false,
        true,
    );
    sched.set_safety_floor_headroom(Arc::clone(&sf));
    let (s, r) = SyncChannelSink::channel(16);
    let _rid = sched.submit(spec(8, 2), Box::new(s)).expect("queued");
    sched.step();
    assert_eq!(sched.active_count(), 0);
    assert_eq!(sched.queued_count(), 1);
    assert!(sched.snapshot().decision_counters.safety_floor_throttles >= 1);

    // Clear pressure -> request runs to completion.
    sf.update_from_floors(
        PressureBand::Normal,
        Some(4 * GIB),
        Some(256 * MIB),
        Some(4 * GIB),
        Some(256 * MIB),
        None,
        None,
        false,
        true,
    );
    let mut toks = Vec::new();
    let mut terms = Vec::new();
    for _ in 0..10 {
        if !sched.has_pending_work() {
            break;
        }
        sched.step();
        drain_events(&r, &mut toks, &mut terms);
    }
    assert_eq!(toks.len(), 2);
    assert_eq!(terms.len(), 1);
    assert!(matches!(terms[0], SchedulerEvent::Completed(_)));
}

#[test]
fn dynamic_chunked_prefill_protects_itl_and_preserves_staged_fallback() {
    let (c_norm, cause_norm) = compute_dynamic_prefill_chunk(
        128,
        256,
        1,
        Some(10.0),
        Some(40.0),
        PressureBand::Normal,
        0.0,
    );
    assert_eq!(c_norm, 128);
    assert_eq!(cause_norm, ChunkShrinkCause::None);

    let (c_load, cause_load) = compute_dynamic_prefill_chunk(
        128,
        256,
        8,
        Some(10.0),
        Some(40.0),
        PressureBand::Normal,
        0.0,
    );
    assert!(c_load < c_norm);
    assert_eq!(cause_load, ChunkShrinkCause::DecodeLoad);

    let (c_itl, cause_itl) = compute_dynamic_prefill_chunk(
        128,
        256,
        1,
        Some(42.0),
        Some(40.0),
        PressureBand::Normal,
        0.0,
    );
    assert!(c_itl <= 64);
    assert_eq!(cause_itl, ChunkShrinkCause::ItlSlo);

    let (c_press, cause_press) =
        compute_dynamic_prefill_chunk(128, 256, 1, None, None, PressureBand::Critical, 0.0);
    assert!(c_press <= 32);
    assert_eq!(cause_press, ChunkShrinkCause::PressureBand);

    // End-to-end scheduler ITL shrink in staged mode (`enable_mixed_batch = false`).
    let eng = AdaptiveMockEngine::new(1024, 256, 4, false);
    let cfg = SchedulerConfig {
        max_active_seqs: 4,
        max_batch_tokens: 256,
        prefill_chunk_size: 128,
        enable_mixed_batch: false,
        target_itl_ms: Some(20.0),
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("sched");
    for _ in 0..8 {
        sched.record_itl_sample(25.0);
    }
    let (s1, _r1) = SyncChannelSink::channel(64);
    sched.submit(spec(200, 2), Box::new(s1)).expect("long");
    sched.step();
    let snap = sched.snapshot();
    assert!(
        snap.effective_prefill_chunk_size <= 64,
        "ITL over SLO must shrink prefill chunk from 128; got {}",
        snap.effective_prefill_chunk_size
    );
    assert!(snap.decision_counters.chunk_shrunk_itl >= 1);
    assert!(
        sched
            .engine()
            .eval_history
            .iter()
            .all(|(_, _, mixed)| !*mixed),
        "enable_mixed_batch=false must never schedule mixed batches"
    );
}

#[test]
fn aging_fairness_bumps_all_skipped_and_prevents_long_prompt_starvation() {
    let eng = AdaptiveMockEngine::new(100, 64, 4, false);
    let cfg = SchedulerConfig {
        max_active_seqs: 4,
        max_batch_tokens: 64,
        prefill_chunk_size: 32,
        max_hol_skips: 1,
        aging_boost_interval_ms: 50,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("sched");

    // Occupy 70 tokens with active req A (capacity = 100 -> 30 free).
    let (sa, _ra) = SyncChannelSink::channel(64);
    sched.submit(spec(60, 10), Box::new(sa)).expect("A");
    sched.step();

    // Queue B (needs 60), C (needs 50), D (needs 20). Both B and C must be skipped when D enters!
    let (sb, rb) = SyncChannelSink::channel(64);
    let (sc, rc) = SyncChannelSink::channel(64);
    let (sd, _rd) = SyncChannelSink::channel(64);
    let _id_b = sched.submit(spec(50, 10), Box::new(sb)).expect("B");
    let _id_c = sched.submit(spec(45, 5), Box::new(sc)).expect("C");
    let _id_d = sched.submit(spec(15, 5), Box::new(sd)).expect("D");
    sched.step();

    let snap = sched.snapshot();
    assert!(
        snap.decision_counters.queue_hol_skips >= 2,
        "both skipped queued requests B and C must increment queue_hol_skips; got {}",
        snap.decision_counters.queue_hol_skips
    );
    assert!(snap.decision_counters.aging_priority_boosts >= 1);

    // Submit short E: aged head B must block further bypassing.
    let (se, _re) = SyncChannelSink::channel(64);
    let _id_e = sched.submit(spec(5, 2), Box::new(se)).expect("E");
    sched.step();
    assert!(
        sched.snapshot().queued_reqs >= 3,
        "aged head B must stop later short request E from bypassing"
    );

    // Wait past time-based aging threshold and drain to completion.
    std::thread::sleep(Duration::from_millis(60));
    let (mut tb, mut termb) = (Vec::new(), Vec::new());
    let (mut tc, mut termc) = (Vec::new(), Vec::new());
    for _ in 0..80 {
        if !sched.has_pending_work() {
            break;
        }
        sched.step();
        drain_events(&rb, &mut tb, &mut termb);
        drain_events(&rc, &mut tc, &mut termc);
    }
    assert_eq!(termb.len(), 1);
    assert_eq!(termc.len(), 1);
    if let SchedulerEvent::Completed(st_c) = &termc[0] {
        assert!(
            st_c.hol_skips >= 1,
            "second skipped request C must record hol_skips >= 1"
        );
    } else {
        panic!("expected C completed");
    }
}

#[test]
fn preemption_guards_hybrid_models_and_prevents_livelock() {
    assert!(RequestState::Decoding.can_preempt_to_queued());
    assert!(!RequestState::Completed.can_preempt_to_queued());
    assert!(!RequestState::Decoding.can_transition_to(RequestState::Queued));

    let cands = [
        PreemptionCandidate {
            req_id: RequestId(1),
            seq_slot: SeqSlot {
                seq_id: 0,
                generation: 1,
            },
            priority: 1, // protected / boosted
            preemption_count: 0,
            remaining_output_tokens: 100,
            arrival_seq: 1,
            committed_kv_tokens: 20,
        },
        PreemptionCandidate {
            req_id: RequestId(2),
            seq_slot: SeqSlot {
                seq_id: 1,
                generation: 2,
            },
            priority: 0,
            preemption_count: 0,
            remaining_output_tokens: 50,
            arrival_seq: 2,
            committed_kv_tokens: 20,
        },
        PreemptionCandidate {
            req_id: RequestId(3),
            seq_slot: SeqSlot {
                seq_id: 2,
                generation: 3,
            },
            priority: 0,
            preemption_count: 0,
            remaining_output_tokens: 50,
            arrival_seq: 3, // youngest tie-breaker loses
            committed_kv_tokens: 20,
        },
    ];

    // Disabled by default.
    assert_eq!(
        select_preemption_victim(&cands, &PreemptionPolicy::default(), true, 8),
        PreemptionDecision::RefusedDisabled
    );

    // Hybrid/recurrent without verified checkpoint MUST refuse.
    let hyb_pol = PreemptionPolicy {
        enabled: true,
        preferred_mode: PreemptionMode::RecomputeFromPrefix,
        max_preemptions_per_request: 2,
        is_hybrid_recurrent: true,
        hybrid_checkpoint_verified: false,
    };
    assert_eq!(
        select_preemption_victim(&cands, &hyb_pol, false, 0),
        PreemptionDecision::RefusedHybridRecurrent
    );

    // Verified checkpoint allows deterministic victim selection (req 3: lowest prio, youngest).
    let ok_pol = PreemptionPolicy {
        hybrid_checkpoint_verified: true,
        preferred_mode: PreemptionMode::HostTierOffload,
        ..hyb_pol
    };
    assert_eq!(
        select_preemption_victim(&cands, &ok_pol, true, 4),
        PreemptionDecision::Victim {
            req_id: RequestId(3),
            action: PreemptionMode::HostTierOffload
        }
    );
    // Without paged_kv + host blocks, degrades cleanly to RecomputeFromPrefix.
    assert_eq!(
        select_preemption_victim(&cands, &ok_pol, false, 0),
        PreemptionDecision::Victim {
            req_id: RequestId(3),
            action: PreemptionMode::RecomputeFromPrefix
        }
    );

    // Anti-livelock cap: all candidates at max_preemptions -> RefusedAllMaxPreemptions.
    let capped: Vec<PreemptionCandidate> = cands
        .iter()
        .map(|c| PreemptionCandidate {
            preemption_count: 2,
            ..*c
        })
        .collect();
    assert_eq!(
        select_preemption_victim(&capped, &ok_pol, true, 4),
        PreemptionDecision::RefusedAllMaxPreemptions
    );
}

#[test]
fn opt_in_recompute_from_prefix_preserves_tokens_without_duplicates_and_host_offload_works() {
    // RecomputeFromPrefix under non-conservative KV overcommit (cap = 10).
    let eng = AdaptiveMockEngine::new(10, 16, 2, false);
    let cfg = SchedulerConfig {
        max_active_seqs: 2,
        max_batch_tokens: 16,
        prefill_chunk_size: 16,
        conservative_output_reservation: false,
        preemption_enabled: true,
        max_preemptions_per_request: 2,
        preemption_mode: PreemptionMode::RecomputeFromPrefix,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("sched");
    let (s1, r1) = SyncChannelSink::channel(32);
    let (s2, r2) = SyncChannelSink::channel(32);
    sched.submit(spec(4, 4), Box::new(s1)).expect("r1");
    sched.submit(spec(4, 4), Box::new(s2)).expect("r2");

    let (mut t1, mut term1) = (Vec::new(), Vec::new());
    let (mut t2, mut term2) = (Vec::new(), Vec::new());
    for _ in 0..40 {
        if !sched.has_pending_work() {
            break;
        }
        sched.step();
        drain_events(&r1, &mut t1, &mut term1);
        drain_events(&r2, &mut t2, &mut term2);
    }
    assert_eq!(term1.len(), 1);
    assert_eq!(term2.len(), 1);
    assert!(matches!(term1[0], SchedulerEvent::Completed(_)));
    assert!(matches!(term2[0], SchedulerEvent::Completed(_)));
    // Exact monotonic step indices 0..4 with zero duplicates and zero lost tokens.
    let idx1: Vec<usize> = t1.iter().map(|(_, s)| *s).collect();
    let idx2: Vec<usize> = t2.iter().map(|(_, s)| *s).collect();
    assert_eq!(idx1, vec![0, 1, 2, 3]);
    assert_eq!(idx2, vec![0, 1, 2, 3]);
    let snap = sched.snapshot();
    assert!(snap.preemptions_total >= 1);
    assert!(snap.decision_counters.preempt_recompute >= 1);
    assert_eq!(snap.kv_tokens_reserved, 0);
    assert_eq!(snap.kv_tokens_committed, 0);

    // HostTierOffload under Critical pressure with paged_kv && host_blocks > 0.
    let mut eng_h = AdaptiveMockEngine::new(32, 32, 2, true);
    eng_h.support_host_offload = true;
    let cfg_h = SchedulerConfig {
        max_active_seqs: 2,
        max_batch_tokens: 32,
        prefill_chunk_size: 16,
        paged_kv: true,
        paged_host_blocks: 8,
        preemption_enabled: true,
        preemption_mode: PreemptionMode::HostTierOffload,
        ..Default::default()
    };
    let mut sched_h = Scheduler::new(eng_h, cfg_h).expect("sched_h");
    let sf = Arc::new(SafetyFloorHeadroom::new());
    sched_h.set_safety_floor_headroom(Arc::clone(&sf));
    let (sh, rh) = SyncChannelSink::channel(32);
    sched_h.submit(spec(4, 3), Box::new(sh)).expect("req");
    sched_h.step(); // prefill + first token
    sf.update_from_floors(
        PressureBand::Critical,
        Some(128 * MIB),
        Some(256 * MIB),
        Some(128 * MIB),
        Some(256 * MIB),
        None,
        None,
        false,
        true,
    );
    sched_h.step(); // triggers HostTierOffload
    assert_eq!(sched_h.engine().offload_calls, 1);
    assert_eq!(sched_h.snapshot().decision_counters.preempt_host_offload, 1);

    // Pressure clears -> restores from host and completes without duplicate tokens.
    sf.update_from_floors(
        PressureBand::Normal,
        Some(4 * GIB),
        Some(256 * MIB),
        Some(4 * GIB),
        Some(256 * MIB),
        None,
        None,
        false,
        true,
    );
    let (mut th, mut termh) = (Vec::new(), Vec::new());
    for _ in 0..20 {
        if !sched_h.has_pending_work() {
            break;
        }
        sched_h.step();
        drain_events(&rh, &mut th, &mut termh);
    }
    assert_eq!(sched_h.engine().restore_calls, 1);
    assert_eq!(termh.len(), 1);
    let idxh: Vec<usize> = th.iter().map(|(_, s)| *s).collect();
    assert_eq!(idxh, vec![0, 1, 2]);
}

#[test]
fn cancellation_and_failure_reclaim_all_slots_and_serde_defaults_stay_backward_compatible() {
    // Immediate cancellation during sampling (same step!) + failure reclamation.
    let mut eng = AdaptiveMockEngine::new(64, 32, 2, false);
    let req_spec = spec(4, 10);
    eng.cancel_on_sample_req_flag = Some(Arc::clone(&req_spec.cancel_flag));
    eng.cancel_after_samples = 0; // cancel during eval_batch -> immediate same-step reclaim!
    let mut sched = Scheduler::new(eng, SchedulerConfig::default()).expect("sched");
    let (s1, r1) = SyncChannelSink::channel(16);
    let _rid = sched.submit(req_spec, Box::new(s1)).expect("r1");
    sched.step(); // cancels mid-sampling and reclaims immediately in same step!
    assert_eq!(sched.active_count(), 0);
    assert!(sched.engine().seqs.is_empty());
    let snap = sched.snapshot();
    assert_eq!(snap.kv_tokens_reserved, 0);
    assert_eq!(snap.kv_tokens_committed, 0);
    assert_eq!(snap.seq_alloc_count, snap.seq_reclaim_count);
    assert_eq!(snap.decision_counters.reclaimed_cancelled, 1);
    let (mut t1, mut term1) = (Vec::new(), Vec::new());
    drain_events(&r1, &mut t1, &mut term1);
    assert!(matches!(term1.as_slice(), [SchedulerEvent::Cancelled(_)]));

    // Eval failure reclaims cleanly and increments ReclaimedFailed.
    sched.engine_mut().fail_next_eval = true;
    let (s2, r2) = SyncChannelSink::channel(16);
    let _rid2 = sched.submit(spec(4, 4), Box::new(s2)).expect("r2");
    sched.step();
    assert_eq!(sched.active_count(), 0);
    assert!(sched.engine().seqs.is_empty());
    let snap2 = sched.snapshot();
    assert_eq!(snap2.kv_tokens_reserved, 0);
    assert_eq!(snap2.decision_counters.reclaimed_failed, 1);
    assert_eq!(snap2.seq_alloc_count, snap2.seq_reclaim_count);
    let (mut t2, mut term2) = (Vec::new(), Vec::new());
    drain_events(&r2, &mut t2, &mut term2);
    assert!(matches!(term2.as_slice(), [SchedulerEvent::Failed { .. }]));

    // Closed sink disconnects immediately.
    struct ClosedSink;
    impl EventSink for ClosedSink {
        fn try_send(&self, _: SchedulerEvent) -> PushResult {
            PushResult::Closed
        }
        fn is_closed(&self) -> bool {
            true
        }
    }
    let _rid3 = sched.submit(spec(4, 4), Box::new(ClosedSink)).expect("r3");
    sched.step();
    assert_eq!(sched.active_count(), 0);
    assert_eq!(sched.snapshot().decision_counters.reclaimed_cancelled, 2);

    // Backward-compatible serde deserialization of legacy JSON lacking Z7.3 fields.
    let legacy_cfg = r#"{
        "max_active_seqs": 2,
        "max_batch_tokens": 256,
        "prefill_chunk_size": 64,
        "decode_priority": true,
        "enable_mixed_batch": true,
        "max_decode_consecutive_steps": 4,
        "max_prefill_consecutive_steps": 2,
        "max_queue_depth": 8,
        "max_hol_skips": 2,
        "output_buffer_capacity": 32,
        "slow_consumer_policy": "CancelOnFull",
        "gpu_memory_budget_bytes": 0,
        "host_memory_budget_bytes": 0,
        "paged_kv": false,
        "paged_block_size": 16,
        "conservative_output_reservation": true
    }"#;
    let parsed_cfg: SchedulerConfig = serde_json::from_str(legacy_cfg).expect("legacy cfg");
    assert!(!parsed_cfg.preemption_enabled);
    assert_eq!(parsed_cfg.max_preemptions_per_request, 2);
    assert_eq!(parsed_cfg.aging_boost_interval_ms, 2_000);

    let legacy_budget = r#"{
        "model_weight_gpu_bytes": 0,
        "model_weight_host_bytes": 0,
        "gpu_memory_budget_bytes": 0,
        "host_memory_budget_bytes": 0,
        "kv_reserved_gpu_bytes": 0,
        "kv_reserved_host_bytes": 0,
        "kv_alignment_padding_bytes": 0,
        "compute_workspace_gpu_bytes": 0,
        "compute_workspace_cpu_bytes": 0,
        "temp_graph_buffer_bytes": 0,
        "migration_staging_bytes": 0,
        "kv_row_bytes_all_layers": 1024,
        "n_ctx": 512,
        "n_seq_max": 4,
        "kv_token_capacity": 512,
        "paged_kv": false,
        "paged_block_size": 16
    }"#;
    let parsed_b: ResourceBudget = serde_json::from_str(legacy_budget).expect("legacy budget");
    assert_eq!(parsed_b.expert_cache_gpu_bytes, 0);
    assert_eq!(parsed_b.kv_fragmentation_overhead_ratio, 0.0);

    let _ = serde_json::to_string(&SchedulerSnapshot::default()).expect("snap json");
    let _ = serde_json::to_string(&StepTelemetry::default()).expect("step json");
    let _ = serde_json::to_string(&RequestStats::default()).expect("stats json");
}

#[test]
fn safety_floor_headroom_seqlock_never_returns_torn_snapshots() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let state_a = SafetyFloorHeadroomSnapshot {
        pressure_band: PressureBand::Critical,
        host_headroom_bytes: Some(-100),
        vram_headroom_bytes: Some(-200),
        swap_headroom_bytes: Some(-50),
        is_unified_memory: false,
        has_discrete_vram: true,
        update_seq: 0,
    };
    let state_b = SafetyFloorHeadroomSnapshot {
        pressure_band: PressureBand::Normal,
        host_headroom_bytes: Some(500),
        vram_headroom_bytes: None,
        swap_headroom_bytes: None,
        is_unified_memory: true,
        has_discrete_vram: false,
        update_seq: 0,
    };
    let hd = Arc::new(SafetyFloorHeadroom::new());
    hd.update(state_a);
    let done = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    for wi in 0..2 {
        let hd_w = Arc::clone(&hd);
        handles.push(thread::spawn(move || {
            for i in 0..5_000usize {
                hd_w.update(if (i + wi) % 2 == 0 { state_a } else { state_b });
            }
        }));
    }
    for _ in 0..2 {
        let hd_r = Arc::clone(&hd);
        let done_r = Arc::clone(&done);
        handles.push(thread::spawn(move || {
            let mut prev_seq = 0u64;
            let mut seen = 0usize;
            while !done_r.load(Ordering::Acquire) || seen < 1_000 {
                let s = hd_r.snapshot();
                assert!(
                    s.update_seq >= prev_seq,
                    "seqlock generation regressed: {} < {}",
                    s.update_seq,
                    prev_seq
                );
                prev_seq = s.update_seq;
                let matches_a = s.pressure_band == state_a.pressure_band
                    && s.host_headroom_bytes == state_a.host_headroom_bytes
                    && s.vram_headroom_bytes == state_a.vram_headroom_bytes
                    && s.swap_headroom_bytes == state_a.swap_headroom_bytes
                    && s.is_unified_memory == state_a.is_unified_memory
                    && s.has_discrete_vram == state_a.has_discrete_vram;
                let matches_b = s.pressure_band == state_b.pressure_band
                    && s.host_headroom_bytes == state_b.host_headroom_bytes
                    && s.vram_headroom_bytes == state_b.vram_headroom_bytes
                    && s.swap_headroom_bytes == state_b.swap_headroom_bytes
                    && s.is_unified_memory == state_b.is_unified_memory
                    && s.has_discrete_vram == state_b.has_discrete_vram;
                assert!(matches_a || matches_b, "observed torn snapshot: {s:?}");
                seen += 1;
            }
        }));
    }
    for h in handles.drain(..2) {
        h.join().expect("writer");
    }
    done.store(true, Ordering::Release);
    for h in handles {
        h.join().expect("reader");
    }
}

#[test]
fn host_offload_restore_failure_fallback_skips_stale_fork_from_req() {
    let mut eng = AdaptiveMockEngine::new(64, 32, 4, true);
    eng.support_host_offload = true;
    let cfg = SchedulerConfig {
        max_active_seqs: 4,
        max_batch_tokens: 32,
        prefill_chunk_size: 16,
        paged_kv: true,
        paged_host_blocks: 8,
        preemption_enabled: true,
        preemption_mode: PreemptionMode::HostTierOffload,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("sched");
    let sf = Arc::new(SafetyFloorHeadroom::new());
    sched.set_safety_floor_headroom(Arc::clone(&sf));

    let mut parent_spec = spec(4, 3);
    parent_spec.isolation_domain = Some("tenant-a".into());
    let (sp, _rp) = SyncChannelSink::channel(32);
    let pid = sched.submit(parent_spec, Box::new(sp)).expect("parent");
    sched.step(); // parent prefills + decodes token 0 (remaining=2)

    let mut child_spec = spec(4, 5);
    child_spec.isolation_domain = Some("tenant-a".into());
    child_spec.fork_from_req = Some(pid);
    child_spec.fork_prefix_len = 3;
    let (sc, rc) = SyncChannelSink::channel(32);
    sched.submit(child_spec, Box::new(sc)).expect("child");
    sched.step(); // child forks on initial admission, prefills last token, emits token 0 (remaining=4 > parent remaining=1)

    // Trigger Critical pressure to offload child (largest remaining output).
    sf.update_from_floors(
        PressureBand::Critical,
        Some(64 * MIB),
        Some(256 * MIB),
        Some(64 * MIB),
        Some(256 * MIB),
        None,
        None,
        false,
        true,
    );
    sched.step();
    assert_eq!(sched.engine().offload_calls, 1);

    // Force kv_restore_from_host failure and record fork_calls before re-admission.
    let forks_before_restore = sched.engine().fork_calls;
    sched.engine_mut().fail_next_restore = true;
    sf.update_from_floors(
        PressureBand::Normal,
        Some(4 * GIB),
        Some(256 * MIB),
        Some(4 * GIB),
        Some(256 * MIB),
        None,
        None,
        false,
        true,
    );
    let (mut tc, mut termc) = (Vec::new(), Vec::new());
    for _ in 0..20 {
        if !sched.has_pending_work() {
            break;
        }
        sched.step();
        drain_events(&rc, &mut tc, &mut termc);
    }
    assert_eq!(
        sched.engine().fork_calls,
        forks_before_restore,
        "restore fallback to recompute_from_prefix must NOT run seq_fork_prefix"
    );
    assert_eq!(termc.len(), 1);
    let idx: Vec<usize> = tc.iter().map(|(_, s)| *s).collect();
    assert_eq!(idx, vec![0, 1, 2, 3, 4]);
}
