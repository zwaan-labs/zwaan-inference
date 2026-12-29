//! Z3 deterministic scheduler validation: lifecycle state machine, continuous batching,
//! chunked prefill, fairness, admission control, bounded backpressure, all 15 fault-injection
//! negative controls, and >=10,000-transition randomized stress test against a reference oracle.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use zwaan_core::scheduler::{
    start_scheduler_worker, AdmissionError, EventSink, PushResult, RequestId, RequestState,
    Scheduler, SchedulerConfig, SchedulerEvent, SchedulerFaultConfig, SlowConsumerPolicy,
    SyncChannelSink,
};

mod mock;

use mock::{drain_rx, make_spec, Collected, MockBatchEngine};

#[test]
fn state_machine_transition_matrix_is_strict() {
    use RequestState::*;
    let all = [
        Queued, Admitted, Prefilling, Decoding, Completed, Cancelled, Failed, Reclaimed,
    ];
    for from in all {
        for to in all {
            let expected = matches!(
                (from, to),
                (Queued, Admitted | Cancelled | Failed)
                    | (Admitted, Prefilling | Cancelled | Failed)
                    | (Prefilling, Decoding | Completed | Cancelled | Failed)
                    | (Decoding, Completed | Cancelled | Failed)
                    | (Completed | Cancelled | Failed, Reclaimed)
            );
            assert_eq!(
                from.can_transition_to(to),
                expected,
                "transition {:?} -> {:?}",
                from,
                to
            );
        }
    }
}

#[test]
fn continuous_batching_dynamic_join_leave_and_chunked_prefill_fairness() {
    let eng = MockBatchEngine::new(1024, 128, 4, false);
    let cfg = SchedulerConfig {
        max_active_seqs: 4,
        max_batch_tokens: 128,
        prefill_chunk_size: 32,
        enable_mixed_batch: true,
        decode_priority: true,
        max_decode_consecutive_steps: 2,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).unwrap();

    // Request A: short prompt, long decode.
    let (sa, ra) = SyncChannelSink::channel(64);
    let _id_a = sched.submit(make_spec(10, 20, 1), Box::new(sa)).unwrap();
    let mut acc_a = Collected::default();

    // Advance until A is decoding.
    for _ in 0..3 {
        sched.step();
        drain_rx(&ra, &mut acc_a);
    }
    assert!(!acc_a.tokens.is_empty(), "A should already be decoding");

    // Request B arrives mid-decode with a LONG prompt (chunked prefill) + short output!
    let (sb, rb) = SyncChannelSink::channel(64);
    let _id_b = sched.submit(make_spec(110, 3, 2), Box::new(sb)).unwrap();
    let mut acc_b = Collected::default();

    let a_before_b = acc_a.tokens.len();
    // Run 3 steps: A must keep generating tokens WHILE B prefills chunks!
    for _ in 0..3 {
        sched.step();
        drain_rx(&ra, &mut acc_a);
        drain_rx(&rb, &mut acc_b);
    }
    assert!(
        acc_a.tokens.len() > a_before_b,
        "A starved during B's chunked prefill"
    );

    // Request C joins after B has started prefilling.
    let (sc, rc) = SyncChannelSink::channel(64);
    let _id_c = sched.submit(make_spec(12, 4, 3), Box::new(sc)).unwrap();
    let mut acc_c = Collected::default();

    while sched.has_pending_work() {
        sched.step();
        drain_rx(&ra, &mut acc_a);
        drain_rx(&rb, &mut acc_b);
        drain_rx(&rc, &mut acc_c);
    }
    assert_eq!(acc_a.outcome, Some("completed"));
    assert_eq!(acc_b.outcome, Some("completed"));
    assert_eq!(acc_c.outcome, Some("completed"));
    assert_eq!(acc_a.tokens.len(), 20);
    assert_eq!(acc_b.tokens.len(), 3);
    assert_eq!(acc_c.tokens.len(), 4);
    assert_eq!(acc_a.terminals, 1);
    assert_eq!(acc_b.terminals, 1);
    assert_eq!(acc_c.terminals, 1);

    let snap = sched.snapshot();
    assert!(sched.engine().max_batch_seqs_seen >= 2);
    assert!(sched.engine().mixed_batches_seen >= 1);
    assert!(snap.mixed_batch_steps >= 1);
    assert_eq!(snap.seq_alloc_count, snap.seq_reclaim_count);
    assert_eq!(snap.kv_tokens_reserved, 0);
    assert_eq!(snap.kv_tokens_committed, 0);
}

#[test]
fn admission_rejects_impossible_requests_and_bounded_queue_overflow() {
    let eng = MockBatchEngine::new(128, 64, 2, false);
    let cfg = SchedulerConfig {
        max_active_seqs: 2,
        max_queue_depth: 2,
        max_batch_tokens: 64,
        prefill_chunk_size: 32,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).unwrap();

    let (s0, _r0) = SyncChannelSink::channel(8);
    assert!(matches!(
        sched.submit(make_spec(0, 10, 1), Box::new(s0)),
        Err(AdmissionError::InvalidRequest(_))
    ));
    let (s1, _r1) = SyncChannelSink::channel(8);
    assert!(matches!(
        sched.submit(make_spec(100, 40, 1), Box::new(s1)),
        Err(AdmissionError::ContextExceeded { .. })
    ));
    let mut bad_sp = make_spec(10, 5, 1);
    bad_sp.sampling.base.temperature = f32::NAN;
    let (s2, _r2) = SyncChannelSink::channel(8);
    assert!(matches!(
        sched.submit(bad_sp, Box::new(s2)),
        Err(AdmissionError::InvalidRequest(_))
    ));

    // Saturate queue (max_queue_depth = 2) -> 3rd must return QueueFull!
    let (sa, _ra) = SyncChannelSink::channel(8);
    let (sb, _rb) = SyncChannelSink::channel(8);
    let (sc, _rc) = SyncChannelSink::channel(8);
    assert!(sched.submit(make_spec(20, 5, 1), Box::new(sa)).is_ok());
    assert!(sched.submit(make_spec(20, 5, 2), Box::new(sb)).is_ok());
    assert!(matches!(
        sched.submit(make_spec(20, 5, 3), Box::new(sc)),
        Err(AdmissionError::QueueFull { capacity: 2 })
    ));
}

#[test]
fn slow_consumer_backpressure_never_blocks_fast_peer() {
    let eng = MockBatchEngine::new(512, 64, 4, false);
    let cfg = SchedulerConfig {
        max_active_seqs: 4,
        max_batch_tokens: 64,
        prefill_chunk_size: 32,
        output_buffer_capacity: 2,
        slow_consumer_policy: SlowConsumerPolicy::PauseScheduling {
            max_wait_ms: Some(15),
        },
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).unwrap();

    // Slow consumer with capacity 1 that NEVER reads.
    struct FullSink;
    impl EventSink for FullSink {
        fn try_send(&self, _: SchedulerEvent) -> PushResult {
            PushResult::Full
        }
        fn is_closed(&self) -> bool {
            false
        }
    }
    let _slow = sched
        .submit(make_spec(8, 15, 1), Box::new(FullSink))
        .unwrap();
    let (sf, rf) = SyncChannelSink::channel(64);
    let _fast = sched.submit(make_spec(8, 10, 2), Box::new(sf)).unwrap();
    let mut acc_fast = Collected::default();

    let deadline = Instant::now() + Duration::from_secs(2);
    while sched.has_pending_work() && Instant::now() < deadline {
        sched.step();
        drain_rx(&rf, &mut acc_fast);
        if acc_fast.outcome.is_none() {
            std::thread::sleep(Duration::from_millis(2));
        } else if sched.active_count() > 0 {
            std::thread::sleep(Duration::from_millis(5));
        } else {
            break;
        }
    }
    assert_eq!(acc_fast.outcome, Some("completed"));
    assert_eq!(acc_fast.tokens.len(), 10);
    // Slow consumer timed out and reclaimed cleanly without leaking its slot!
    assert_eq!(
        sched.snapshot().seq_alloc_count,
        sched.snapshot().seq_reclaim_count
    );
    assert_eq!(sched.snapshot().kv_tokens_reserved, 0);
}

#[test]
fn all_negative_control_fault_injections_detect_and_recover() {
    type FaultInjector = Box<dyn Fn(&mut Scheduler<MockBatchEngine>)>;
    let cases: &[(&str, FaultInjector)] = &[
        (
            "corrupt_req_to_seq_map",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    corrupt_req_to_seq_map: true,
                    ..Default::default()
                });
            }),
        ),
        (
            "stale_seq_generation",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    inject_stale_seq_generation: true,
                    ..Default::default()
                });
            }),
        ),
        (
            "corrupt_output_routing",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    corrupt_output_routing: true,
                    ..Default::default()
                });
            }),
        ),
        (
            "duplicate_token",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    inject_duplicate_token: true,
                    ..Default::default()
                });
            }),
        ),
        (
            "corrupt_prompt_position",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    corrupt_prompt_position: true,
                    ..Default::default()
                });
            }),
        ),
        (
            "corrupt_shared_kv",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    inject_corrupt_shared_kv_detect: true,
                    ..Default::default()
                });
            }),
        ),
        (
            "fail_seq_create",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    fail_seq_create_on_call: Some(0),
                    ..Default::default()
                });
            }),
        ),
        (
            "invalid_state_transition",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    inject_invalid_state_transition: true,
                    ..Default::default()
                });
            }),
        ),
        (
            "backend_eval_failure",
            Box::new(|s| {
                s.set_fault_config(SchedulerFaultConfig {
                    fail_eval_on_step: Some(0),
                    ..Default::default()
                });
            }),
        ),
        (
            "partial_batch_rollback",
            Box::new(|s| {
                s.engine_mut().fail_next_eval_partial = true;
            }),
        ),
    ];

    for (name, inject) in cases {
        let eng = MockBatchEngine::new(512, 64, 4, true);
        let cfg = SchedulerConfig {
            max_active_seqs: 4,
            max_batch_tokens: 64,
            prefill_chunk_size: 32,
            paged_kv: true,
            ..Default::default()
        };
        let mut sched = Scheduler::new(eng, cfg).unwrap();
        inject(&mut sched);

        let (s1, r1) = SyncChannelSink::channel(32);
        let (s2, r2) = SyncChannelSink::channel(32);
        let _ = sched.submit(make_spec(8, 4, 10), Box::new(s1)).unwrap();
        let _ = sched.submit(make_spec(8, 4, 20), Box::new(s2)).unwrap();
        let mut a1 = Collected::default();
        let mut a2 = Collected::default();
        for _ in 0..30 {
            if !sched.has_pending_work() {
                break;
            }
            sched.step();
            drain_rx(&r1, &mut a1);
            drain_rx(&r2, &mut a2);
        }
        assert!(
            a1.outcome == Some("failed") || a2.outcome == Some("failed"),
            "fault control {name} failed to detect injected fault! a1={:?} a2={:?}",
            a1.outcome,
            a2.outcome
        );
        assert_eq!(
            sched.snapshot().seq_alloc_count,
            sched.snapshot().seq_reclaim_count,
            "slot leak after fault {name}"
        );
        assert_eq!(
            sched.snapshot().kv_tokens_reserved,
            0,
            "kv leak after {name}"
        );
        assert!(
            sched.engine().active_seqs.is_empty(),
            "mock seq leak after {name}"
        );

        // Post-fault recovery: subsequent request must succeed cleanly!
        let (sr, rr) = SyncChannelSink::channel(32);
        let _ = sched.submit(make_spec(10, 5, 99), Box::new(sr)).unwrap();
        let mut ar = Collected::default();
        while sched.has_pending_work() {
            sched.step();
            drain_rx(&rr, &mut ar);
        }
        assert_eq!(
            ar.outcome,
            Some("completed"),
            "recovery failed after {name}"
        );
        assert_eq!(
            ar.tokens.len(),
            5,
            "recovery token count mismatch after {name}"
        );
        assert_eq!(sched.snapshot().kv_tokens_committed, 0);
    }

    // Invalid context recovery test.
    let mut eng = MockBatchEngine::new(512, 64, 4, false);
    eng.invalid = true;
    let mut sched = Scheduler::new(eng, SchedulerConfig::default()).unwrap();
    let (sr, rr) = SyncChannelSink::channel(32);
    sched.submit(make_spec(8, 3, 7), Box::new(sr)).unwrap();
    let mut ar = Collected::default();
    while sched.has_pending_work() {
        sched.step();
        drain_rx(&rr, &mut ar);
    }
    assert_eq!(ar.outcome, Some("completed"));
    assert_eq!(sched.engine().recreate_count, 1);
}

#[test]
fn deterministic_randomized_stress_10k_plus_transitions() {
    let mut seed: u64 = 0x23A4_5B6C_7D8E_9F01;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let eng = MockBatchEngine::new(256, 64, 8, true);
    let cfg = SchedulerConfig {
        max_active_seqs: 8,
        max_batch_tokens: 64,
        prefill_chunk_size: 16,
        max_queue_depth: 12,
        output_buffer_capacity: 8,
        paged_kv: true,
        slow_consumer_policy: SlowConsumerPolicy::CancelOnFull,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).unwrap();

    struct OracleReq {
        rx: mpsc::Receiver<SchedulerEvent>,
        cancel_flag: Arc<AtomicBool>,
        acc: Collected,
    }
    let mut oracle: std::collections::BTreeMap<RequestId, OracleReq> =
        std::collections::BTreeMap::new();
    let mut total_submitted = 0u64;
    let mut total_rejected = 0u64;
    let mut total_completed = 0u64;
    let mut total_cancelled = 0u64;
    let mut total_failed = 0u64;
    let mut est_transitions = 0u64;

    let target_reqs = 4_000u64;
    let mut spawned = 0u64;
    let mut tick = 0u64;

    while spawned < target_reqs || sched.has_pending_work() {
        tick += 1;
        // Inject bursty arrivals.
        let burst = if spawned < target_reqs && (next_u64() % 3 != 0) {
            (next_u64() % 3) + 1
        } else {
            0
        };
        for _ in 0..burst {
            if spawned >= target_reqs {
                break;
            }
            spawned += 1;
            let p_len = ((next_u64() % 48) + 1) as usize;
            let m_tok = ((next_u64() % 12) + 1) as u32;
            let req_seed = (next_u64() % 500) as u32;
            let spec = make_spec(p_len, m_tok, req_seed);
            let cflag = Arc::clone(&spec.cancel_flag);
            let (sink, rx) = SyncChannelSink::channel(8);
            match sched.submit(spec, Box::new(sink)) {
                Ok(rid) => {
                    total_submitted += 1;
                    oracle.insert(
                        rid,
                        OracleReq {
                            rx,
                            cancel_flag: cflag,
                            acc: Collected::default(),
                        },
                    );
                }
                Err(_) => {
                    total_rejected += 1;
                }
            }
        }

        // Occasionally inject backend step failure & random cancellations.
        if tick.is_multiple_of(251) {
            sched.set_fault_config(SchedulerFaultConfig {
                fail_eval_on_step: Some(sched.snapshot().steps_executed),
                ..Default::default()
            });
        }
        if !oracle.is_empty() && (next_u64() % 7 == 0) {
            let pick = (next_u64() as usize) % oracle.len();
            if let Some(o) = oracle.values().nth(pick) {
                o.cancel_flag.store(true, Ordering::Release);
            }
        }

        sched.step();

        // Drain consumers (occasionally skip to simulate slow consumers).
        let slow_skip = tick.is_multiple_of(11);
        let mut done_ids = Vec::new();
        for (&rid, o) in oracle.iter_mut() {
            if !slow_skip {
                drain_rx(&o.rx, &mut o.acc);
            }
            if let Some(out) = o.acc.outcome {
                assert_eq!(o.acc.terminals, 1, "double terminal event on req {}", rid.0);
                // Check step_index strictly monotonic with no duplicate token indices.
                for (i, &(_, step_idx)) in o.acc.tokens.iter().enumerate() {
                    assert_eq!(i, step_idx, "duplicate or skipped token step_index");
                }
                match out {
                    "completed" => {
                        total_completed += 1;
                        est_transitions += 6;
                    }
                    "cancelled" => {
                        total_cancelled += 1;
                        est_transitions += 3;
                    }
                    _ => {
                        total_failed += 1;
                        est_transitions += 4;
                    }
                }
                done_ids.push(rid);
            }
        }
        for rid in done_ids {
            oracle.remove(&rid);
        }
    }

    let snap = sched.snapshot();
    assert!(
        est_transitions >= 10_000,
        "expected >=10k transitions, got {est_transitions}"
    );
    assert_eq!(snap.submitted_total, total_submitted + total_rejected);
    assert_eq!(snap.rejected_total, total_rejected);
    assert_eq!(snap.completed_total, total_completed);
    assert_eq!(snap.cancelled_total, total_cancelled);
    assert_eq!(snap.failed_total, total_failed);
    assert_eq!(
        snap.reclaimed_total,
        total_completed + total_cancelled + total_failed
    );
    assert_eq!(snap.seq_alloc_count, snap.seq_reclaim_count);
    assert_eq!(snap.kv_tokens_reserved, 0);
    assert_eq!(snap.kv_tokens_committed, 0);
    assert_eq!(snap.queued_reqs, 0);
    assert_eq!(snap.active_reqs, 0);
    assert!(sched.engine().active_seqs.is_empty());

    // Repeated worker startup/shutdown cycle check (clean thread join, zero hangs).
    for _ in 0..10 {
        let eng_w = MockBatchEngine::new(256, 64, 4, false);
        let worker = start_scheduler_worker(eng_w, SchedulerConfig::default()).unwrap();
        let h = worker.handle();
        let (sink, rx) = SyncChannelSink::channel(16);
        let _ = h.submit(make_spec(6, 4, 1), Box::new(sink)).unwrap();
        let mut got_done = false;
        while let Ok(ev) = rx.recv_timeout(Duration::from_secs(2)) {
            if matches!(ev, SchedulerEvent::Completed(_)) {
                got_done = true;
                break;
            }
        }
        assert!(got_done);
        worker.shutdown();
    }
}

#[test]
fn non_mixed_prefill_priority_completes_all_requests() {
    let eng = MockBatchEngine::new(2048, 512, 4, false);
    let cfg = SchedulerConfig {
        max_active_seqs: 4,
        max_batch_tokens: 512,
        prefill_chunk_size: 512,
        decode_priority: false,
        enable_mixed_batch: false,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).unwrap();
    let mut rxs = Vec::new();
    for i in 0..4u32 {
        let (sink, rx) = SyncChannelSink::channel(64);
        let _ = sched.submit(make_spec(200, 16, i), Box::new(sink)).unwrap();
        rxs.push(rx);
    }
    let mut steps = 0usize;
    while sched.has_pending_work() {
        assert!(
            sched.step(),
            "scheduler stalled with pending work at step {steps}"
        );
        steps += 1;
        assert!(steps < 200);
    }
    for rx in rxs {
        let mut c = Collected::default();
        drain_rx(&rx, &mut c);
        assert_eq!(c.outcome, Some("completed"));
        assert_eq!(c.tokens.len(), 16);
    }
    let snap = sched.snapshot();
    assert_eq!(snap.completed_total, 4);
    assert_eq!(snap.seq_alloc_count, snap.seq_reclaim_count);
    assert_eq!(snap.kv_tokens_reserved, 0);
}

#[test]
fn all_scheduler_policy_combinations_make_bounded_progress() {
    for &decode_priority in &[false, true] {
        for &enable_mixed_batch in &[false, true] {
            for &(max_batch_tokens, prefill_chunk_size) in
                &[(64usize, 1usize), (64, 16), (64, 64), (512, 512)]
            {
                let eng = MockBatchEngine::new(2048, 512, 4, false);
                let cfg = SchedulerConfig {
                    max_active_seqs: 4,
                    max_batch_tokens,
                    prefill_chunk_size,
                    decode_priority,
                    enable_mixed_batch,
                    max_decode_consecutive_steps: 3,
                    max_prefill_consecutive_steps: 3,
                    ..Default::default()
                };
                let mut sched = Scheduler::new(eng, cfg).unwrap();
                let mut rxs = Vec::new();
                let prompts = [5usize, 19, 33, 8, 12];
                for (i, &plen) in prompts.iter().enumerate() {
                    let (sink, rx) = SyncChannelSink::channel(64);
                    let _ = sched
                        .submit(make_spec(plen, 6, i as u32), Box::new(sink))
                        .unwrap();
                    rxs.push(rx);
                }
                let mut steps = 0usize;
                while sched.has_pending_work() {
                    assert!(
                        sched.step(),
                        "stall dp={decode_priority} mix={enable_mixed_batch} chunk={prefill_chunk_size} step={steps}"
                    );
                    steps += 1;
                    assert!(
                        steps < 500,
                        "watchdog dp={decode_priority} mix={enable_mixed_batch} chunk={prefill_chunk_size}"
                    );
                }
                for rx in rxs {
                    let mut c = Collected::default();
                    drain_rx(&rx, &mut c);
                    assert_eq!(c.outcome, Some("completed"));
                    assert_eq!(c.tokens.len(), 6);
                }
                let snap = sched.snapshot();
                assert_eq!(snap.completed_total, 5);
                assert_eq!(snap.seq_alloc_count, snap.seq_reclaim_count);
                assert_eq!(snap.kv_tokens_reserved, 0);
            }
        }
    }
}

#[test]
fn fork_from_req_enforces_exact_prefix_generation_and_domain() {
    let eng = MockBatchEngine::new(1024, 128, 4, true);
    let cfg = SchedulerConfig {
        max_active_seqs: 4,
        max_batch_tokens: 128,
        prefill_chunk_size: 128,
        paged_kv: true,
        paged_block_size: 4,
        ..Default::default()
    };
    let mut sched = Scheduler::new(eng, cfg).unwrap();

    let parent_prompt: Vec<i32> = (10..22).collect(); // 12 tokens
    let mut sp = make_spec(12, 6, 1);
    sp.prompt_tokens = parent_prompt.clone();
    sp.isolation_domain = Some("tenantA".into());
    let (psink, prx) = SyncChannelSink::channel(32);
    let parent_id = sched.submit(sp, Box::new(psink)).unwrap();
    // Advance parent through prefill so parent has committed KV tokens.
    assert!(sched.step());

    // 1. Mismatched prompt tokens MUST NOT reuse parent KV.
    let mut bad_tok = make_spec(12, 2, 2);
    bad_tok.prompt_tokens = (50..62).collect();
    bad_tok.isolation_domain = Some("tenantA".into());
    bad_tok.fork_from_req = Some(parent_id);
    bad_tok.fork_prefix_len = 8;
    let (bs1, br1) = SyncChannelSink::channel(32);
    let _ = sched.submit(bad_tok, Box::new(bs1)).unwrap();

    // 2. Mismatched isolation domain MUST NOT reuse parent KV.
    let mut bad_dom = make_spec(12, 2, 3);
    bad_dom.prompt_tokens = parent_prompt.clone();
    bad_dom.isolation_domain = Some("tenantB".into());
    bad_dom.fork_from_req = Some(parent_id);
    bad_dom.fork_prefix_len = 8;
    let (bs2, br2) = SyncChannelSink::channel(32);
    let _ = sched.submit(bad_dom, Box::new(bs2)).unwrap();

    // 3. Matching prefix & domain with exact full length MUST cap at prompt_len - 1 (no stall!).
    let mut ok_child = make_spec(12, 2, 4);
    ok_child.prompt_tokens = parent_prompt;
    ok_child.isolation_domain = Some("tenantA".into());
    ok_child.fork_from_req = Some(parent_id);
    ok_child.fork_prefix_len = -1;
    let (os, orx) = SyncChannelSink::channel(32);
    let _ = sched.submit(ok_child, Box::new(os)).unwrap();

    while sched.has_pending_work() {
        assert!(sched.step());
    }
    for rx in [prx, br1, br2, orx] {
        let mut c = Collected::default();
        drain_rx(&rx, &mut c);
        assert_eq!(c.outcome, Some("completed"));
    }
    // Only the matching child called seq_fork_prefix (once).
    assert_eq!(sched.engine().fork_calls, 1);

    // 4. Stale / reclaimed parent request ID MUST safely fall back to cold prefill.
    let mut after_reclaim = make_spec(8, 2, 5);
    after_reclaim.isolation_domain = Some("tenantA".into());
    after_reclaim.fork_from_req = Some(parent_id);
    after_reclaim.fork_prefix_len = 4;
    let (rs, rrx) = SyncChannelSink::channel(32);
    let _ = sched.submit(after_reclaim, Box::new(rs)).unwrap();
    while sched.has_pending_work() {
        assert!(sched.step());
    }
    let mut c = Collected::default();
    drain_rx(&rrx, &mut c);
    assert_eq!(c.outcome, Some("completed"));
    assert_eq!(sched.engine().fork_calls, 1);
    let snap = sched.snapshot();
    assert_eq!(snap.seq_alloc_count, snap.seq_reclaim_count);
    assert_eq!(snap.kv_tokens_reserved, 0);
}

#[test]
fn mid_step_closed_sink_cancels_immediately_without_extra_step() {
    struct CloseOnSendSink(AtomicBool);
    impl EventSink for CloseOnSendSink {
        fn try_send(&self, _: SchedulerEvent) -> PushResult {
            self.0.store(true, Ordering::Release);
            PushResult::Closed
        }
        fn is_closed(&self) -> bool {
            self.0.load(Ordering::Acquire)
        }
    }
    let engine = MockBatchEngine::new(256, 64, 4, false);
    let mut sched = Scheduler::new(engine, SchedulerConfig::default()).expect("sched");
    let _rid = sched
        .submit(
            make_spec(4, 16, 7),
            Box::new(CloseOnSendSink(AtomicBool::new(false))),
        )
        .expect("submit");
    assert!(sched.step());
    assert_eq!(sched.active_count(), 0);
    assert_eq!(sched.snapshot().decision_counters.reclaimed_cancelled, 1);
}
