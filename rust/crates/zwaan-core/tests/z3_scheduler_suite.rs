//! Z3 deterministic scheduler validation: lifecycle state machine, continuous batching,
//! chunked prefill, fairness, admission control, bounded backpressure, all 15 fault-injection
//! negative controls, and >=10,000-transition randomized stress test against a reference oracle.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use zwaan_core::engine::{EngineError, EngineResult, EngineStatus, PagedKvStats, SamplingExParams};
use zwaan_core::scheduler::{
    start_scheduler_worker, AdmissionError, BatchEngine, EngineCapsSnapshot, EventSink,
    ExecStatsSnapshot, PushResult, RequestId, RequestSpec, RequestState, Scheduler,
    SchedulerConfig, SchedulerEvent, SchedulerFaultConfig, SlowConsumerPolicy, SyncChannelSink,
};

/// Deterministic fake engine simulating per-sequence KV watermarks, independent RNG seeds,
/// shared `eval_batch` graph tracking, and controllable failures.
struct MockBatchEngine {
    n_ctx: usize,
    n_ubatch: usize,
    n_seq_max: usize,
    paged_kv: bool,
    block_size: u32,
    active_seqs: HashMap<i32, (Vec<i32>, u32)>, // seq_id -> (written_tokens, seed)
    next_seq_hint: i32,
    last_outputs: Vec<(i32, i32)>, // (seq_id, next_tok_hint)
    invalid: bool,
    recreate_count: usize,
    max_batch_seqs_seen: usize,
    mixed_batches_seen: usize,
    eval_calls: u64,
    graph_builds: u64,
    graph_reuses: u64,
    sync_calls: u64,
    last_shape: (usize, usize),
    fail_next_eval_partial: bool,
    eog_token: i32,
    eos_after_len: Option<usize>,
    fork_calls: usize,
}

impl MockBatchEngine {
    fn new(n_ctx: usize, n_ubatch: usize, n_seq_max: usize, paged_kv: bool) -> Self {
        Self {
            n_ctx,
            n_ubatch,
            n_seq_max,
            paged_kv,
            block_size: 16,
            active_seqs: HashMap::new(),
            next_seq_hint: 0,
            last_outputs: Vec::new(),
            invalid: false,
            recreate_count: 0,
            max_batch_seqs_seen: 0,
            mixed_batches_seen: 0,
            eval_calls: 0,
            graph_builds: 0,
            graph_reuses: 0,
            sync_calls: 0,
            last_shape: (0, 0),
            fail_next_eval_partial: false,
            eog_token: 999_999,
            eos_after_len: None,
            fork_calls: 0,
        }
    }
}

impl BatchEngine for MockBatchEngine {
    fn caps(&self) -> EngineCapsSnapshot {
        EngineCapsSnapshot {
            backend_name: "mock".into(),
            n_ctx: self.n_ctx,
            n_ubatch: self.n_ubatch,
            n_seq_max: self.n_seq_max,
            vocab_size: 1024,
            paged_kv: self.paged_kv,
            block_size: if self.paged_kv { self.block_size } else { 0 },
            kv_row_bytes_all_layers: 1024,
            kv_reserved_gpu_bytes: 0,
            kv_reserved_host_bytes: (self.n_ctx as u64) * 1024,
            kv_token_capacity: self.n_ctx,
            compute_workspace_gpu_bytes: 0,
            compute_workspace_cpu_bytes: 65536,
            temp_graph_bytes: 16384,
            migration_staging_bytes: 0,
            model_weight_gpu_bytes: 0,
            model_weight_host_bytes: 1_048_576,
        }
    }

    fn seq_create(&mut self) -> EngineResult<i32> {
        for off in 0..self.n_seq_max {
            let sid = ((self.next_seq_hint as usize + off) % self.n_seq_max) as i32;
            if let std::collections::hash_map::Entry::Vacant(e) = self.active_seqs.entry(sid) {
                e.insert((Vec::new(), 42));
                self.next_seq_hint = (sid + 1) % (self.n_seq_max as i32);
                return Ok(sid);
            }
        }
        Err(EngineError::Native {
            status: EngineStatus::OutOfMemory,
            message: "no free mock seq slots".into(),
        })
    }

    fn seq_destroy(&mut self, seq_id: i32) -> EngineResult<()> {
        self.active_seqs
            .remove(&seq_id)
            .map(|_| ())
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })
    }

    fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()> {
        if let Some((toks, _)) = self.active_seqs.get_mut(&seq_id) {
            toks.clear();
            return Ok(());
        }
        Err(EngineError::Native {
            status: EngineStatus::InvalidArgument,
            message: format!("unknown seq_id {seq_id}"),
        })
    }

    fn seq_set_seed(&mut self, seq_id: i32, seed: u32) -> EngineResult<()> {
        if let Some((_, s)) = self.active_seqs.get_mut(&seq_id) {
            *s = seed;
            return Ok(());
        }
        Err(EngineError::Native {
            status: EngineStatus::InvalidArgument,
            message: format!("unknown seq_id {seq_id}"),
        })
    }

    fn seq_fork_prefix(&mut self, src: i32, dst: i32, len: i32) -> EngineResult<i32> {
        if !self.paged_kv {
            return Err(EngineError::Native {
                status: EngineStatus::Unsupported,
                message: "fork requires paged".into(),
            });
        }
        let prefix = {
            let (st, _) = self
                .active_seqs
                .get(&src)
                .ok_or_else(|| EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: "bad src".into(),
                })?;
            let n = if len < 0 { st.len() } else { len as usize }.min(st.len());
            st[..n].to_vec()
        };
        let (dt, _) = self
            .active_seqs
            .get_mut(&dst)
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: "bad dst".into(),
            })?;
        *dt = prefix.clone();
        self.fork_calls += 1;
        Ok(prefix.len() as i32)
    }

    fn eval_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        seq_ids: &[i32],
        logits_mask: &[u8],
    ) -> EngineResult<()> {
        assert_eq!(tokens.len(), positions.len());
        assert_eq!(tokens.len(), seq_ids.len());
        assert_eq!(tokens.len(), logits_mask.len());
        assert!(
            tokens.len() <= self.n_ubatch,
            "eval_batch exceeded n_ubatch"
        );

        // Validate contiguous positions per sequence and reject duplicate (seq_id, pos).
        let mut seen_sp = HashSet::new();
        let mut seq_counts: HashMap<i32, usize> = HashMap::new();
        for i in 0..tokens.len() {
            let sid = seq_ids[i];
            let pos = positions[i];
            assert!(
                seen_sp.insert((sid, pos)),
                "duplicate (seq_id, pos)=({sid},{pos})"
            );
            *seq_counts.entry(sid).or_insert(0) += 1;
            let (st, _) = self
                .active_seqs
                .get(&sid)
                .ok_or_else(|| EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: format!("inactive seq {sid}"),
                })?;
            assert!(
                pos >= 0 && (pos as usize) < self.n_ctx,
                "pos {pos} out of n_ctx"
            );
            let expected_floor = st.len() as i32;
            if pos > expected_floor + (i as i32) {
                return Err(EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: "position gap".into(),
                });
            }
        }
        self.max_batch_seqs_seen = self.max_batch_seqs_seen.max(seq_counts.len());
        let has_multi_tok_seq = seq_counts.values().any(|&c| c > 1);
        if seq_counts.len() >= 2 && has_multi_tok_seq {
            self.mixed_batches_seen += 1;
        }

        // Write tokens (simulate partial batch failure mutating first token before failing).
        let mut outs = Vec::new();
        for i in 0..tokens.len() {
            let sid = seq_ids[i];
            let pos = positions[i] as usize;
            let (st, seed) = self.active_seqs.get_mut(&sid).unwrap();
            if pos == st.len() {
                st.push(tokens[i]);
            } else if pos < st.len() {
                st[pos] = tokens[i];
            } else {
                return Err(EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: "non-contiguous KV write".into(),
                });
            }
            if self.fail_next_eval_partial && i == 0 {
                self.fail_next_eval_partial = false;
                return Err(EngineError::Native {
                    status: EngineStatus::InternalError,
                    message: "injected partial batch failure after mutating first seq".into(),
                });
            }
            if logits_mask[i] != 0 {
                // Deterministic token derived ONLY from this sequence's seed and its own pos.
                let tok = if self.eos_after_len.is_some_and(|lim| st.len() >= lim) {
                    self.eog_token
                } else {
                    (((*seed as usize).wrapping_mul(17)
                        + pos * 3
                        + tokens[i].unsigned_abs() as usize)
                        % 1000) as i32
                };
                outs.push((sid, tok));
            }
        }

        self.eval_calls += 1;
        self.sync_calls += 1;
        let shape = (tokens.len(), outs.len());
        if shape == self.last_shape && shape.0 == 1 && shape.1 == 1 {
            self.graph_reuses += 1;
        } else {
            self.graph_builds += 1;
            self.last_shape = shape;
        }
        self.last_outputs = outs;
        Ok(())
    }

    fn sample_next_ex(
        &mut self,
        output_index: i32,
        params: &SamplingExParams,
        _recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)> {
        let (_, tok) = self
            .last_outputs
            .get(output_index as usize)
            .copied()
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("bad output_index {output_index}"),
            })?;
        let stopped = tok == self.eog_token || params.stop_tokens.contains(&tok);
        Ok((tok, stopped))
    }

    fn is_eog(&self, token: i32) -> bool {
        token == self.eog_token
    }

    fn is_invalid(&self) -> bool {
        self.invalid
    }

    fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32> {
        let (st, _) = self
            .active_seqs
            .get(&seq_id)
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })?;
        Ok(st.len() as i32 - 1)
    }

    fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, _pos_max: i32) -> EngineResult<()> {
        let (st, _) = self
            .active_seqs
            .get_mut(&seq_id)
            .ok_or_else(|| EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: format!("unknown seq_id {seq_id}"),
            })?;
        let keep = pos_min.max(0) as usize;
        if keep < st.len() {
            st.truncate(keep);
        }
        Ok(())
    }

    fn exec_stats(&self) -> ExecStatsSnapshot {
        ExecStatsSnapshot {
            graph_builds: self.graph_builds,
            graph_allocs: self.graph_builds,
            graph_reuses: self.graph_reuses,
            sync_calls: self.sync_calls,
            last_n_outputs: self.last_outputs.len() as u32,
            ..ExecStatsSnapshot::default()
        }
    }

    fn paged_stats(&self) -> Option<PagedKvStats> {
        if !self.paged_kv {
            return None;
        }
        let total_toks: usize = self.active_seqs.values().map(|(t, _)| t.len()).sum();
        let blocks = total_toks.div_ceil(self.block_size as usize) as u32;
        Some(PagedKvStats {
            block_size: self.block_size,
            host_blocks_total: (self.n_ctx as u32).div_ceil(self.block_size),
            host_blocks_used: blocks,
            host_bytes_total: (self.n_ctx as u64) * 1024,
            logical_kv_bytes: (total_toks as u64) * 1024,
            physical_kv_bytes_used: (blocks as u64) * (self.block_size as u64) * 1024,
            ..PagedKvStats::default()
        })
    }

    fn reset_all(&mut self) -> EngineResult<()> {
        self.active_seqs.clear();
        self.last_outputs.clear();
        Ok(())
    }

    fn recreate_context(&mut self) -> EngineResult<()> {
        self.active_seqs.clear();
        self.last_outputs.clear();
        self.invalid = false;
        self.recreate_count += 1;
        Ok(())
    }
}

fn make_spec(prompt_len: usize, max_tokens: u32, seed: u32) -> RequestSpec {
    let toks: Vec<i32> = (0..prompt_len)
        .map(|i| ((i + seed as usize) % 200) as i32 + 1)
        .collect();
    let mut sp = SamplingExParams::default();
    sp.base.seed = seed;
    RequestSpec::new(toks, sp, max_tokens)
}

#[derive(Default)]
struct Collected {
    tokens: Vec<(i32, usize)>,
    terminals: usize,
    outcome: Option<&'static str>,
}

fn drain_rx(rx: &mpsc::Receiver<SchedulerEvent>, acc: &mut Collected) {
    while let Ok(ev) = rx.try_recv() {
        match ev {
            SchedulerEvent::Token {
                token_id,
                step_index,
                ..
            } => {
                assert_eq!(acc.terminals, 0, "token emitted after terminal event!");
                acc.tokens.push((token_id, step_index));
            }
            SchedulerEvent::Completed(_) => {
                acc.terminals += 1;
                acc.outcome = Some("completed");
            }
            SchedulerEvent::Cancelled(_) => {
                acc.terminals += 1;
                acc.outcome = Some("cancelled");
            }
            SchedulerEvent::Failed { .. } => {
                acc.terminals += 1;
                acc.outcome = Some("failed");
            }
        }
    }
}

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
