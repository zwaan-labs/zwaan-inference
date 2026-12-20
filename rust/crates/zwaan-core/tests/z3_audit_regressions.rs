//! Focused adversarial regression tests added during the Z3 independent audit.

use std::time::{Duration, Instant};

use zwaan_core::engine::{EngineError, EngineResult, EngineStatus, PagedKvStats, SamplingExParams};
use zwaan_core::scheduler::{
    start_scheduler_worker, BatchEngine, EngineCapsSnapshot, ExecStatsSnapshot, RequestSpec,
    Scheduler, SchedulerConfig, SchedulerEvent, SubmitError, SyncChannelSink,
};

struct AuditMockEngine {
    caps: EngineCapsSnapshot,
    next_sid: i32,
    active_sids: Vec<i32>,
    invalid: bool,
    panic_on_eval: bool,
    recreate_count: u64,
    eval_calls: u64,
}

impl AuditMockEngine {
    fn new(n_ctx: usize, n_seq_max: usize) -> Self {
        Self {
            caps: EngineCapsSnapshot {
                backend_name: "cpu".into(),
                n_ctx,
                n_ubatch: 16,
                n_seq_max,
                vocab_size: 32,
                paged_kv: false,
                block_size: 0,
                kv_row_bytes_all_layers: 16,
                kv_reserved_gpu_bytes: 0,
                kv_reserved_host_bytes: (n_ctx * 16) as u64,
                kv_token_capacity: n_ctx,
                ..Default::default()
            },
            next_sid: 0,
            active_sids: Vec::new(),
            invalid: false,
            panic_on_eval: false,
            recreate_count: 0,
            eval_calls: 0,
        }
    }
}

impl BatchEngine for AuditMockEngine {
    fn caps(&self) -> EngineCapsSnapshot {
        self.caps.clone()
    }

    fn seq_create(&mut self) -> EngineResult<i32> {
        if self.active_sids.len() >= self.caps.n_seq_max {
            return Err(EngineError::Native {
                status: EngineStatus::OutOfMemory,
                message: "no free slots".into(),
            });
        }
        let sid = self.next_sid;
        self.next_sid += 1;
        self.active_sids.push(sid);
        Ok(sid)
    }

    fn seq_destroy(&mut self, seq_id: i32) -> EngineResult<()> {
        self.active_sids.retain(|&s| s != seq_id);
        Ok(())
    }

    fn seq_reset(&mut self, _seq_id: i32) -> EngineResult<()> {
        Ok(())
    }

    fn seq_set_seed(&mut self, _seq_id: i32, _seed: u32) -> EngineResult<()> {
        Ok(())
    }

    fn seq_fork_prefix(&mut self, _src: i32, _dst: i32, _prefix_len: i32) -> EngineResult<i32> {
        Ok(0)
    }

    fn eval_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        _seq_ids: &[i32],
        _logits_mask: &[u8],
    ) -> EngineResult<()> {
        if self.panic_on_eval {
            panic!("simulated backend panic inside zwaan-sched");
        }
        self.eval_calls += 1;
        Ok(())
    }

    fn sample_next_ex(
        &mut self,
        _output_index: i32,
        _params: &SamplingExParams,
        _recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)> {
        Ok((7, false))
    }

    fn is_eog(&self, _token: i32) -> bool {
        false
    }

    fn is_invalid(&self) -> bool {
        self.invalid
    }

    fn kv_seq_pos_max(&self, _seq_id: i32) -> EngineResult<i32> {
        Ok(0)
    }

    fn kv_rollback(&mut self, _seq_id: i32, _pos_min: i32, _pos_max: i32) -> EngineResult<()> {
        Ok(())
    }

    fn exec_stats(&self) -> ExecStatsSnapshot {
        ExecStatsSnapshot::default()
    }

    fn paged_stats(&self) -> Option<PagedKvStats> {
        None
    }

    fn reset_all(&mut self) -> EngineResult<()> {
        self.active_sids.clear();
        Ok(())
    }

    fn recreate_context(&mut self) -> EngineResult<()> {
        self.invalid = false;
        self.active_sids.clear();
        self.recreate_count += 1;
        Ok(())
    }
}

#[test]
fn worker_panic_fails_future_submits_instead_of_deadlocking() {
    let mut eng = AuditMockEngine::new(64, 2);
    eng.panic_on_eval = true;
    let cfg = SchedulerConfig {
        max_active_seqs: 2,
        max_batch_tokens: 16,
        prefill_chunk_size: 16,
        ..SchedulerConfig::default()
    };
    let worker = start_scheduler_worker(eng, cfg).expect("start worker");
    let handle = worker.handle();

    let (sink, rx) = SyncChannelSink::channel(8);
    let _rid = handle
        .submit(
            RequestSpec::new(vec![1, 2, 3], SamplingExParams::default(), 2),
            Box::new(sink),
        )
        .expect("initial submit succeeds before panic");

    // Once the worker panics on eval_batch, the event receiver disconnects promptly.
    assert!(
        rx.recv_timeout(Duration::from_secs(2)).is_err(),
        "receiver must disconnect after worker panic"
    );

    // Subsequent submit must return Shutdown quickly instead of hanging forever.
    let (tx_done, rx_done) = std::sync::mpsc::channel();
    let h2 = handle.clone();
    std::thread::spawn(move || {
        let (s2, _r2) = SyncChannelSink::channel(4);
        let res = h2.submit(
            RequestSpec::new(vec![1, 2], SamplingExParams::default(), 1),
            Box::new(s2),
        );
        let _ = tx_done.send(res);
    });
    let res = rx_done
        .recv_timeout(Duration::from_secs(2))
        .expect("submit after worker panic must not deadlock");
    assert_eq!(res, Err(SubmitError::Shutdown));
    worker.shutdown();
}

#[test]
fn non_conservative_output_reservation_blocks_kv_overcommit() {
    let eng = AuditMockEngine::new(10, 2);
    let cfg = SchedulerConfig {
        max_active_seqs: 2,
        max_batch_tokens: 16,
        prefill_chunk_size: 16,
        conservative_output_reservation: false,
        ..SchedulerConfig::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("scheduler");

    // Each request reserves prompt(4) + 1 = 5 tokens -> both admitted into capacity 10.
    // Growing beyond step 1 would exceed 10 total KV tokens if unguarded.
    let (s1, r1) = SyncChannelSink::channel(16);
    let (s2, r2) = SyncChannelSink::channel(16);
    let _ = sched
        .submit(
            RequestSpec::new(vec![1, 2, 3, 4], SamplingExParams::default(), 4),
            Box::new(s1),
        )
        .expect("req1");
    let _ = sched
        .submit(
            RequestSpec::new(vec![5, 6, 7, 8], SamplingExParams::default(), 4),
            Box::new(s2),
        )
        .expect("req2");

    let mut events1 = Vec::new();
    let mut events2 = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(2);
    while sched.has_pending_work() && Instant::now() < deadline {
        sched.step();
        let snap = sched.snapshot();
        assert!(
            snap.kv_tokens_reserved <= snap.kv_tokens_capacity,
            "reserved {} exceeded capacity {}",
            snap.kv_tokens_reserved,
            snap.kv_tokens_capacity
        );
        assert!(
            snap.kv_tokens_committed <= snap.kv_tokens_capacity,
            "committed {} exceeded capacity {}",
            snap.kv_tokens_committed,
            snap.kv_tokens_capacity
        );
        while let Ok(ev) = r1.try_recv() {
            events1.push(ev);
        }
        while let Ok(ev) = r2.try_recv() {
            events2.push(ev);
        }
    }
    while let Ok(ev) = r1.try_recv() {
        events1.push(ev);
    }
    while let Ok(ev) = r2.try_recv() {
        events2.push(ev);
    }

    let term1 = events1
        .iter()
        .filter(|e| !matches!(e, SchedulerEvent::Token { .. }))
        .count();
    let term2 = events2
        .iter()
        .filter(|e| !matches!(e, SchedulerEvent::Token { .. }))
        .count();
    assert_eq!(term1, 1, "req1 must emit exactly one terminal event");
    assert_eq!(term2, 1, "req2 must emit exactly one terminal event");
    assert!(
        events1
            .iter()
            .chain(events2.iter())
            .any(|e| matches!(e, SchedulerEvent::Failed { error, .. } if error.contains("kv_token_capacity exhausted"))),
        "at least one over-growing request must fail cleanly on budget exhaustion"
    );
    let end_snap = sched.snapshot();
    assert_eq!(end_snap.active_reqs, 0);
    assert_eq!(end_snap.kv_tokens_reserved, 0);
    assert_eq!(end_snap.kv_tokens_committed, 0);
    assert_eq!(sched.engine().active_sids.len(), 0);
}

#[test]
fn submit_after_engine_invalidation_reclaims_stale_active_requests() {
    let eng = AuditMockEngine::new(32, 2);
    let cfg = SchedulerConfig {
        max_active_seqs: 2,
        max_batch_tokens: 16,
        prefill_chunk_size: 2,
        ..SchedulerConfig::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("scheduler");

    let (s1, r1) = SyncChannelSink::channel(8);
    let _rid1 = sched
        .submit(
            RequestSpec::new(vec![1, 2, 3, 4], SamplingExParams::default(), 2),
            Box::new(s1),
        )
        .expect("req1");
    // Advance one prefill chunk so req1 holds an active seq_slot.
    assert!(sched.step());
    assert_eq!(sched.active_count(), 1);

    // Simulate out-of-band engine invalidation before next submit.
    sched.engine_mut().invalid = true;
    let (s2, r2) = SyncChannelSink::channel(8);
    let _rid2 = sched
        .submit(
            RequestSpec::new(vec![9, 10], SamplingExParams::default(), 1),
            Box::new(s2),
        )
        .expect("req2 triggers recreate");
    assert_eq!(sched.engine().recreate_count, 1);

    // req1 must receive exactly one Failed terminal event with context_recreated=true.
    let mut saw_r1_fail = false;
    while let Ok(ev) = r1.try_recv() {
        if let SchedulerEvent::Failed { stats, .. } = ev {
            assert!(stats.context_recreated);
            saw_r1_fail = true;
        }
    }
    assert!(saw_r1_fail);

    // req2 must run to completion cleanly with zero leaked slots or budget.
    while sched.has_pending_work() {
        sched.step();
    }
    let mut saw_r2_done = false;
    while let Ok(ev) = r2.try_recv() {
        if let SchedulerEvent::Completed(_) = ev {
            saw_r2_done = true;
        }
    }
    assert!(saw_r2_done);
    let snap = sched.snapshot();
    assert_eq!(snap.active_reqs, 0);
    assert_eq!(snap.kv_tokens_reserved, 0);
    assert_eq!(snap.kv_tokens_committed, 0);
    assert_eq!(sched.engine().active_sids.len(), 0);
}

#[test]
fn cancel_on_full_does_not_drop_terminal_event_for_reclaimed_tail() {
    use zwaan_core::scheduler::SlowConsumerPolicy;
    let eng = AuditMockEngine::new(32, 1);
    let cfg = SchedulerConfig {
        max_active_seqs: 1,
        max_batch_tokens: 16,
        prefill_chunk_size: 16,
        output_buffer_capacity: 1,
        slow_consumer_policy: SlowConsumerPolicy::CancelOnFull,
        ..SchedulerConfig::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("scheduler");
    let (sink, rx) = SyncChannelSink::channel(1);
    let _rid = sched
        .submit(
            RequestSpec::new(vec![1, 2], SamplingExParams::default(), 1),
            Box::new(sink),
        )
        .expect("submit");
    // Step 1: emits Token (fills 1/1 channel) + Completed (spills into draining_tails).
    assert!(sched.step());
    assert_eq!(sched.snapshot().completed_total, 1);
    assert_eq!(sched.snapshot().active_reqs, 0);
    // Step 2: runs BEFORE consumer drains rx; Completed must NOT be dropped immediately.
    let _ = sched.step();
    assert!(
        sched.has_pending_work(),
        "reclaimed terminal tail must survive brief full channel"
    );
    // Consumer drains token, then step 3 delivers Completed.
    let ev1 = rx.try_recv().expect("token");
    assert!(matches!(ev1, SchedulerEvent::Token { .. }));
    assert!(sched.step());
    let ev2 = rx
        .try_recv()
        .expect("completed terminal event must be delivered");
    assert!(matches!(ev2, SchedulerEvent::Completed(_)));
    assert!(!sched.has_pending_work());
}

#[test]
fn draining_tails_is_bounded_when_max_wait_is_none() {
    use zwaan_core::scheduler::SlowConsumerPolicy;
    let eng = AuditMockEngine::new(32, 1);
    let cfg = SchedulerConfig {
        max_active_seqs: 1,
        max_batch_tokens: 16,
        prefill_chunk_size: 16,
        output_buffer_capacity: 1,
        slow_consumer_policy: SlowConsumerPolicy::PauseScheduling { max_wait_ms: None },
        ..SchedulerConfig::default()
    };
    let mut sched = Scheduler::new(eng, cfg).expect("scheduler");
    // Hold receivers open without ever reading (cap is max_active_seqs * 4, floored to 16).
    let mut rxs = Vec::new();
    for _ in 0..24 {
        let (sink, rx) = SyncChannelSink::channel(1);
        rxs.push(rx);
        let _ = sched
            .submit(
                RequestSpec::new(vec![1, 2], SamplingExParams::default(), 1),
                Box::new(sink),
            )
            .expect("submit");
        assert!(sched.step());
    }
    let snap = sched.snapshot();
    assert_eq!(snap.completed_total, 24);
    assert_eq!(snap.reclaimed_total, 24);
    assert_eq!(snap.active_reqs, 0);
    // Oldest 8 tails were evicted at cap=16; draining the newest 16 clears pending work.
    for rx in &rxs[8..] {
        let _ = rx.try_recv();
    }
    while sched.step() {}
    for rx in &rxs[8..] {
        let _ = rx.try_recv();
    }
    assert!(!sched.has_pending_work());
}
