//! Deterministic tests for Z9.4 distributed foundations (zero sockets, zero real timers).

use zwaan_core::distributed::coordinator::{
    CoordinatorConfig, CoordinatorError, DistributedCoordinator, RoutingPolicy, SubmitOutcome,
    SubmitParams,
};
use zwaan_core::distributed::protocol::{
    CapabilityNegotiator, CapabilityRequirements, CompatMismatchReason, ExecutionScope,
    IsolationDomain, ModelIdentity, NegotiationError, ProtocolError, RequestId, WorkerCapabilities,
    WorkerId, DISTRIBUTED_PROTOCOL_VERSION,
};
use zwaan_core::distributed::transport::{
    DistributedTransport, InProcessMockTransport, TransportConfig, TransportError, TransportEvent,
    TransportMessage,
};
use zwaan_core::distributed::worker::{
    InProcessDistributedWorker, KvMemoryOwnershipTable, KvOwnershipRecord, WorkerError,
    WorkerLifecycleState,
};

fn base_model() -> ModelIdentity {
    ModelIdentity {
        model_sha256: "sha256-model-aaa".to_string(),
        tokenizer_sha256: "sha256-tok-bbb".to_string(),
        arch_kind: "qwen2".to_string(),
        kv_dtype_k: "f16".to_string(),
        kv_dtype_v: "f16".to_string(),
        block_size: 16,
        compat_digest: "digest-ccc".to_string(),
        quant_format: "q4_k".to_string(),
    }
}

fn base_requirements() -> CapabilityRequirements {
    CapabilityRequirements {
        required_scope: None,
        min_protocol_version: DISTRIBUTED_PROTOCOL_VERSION,
        max_protocol_version: DISTRIBUTED_PROTOCOL_VERSION,
        required_model: base_model(),
        require_paged_kv: true,
        require_prefix_sharing: false,
        min_usable_vram_bytes: 1024,
    }
}

fn worker_caps(
    id: &str,
    scope: ExecutionScope,
    vram_bytes: u64,
    max_conc: u32,
    rtt_us: Option<u64>,
) -> WorkerCapabilities {
    WorkerCapabilities {
        worker_id: WorkerId::new(id),
        scope,
        device_count: 2,
        total_usable_vram_bytes: vram_bytes,
        max_concurrent_requests: max_conc,
        supports_paged_kv: true,
        supports_prefix_sharing: true,
        protocol_version: DISTRIBUTED_PROTOCOL_VERSION,
        loaded_model: Some(base_model()),
        transport_rtt_us: rtt_us,
    }
}

fn make_coordinator(policy: RoutingPolicy, max_queue_depth: usize) -> DistributedCoordinator {
    DistributedCoordinator::new(CoordinatorConfig {
        coordinator_id: "coord-0".to_string(),
        routing_policy: policy,
        max_queue_depth,
        heartbeat_lease_ms: 500,
        default_request_timeout_ms: 200,
        retry_after_base_secs: 2,
        requirements: base_requirements(),
    })
}

fn submit_params(id: u64, domain: Option<&str>, kv: u64, state: u64) -> SubmitParams {
    SubmitParams {
        request_id: RequestId(id),
        isolation_domain: domain.map(ToOwned::to_owned),
        required_kv_bytes: kv,
        required_state_bytes: state,
        prompt_tokens: 64,
        max_new_tokens: 32,
        timeout_ms: None,
    }
}

#[test]
fn scope_separation_and_locality_preference() {
    assert!(!ExecutionScope::LocalMultiDevice.requires_network_transport());
    assert!(ExecutionScope::MultiNodeDistributed.requires_network_transport());

    let mut transport = InProcessMockTransport::default();
    transport.register_endpoint("coord-0").unwrap();
    transport.register_endpoint("local-w").unwrap();
    transport.register_endpoint("remote-w").unwrap();

    let mut coord = make_coordinator(RoutingPolicy::LocalityThenHeadroom, 2);
    // Remote worker has much more VRAM, but local worker satisfies requirements.
    coord
        .register_worker(
            worker_caps(
                "remote-w",
                ExecutionScope::MultiNodeDistributed,
                64_000,
                8,
                Some(1500),
            ),
            &mut transport,
        )
        .unwrap();
    coord
        .register_worker(
            worker_caps(
                "local-w",
                ExecutionScope::LocalMultiDevice,
                4_000,
                2,
                Some(20),
            ),
            &mut transport,
        )
        .unwrap();

    let outcome = coord
        .submit_request(submit_params(1, Some("tenant-a"), 512, 128), &mut transport)
        .unwrap();
    match outcome {
        SubmitOutcome::Dispatched(decision) => {
            assert_eq!(decision.worker_id, WorkerId::new("local-w"));
            assert_eq!(decision.scope, ExecutionScope::LocalMultiDevice);
            assert_eq!(decision.estimated_rtt_us, Some(20));
            assert!(decision.reason.contains("local_multi_device"));
            assert!(decision.reason.contains("LocalityThenHeadroom"));
        }
        other => panic!("expected immediate dispatch, got {other:?}"),
    }
}

#[test]
fn capability_negotiation_passes_and_rejects_every_constraint() {
    let mut req = base_requirements();
    req.required_scope = Some(ExecutionScope::LocalMultiDevice);
    req.require_prefix_sharing = true;
    req.min_usable_vram_bytes = 4_096;

    let ok_caps = worker_caps("w-ok", ExecutionScope::LocalMultiDevice, 8_192, 4, Some(10));
    let summary = CapabilityNegotiator::negotiate(&req, &ok_caps).unwrap();
    assert_eq!(
        summary.agreed_protocol_version,
        DISTRIBUTED_PROTOCOL_VERSION
    );
    assert_eq!(summary.worker_id, WorkerId::new("w-ok"));

    // Protocol version mismatch
    let mut bad_ver = ok_caps.clone();
    bad_ver.protocol_version = DISTRIBUTED_PROTOCOL_VERSION + 1;
    assert!(matches!(
        CapabilityNegotiator::negotiate(&req, &bad_ver),
        Err(NegotiationError::ProtocolVersionMismatch { .. })
    ));

    // Scope mismatch
    let mut bad_scope = ok_caps.clone();
    bad_scope.scope = ExecutionScope::MultiNodeDistributed;
    assert!(matches!(
        CapabilityNegotiator::negotiate(&req, &bad_scope),
        Err(NegotiationError::ScopeMismatch { .. })
    ));

    // Insufficient VRAM
    let mut low_vram = ok_caps.clone();
    low_vram.total_usable_vram_bytes = 2_048;
    assert!(matches!(
        CapabilityNegotiator::negotiate(&req, &low_vram),
        Err(NegotiationError::InsufficientVram { .. })
    ));

    // Missing paged KV
    let mut no_paged = ok_caps.clone();
    no_paged.supports_paged_kv = false;
    assert_eq!(
        CapabilityNegotiator::negotiate(&req, &no_paged),
        Err(NegotiationError::MissingPagedKv)
    );

    // Missing prefix sharing
    let mut no_prefix = ok_caps.clone();
    no_prefix.supports_prefix_sharing = false;
    assert_eq!(
        CapabilityNegotiator::negotiate(&req, &no_prefix),
        Err(NegotiationError::MissingPrefixSharing)
    );

    // No model loaded
    let mut no_model = ok_caps;
    no_model.loaded_model = None;
    assert_eq!(
        CapabilityNegotiator::negotiate(&req, &no_model),
        Err(NegotiationError::NoModelLoaded)
    );
}

#[test]
fn model_identity_rejects_every_single_field_mismatch() {
    let expected = base_model();
    let req = base_requirements();
    assert_eq!(expected.verify_compatible(&expected), Ok(()));

    type MismatchCase = (
        &'static str,
        ModelIdentity,
        fn(&CompatMismatchReason) -> bool,
    );
    let mut cases: Vec<MismatchCase> = vec![
        (
            "model_sha256",
            ModelIdentity {
                model_sha256: "other-model-sha".to_string(),
                ..expected.clone()
            },
            |r| matches!(r, CompatMismatchReason::ModelSha256 { .. }),
        ),
        (
            "tokenizer_sha256",
            ModelIdentity {
                tokenizer_sha256: "other-tok-sha".to_string(),
                ..expected.clone()
            },
            |r| matches!(r, CompatMismatchReason::TokenizerSha256 { .. }),
        ),
        (
            "arch_kind",
            ModelIdentity {
                arch_kind: "llama".to_string(),
                ..expected.clone()
            },
            |r| matches!(r, CompatMismatchReason::ArchKind { .. }),
        ),
        (
            "kv_dtype_k",
            ModelIdentity {
                kv_dtype_k: "q8_0".to_string(),
                ..expected.clone()
            },
            |r| matches!(r, CompatMismatchReason::KvDtypeK { .. }),
        ),
        (
            "kv_dtype_v",
            ModelIdentity {
                kv_dtype_v: "q8_0".to_string(),
                ..expected.clone()
            },
            |r| matches!(r, CompatMismatchReason::KvDtypeV { .. }),
        ),
        (
            "block_size",
            ModelIdentity {
                block_size: 32,
                ..expected.clone()
            },
            |r| matches!(r, CompatMismatchReason::BlockSize { .. }),
        ),
        (
            "compat_digest",
            ModelIdentity {
                compat_digest: "digest-other".to_string(),
                ..expected.clone()
            },
            |r| matches!(r, CompatMismatchReason::CompatDigest { .. }),
        ),
        (
            "quant_format",
            ModelIdentity {
                quant_format: "q8_0".to_string(),
                ..expected.clone()
            },
            |r| matches!(r, CompatMismatchReason::QuantFormat { .. }),
        ),
    ];

    let mut transport = InProcessMockTransport::default();
    transport.register_endpoint("coord-0").unwrap();
    let mut coord = make_coordinator(RoutingPolicy::LocalityThenHeadroom, 2);

    for (idx, (field, candidate, predicate)) in cases.drain(..).enumerate() {
        let err = expected
            .verify_compatible(&candidate)
            .expect_err("mismatch must fail closed");
        assert_eq!(err.field_name(), field);
        assert!(predicate(&err), "unexpected variant for {field}: {err:?}");

        let wid = format!("bad-{idx}");
        transport.register_endpoint(&wid).unwrap();
        let mut caps = worker_caps(&wid, ExecutionScope::LocalMultiDevice, 8_192, 2, Some(10));
        caps.loaded_model = Some(candidate);
        let coord_err = coord
            .register_worker(caps, &mut transport)
            .expect_err("coordinator must reject incompatible model");
        assert!(matches!(
            coord_err,
            CoordinatorError::NegotiationFailed(NegotiationError::ModelIncompatible(ref inner))
                if inner.field_name() == field
        ));
    }
    assert_eq!(coord.observability_snapshot().compat_rejections, 8);
    // Sanity check direct negotiator also matches expected digest-collision defense.
    let mut collision = expected;
    collision.model_sha256 = "different-bytes-same-digest".to_string();
    let mut caps = worker_caps("col", ExecutionScope::LocalMultiDevice, 8_192, 2, Some(10));
    caps.loaded_model = Some(collision);
    assert!(matches!(
        CapabilityNegotiator::negotiate(&req, &caps),
        Err(NegotiationError::ModelIncompatible(
            CompatMismatchReason::ModelSha256 { .. }
        ))
    ));
}

#[test]
fn routing_across_asymmetric_loads_and_capacities() {
    let mut transport = InProcessMockTransport::default();
    for ep in ["coord-0", "w-small", "w-big"] {
        transport.register_endpoint(ep).unwrap();
    }

    // LeastLoaded spreads requests across workers despite smaller VRAM on w-small.
    let mut coord = make_coordinator(RoutingPolicy::LeastLoaded, 4);
    coord
        .register_worker(
            worker_caps(
                "w-small",
                ExecutionScope::LocalMultiDevice,
                4_000,
                2,
                Some(10),
            ),
            &mut transport,
        )
        .unwrap();
    coord
        .register_worker(
            worker_caps(
                "w-big",
                ExecutionScope::LocalMultiDevice,
                16_000,
                4,
                Some(10),
            ),
            &mut transport,
        )
        .unwrap();

    let d1 = match coord
        .submit_request(submit_params(1, Some("t"), 500, 0), &mut transport)
        .unwrap()
    {
        SubmitOutcome::Dispatched(d) => d,
        other => panic!("expected dispatch, got {other:?}"),
    };
    assert_eq!(d1.worker_id, WorkerId::new("w-big"));
    let d2 = match coord
        .submit_request(submit_params(2, Some("t"), 500, 0), &mut transport)
        .unwrap()
    {
        SubmitOutcome::Dispatched(d) => d,
        other => panic!("expected dispatch, got {other:?}"),
    };
    assert_eq!(d2.worker_id, WorkerId::new("w-small"));

    // MaxFreeVram picks w-big consistently while it still has more free headroom.
    let mut vram_coord = make_coordinator(RoutingPolicy::MaxFreeVram, 4);
    vram_coord
        .register_worker(
            worker_caps(
                "w-small",
                ExecutionScope::LocalMultiDevice,
                4_000,
                4,
                Some(5),
            ),
            &mut transport,
        )
        .unwrap();
    vram_coord
        .register_worker(
            worker_caps(
                "w-big",
                ExecutionScope::LocalMultiDevice,
                16_000,
                4,
                Some(50),
            ),
            &mut transport,
        )
        .unwrap();
    let d3 = match vram_coord
        .submit_request(submit_params(3, None, 1_000, 0), &mut transport)
        .unwrap()
    {
        SubmitOutcome::Dispatched(d) => d,
        other => panic!("expected dispatch, got {other:?}"),
    };
    assert_eq!(d3.worker_id, WorkerId::new("w-big"));
    assert!(d3.reason.contains("MaxFreeVram"));
}

#[test]
fn bounded_queue_backpressure_returns_retry_after_at_least_one() {
    let mut transport = InProcessMockTransport::default();
    transport.register_endpoint("coord-0").unwrap();
    transport.register_endpoint("w-1").unwrap();

    let mut coord = DistributedCoordinator::new(CoordinatorConfig {
        coordinator_id: "coord-0".to_string(),
        routing_policy: RoutingPolicy::LocalityThenHeadroom,
        max_queue_depth: 1,
        heartbeat_lease_ms: 500,
        default_request_timeout_ms: 200,
        retry_after_base_secs: 0, // Must clamp to >= 1.
        requirements: base_requirements(),
    });
    coord
        .register_worker(
            worker_caps("w-1", ExecutionScope::LocalMultiDevice, 4_096, 1, Some(10)),
            &mut transport,
        )
        .unwrap();

    assert!(matches!(
        coord.submit_request(submit_params(1, None, 512, 0), &mut transport),
        Ok(SubmitOutcome::Dispatched(_))
    ));
    assert!(matches!(
        coord.submit_request(submit_params(2, None, 512, 0), &mut transport),
        Ok(SubmitOutcome::Queued {
            queue_position: 1,
            ..
        })
    ));
    let err = coord
        .submit_request(submit_params(3, None, 512, 0), &mut transport)
        .expect_err("queue cap reached must trigger backpressure");
    match err {
        CoordinatorError::Backpressure(status) => {
            assert_eq!(status.queue_depth, 1);
            assert_eq!(status.queue_cap, 1);
            assert!(status.retry_after_secs >= 1);
        }
        other => panic!("expected Backpressure, got {other:?}"),
    }
    assert_eq!(coord.observability_snapshot().backpressure_rejections, 1);
}

#[test]
fn request_timeout_and_cancel_propagation_release_kv_ownership() {
    let mut transport = InProcessMockTransport::default();
    transport.register_endpoint("coord-0").unwrap();
    transport.register_endpoint("w-1").unwrap();

    let mut worker = InProcessDistributedWorker::new(worker_caps(
        "w-1",
        ExecutionScope::LocalMultiDevice,
        8_192,
        4,
        Some(5),
    ));
    let _ = worker.begin_register().unwrap();
    worker.complete_register().unwrap();

    let mut coord = make_coordinator(RoutingPolicy::LocalityThenHeadroom, 4);
    coord
        .register_worker(worker.capabilities().clone(), &mut transport)
        .unwrap();
    let _ = worker.poll_transport("coord-0", &mut transport).unwrap();

    // Submit req 1 (explicit cancel) and req 2 (timeout at 100ms).
    coord
        .submit_request(submit_params(1, Some("t-a"), 1_000, 200), &mut transport)
        .unwrap();
    let mut p2 = submit_params(2, Some("t-a"), 1_000, 200);
    p2.timeout_ms = Some(100);
    coord.submit_request(p2, &mut transport).unwrap();

    assert_eq!(worker.poll_transport("coord-0", &mut transport).unwrap(), 2);
    assert_eq!(worker.active_requests(), 2);
    assert_eq!(worker.ownership().total_bytes(), 2_400);

    // Explicit cancellation releases both coordinator and worker KV ownership.
    coord
        .cancel_request(RequestId(1), "client disconnect", &mut transport)
        .unwrap();
    assert!(!coord.ownership().contains(RequestId(1)));
    assert_eq!(worker.poll_transport("coord-0", &mut transport).unwrap(), 1);
    assert!(!worker.ownership().contains(RequestId(1)));

    // Timeout advances clock past req 2 deadline and cancels over transport.
    transport.advance_clock_ms(120);
    let report = coord.tick(&mut transport).unwrap();
    assert_eq!(report.timed_out_requests, vec![RequestId(2)]);
    assert_eq!(worker.poll_transport("coord-0", &mut transport).unwrap(), 1);
    assert_eq!(worker.active_requests(), 0);
    assert_eq!(worker.ownership().total_bytes(), 0);

    let snap = coord.observability_snapshot();
    assert_eq!(snap.cancelled_requests, 1);
    assert_eq!(snap.timed_out_requests, 1);
    assert_eq!(snap.owned_kv_bytes, 0);
    assert_eq!(snap.leaked_kv_bytes, 0);
}

#[test]
fn worker_crash_and_partition_lease_expiry_reclaim_all_kv() {
    let mut transport = InProcessMockTransport::default();
    transport.register_endpoint("coord-0").unwrap();
    transport.register_endpoint("w-1").unwrap();

    let mut worker = InProcessDistributedWorker::new(worker_caps(
        "w-1",
        ExecutionScope::LocalMultiDevice,
        8_192,
        4,
        Some(10),
    ));
    let _ = worker.begin_register().unwrap();
    worker.complete_register().unwrap();

    let mut coord = make_coordinator(RoutingPolicy::LocalityThenHeadroom, 2);
    coord
        .register_worker(worker.capabilities().clone(), &mut transport)
        .unwrap();
    let _ = worker.poll_transport("coord-0", &mut transport).unwrap();

    coord
        .submit_request(
            submit_params(10, Some("tenant-x"), 1_500, 300),
            &mut transport,
        )
        .unwrap();
    coord
        .submit_request(submit_params(11, None, 1_000, 200), &mut transport)
        .unwrap();
    assert_eq!(worker.poll_transport("coord-0", &mut transport).unwrap(), 2);

    // Simulate network partition blocking heartbeats from w-1 -> coord-0.
    transport.set_partition("coord-0", "w-1", true);
    let hb = worker.emit_heartbeat();
    assert!(matches!(
        transport.send("w-1", "coord-0", hb),
        Err(TransportError::Partitioned { .. })
    ));

    // Lease expires after 500ms: worker marked Failed, all KV reclaimed atomically.
    transport.advance_clock_ms(500);
    let report = coord.tick(&mut transport).unwrap();
    assert_eq!(report.expired_workers, vec![WorkerId::new("w-1")]);
    assert_eq!(report.reclaim_bytes, 3_000);
    assert_eq!(report.failed_requests.len(), 2);
    assert_eq!(
        coord.worker_state(&WorkerId::new("w-1")),
        Some(WorkerLifecycleState::Failed)
    );
    assert!(coord.failed_request_log()[&RequestId(10)].retryable);
    assert!(coord.failed_request_log()[&RequestId(11)].retryable);

    let snap = coord.observability_snapshot();
    assert_eq!(snap.worker_recoveries, 1);
    assert_eq!(snap.failed_requests, 2);
    assert_eq!(snap.owned_kv_bytes, 0);
    assert_eq!(snap.leaked_kv_bytes, 0);
    assert_eq!(snap.worker_counts_by_state["failed"], 1);

    // Crash on worker side also reclaims 100% of worker-local ownership records.
    let reclaimed = worker.inject_crash("simulated gpu fault");
    assert_eq!(reclaimed.record_count, 2);
    assert_eq!(reclaimed.total_bytes(), 3_000);
    assert_eq!(worker.state(), WorkerLifecycleState::Failed);
    assert_eq!(worker.ownership().active_count(), 0);
}

#[test]
fn tenant_isolation_private_by_default_and_reserved_prefix_rejected() {
    assert!(matches!(
        IsolationDomain::new("__private_seq_42"),
        Err(ProtocolError::ReservedIsolationDomain(_))
    ));
    assert!(matches!(
        IsolationDomain::new("   __private_seq_99"),
        Err(ProtocolError::ReservedIsolationDomain(_))
    ));
    assert!(matches!(
        IsolationDomain::new("   "),
        Err(ProtocolError::EmptyIsolationDomain)
    ));
    assert!(IsolationDomain::new("acme-prod").is_ok());

    let mut table = KvMemoryOwnershipTable::new();
    let w1 = WorkerId::new("w-1");
    let rec = |id: u64, dom: Option<&str>, pinned: bool| KvOwnershipRecord {
        request_id: RequestId(id),
        isolation_domain: dom.map(ToOwned::to_owned),
        worker_id: w1.clone(),
        device_id: 0,
        kv_bytes: 512,
        state_bytes: 64,
        pinned,
    };

    table.insert(rec(1, None, false)).unwrap();
    table.insert(rec(2, None, false)).unwrap();
    table.insert(rec(3, Some("tenant-a"), true)).unwrap();
    table.insert(rec(4, Some("tenant-a"), false)).unwrap();
    table.insert(rec(5, Some("tenant-b"), false)).unwrap();

    // Duplicate active ownership rejected.
    assert_eq!(
        table.insert(rec(1, Some("tenant-a"), false)),
        Err(WorkerError::DuplicateActiveOwnership(RequestId(1)))
    );
    // Reserved prefix rejected in ownership table.
    assert!(matches!(
        table.insert(rec(6, Some("__private_seq_internal"), false)),
        Err(WorkerError::InvalidIsolationDomain(
            ProtocolError::ReservedIsolationDomain(_)
        ))
    ));

    // None NEVER shares even with another None.
    assert!(!table.can_share_kv(RequestId(1), RequestId(2)));
    assert!(!KvMemoryOwnershipTable::domains_may_share(None, None));
    assert!(!table.can_share_kv(RequestId(1), RequestId(3)));
    // Distinct tenants never share.
    assert!(!table.can_share_kv(RequestId(3), RequestId(5)));
    // Same explicit valid tenant domain may share across distinct requests.
    assert!(table.can_share_kv(RequestId(3), RequestId(4)));
    assert!(!table.can_share_kv(RequestId(3), RequestId(3)));

    // Atomic reclaim clears even pinned records leaving zero leaked records.
    let summary = table.reclaim_worker(&w1);
    assert_eq!(summary.record_count, 5);
    assert_eq!(summary.total_bytes(), 5 * 576);
    assert_eq!(table.active_count(), 0);
}

#[test]
fn worker_lifecycle_rejects_illegal_transitions_and_requires_drain_before_unload() {
    let mut worker = InProcessDistributedWorker::new(worker_caps(
        "w-life",
        ExecutionScope::LocalMultiDevice,
        4_096,
        2,
        Some(5),
    ));
    assert_eq!(worker.state(), WorkerLifecycleState::Offline);
    assert!(matches!(
        worker.transition_to(WorkerLifecycleState::Busy),
        Err(WorkerError::IllegalStateTransition { .. })
    ));

    let _ = worker.begin_register().unwrap();
    worker.complete_register().unwrap();
    worker
        .admit_request(RequestId(1), Some("t".to_string()), 512, 64, 500)
        .unwrap();
    assert_eq!(worker.state(), WorkerLifecycleState::Busy);

    // Unload refused while busy with active request.
    assert!(matches!(
        worker.unload(false),
        Err(WorkerError::UnloadWhileBusy { in_flight: 1 })
    ));

    // Drain blocks new admissions while allowing existing work to finish.
    worker.begin_drain().unwrap();
    assert!(matches!(
        worker.admit_request(RequestId(2), Some("t".to_string()), 512, 64, 500),
        Err(WorkerError::NotReady(WorkerLifecycleState::Draining))
    ));
    assert!(matches!(
        worker.unload(false),
        Err(WorkerError::UnloadWhileBusy { in_flight: 1 })
    ));

    let msgs = worker.complete_request(RequestId(1), 16).unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(worker.state(), WorkerLifecycleState::Draining);

    // Clean unload succeeds once drained and idle.
    let summary = worker.unload(false).unwrap();
    assert_eq!(summary.record_count, 0);
    assert_eq!(worker.state(), WorkerLifecycleState::Unloaded);

    // Unloaded -> Ready is strictly illegal.
    assert!(!WorkerLifecycleState::Unloaded.can_transition_to(WorkerLifecycleState::Ready));
    assert!(!WorkerLifecycleState::Failed.can_transition_to(WorkerLifecycleState::Busy));
    assert!(matches!(
        worker.transition_to(WorkerLifecycleState::Ready),
        Err(WorkerError::IllegalStateTransition { .. })
    ));

    // Failed -> Busy rejected until explicit reset to Offline.
    let mut w2 = InProcessDistributedWorker::new(worker_caps(
        "w-fail",
        ExecutionScope::LocalMultiDevice,
        4_096,
        2,
        Some(5),
    ));
    let _ = w2.begin_register().unwrap();
    w2.complete_register().unwrap();
    let _ = w2.inject_crash("boom");
    assert!(matches!(
        w2.transition_to(WorkerLifecycleState::Busy),
        Err(WorkerError::IllegalStateTransition { .. })
    ));
    let _ = w2.reset_after_failure().unwrap();
    assert_eq!(w2.state(), WorkerLifecycleState::Offline);
    let _ = w2.begin_register().unwrap();
    w2.complete_register().unwrap();
    assert_eq!(w2.state(), WorkerLifecycleState::Ready);
}

#[test]
fn oom_fault_injection_and_coordinator_drain_release_kv_cleanly() {
    let mut transport = InProcessMockTransport::default();
    transport.register_endpoint("coord-0").unwrap();
    transport.register_endpoint("w-oom").unwrap();

    let mut worker = InProcessDistributedWorker::new(worker_caps(
        "w-oom",
        ExecutionScope::LocalMultiDevice,
        4_096,
        2,
        Some(5),
    ));
    let _ = worker.begin_register().unwrap();
    worker.complete_register().unwrap();

    let mut coord = make_coordinator(RoutingPolicy::LocalityThenHeadroom, 2);
    coord
        .register_worker(worker.capabilities().clone(), &mut transport)
        .unwrap();
    let _ = worker.poll_transport("coord-0", &mut transport).unwrap();

    coord
        .submit_request(submit_params(21, Some("t"), 1_024, 256), &mut transport)
        .unwrap();
    assert_eq!(worker.poll_transport("coord-0", &mut transport).unwrap(), 1);
    let err_msg = worker.inject_oom(Some(RequestId(21)), "kv arena exhausted");
    transport.send("w-oom", "coord-0", err_msg).unwrap();
    let report = coord.tick(&mut transport).unwrap();
    assert_eq!(report.failed_requests, vec![RequestId(21)]);
    assert_eq!(worker.ownership().total_bytes(), 0);
    assert_eq!(coord.observability_snapshot().leaked_kv_bytes, 0);

    coord
        .drain_worker(&WorkerId::new("w-oom"), "maintenance", &mut transport)
        .unwrap();
    assert_eq!(worker.poll_transport("coord-0", &mut transport).unwrap(), 1);
    assert_eq!(worker.state(), WorkerLifecycleState::Draining);
    let worker_oom = worker.inject_oom(None, "device lost");
    transport.send("w-oom", "coord-0", worker_oom).unwrap();
    let report2 = coord.tick(&mut transport).unwrap();
    assert_eq!(report2.expired_workers, vec![WorkerId::new("w-oom")]);
    assert_eq!(
        coord.worker_state(&WorkerId::new("w-oom")),
        Some(WorkerLifecycleState::Failed)
    );
    assert_eq!(coord.observability_snapshot().leaked_kv_bytes, 0);
    let recoveries_before_dup = coord.observability_snapshot().worker_recoveries;

    // Duplicate worker-wide error after Failed must not double-count recovery or duplicate id.
    let dup_oom = worker.inject_oom(None, "duplicate device lost");
    transport.send("w-oom", "coord-0", dup_oom).unwrap();
    let report3 = coord.tick(&mut transport).unwrap();
    assert!(report3.expired_workers.is_empty());
    assert_eq!(
        coord.observability_snapshot().worker_recoveries,
        recoveries_before_dup
    );

    // Re-registering after Failed is allowed and restores Ready state.
    coord
        .register_worker(worker.capabilities().clone(), &mut transport)
        .unwrap();
    assert_eq!(
        coord.worker_state(&WorkerId::new("w-oom")),
        Some(WorkerLifecycleState::Ready)
    );
}

#[test]
fn live_worker_reregistration_rejected_and_duplicate_heartbeat_ignored() {
    let mut transport = InProcessMockTransport::default();
    transport.register_endpoint("coord-0").unwrap();
    transport.register_endpoint("w-dup").unwrap();

    let mut coord = make_coordinator(RoutingPolicy::LocalityThenHeadroom, 2);
    let caps = worker_caps("w-dup", ExecutionScope::LocalMultiDevice, 4_096, 1, Some(5));
    coord.register_worker(caps.clone(), &mut transport).unwrap();
    let mut p30 = submit_params(30, Some("t"), 512, 0);
    p30.timeout_ms = Some(2_000);
    coord.submit_request(p30, &mut transport).unwrap();
    assert_eq!(
        coord.worker_state(&WorkerId::new("w-dup")),
        Some(WorkerLifecycleState::Busy)
    );

    // Re-registering a live Busy worker must fail closed without resetting active load/ownership.
    assert!(matches!(
        coord.register_worker(caps, &mut transport),
        Err(CoordinatorError::WorkerAlreadyRegistered(ref id)) if id == &WorkerId::new("w-dup")
    ));
    assert_eq!(
        coord.worker_state(&WorkerId::new("w-dup")),
        Some(WorkerLifecycleState::Busy)
    );
    assert!(coord.ownership().contains(RequestId(30)));
    assert_eq!(coord.observability_snapshot().active_requests, 1);

    // Heartbeat seq=1 advances lease; replayed seq=1 must NOT extend lease.
    transport.advance_clock_ms(200);
    transport
        .send(
            "w-dup",
            "coord-0",
            TransportMessage::Heartbeat {
                worker_id: WorkerId::new("w-dup"),
                active_requests: 1,
                free_vram_bytes: 3_584,
                seq: 1,
            },
        )
        .unwrap();
    let _ = coord.tick(&mut transport).unwrap();

    transport.advance_clock_ms(300);
    transport
        .send(
            "w-dup",
            "coord-0",
            TransportMessage::Heartbeat {
                worker_id: WorkerId::new("w-dup"),
                active_requests: 1,
                free_vram_bytes: 3_584,
                seq: 1,
            },
        )
        .unwrap();
    // 500ms elapsed since valid seq=1 (at t=200 -> wait, advance 200 more so t=700).
    let _ = coord.tick(&mut transport).unwrap();
    assert_eq!(
        coord.worker_state(&WorkerId::new("w-dup")),
        Some(WorkerLifecycleState::Busy)
    );
    transport.advance_clock_ms(200);
    let report = coord.tick(&mut transport).unwrap();
    assert_eq!(report.expired_workers, vec![WorkerId::new("w-dup")]);
    assert_eq!(coord.observability_snapshot().leaked_kv_bytes, 0);
}

#[test]
fn deterministic_mock_transport_replay_matches_identically() {
    fn run_script() -> Vec<TransportEvent> {
        let mut t = InProcessMockTransport::new(TransportConfig {
            default_latency_ms: 10,
            max_message_bytes: 4096,
            max_inbox_capacity: 2,
        });
        t.register_endpoint("coord").unwrap();
        t.register_endpoint("w1").unwrap();
        t.set_link_latency_ms("coord", "w1", 25);
        t.drop_send_index(1);

        let _ = t
            .send(
                "coord",
                "w1",
                TransportMessage::DrainWorker {
                    reason: "m0".to_string(),
                },
            )
            .unwrap();
        assert!(matches!(
            t.send(
                "coord",
                "w1",
                TransportMessage::DrainWorker {
                    reason: "m1-dropped".to_string(),
                },
            ),
            Err(TransportError::Dropped { .. })
        ));
        let _ = t
            .send(
                "coord",
                "w1",
                TransportMessage::DrainWorker {
                    reason: "m2".to_string(),
                },
            )
            .unwrap();
        // Inbox cap is 2 -> next send hits backpressure.
        assert!(matches!(
            t.send(
                "coord",
                "w1",
                TransportMessage::DrainWorker {
                    reason: "m3-full".to_string(),
                },
            ),
            Err(TransportError::QueueFull { capacity: 2, .. })
        ));

        // Oversized message rejected cleanly.
        assert!(matches!(
            t.send(
                "coord",
                "w1",
                TransportMessage::DrainWorker {
                    reason: "x".repeat(5000),
                },
            ),
            Err(TransportError::MessageTooLarge { .. })
        ));

        // Not delivered before latency elapses.
        t.advance_clock_ms(10);
        assert!(t.recv_ready("w1").unwrap().is_empty());
        t.advance_clock_ms(15);
        assert_eq!(t.recv_ready("w1").unwrap().len(), 2);

        // Partition blocks both directions.
        t.set_partition("coord", "w1", true);
        assert!(matches!(
            t.send(
                "w1",
                "coord",
                TransportMessage::DrainWorker {
                    reason: "blocked".to_string(),
                },
            ),
            Err(TransportError::Partitioned { .. })
        ));
        t.set_partition("coord", "w1", false);
        t.send(
            "w1",
            "coord",
            TransportMessage::DrainWorker {
                reason: "recovered".to_string(),
            },
        )
        .unwrap();
        t.advance_clock_ms(10);
        assert_eq!(t.recv_ready("coord").unwrap().len(), 1);
        t.event_log().to_vec()
    }

    let run1 = run_script();
    let run2 = run_script();
    assert_eq!(run1, run2);
    assert!(!run1.is_empty());
}
