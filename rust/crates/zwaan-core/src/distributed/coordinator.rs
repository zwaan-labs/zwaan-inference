//! Distributed coordinator for capability enforcement, routing, backpressure, and recovery.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::protocol::{
    CapabilityNegotiator, CapabilityRequirements, ExecutionScope, IsolationDomain,
    NegotiationError, NegotiationSummary, ProtocolError, RequestId, WorkerCapabilities, WorkerId,
};
use super::transport::{DistributedTransport, TransportError, TransportMessage};
use super::worker::{KvMemoryOwnershipTable, KvOwnershipRecord, WorkerError, WorkerLifecycleState};

/// Policy governing worker selection across eligible workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingPolicy {
    LocalityThenHeadroom,
    LeastLoaded,
    MaxFreeVram,
}

/// Explainable worker assignment emitted when a request is dispatched.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub request_id: RequestId,
    pub worker_id: WorkerId,
    pub scope: ExecutionScope,
    pub reason: String,
    pub estimated_rtt_us: Option<u64>,
}

/// Bounded-queue rejection payload carrying an explicit retry-after hint (`>= 1` second).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error(
    "backpressure active ({queue_depth}/{queue_cap}); retry after {retry_after_secs}s: {reason}"
)]
pub struct BackpressureStatus {
    pub queue_depth: usize,
    pub queue_cap: usize,
    pub retry_after_secs: u64,
    pub reason: String,
}

/// Consistent point-in-time coordinator telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistributedObservabilitySnapshot {
    pub worker_counts_by_state: BTreeMap<String, usize>,
    pub queue_depth: usize,
    pub active_requests: usize,
    pub completed_requests: u64,
    pub cancelled_requests: u64,
    pub timed_out_requests: u64,
    pub failed_requests: u64,
    pub backpressure_rejections: u64,
    pub compat_rejections: u64,
    pub worker_recoveries: u64,
    pub owned_kv_bytes: u64,
    pub leaked_kv_bytes: u64,
    pub event_count: u64,
}

/// Configuration for [`DistributedCoordinator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoordinatorConfig {
    pub coordinator_id: String,
    pub routing_policy: RoutingPolicy,
    pub max_queue_depth: usize,
    pub heartbeat_lease_ms: u64,
    pub default_request_timeout_ms: u64,
    pub retry_after_base_secs: u64,
    pub requirements: CapabilityRequirements,
}

/// Request submission parameters accepted by [`DistributedCoordinator::submit_request`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmitParams {
    pub request_id: RequestId,
    pub isolation_domain: Option<String>,
    pub required_kv_bytes: u64,
    pub required_state_bytes: u64,
    pub prompt_tokens: u32,
    pub max_new_tokens: u32,
    pub timeout_ms: Option<u64>,
}

impl SubmitParams {
    pub fn total_bytes(&self) -> u64 {
        self.required_kv_bytes
            .saturating_add(self.required_state_bytes)
    }
}

/// Outcome returned when a request is accepted by the coordinator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubmitOutcome {
    Dispatched(RoutingDecision),
    Queued {
        request_id: RequestId,
        queue_position: usize,
    },
}

/// Record describing a request transitioned to failed state (e.g., worker crash or lease expiry).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailedRequestRecord {
    pub request_id: RequestId,
    pub worker_id: WorkerId,
    pub retryable: bool,
    pub reason: String,
}

/// Summary of events processed during a coordinator [`tick`](DistributedCoordinator::tick).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TickReport {
    pub messages_processed: usize,
    pub timed_out_requests: Vec<RequestId>,
    pub expired_workers: Vec<WorkerId>,
    pub failed_requests: Vec<RequestId>,
    pub dispatched_from_queue: Vec<RoutingDecision>,
    pub reclaim_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoordinatorError {
    #[error(transparent)]
    Backpressure(#[from] BackpressureStatus),
    #[error(transparent)]
    NegotiationFailed(#[from] NegotiationError),
    #[error(transparent)]
    InvalidIsolationDomain(#[from] ProtocolError),
    #[error("duplicate request id: {0}")]
    DuplicateRequest(RequestId),
    #[error("request not found: {0}")]
    RequestNotFound(RequestId),
    #[error("worker not found: {0}")]
    WorkerNotFound(WorkerId),
    #[error("worker already registered and active: {0}")]
    WorkerAlreadyRegistered(WorkerId),
    #[error(transparent)]
    Transport(#[from] TransportError),
    #[error(transparent)]
    Ownership(#[from] WorkerError),
}

#[derive(Debug, Clone)]
struct WorkerEntry {
    capabilities: WorkerCapabilities,
    negotiation: NegotiationSummary,
    state: WorkerLifecycleState,
    last_heartbeat_ms: u64,
    reported_free_vram_bytes: u64,
    active_requests: u32,
    heartbeat_seq: u64,
}

#[derive(Debug, Clone)]
struct ActiveRequestEntry {
    worker_id: WorkerId,
    device_id: Option<u32>,
    deadline_ms: u64,
}

/// Deterministic coordinator enforcing compatibility, locality routing, leases, and KV cleanup.
#[derive(Debug, Clone)]
pub struct DistributedCoordinator {
    config: CoordinatorConfig,
    workers: BTreeMap<WorkerId, WorkerEntry>,
    pending_queue: VecDeque<SubmitParams>,
    active_requests: BTreeMap<RequestId, ActiveRequestEntry>,
    failed_request_log: BTreeMap<RequestId, FailedRequestRecord>,
    ownership: KvMemoryOwnershipTable,
    completed_requests: u64,
    cancelled_requests: u64,
    timed_out_requests: u64,
    failed_requests: u64,
    backpressure_rejections: u64,
    compat_rejections: u64,
    worker_recoveries: u64,
    event_count: u64,
}

impl DistributedCoordinator {
    pub fn new(config: CoordinatorConfig) -> Self {
        Self {
            config,
            workers: BTreeMap::new(),
            pending_queue: VecDeque::new(),
            active_requests: BTreeMap::new(),
            failed_request_log: BTreeMap::new(),
            ownership: KvMemoryOwnershipTable::new(),
            completed_requests: 0,
            cancelled_requests: 0,
            timed_out_requests: 0,
            failed_requests: 0,
            backpressure_rejections: 0,
            compat_rejections: 0,
            worker_recoveries: 0,
            event_count: 0,
        }
    }

    pub fn coordinator_id(&self) -> &str {
        &self.config.coordinator_id
    }

    pub fn worker_state(&self, worker_id: &WorkerId) -> Option<WorkerLifecycleState> {
        self.workers.get(worker_id).map(|w| w.state)
    }

    pub fn worker_negotiation(&self, worker_id: &WorkerId) -> Option<&NegotiationSummary> {
        self.workers.get(worker_id).map(|w| &w.negotiation)
    }

    pub fn failed_request_log(&self) -> &BTreeMap<RequestId, FailedRequestRecord> {
        &self.failed_request_log
    }

    pub fn ownership(&self) -> &KvMemoryOwnershipTable {
        &self.ownership
    }

    /// Negotiates capabilities and registers an eligible worker in `Ready` state.
    pub fn register_worker(
        &mut self,
        caps: WorkerCapabilities,
        transport: &mut dyn DistributedTransport,
    ) -> Result<NegotiationSummary, CoordinatorError> {
        let worker_id = caps.worker_id.clone();
        if let Some(existing) = self.workers.get(&worker_id) {
            if !matches!(
                existing.state,
                WorkerLifecycleState::Failed
                    | WorkerLifecycleState::Unloaded
                    | WorkerLifecycleState::Offline
            ) {
                return Err(CoordinatorError::WorkerAlreadyRegistered(worker_id));
            }
        }
        let negotiation = match CapabilityNegotiator::negotiate(&self.config.requirements, &caps) {
            Ok(summary) => summary,
            Err(err) => {
                self.compat_rejections += 1;
                self.event_count += 1;
                // Best-effort notification: rejected workers may not have an active endpoint.
                let _ = transport.send(
                    &self.config.coordinator_id,
                    worker_id.as_str(),
                    TransportMessage::NegotiateResponse {
                        result: Err(err.clone()),
                    },
                );
                return Err(CoordinatorError::NegotiationFailed(err));
            }
        };
        transport.send(
            &self.config.coordinator_id,
            worker_id.as_str(),
            TransportMessage::NegotiateResponse {
                result: Ok(negotiation.clone()),
            },
        )?;
        let now_ms = transport.now_ms();
        // Defensively clear any residual entries when replacing Failed/Unloaded/Offline without
        // double-counting worker_recoveries.
        if self.workers.contains_key(&worker_id) {
            let _ = self.ownership.reclaim_worker(&worker_id);
            let stale: Vec<RequestId> = self
                .active_requests
                .iter()
                .filter_map(|(id, entry)| (entry.worker_id == worker_id).then_some(*id))
                .collect();
            for req_id in stale {
                self.active_requests.remove(&req_id);
            }
        }
        let reported_free_vram_bytes = caps.total_usable_vram_bytes;
        self.workers.insert(
            worker_id,
            WorkerEntry {
                capabilities: caps,
                negotiation: negotiation.clone(),
                state: WorkerLifecycleState::Ready,
                last_heartbeat_ms: now_ms,
                reported_free_vram_bytes,
                active_requests: 0,
                heartbeat_seq: 0,
            },
        );
        self.event_count += 1;
        Ok(negotiation)
    }

    /// Submits a request, dispatching immediately when capacity exists or queueing within bounds.
    pub fn submit_request(
        &mut self,
        params: SubmitParams,
        transport: &mut dyn DistributedTransport,
    ) -> Result<SubmitOutcome, CoordinatorError> {
        IsolationDomain::validate_optional(params.isolation_domain.as_deref())?;
        if self.active_requests.contains_key(&params.request_id)
            || self
                .pending_queue
                .iter()
                .any(|p| p.request_id == params.request_id)
        {
            return Err(CoordinatorError::DuplicateRequest(params.request_id));
        }
        if let Some(decision) = self.select_worker(&params) {
            self.dispatch_to_worker(params, decision.clone(), transport)?;
            return Ok(SubmitOutcome::Dispatched(decision));
        }
        if self.pending_queue.len() >= self.config.max_queue_depth {
            self.backpressure_rejections += 1;
            self.event_count += 1;
            let retry_after_secs = self.config.retry_after_base_secs.max(1);
            return Err(CoordinatorError::Backpressure(BackpressureStatus {
                queue_depth: self.pending_queue.len(),
                queue_cap: self.config.max_queue_depth,
                retry_after_secs,
                reason: "no eligible worker headroom and pending queue is full".to_string(),
            }));
        }
        let req_id = params.request_id;
        self.pending_queue.push_back(params);
        self.event_count += 1;
        Ok(SubmitOutcome::Queued {
            request_id: req_id,
            queue_position: self.pending_queue.len(),
        })
    }

    /// Cancels a queued or active request and propagates cancellation over the transport.
    pub fn cancel_request(
        &mut self,
        request_id: RequestId,
        reason: &str,
        transport: &mut dyn DistributedTransport,
    ) -> Result<(), CoordinatorError> {
        if let Some(pos) = self
            .pending_queue
            .iter()
            .position(|p| p.request_id == request_id)
        {
            self.pending_queue.remove(pos);
            self.cancelled_requests += 1;
            self.event_count += 1;
            return Ok(());
        }
        let Some(active) = self.active_requests.get(&request_id).cloned() else {
            return Err(CoordinatorError::RequestNotFound(request_id));
        };
        transport.send(
            &self.config.coordinator_id,
            active.worker_id.as_str(),
            TransportMessage::CancelRequest {
                request_id,
                reason: reason.to_string(),
            },
        )?;
        self.active_requests.remove(&request_id);
        self.ownership.release_request(request_id);
        self.decrement_worker_load(&active.worker_id);
        self.cancelled_requests += 1;
        self.event_count += 1;
        Ok(())
    }

    /// Requests graceful drain on a worker, blocking new admissions while active work finishes.
    pub fn drain_worker(
        &mut self,
        worker_id: &WorkerId,
        reason: &str,
        transport: &mut dyn DistributedTransport,
    ) -> Result<(), CoordinatorError> {
        let state = self
            .workers
            .get(worker_id)
            .map(|w| w.state)
            .ok_or_else(|| CoordinatorError::WorkerNotFound(worker_id.clone()))?;
        if !state.can_transition_to(WorkerLifecycleState::Draining) {
            return Err(CoordinatorError::Ownership(
                WorkerError::IllegalStateTransition {
                    from: state,
                    to: WorkerLifecycleState::Draining,
                },
            ));
        }
        transport.send(
            &self.config.coordinator_id,
            worker_id.as_str(),
            TransportMessage::DrainWorker {
                reason: reason.to_string(),
            },
        )?;
        if let Some(entry) = self.workers.get_mut(worker_id) {
            entry.state = WorkerLifecycleState::Draining;
        }
        self.event_count += 1;
        Ok(())
    }

    /// Polls incoming messages, enforces deadlines and heartbeat leases, and drains pending queue.
    pub fn tick(
        &mut self,
        transport: &mut dyn DistributedTransport,
    ) -> Result<TickReport, CoordinatorError> {
        let mut report = TickReport::default();
        let envelopes = transport.recv_ready(&self.config.coordinator_id)?;
        let now_ms = transport.now_ms();
        for env in envelopes {
            report.messages_processed += 1;
            self.handle_message(&env.from, env.message, now_ms, transport, &mut report)?;
        }
        // Fail expired workers before emitting request-timeout cancels to dead endpoints.
        self.enforce_heartbeat_leases(now_ms, &mut report);
        self.enforce_timeouts(now_ms, transport, &mut report);
        self.drain_pending_queue(transport, &mut report);
        Ok(report)
    }

    /// Emits a consistent snapshot including dynamically verified `leaked_kv_bytes`.
    pub fn observability_snapshot(&self) -> DistributedObservabilitySnapshot {
        let mut worker_counts_by_state = BTreeMap::new();
        for state in [
            WorkerLifecycleState::Offline,
            WorkerLifecycleState::Registering,
            WorkerLifecycleState::Ready,
            WorkerLifecycleState::Busy,
            WorkerLifecycleState::Draining,
            WorkerLifecycleState::Failed,
            WorkerLifecycleState::Unloaded,
        ] {
            worker_counts_by_state.insert(state.as_str().to_string(), 0usize);
        }
        for entry in self.workers.values() {
            *worker_counts_by_state
                .entry(entry.state.as_str().to_string())
                .or_insert(0) += 1;
        }
        let leaked_kv_bytes = self.ownership.iter().fold(0u64, |acc, rec| {
            let orphaned_req = !self.active_requests.contains_key(&rec.request_id);
            let dead_worker = self.workers.get(&rec.worker_id).is_some_and(|w| {
                matches!(
                    w.state,
                    WorkerLifecycleState::Failed | WorkerLifecycleState::Unloaded
                )
            });
            if orphaned_req || dead_worker {
                acc.saturating_add(rec.total_bytes())
            } else {
                acc
            }
        });
        DistributedObservabilitySnapshot {
            worker_counts_by_state,
            queue_depth: self.pending_queue.len(),
            active_requests: self.active_requests.len(),
            completed_requests: self.completed_requests,
            cancelled_requests: self.cancelled_requests,
            timed_out_requests: self.timed_out_requests,
            failed_requests: self.failed_requests,
            backpressure_rejections: self.backpressure_rejections,
            compat_rejections: self.compat_rejections,
            worker_recoveries: self.worker_recoveries,
            owned_kv_bytes: self.ownership.total_bytes(),
            leaked_kv_bytes,
            event_count: self.event_count,
        }
    }

    fn effective_free_vram(&self, worker_id: &WorkerId, entry: &WorkerEntry) -> u64 {
        let reserved = self.ownership.worker_total_bytes(worker_id);
        let ledger_free = entry
            .capabilities
            .total_usable_vram_bytes
            .saturating_sub(reserved);
        entry.reported_free_vram_bytes.min(ledger_free)
    }

    fn select_worker(&self, params: &SubmitParams) -> Option<RoutingDecision> {
        let needed = params.total_bytes();
        let mut candidates: Vec<(&WorkerId, &WorkerEntry, u64)> = self
            .workers
            .iter()
            .filter_map(|(id, entry)| {
                if !entry.state.is_accepting_work() {
                    return None;
                }
                if entry.active_requests >= entry.capabilities.max_concurrent_requests {
                    return None;
                }
                let free_vram = self.effective_free_vram(id, entry);
                if free_vram < needed {
                    return None;
                }
                Some((id, entry, free_vram))
            })
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let policy = self.config.routing_policy;
        candidates.sort_by_key(|(id, entry, free_vram)| {
            let scope = scope_rank(entry.capabilities.scope) as u64;
            let inv_free = u64::MAX - *free_vram;
            let active = entry.active_requests as u64;
            let rtt = entry.capabilities.transport_rtt_us.unwrap_or(u64::MAX);
            match policy {
                RoutingPolicy::LocalityThenHeadroom => {
                    (scope, inv_free, active, rtt, id.0.as_str())
                }
                RoutingPolicy::LeastLoaded => (active, scope, inv_free, rtt, id.0.as_str()),
                RoutingPolicy::MaxFreeVram => (inv_free, scope, active, rtt, id.0.as_str()),
            }
        });
        let (worker_id, entry, free_vram) = candidates[0];
        let scope = entry.capabilities.scope;
        let reason = format!(
            "policy={policy:?} scope={} active={}/{} free_vram_bytes={free_vram}",
            scope.as_str(),
            entry.active_requests,
            entry.capabilities.max_concurrent_requests
        );
        Some(RoutingDecision {
            request_id: params.request_id,
            worker_id: worker_id.clone(),
            scope,
            reason,
            estimated_rtt_us: entry.capabilities.transport_rtt_us,
        })
    }

    fn dispatch_to_worker(
        &mut self,
        params: SubmitParams,
        decision: RoutingDecision,
        transport: &mut dyn DistributedTransport,
    ) -> Result<(), CoordinatorError> {
        let timeout_ms = params
            .timeout_ms
            .unwrap_or(self.config.default_request_timeout_ms);
        let deadline_ms = transport.now_ms().saturating_add(timeout_ms);
        transport.send(
            &self.config.coordinator_id,
            decision.worker_id.as_str(),
            TransportMessage::SubmitRequest {
                request_id: params.request_id,
                isolation_domain: params.isolation_domain.clone(),
                required_kv_bytes: params.required_kv_bytes,
                required_state_bytes: params.required_state_bytes,
                prompt_tokens: params.prompt_tokens,
                max_new_tokens: params.max_new_tokens,
                deadline_ms,
            },
        )?;
        self.ownership.insert(KvOwnershipRecord {
            request_id: params.request_id,
            isolation_domain: params.isolation_domain,
            worker_id: decision.worker_id.clone(),
            device_id: 0,
            kv_bytes: params.required_kv_bytes,
            state_bytes: params.required_state_bytes,
            pinned: false,
        })?;
        self.active_requests.insert(
            params.request_id,
            ActiveRequestEntry {
                worker_id: decision.worker_id.clone(),
                device_id: None,
                deadline_ms,
            },
        );
        if let Some(entry) = self.workers.get_mut(&decision.worker_id) {
            entry.active_requests += 1;
            if entry.state == WorkerLifecycleState::Ready {
                entry.state = WorkerLifecycleState::Busy;
            }
        }
        self.event_count += 1;
        Ok(())
    }

    fn handle_message(
        &mut self,
        from: &str,
        message: TransportMessage,
        now_ms: u64,
        transport: &mut dyn DistributedTransport,
        report: &mut TickReport,
    ) -> Result<(), CoordinatorError> {
        match message {
            TransportMessage::Register { capabilities } => {
                // Negotiation rejections are already counted and replied to; ignore only
                // compatibility rejection so other messages in this tick keep flowing.
                if let Err(err) = self.register_worker(capabilities, transport) {
                    if !matches!(err, CoordinatorError::NegotiationFailed(_)) {
                        return Err(err);
                    }
                }
            }
            TransportMessage::Heartbeat {
                worker_id,
                active_requests,
                free_vram_bytes,
                seq,
            } => {
                if let Some(entry) = self.workers.get_mut(&worker_id) {
                    if !matches!(
                        entry.state,
                        WorkerLifecycleState::Failed | WorkerLifecycleState::Unloaded
                    ) && (entry.heartbeat_seq == 0 || seq > entry.heartbeat_seq)
                    {
                        entry.heartbeat_seq = seq;
                        entry.last_heartbeat_ms = now_ms;
                        entry.reported_free_vram_bytes = free_vram_bytes;
                        entry.active_requests = entry.active_requests.max(active_requests);
                    }
                }
                self.event_count += 1;
            }
            TransportMessage::RequestAck {
                request_id,
                accepted,
                device_id,
                reason,
            } => {
                if accepted {
                    if let Some(active) = self.active_requests.get_mut(&request_id) {
                        active.device_id = device_id;
                    }
                } else if let Some(active) = self.active_requests.remove(&request_id) {
                    self.ownership.release_request(request_id);
                    self.decrement_worker_load(&active.worker_id);
                    let msg = reason.unwrap_or_else(|| "rejected by worker".to_string());
                    if msg.starts_with("cancelled") {
                        self.cancelled_requests += 1;
                    } else {
                        self.record_failure(request_id, active.worker_id, true, msg, report);
                    }
                }
                self.event_count += 1;
            }
            TransportMessage::RequestComplete { request_id, .. } => {
                if let Some(active) = self.active_requests.remove(&request_id) {
                    self.ownership.release_request(request_id);
                    self.decrement_worker_load(&active.worker_id);
                    self.completed_requests += 1;
                }
                self.event_count += 1;
            }
            TransportMessage::OwnershipRelease { request_id, .. } => {
                self.ownership.release_request(request_id);
                self.event_count += 1;
            }
            TransportMessage::WorkerError {
                request_id,
                code,
                message,
                retryable,
            } => {
                if let Some(req_id) = request_id {
                    if let Some(active) = self.active_requests.remove(&req_id) {
                        self.ownership.release_request(req_id);
                        self.decrement_worker_load(&active.worker_id);
                        self.record_failure(
                            req_id,
                            active.worker_id,
                            retryable,
                            format!("{code}: {message}"),
                            report,
                        );
                    }
                } else {
                    let worker_id = WorkerId::new(from);
                    if self.workers.get(&worker_id).is_some_and(|w| {
                        !matches!(
                            w.state,
                            WorkerLifecycleState::Failed | WorkerLifecycleState::Unloaded
                        )
                    }) {
                        self.fail_and_reclaim_worker(
                            &worker_id,
                            &format!("{code}: {message}"),
                            report,
                        );
                        report.expired_workers.push(worker_id);
                    }
                }
                self.event_count += 1;
            }
            _ => {}
        }
        Ok(())
    }

    fn enforce_timeouts(
        &mut self,
        now_ms: u64,
        transport: &mut dyn DistributedTransport,
        report: &mut TickReport,
    ) {
        let expired: Vec<(RequestId, WorkerId)> = self
            .active_requests
            .iter()
            .filter_map(|(id, entry)| {
                if now_ms >= entry.deadline_ms {
                    Some((*id, entry.worker_id.clone()))
                } else {
                    None
                }
            })
            .collect();
        for (req_id, worker_id) in expired {
            // Best-effort cancel: coordinator still releases ownership and times out the request.
            let _ = transport.send(
                &self.config.coordinator_id,
                worker_id.as_str(),
                TransportMessage::CancelRequest {
                    request_id: req_id,
                    reason: "timeout".to_string(),
                },
            );
            self.active_requests.remove(&req_id);
            self.ownership.release_request(req_id);
            self.decrement_worker_load(&worker_id);
            self.timed_out_requests += 1;
            self.event_count += 1;
            report.timed_out_requests.push(req_id);
        }
    }

    fn enforce_heartbeat_leases(&mut self, now_ms: u64, report: &mut TickReport) {
        let expired_workers: Vec<WorkerId> = self
            .workers
            .iter()
            .filter_map(|(id, entry)| {
                let live = matches!(
                    entry.state,
                    WorkerLifecycleState::Ready
                        | WorkerLifecycleState::Busy
                        | WorkerLifecycleState::Draining
                );
                if live
                    && now_ms.saturating_sub(entry.last_heartbeat_ms)
                        >= self.config.heartbeat_lease_ms
                {
                    Some(id.clone())
                } else {
                    None
                }
            })
            .collect();
        for worker_id in expired_workers {
            self.fail_and_reclaim_worker(&worker_id, "heartbeat lease expired", report);
            report.expired_workers.push(worker_id);
        }
    }

    fn fail_and_reclaim_worker(
        &mut self,
        worker_id: &WorkerId,
        reason: &str,
        report: &mut TickReport,
    ) {
        if let Some(entry) = self.workers.get_mut(worker_id) {
            entry.state = WorkerLifecycleState::Failed;
            entry.active_requests = 0;
            entry.reported_free_vram_bytes = entry.capabilities.total_usable_vram_bytes;
        }
        let reclaimed = self.ownership.reclaim_worker(worker_id);
        report.reclaim_bytes = report.reclaim_bytes.saturating_add(reclaimed.total_bytes());
        let affected: Vec<RequestId> = self
            .active_requests
            .iter()
            .filter_map(|(id, entry)| (&entry.worker_id == worker_id).then_some(*id))
            .collect();
        for req_id in affected {
            self.active_requests.remove(&req_id);
            self.record_failure(req_id, worker_id.clone(), true, reason.to_string(), report);
        }
        self.worker_recoveries += 1;
        self.event_count += 1;
    }

    fn record_failure(
        &mut self,
        request_id: RequestId,
        worker_id: WorkerId,
        retryable: bool,
        reason: String,
        report: &mut TickReport,
    ) {
        self.failed_requests += 1;
        self.failed_request_log.insert(
            request_id,
            FailedRequestRecord {
                request_id,
                worker_id,
                retryable,
                reason,
            },
        );
        report.failed_requests.push(request_id);
    }

    fn drain_pending_queue(
        &mut self,
        transport: &mut dyn DistributedTransport,
        report: &mut TickReport,
    ) {
        let count = self.pending_queue.len();
        for _ in 0..count {
            let Some(params) = self.pending_queue.pop_front() else {
                break;
            };
            if let Some(decision) = self.select_worker(&params) {
                if self
                    .dispatch_to_worker(params.clone(), decision.clone(), transport)
                    .is_ok()
                {
                    report.dispatched_from_queue.push(decision);
                } else {
                    self.pending_queue.push_back(params);
                }
            } else {
                self.pending_queue.push_back(params);
            }
        }
    }

    fn decrement_worker_load(&mut self, worker_id: &WorkerId) {
        if let Some(entry) = self.workers.get_mut(worker_id) {
            entry.active_requests = entry.active_requests.saturating_sub(1);
            if entry.active_requests == 0 && entry.state == WorkerLifecycleState::Busy {
                entry.state = WorkerLifecycleState::Ready;
            }
        }
    }
}

fn scope_rank(scope: ExecutionScope) -> u8 {
    match scope {
        ExecutionScope::LocalMultiDevice => 0,
        ExecutionScope::MultiNodeDistributed => 1,
    }
}
