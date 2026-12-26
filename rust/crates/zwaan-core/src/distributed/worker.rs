//! Distributed worker lifecycle state machine, KV ownership ledger, and in-process worker.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::protocol::{
    CapabilityNegotiator, CapabilityRequirements, IsolationDomain, ProtocolError, RequestId,
    WorkerCapabilities, WorkerId,
};
use super::transport::{DistributedTransport, TransportError, TransportMessage};

/// Explicit worker lifecycle state machine with fail-closed transition guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerLifecycleState {
    Offline,
    Registering,
    Ready,
    Busy,
    Draining,
    Failed,
    Unloaded,
}

impl WorkerLifecycleState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Offline => "offline",
            Self::Registering => "registering",
            Self::Ready => "ready",
            Self::Busy => "busy",
            Self::Draining => "draining",
            Self::Failed => "failed",
            Self::Unloaded => "unloaded",
        }
    }

    /// Strict lifecycle transition matrix.
    ///
    /// `Unloaded` is terminal. `Failed` requires an explicit reset to `Offline` (or `Unloaded`)
    /// before re-entering `Registering`/`Ready`/`Busy`.
    pub fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Offline, Self::Registering | Self::Unloaded)
                | (
                    Self::Registering,
                    Self::Ready | Self::Failed | Self::Unloaded
                )
                | (
                    Self::Ready,
                    Self::Busy | Self::Draining | Self::Failed | Self::Unloaded
                )
                | (Self::Busy, Self::Ready | Self::Draining | Self::Failed)
                | (Self::Draining, Self::Failed | Self::Unloaded)
                | (Self::Failed, Self::Offline | Self::Unloaded)
        )
    }

    pub fn is_accepting_work(self) -> bool {
        matches!(self, Self::Ready | Self::Busy)
    }
}

/// Active KV-cache and hybrid-state memory ownership record for one request on one worker device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvOwnershipRecord {
    pub request_id: RequestId,
    pub isolation_domain: Option<String>,
    pub worker_id: WorkerId,
    pub device_id: u32,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub pinned: bool,
}

impl KvOwnershipRecord {
    pub fn total_bytes(&self) -> u64 {
        self.kv_bytes.saturating_add(self.state_bytes)
    }
}

/// Summary returned when atomically reclaiming all ownership records belonging to a worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReclaimedSummary {
    pub worker_id: WorkerId,
    pub record_count: usize,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub request_ids: Vec<RequestId>,
}

impl ReclaimedSummary {
    pub fn total_bytes(&self) -> u64 {
        self.kv_bytes.saturating_add(self.state_bytes)
    }
}

/// Typed errors emitted by [`KvMemoryOwnershipTable`] and [`InProcessDistributedWorker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum WorkerError {
    #[error("illegal worker state transition: {from:?} -> {to:?}")]
    IllegalStateTransition {
        from: WorkerLifecycleState,
        to: WorkerLifecycleState,
    },
    #[error(transparent)]
    InvalidIsolationDomain(#[from] ProtocolError),
    #[error("duplicate active KV ownership for request {0}")]
    DuplicateActiveOwnership(RequestId),
    #[error("worker not accepting admissions in state {0:?}")]
    NotReady(WorkerLifecycleState),
    #[error("worker concurrency capacity exhausted ({active}/{max})")]
    CapacityExhausted { active: u32, max: u32 },
    #[error("worker device {device_id} out of memory: required {required_bytes}, available {available_bytes}")]
    OutOfMemory {
        required_bytes: u64,
        available_bytes: u64,
        device_id: u32,
    },
    #[error("cannot unload worker while {in_flight} request(s) remain in flight")]
    UnloadWhileBusy { in_flight: usize },
    #[error("request {0} not found on worker")]
    RequestNotFound(RequestId),
    #[error(transparent)]
    Transport(#[from] TransportError),
}

/// Tracks per-worker/per-device KV ownership with private-by-default tenant isolation.
#[derive(Debug, Clone, Default)]
pub struct KvMemoryOwnershipTable {
    records: BTreeMap<RequestId, KvOwnershipRecord>,
}

impl KvMemoryOwnershipTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, record: KvOwnershipRecord) -> Result<(), WorkerError> {
        IsolationDomain::validate_optional(record.isolation_domain.as_deref())?;
        if self.records.contains_key(&record.request_id) {
            return Err(WorkerError::DuplicateActiveOwnership(record.request_id));
        }
        self.records.insert(record.request_id, record);
        Ok(())
    }

    pub fn get(&self, request_id: RequestId) -> Option<&KvOwnershipRecord> {
        self.records.get(&request_id)
    }
    pub fn contains(&self, request_id: RequestId) -> bool {
        self.records.contains_key(&request_id)
    }

    /// Returns `true` only when two distinct active requests carry identical valid tenant domains.
    /// Requests with `isolation_domain == None` are strictly private and NEVER match.
    pub fn can_share_kv(&self, a: RequestId, b: RequestId) -> bool {
        if a == b {
            return false;
        }
        let (Some(rec_a), Some(rec_b)) = (self.records.get(&a), self.records.get(&b)) else {
            return false;
        };
        Self::domains_may_share(
            rec_a.isolation_domain.as_deref(),
            rec_b.isolation_domain.as_deref(),
        )
    }

    pub fn domains_may_share(a: Option<&str>, b: Option<&str>) -> bool {
        match (a, b) {
            (Some(da), Some(db)) if da == db => {
                IsolationDomain::validate_optional(Some(da)).is_ok()
            }
            _ => false,
        }
    }

    pub fn release_request(&mut self, request_id: RequestId) -> Option<KvOwnershipRecord> {
        self.records.remove(&request_id)
    }

    /// Atomically removes every ownership record owned by `worker_id` (including pinned records).
    pub fn reclaim_worker(&mut self, worker_id: &WorkerId) -> ReclaimedSummary {
        let mut request_ids = Vec::new();
        let mut kv_bytes = 0u64;
        let mut state_bytes = 0u64;
        for (req_id, rec) in &self.records {
            if &rec.worker_id == worker_id {
                request_ids.push(*req_id);
                kv_bytes = kv_bytes.saturating_add(rec.kv_bytes);
                state_bytes = state_bytes.saturating_add(rec.state_bytes);
            }
        }
        for req_id in &request_ids {
            self.records.remove(req_id);
        }
        ReclaimedSummary {
            worker_id: worker_id.clone(),
            record_count: request_ids.len(),
            kv_bytes,
            state_bytes,
            request_ids,
        }
    }

    pub fn records_for_worker(&self, worker_id: &WorkerId) -> Vec<&KvOwnershipRecord> {
        self.records
            .values()
            .filter(|rec| &rec.worker_id == worker_id)
            .collect()
    }

    pub fn worker_total_bytes(&self, worker_id: &WorkerId) -> u64 {
        self.records
            .values()
            .filter(|r| &r.worker_id == worker_id)
            .map(KvOwnershipRecord::total_bytes)
            .sum()
    }

    pub fn total_kv_bytes(&self) -> u64 {
        self.records.values().map(|r| r.kv_bytes).sum()
    }

    pub fn total_state_bytes(&self) -> u64 {
        self.records.values().map(|r| r.state_bytes).sum()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_kv_bytes()
            .saturating_add(self.total_state_bytes())
    }

    pub fn active_count(&self) -> usize {
        self.records.len()
    }
    pub fn iter(&self) -> impl Iterator<Item = &KvOwnershipRecord> {
        self.records.values()
    }
}

#[derive(Debug, Clone)]
struct ActiveWorkerRequest {
    device_id: u32,
    deadline_ms: u64,
}

/// Deterministic in-process worker executing Z9 control-plane messages without network I/O.
#[derive(Debug, Clone)]
pub struct InProcessDistributedWorker {
    capabilities: WorkerCapabilities,
    state: WorkerLifecycleState,
    ownership: KvMemoryOwnershipTable,
    in_flight: BTreeMap<RequestId, ActiveWorkerRequest>,
    heartbeat_seq: u64,
    next_device_idx: u32,
    last_error: Option<String>,
}

impl InProcessDistributedWorker {
    pub fn new(capabilities: WorkerCapabilities) -> Self {
        Self {
            capabilities,
            state: WorkerLifecycleState::Offline,
            ownership: KvMemoryOwnershipTable::new(),
            in_flight: BTreeMap::new(),
            heartbeat_seq: 0,
            next_device_idx: 0,
            last_error: None,
        }
    }

    pub fn worker_id(&self) -> &WorkerId {
        &self.capabilities.worker_id
    }
    pub fn state(&self) -> WorkerLifecycleState {
        self.state
    }
    pub fn capabilities(&self) -> &WorkerCapabilities {
        &self.capabilities
    }
    pub fn active_requests(&self) -> usize {
        self.in_flight.len()
    }
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }
    pub fn ownership(&self) -> &KvMemoryOwnershipTable {
        &self.ownership
    }
    pub fn used_vram_bytes(&self) -> u64 {
        self.ownership.worker_total_bytes(self.worker_id())
    }
    pub fn free_vram_bytes(&self) -> u64 {
        self.capabilities
            .total_usable_vram_bytes
            .saturating_sub(self.used_vram_bytes())
    }

    pub fn transition_to(&mut self, next: WorkerLifecycleState) -> Result<(), WorkerError> {
        if !self.state.can_transition_to(next) {
            return Err(WorkerError::IllegalStateTransition {
                from: self.state,
                to: next,
            });
        }
        self.state = next;
        Ok(())
    }

    /// Transitions `Offline -> Registering` and emits a `Register` message.
    pub fn begin_register(&mut self) -> Result<TransportMessage, WorkerError> {
        self.transition_to(WorkerLifecycleState::Registering)?;
        Ok(TransportMessage::Register {
            capabilities: self.capabilities.clone(),
        })
    }

    pub fn complete_register(&mut self) -> Result<(), WorkerError> {
        self.transition_to(WorkerLifecycleState::Ready)
    }

    /// Explicit reset from `Failed -> Offline` after reclaiming any leftover ownership.
    pub fn reset_after_failure(&mut self) -> Result<ReclaimedSummary, WorkerError> {
        self.transition_to(WorkerLifecycleState::Offline)?;
        self.in_flight.clear();
        self.last_error = None;
        Ok(self.ownership.reclaim_worker(&self.capabilities.worker_id))
    }

    pub fn emit_heartbeat(&mut self) -> TransportMessage {
        self.heartbeat_seq += 1;
        TransportMessage::Heartbeat {
            worker_id: self.worker_id().clone(),
            active_requests: self.in_flight.len() as u32,
            free_vram_bytes: self.free_vram_bytes(),
            seq: self.heartbeat_seq,
        }
    }

    pub fn handle_negotiate(&mut self, req: &CapabilityRequirements) -> TransportMessage {
        let result = CapabilityNegotiator::negotiate(req, &self.capabilities);
        if self.state == WorkerLifecycleState::Registering {
            self.state = if result.is_ok() {
                WorkerLifecycleState::Ready
            } else {
                WorkerLifecycleState::Failed
            };
        }
        TransportMessage::NegotiateResponse { result }
    }

    /// Fail-closed admission check (state, isolation domain, concurrency).
    fn validate_admit(&self, domain: Option<&str>, kv: u64, state: u64) -> Option<WorkerError> {
        if !self.state.is_accepting_work() {
            return Some(WorkerError::NotReady(self.state));
        }
        if let Err(err) = IsolationDomain::validate_optional(domain) {
            return Some(WorkerError::InvalidIsolationDomain(err));
        }
        let active = self.in_flight.len() as u32;
        if active >= self.capabilities.max_concurrent_requests {
            return Some(WorkerError::CapacityExhausted {
                active,
                max: self.capabilities.max_concurrent_requests,
            });
        }
        let needed = kv.saturating_add(state);
        let available = self.free_vram_bytes();
        if needed > available {
            let device_id = self.next_device_idx % self.capabilities.device_count.max(1);
            return Some(WorkerError::OutOfMemory {
                required_bytes: needed,
                available_bytes: available,
                device_id,
            });
        }
        None
    }

    pub fn admit_request(
        &mut self,
        request_id: RequestId,
        isolation_domain: Option<String>,
        required_kv_bytes: u64,
        required_state_bytes: u64,
        deadline_ms: u64,
    ) -> Result<TransportMessage, WorkerError> {
        if let Some(err) = self.validate_admit(
            isolation_domain.as_deref(),
            required_kv_bytes,
            required_state_bytes,
        ) {
            return Err(err);
        }
        let device_id = self.next_device_idx % self.capabilities.device_count.max(1);
        self.ownership.insert(KvOwnershipRecord {
            request_id,
            isolation_domain,
            worker_id: self.capabilities.worker_id.clone(),
            device_id,
            kv_bytes: required_kv_bytes,
            state_bytes: required_state_bytes,
            pinned: false,
        })?;
        self.in_flight.insert(
            request_id,
            ActiveWorkerRequest {
                device_id,
                deadline_ms,
            },
        );
        self.next_device_idx = self.next_device_idx.wrapping_add(1);
        if self.state == WorkerLifecycleState::Ready {
            self.state = WorkerLifecycleState::Busy;
        }
        Ok(TransportMessage::RequestAck {
            request_id,
            accepted: true,
            device_id: Some(device_id),
            reason: None,
        })
    }

    pub fn complete_request(
        &mut self,
        request_id: RequestId,
        generated_tokens: u32,
    ) -> Result<Vec<TransportMessage>, WorkerError> {
        if self.in_flight.remove(&request_id).is_none() {
            return Err(WorkerError::RequestNotFound(request_id));
        }
        let released = self
            .ownership
            .release_request(request_id)
            .map_or(0, |r| r.total_bytes());
        self.return_ready_if_idle();
        Ok(vec![
            TransportMessage::RequestComplete {
                request_id,
                generated_tokens,
                kv_bytes_released: released,
            },
            TransportMessage::OwnershipRelease {
                request_id,
                worker_id: self.worker_id().clone(),
                released_bytes: released,
            },
        ])
    }

    pub fn cancel_request(
        &mut self,
        request_id: RequestId,
        reason: &str,
    ) -> Result<Vec<TransportMessage>, WorkerError> {
        if self.in_flight.remove(&request_id).is_none() {
            return Err(WorkerError::RequestNotFound(request_id));
        }
        let released = self
            .ownership
            .release_request(request_id)
            .map_or(0, |r| r.total_bytes());
        self.return_ready_if_idle();
        Ok(vec![
            TransportMessage::RequestAck {
                request_id,
                accepted: false,
                device_id: None,
                reason: Some(format!("cancelled: {reason}")),
            },
            TransportMessage::OwnershipRelease {
                request_id,
                worker_id: self.worker_id().clone(),
                released_bytes: released,
            },
        ])
    }

    pub fn begin_drain(&mut self) -> Result<(), WorkerError> {
        self.transition_to(WorkerLifecycleState::Draining)
    }

    /// Simulates a hard worker crash, transitioning to `Failed` and reclaiming all KV ownership.
    pub fn inject_crash(&mut self, reason: &str) -> ReclaimedSummary {
        self.last_error = Some(reason.to_string());
        if self.state != WorkerLifecycleState::Unloaded
            && self.state != WorkerLifecycleState::Failed
        {
            self.state = WorkerLifecycleState::Failed;
        }
        self.in_flight.clear();
        self.ownership.reclaim_worker(&self.capabilities.worker_id)
    }

    /// Simulates a deterministic OOM fault for a specific request or the entire worker.
    pub fn inject_oom(&mut self, request_id: Option<RequestId>, message: &str) -> TransportMessage {
        self.last_error = Some(message.to_string());
        if let Some(req_id) = request_id {
            self.in_flight.remove(&req_id);
            self.ownership.release_request(req_id);
            self.return_ready_if_idle();
            TransportMessage::WorkerError {
                request_id: Some(req_id),
                code: "out_of_memory".to_string(),
                message: message.to_string(),
                retryable: true,
            }
        } else {
            self.inject_crash(message);
            TransportMessage::WorkerError {
                request_id: None,
                code: "worker_oom".to_string(),
                message: message.to_string(),
                retryable: true,
            }
        }
    }

    /// Unloads worker cleanly; refuses while busy or in-flight unless `force` is set.
    pub fn unload(&mut self, force: bool) -> Result<ReclaimedSummary, WorkerError> {
        if self.state == WorkerLifecycleState::Unloaded {
            return Err(WorkerError::IllegalStateTransition {
                from: WorkerLifecycleState::Unloaded,
                to: WorkerLifecycleState::Unloaded,
            });
        }
        if !force {
            if !self.in_flight.is_empty() {
                return Err(WorkerError::UnloadWhileBusy {
                    in_flight: self.in_flight.len(),
                });
            }
            self.transition_to(WorkerLifecycleState::Unloaded)?;
        } else {
            self.in_flight.clear();
            self.state = WorkerLifecycleState::Unloaded;
        }
        Ok(self.ownership.reclaim_worker(&self.capabilities.worker_id))
    }

    /// Drains ready transport messages for this worker and sends replies back to `coordinator_id`.
    pub fn poll_transport(
        &mut self,
        coordinator_id: &str,
        transport: &mut dyn DistributedTransport,
    ) -> Result<usize, WorkerError> {
        let envelopes = transport.recv_ready(self.worker_id().as_str())?;
        let mut processed = 0usize;
        for env in envelopes {
            processed += 1;
            let replies = match env.message {
                TransportMessage::NegotiateRequest { requirements } => {
                    vec![self.handle_negotiate(&requirements)]
                }
                TransportMessage::SubmitRequest {
                    request_id,
                    isolation_domain,
                    required_kv_bytes,
                    required_state_bytes,
                    deadline_ms,
                    ..
                } => match self.admit_request(
                    request_id,
                    isolation_domain,
                    required_kv_bytes,
                    required_state_bytes,
                    deadline_ms,
                ) {
                    Ok(ack) => vec![ack],
                    Err(err) => vec![TransportMessage::RequestAck {
                        request_id,
                        accepted: false,
                        device_id: None,
                        reason: Some(err.to_string()),
                    }],
                },
                TransportMessage::CancelRequest { request_id, reason } => {
                    match self.cancel_request(request_id, &reason) {
                        Ok(msgs) => msgs,
                        Err(err) => vec![TransportMessage::WorkerError {
                            request_id: Some(request_id),
                            code: "cancel_failed".to_string(),
                            message: err.to_string(),
                            retryable: false,
                        }],
                    }
                }
                TransportMessage::DrainWorker { .. } => {
                    if let Err(err) = self.begin_drain() {
                        vec![TransportMessage::WorkerError {
                            request_id: None,
                            code: "drain_failed".to_string(),
                            message: err.to_string(),
                            retryable: false,
                        }]
                    } else {
                        Vec::new()
                    }
                }
                _ => Vec::new(),
            };
            for reply in replies {
                transport.send(self.worker_id().as_str(), coordinator_id, reply)?;
            }
        }
        Ok(processed)
    }

    pub fn request_deadline_ms(&self, request_id: RequestId) -> Option<u64> {
        self.in_flight.get(&request_id).map(|req| req.deadline_ms)
    }

    pub fn request_device_id(&self, request_id: RequestId) -> Option<u32> {
        self.in_flight.get(&request_id).map(|req| req.device_id)
    }

    fn return_ready_if_idle(&mut self) {
        if self.in_flight.is_empty() && self.state == WorkerLifecycleState::Busy {
            self.state = WorkerLifecycleState::Ready;
        }
    }
}
