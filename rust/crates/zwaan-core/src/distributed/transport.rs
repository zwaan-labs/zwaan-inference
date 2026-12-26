//! Synchronous, deterministic in-process transport abstraction for Z9 distributed simulation.
//!
//! No sockets, network listeners, `std::time::Instant`, or `thread::sleep` calls exist here.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::protocol::{
    CapabilityRequirements, NegotiationError, NegotiationSummary, RequestId, WorkerCapabilities,
    WorkerId,
};

/// Typed control-plane and execution messages exchanged between coordinator and workers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TransportMessage {
    Register {
        capabilities: WorkerCapabilities,
    },
    Heartbeat {
        worker_id: WorkerId,
        active_requests: u32,
        free_vram_bytes: u64,
        seq: u64,
    },
    NegotiateRequest {
        requirements: CapabilityRequirements,
    },
    NegotiateResponse {
        result: Result<NegotiationSummary, NegotiationError>,
    },
    SubmitRequest {
        request_id: RequestId,
        isolation_domain: Option<String>,
        required_kv_bytes: u64,
        required_state_bytes: u64,
        prompt_tokens: u32,
        max_new_tokens: u32,
        deadline_ms: u64,
    },
    CancelRequest {
        request_id: RequestId,
        reason: String,
    },
    DrainWorker {
        reason: String,
    },
    RequestAck {
        request_id: RequestId,
        accepted: bool,
        device_id: Option<u32>,
        reason: Option<String>,
    },
    TokenChunk {
        request_id: RequestId,
        token_count: u32,
        is_final: bool,
    },
    RequestComplete {
        request_id: RequestId,
        generated_tokens: u32,
        kv_bytes_released: u64,
    },
    WorkerError {
        request_id: Option<RequestId>,
        code: String,
        message: String,
        retryable: bool,
    },
    OwnershipRelease {
        request_id: RequestId,
        worker_id: WorkerId,
        released_bytes: u64,
    },
}

impl TransportMessage {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Register { .. } => "register",
            Self::Heartbeat { .. } => "heartbeat",
            Self::NegotiateRequest { .. } => "negotiate_request",
            Self::NegotiateResponse { .. } => "negotiate_response",
            Self::SubmitRequest { .. } => "submit_request",
            Self::CancelRequest { .. } => "cancel_request",
            Self::DrainWorker { .. } => "drain_worker",
            Self::RequestAck { .. } => "request_ack",
            Self::TokenChunk { .. } => "token_chunk",
            Self::RequestComplete { .. } => "request_complete",
            Self::WorkerError { .. } => "worker_error",
            Self::OwnershipRelease { .. } => "ownership_release",
        }
    }

    /// Deterministic serialized payload byte length for size-cap enforcement.
    pub fn payload_bytes(&self) -> usize {
        serde_json::to_vec(self).map(|v| v.len()).unwrap_or(0)
    }
}

/// Envelope stamped by the transport with virtual timestamps and payload size.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope {
    pub msg_id: u64,
    pub from: String,
    pub to: String,
    pub sent_at_ms: u64,
    pub deliver_at_ms: u64,
    pub payload_bytes: usize,
    pub message: TransportMessage,
}

/// Explicit transport failure variants returned by [`DistributedTransport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum TransportError {
    #[error("endpoint not found: {0}")]
    EndpointNotFound(String),
    #[error("link partitioned between {from} and {to}")]
    Partitioned { from: String, to: String },
    #[error("message payload {payload_bytes} bytes exceeds cap {max_bytes} bytes")]
    MessageTooLarge {
        payload_bytes: usize,
        max_bytes: usize,
    },
    #[error("message {msg_id} dropped by fault injector ({from} -> {to})")]
    Dropped {
        msg_id: u64,
        from: String,
        to: String,
    },
    #[error("inbox queue full for endpoint {to} (cap={capacity})")]
    QueueFull { to: String, capacity: usize },
    #[error("transport is closed")]
    Closed,
}

/// Deterministic monotonic virtual clock in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SimClock {
    now_ms: u64,
}

impl SimClock {
    pub fn new(start_ms: u64) -> Self {
        Self { now_ms: start_ms }
    }

    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }

    pub fn advance_ms(&mut self, delta_ms: u64) -> u64 {
        self.now_ms = self.now_ms.saturating_add(delta_ms);
        self.now_ms
    }
}

/// Synchronous, deterministic message-passing contract between coordinator and workers.
pub trait DistributedTransport {
    fn register_endpoint(&mut self, endpoint: &str) -> Result<(), TransportError>;
    fn unregister_endpoint(&mut self, endpoint: &str) -> Result<(), TransportError>;
    fn send(
        &mut self,
        from: &str,
        to: &str,
        message: TransportMessage,
    ) -> Result<u64, TransportError>;
    fn recv_ready(&mut self, endpoint: &str) -> Result<Vec<Envelope>, TransportError>;
    fn advance_clock_ms(&mut self, delta_ms: u64) -> u64;
    fn now_ms(&self) -> u64;
}

/// Limits and defaults for [`InProcessMockTransport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportConfig {
    pub default_latency_ms: u64,
    pub max_message_bytes: usize,
    pub max_inbox_capacity: usize,
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            default_latency_ms: 0,
            max_message_bytes: 1024 * 1024,
            max_inbox_capacity: 1024,
        }
    }
}

/// Event kinds recorded in [`InProcessMockTransport::event_log`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportEventKind {
    EndpointRegistered,
    EndpointUnregistered,
    Sent,
    Delivered,
    Dropped,
    RejectedPartitioned,
    RejectedTooLarge,
    RejectedQueueFull,
    RejectedEndpointNotFound,
    RejectedClosed,
    PartitionChanged,
    ClockAdvanced,
}

/// Immutable replay record describing every transport action and fault outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportEvent {
    pub seq: u64,
    pub at_ms: u64,
    pub kind: TransportEventKind,
    pub msg_id: Option<u64>,
    pub from: Option<String>,
    pub to: Option<String>,
    pub detail: String,
}

/// Deterministic in-memory mock transport supporting latency, drops, partitions, and backpressure.
#[derive(Debug, Clone)]
pub struct InProcessMockTransport {
    config: TransportConfig,
    clock: SimClock,
    closed: bool,
    next_msg_id: u64,
    next_event_seq: u64,
    send_attempts: u64,
    endpoints: BTreeSet<String>,
    inboxes: BTreeMap<String, VecDeque<Envelope>>,
    link_latencies_ms: BTreeMap<(String, String), u64>,
    partitions: BTreeSet<(String, String)>,
    drop_indices: BTreeSet<u64>,
    events: Vec<TransportEvent>,
}

impl InProcessMockTransport {
    pub fn new(config: TransportConfig) -> Self {
        Self {
            config,
            clock: SimClock::new(0),
            closed: false,
            next_msg_id: 1,
            next_event_seq: 1,
            send_attempts: 0,
            endpoints: BTreeSet::new(),
            inboxes: BTreeMap::new(),
            link_latencies_ms: BTreeMap::new(),
            partitions: BTreeSet::new(),
            drop_indices: BTreeSet::new(),
            events: Vec::new(),
        }
    }

    pub fn config(&self) -> &TransportConfig {
        &self.config
    }

    pub fn set_link_latency_ms(&mut self, from: &str, to: &str, latency_ms: u64) {
        self.link_latencies_ms
            .insert((from.to_string(), to.to_string()), latency_ms);
    }

    /// Marks a 0-based valid send attempt index for deterministic drop injection.
    pub fn drop_send_index(&mut self, index: u64) {
        self.drop_indices.insert(index);
    }

    pub fn set_drop_indices(&mut self, indices: impl IntoIterator<Item = u64>) {
        self.drop_indices = indices.into_iter().collect();
    }

    /// Enables or clears a bidirectional partition between endpoints `a` and `b`.
    pub fn set_partition(&mut self, a: &str, b: &str, partitioned: bool) {
        let pair = canonical_pair(a, b);
        if partitioned {
            self.partitions.insert(pair);
        } else {
            self.partitions.remove(&pair);
        }
        self.record_event(
            TransportEventKind::PartitionChanged,
            None,
            Some(a),
            Some(b),
            format!("partitioned={partitioned}"),
        );
    }

    pub fn is_partitioned(&self, a: &str, b: &str) -> bool {
        self.partitions.contains(&canonical_pair(a, b))
    }

    pub fn pending_count(&self, endpoint: &str) -> usize {
        self.inboxes.get(endpoint).map_or(0, VecDeque::len)
    }

    pub fn close(&mut self) {
        self.closed = true;
    }

    pub fn event_log(&self) -> &[TransportEvent] {
        &self.events
    }

    fn record_event(
        &mut self,
        kind: TransportEventKind,
        msg_id: Option<u64>,
        from: Option<&str>,
        to: Option<&str>,
        detail: String,
    ) {
        let seq = self.next_event_seq;
        self.next_event_seq += 1;
        self.events.push(TransportEvent {
            seq,
            at_ms: self.clock.now_ms(),
            kind,
            msg_id,
            from: from.map(ToOwned::to_owned),
            to: to.map(ToOwned::to_owned),
            detail,
        });
    }
    fn reject<T>(
        &mut self,
        kind: TransportEventKind,
        from: Option<&str>,
        to: Option<&str>,
        detail: String,
        err: TransportError,
    ) -> Result<T, TransportError> {
        self.record_event(kind, None, from, to, detail);
        Err(err)
    }
}

impl Default for InProcessMockTransport {
    fn default() -> Self {
        Self::new(TransportConfig::default())
    }
}

impl DistributedTransport for InProcessMockTransport {
    fn register_endpoint(&mut self, endpoint: &str) -> Result<(), TransportError> {
        if self.closed {
            return self.reject(
                TransportEventKind::RejectedClosed,
                Some(endpoint),
                None,
                "register_endpoint".to_string(),
                TransportError::Closed,
            );
        }
        let ep = endpoint.to_string();
        self.endpoints.insert(ep.clone());
        self.inboxes.entry(ep).or_default();
        self.record_event(
            TransportEventKind::EndpointRegistered,
            None,
            Some(endpoint),
            None,
            "registered".to_string(),
        );
        Ok(())
    }

    fn unregister_endpoint(&mut self, endpoint: &str) -> Result<(), TransportError> {
        if self.closed {
            return self.reject(
                TransportEventKind::RejectedClosed,
                Some(endpoint),
                None,
                "unregister_endpoint".to_string(),
                TransportError::Closed,
            );
        }
        if !self.endpoints.remove(endpoint) {
            return self.reject(
                TransportEventKind::RejectedEndpointNotFound,
                Some(endpoint),
                None,
                "unregister_endpoint".to_string(),
                TransportError::EndpointNotFound(endpoint.to_string()),
            );
        }
        let dropped = self.inboxes.remove(endpoint).map_or(0, |q| q.len());
        self.record_event(
            TransportEventKind::EndpointUnregistered,
            None,
            Some(endpoint),
            None,
            format!("unregistered dropped_pending={dropped}"),
        );
        Ok(())
    }

    fn send(
        &mut self,
        from: &str,
        to: &str,
        message: TransportMessage,
    ) -> Result<u64, TransportError> {
        if self.closed {
            return self.reject(
                TransportEventKind::RejectedClosed,
                Some(from),
                Some(to),
                message.kind_name().to_string(),
                TransportError::Closed,
            );
        }
        if !self.endpoints.contains(from) {
            return self.reject(
                TransportEventKind::RejectedEndpointNotFound,
                Some(from),
                Some(to),
                format!("unknown sender {from}"),
                TransportError::EndpointNotFound(from.to_string()),
            );
        }
        if !self.endpoints.contains(to) {
            return self.reject(
                TransportEventKind::RejectedEndpointNotFound,
                Some(from),
                Some(to),
                format!("unknown recipient {to}"),
                TransportError::EndpointNotFound(to.to_string()),
            );
        }
        let payload_bytes = message.payload_bytes();
        if payload_bytes > self.config.max_message_bytes {
            return self.reject(
                TransportEventKind::RejectedTooLarge,
                Some(from),
                Some(to),
                format!(
                    "bytes={payload_bytes} cap={}",
                    self.config.max_message_bytes
                ),
                TransportError::MessageTooLarge {
                    payload_bytes,
                    max_bytes: self.config.max_message_bytes,
                },
            );
        }
        if self.is_partitioned(from, to) {
            return self.reject(
                TransportEventKind::RejectedPartitioned,
                Some(from),
                Some(to),
                message.kind_name().to_string(),
                TransportError::Partitioned {
                    from: from.to_string(),
                    to: to.to_string(),
                },
            );
        }
        let queued = self.inboxes.get(to).map_or(0, VecDeque::len);
        if queued >= self.config.max_inbox_capacity {
            return self.reject(
                TransportEventKind::RejectedQueueFull,
                Some(from),
                Some(to),
                format!("queued={queued} cap={}", self.config.max_inbox_capacity),
                TransportError::QueueFull {
                    to: to.to_string(),
                    capacity: self.config.max_inbox_capacity,
                },
            );
        }
        let msg_id = self.next_msg_id;
        self.next_msg_id += 1;
        let attempt_index = self.send_attempts;
        self.send_attempts += 1;
        if self.drop_indices.contains(&attempt_index) {
            self.record_event(
                TransportEventKind::Dropped,
                Some(msg_id),
                Some(from),
                Some(to),
                format!("kind={} attempt={attempt_index}", message.kind_name()),
            );
            return Err(TransportError::Dropped {
                msg_id,
                from: from.to_string(),
                to: to.to_string(),
            });
        }
        let sent_at_ms = self.clock.now_ms();
        let latency_ms = self
            .link_latencies_ms
            .get(&(from.to_string(), to.to_string()))
            .copied()
            .unwrap_or(self.config.default_latency_ms);
        let deliver_at_ms = sent_at_ms.saturating_add(latency_ms);
        let kind_name = message.kind_name();
        let envelope = Envelope {
            msg_id,
            from: from.to_string(),
            to: to.to_string(),
            sent_at_ms,
            deliver_at_ms,
            payload_bytes,
            message,
        };
        if let Some(inbox) = self.inboxes.get_mut(to) {
            inbox.push_back(envelope);
        }
        self.record_event(
            TransportEventKind::Sent,
            Some(msg_id),
            Some(from),
            Some(to),
            format!("kind={kind_name} bytes={payload_bytes} deliver_at_ms={deliver_at_ms}"),
        );
        Ok(msg_id)
    }

    fn recv_ready(&mut self, endpoint: &str) -> Result<Vec<Envelope>, TransportError> {
        if self.closed {
            return self.reject(
                TransportEventKind::RejectedClosed,
                None,
                Some(endpoint),
                "recv_ready".to_string(),
                TransportError::Closed,
            );
        }
        if !self.endpoints.contains(endpoint) {
            return self.reject(
                TransportEventKind::RejectedEndpointNotFound,
                None,
                Some(endpoint),
                "recv_ready".to_string(),
                TransportError::EndpointNotFound(endpoint.to_string()),
            );
        }
        let now_ms = self.clock.now_ms();
        let mut ready = Vec::new();
        let mut remaining = VecDeque::new();
        if let Some(inbox) = self.inboxes.get_mut(endpoint) {
            while let Some(env) = inbox.pop_front() {
                if env.deliver_at_ms <= now_ms {
                    ready.push(env);
                } else {
                    remaining.push_back(env);
                }
            }
            *inbox = remaining;
        }
        // Order deterministically by delivery timestamp, then monotonic msg_id.
        ready.sort_by_key(|env| (env.deliver_at_ms, env.msg_id));
        for env in &ready {
            self.record_event(
                TransportEventKind::Delivered,
                Some(env.msg_id),
                Some(&env.from),
                Some(&env.to),
                format!("kind={}", env.message.kind_name()),
            );
        }
        Ok(ready)
    }

    fn advance_clock_ms(&mut self, delta_ms: u64) -> u64 {
        let now = self.clock.advance_ms(delta_ms);
        self.record_event(
            TransportEventKind::ClockAdvanced,
            None,
            None,
            None,
            format!("delta_ms={delta_ms} now_ms={now}"),
        );
        now
    }

    fn now_ms(&self) -> u64 {
        self.clock.now_ms()
    }
}

fn canonical_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}
