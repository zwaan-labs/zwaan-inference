//! Core types, request lifecycle state machine, configuration, and telemetry for Z3 scheduler.

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::TrySendError;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::engine::SamplingExParams;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub u64);

/// Generation-checked native sequence slot handle (prevents stale reuse across lifecycles).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SeqSlot {
    pub seq_id: i32,
    pub generation: u64,
}

/// Explicit bounded request lifecycle state machine.
///
/// Legal transitions:
/// - `Queued -> Admitted | Cancelled | Failed`
/// - `Admitted -> Prefilling | Cancelled | Failed`
/// - `Prefilling -> Decoding | Completed | Cancelled | Failed`
/// - `Decoding -> Completed | Cancelled | Failed`
/// - `Completed | Cancelled | Failed -> Reclaimed`
/// - `Reclaimed -> (terminal; no outgoing transitions)`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestState {
    Queued,
    Admitted,
    Prefilling,
    Decoding,
    Completed,
    Cancelled,
    Failed,
    Reclaimed,
}

impl RequestState {
    pub fn is_terminal_outcome(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }

    pub fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (
                Self::Queued,
                Self::Admitted | Self::Cancelled | Self::Failed
            ) | (
                Self::Admitted,
                Self::Prefilling | Self::Cancelled | Self::Failed
            ) | (
                Self::Prefilling,
                Self::Decoding | Self::Completed | Self::Cancelled | Self::Failed
            ) | (
                Self::Decoding,
                Self::Completed | Self::Cancelled | Self::Failed
            ) | (
                Self::Completed | Self::Cancelled | Self::Failed,
                Self::Reclaimed
            )
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
    Error(String),
    AdmissionRejected(String),
    QueueFull,
    OutputBackpressureTimeout,
}

impl FinishReason {
    pub fn as_openai_str(&self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
            Self::OutputBackpressureTimeout => "cancelled",
            Self::Error(_) | Self::AdmissionRejected(_) | Self::QueueFull => "error",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlowConsumerPolicy {
    /// Pause scheduling this sequence when its bounded output buffer is full,
    /// without stalling unrelated requests. Optional timeout cancels the slow request.
    PauseScheduling { max_wait_ms: Option<u64> },
    /// Immediately cancel the request when its bounded output buffer overflows.
    CancelOnFull,
}

impl Default for SlowConsumerPolicy {
    fn default() -> Self {
        Self::PauseScheduling {
            max_wait_ms: Some(30_000),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    /// Maximum concurrent sequences holding active native sequence slots.
    pub max_active_seqs: usize,
    /// Maximum total tokens scheduled per native `eval_batch` call (clamped to `n_ubatch`).
    pub max_batch_tokens: usize,
    /// Maximum prompt tokens evaluated for a single request in one step (chunked prefill).
    pub prefill_chunk_size: usize,
    /// When true, ready decode tokens run before chunked prefill subject to `max_decode_consecutive_steps`.
    pub decode_priority: bool,
    /// Allow mixing decode tokens and prefill chunks inside one shared `eval_batch` graph.
    /// When false, decode-only and prefill-only batches strictly alternate (staged mode).
    pub enable_mixed_batch: bool,
    /// Anti-starvation bound: after this many consecutive decode-only steps with waiting prefill,
    /// schedule at least one prefill chunk.
    pub max_decode_consecutive_steps: usize,
    /// Anti-starvation bound when prefill runs ahead of decode.
    pub max_prefill_consecutive_steps: usize,
    /// Bounded waiting queue depth (strictly rejects new requests with `QueueFull` when saturated).
    pub max_queue_depth: usize,
    /// Bounded head-of-line skip allowance so smaller later requests can bypass a temporarily
    /// oversized queued request without starving it indefinitely.
    pub max_hol_skips: usize,
    /// Bounded per-request output buffer capacity (zero unbounded channels).
    pub output_buffer_capacity: usize,
    /// Policy when a consumer stops draining its bounded output buffer.
    pub slow_consumer_policy: SlowConsumerPolicy,
    /// Explicit GPU memory budget in bytes (`0` = derived from discovered/engine reserved budget).
    pub gpu_memory_budget_bytes: u64,
    /// Explicit host memory budget in bytes (`0` = derived from discovered/engine reserved budget).
    pub host_memory_budget_bytes: u64,
    /// Opt-in Z2 heterogeneous paged KV (contiguous `NativeKvCache` remains default oracle).
    pub paged_kv: bool,
    /// Logical block size when `paged_kv == true` (default `16`).
    pub paged_block_size: u32,
    /// Reserve `max_tokens` KV capacity upfront at admission (prevents predictable mid-decode OOM).
    pub conservative_output_reservation: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_active_seqs: 4,
            max_batch_tokens: 512,
            prefill_chunk_size: 128,
            decode_priority: true,
            enable_mixed_batch: true,
            max_decode_consecutive_steps: 4,
            max_prefill_consecutive_steps: 2,
            max_queue_depth: 16,
            max_hol_skips: 2,
            output_buffer_capacity: 64,
            slow_consumer_policy: SlowConsumerPolicy::default(),
            gpu_memory_budget_bytes: 0,
            host_memory_budget_bytes: 0,
            paged_kv: false,
            paged_block_size: 16,
            conservative_output_reservation: true,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_active_seqs == 0 || self.max_active_seqs > 64 {
            return Err(format!(
                "max_active_seqs must be in 1..=64; got {}",
                self.max_active_seqs
            ));
        }
        if self.max_batch_tokens == 0 || self.max_batch_tokens > 8192 {
            return Err(format!(
                "max_batch_tokens must be in 1..=8192; got {}",
                self.max_batch_tokens
            ));
        }
        if self.prefill_chunk_size == 0 || self.prefill_chunk_size > self.max_batch_tokens {
            return Err(format!(
                "prefill_chunk_size ({}) must be in 1..=max_batch_tokens ({})",
                self.prefill_chunk_size, self.max_batch_tokens
            ));
        }
        if self.max_queue_depth == 0 || self.max_queue_depth > 256 {
            return Err(format!(
                "max_queue_depth must be in 1..=256; got {}",
                self.max_queue_depth
            ));
        }
        if self.output_buffer_capacity == 0 || self.output_buffer_capacity > 4096 {
            return Err(format!(
                "output_buffer_capacity must be in 1..=4096; got {}",
                self.output_buffer_capacity
            ));
        }
        if self.paged_block_size == 0 || self.paged_block_size > 1024 {
            return Err(format!(
                "paged_block_size must be in 1..=1024; got {}",
                self.paged_block_size
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdmissionError {
    InvalidRequest(String),
    ContextExceeded {
        prompt_tokens: usize,
        max_tokens: u32,
        n_ctx: usize,
    },
    MemoryBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
        tier: String,
    },
    QueueFull {
        capacity: usize,
    },
    EngineInvalid(String),
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRequest(m) => write!(f, "invalid request: {m}"),
            Self::ContextExceeded {
                prompt_tokens,
                max_tokens,
                n_ctx,
            } => write!(
                f,
                "request exceeds context window: prompt({prompt_tokens}) + max_tokens({max_tokens}) > n_ctx({n_ctx}); silent truncation is forbidden"
            ),
            Self::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes,
                tier,
            } => write!(
                f,
                "request exceeds {tier} KV memory budget: required={required_bytes} > budget={budget_bytes}"
            ),
            Self::QueueFull { capacity } => {
                write!(f, "scheduler queue full (capacity={capacity})")
            }
            Self::EngineInvalid(m) => write!(f, "native engine invalid: {m}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    Admission(AdmissionError),
    Shutdown,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Admission(e) => write!(f, "{e}"),
            Self::Shutdown => write!(f, "scheduler is shutting down"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RequestSpec {
    pub prompt_tokens: Vec<i32>,
    pub sampling: SamplingExParams,
    pub max_tokens: u32,
    /// Optional explicit sequence isolation domain tag (reserved for future policy enforcement).
    pub isolation_domain: Option<String>,
    /// Optional pre-shared request parent for explicit seq-to-seq fork (`paged_kv` only).
    /// Automatic global cross-request prefix caching is intentionally disabled.
    pub fork_from_req: Option<RequestId>,
    pub fork_prefix_len: i32,
    pub arrived_at: Instant,
    pub cancel_flag: Arc<AtomicBool>,
}

impl RequestSpec {
    pub fn new(prompt_tokens: Vec<i32>, sampling: SamplingExParams, max_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            sampling,
            max_tokens,
            isolation_domain: None,
            fork_from_req: None,
            fork_prefix_len: -1,
            arrived_at: Instant::now(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RequestStats {
    pub req_id: u64,
    pub seq_id: Option<i32>,
    pub seq_generation: Option<u64>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_chunks: usize,
    pub queue_wait_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub ttft_with_queue_ms: f64,
    pub ttft_without_queue_ms: f64,
    pub end_to_end_ms: f64,
    pub mean_itl_ms: f64,
    pub max_itl_ms: f64,
    pub finish_reason: String,
    pub context_recreated: bool,
}

#[derive(Debug, Clone)]
pub enum SchedulerEvent {
    Token {
        req_id: RequestId,
        seq_slot: SeqSlot,
        token_id: i32,
        step_index: usize,
    },
    Completed(RequestStats),
    Cancelled(RequestStats),
    Failed {
        stats: RequestStats,
        error: String,
    },
}

pub enum PushResult {
    Sent,
    Full,
    Closed,
}

/// Bounded non-blocking output sink allowing `zwaan-core` to stay tokio-free while `zwaand`
/// plugs in `tokio::sync::mpsc::Sender` directly without holding any scheduler lock across I/O.
pub trait EventSink: Send {
    fn try_send(&self, event: SchedulerEvent) -> PushResult;
    fn is_closed(&self) -> bool;
}

pub struct SyncChannelSink {
    tx: std::sync::mpsc::SyncSender<SchedulerEvent>,
}

impl SyncChannelSink {
    pub fn channel(capacity: usize) -> (Self, std::sync::mpsc::Receiver<SchedulerEvent>) {
        let (tx, rx) = std::sync::mpsc::sync_channel(capacity.max(1));
        (Self { tx }, rx)
    }
}

impl EventSink for SyncChannelSink {
    fn try_send(&self, event: SchedulerEvent) -> PushResult {
        match self.tx.try_send(event) {
            Ok(()) => PushResult::Sent,
            Err(TrySendError::Full(_)) => PushResult::Full,
            Err(TrySendError::Disconnected(_)) => PushResult::Closed,
        }
    }

    fn is_closed(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StepTelemetry {
    pub step_index: u64,
    pub active_seqs: usize,
    pub queued_reqs: usize,
    pub tokens_scheduled: usize,
    pub prefill_tokens_scheduled: usize,
    pub decode_tokens_scheduled: usize,
    pub outputs_requested: usize,
    pub is_mixed_batch: bool,
    pub effective_batch_size: usize,
    pub batch_occupancy: f64,
    pub padding_overhead_tokens: usize,
    pub scheduling_overhead_us: u64,
    pub eval_us: u64,
    pub compute_us: u64,
    pub d2h_us: u64,
    pub sync_calls_delta: u64,
    pub graph_builds_delta: u64,
    pub graph_allocs_delta: u64,
    pub graph_reuses_delta: u64,
    pub bytes_transferred_est: u64,
    pub kv_reserved_bytes: u64,
    pub kv_live_bytes: u64,
    pub kv_logical_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SchedulerSnapshot {
    pub steps_executed: u64,
    pub native_graph_execs: u64,
    pub mixed_batch_steps: u64,
    pub decode_only_steps: u64,
    pub prefill_only_steps: u64,
    pub queued_reqs: usize,
    pub active_reqs: usize,
    pub paused_backpressure_reqs: usize,
    pub submitted_total: u64,
    pub admitted_total: u64,
    pub completed_total: u64,
    pub cancelled_total: u64,
    pub failed_total: u64,
    pub rejected_total: u64,
    pub reclaimed_total: u64,
    pub context_recreations: u64,
    pub seq_alloc_count: u64,
    pub seq_reclaim_count: u64,
    pub tokens_prefilled_total: u64,
    pub tokens_decoded_total: u64,
    pub graph_builds_total: u64,
    pub graph_allocs_total: u64,
    pub graph_reuses_total: u64,
    pub sync_calls_total: u64,
    pub total_scheduling_overhead_us: u64,
    pub total_compute_us: u64,
    pub total_d2h_us: u64,
    pub bytes_transferred_est_total: u64,
    pub kv_reserved_gpu_bytes: u64,
    pub kv_reserved_host_bytes: u64,
    pub kv_live_bytes: u64,
    pub kv_logical_bytes: u64,
    pub compute_workspace_gpu_bytes: u64,
    pub compute_workspace_cpu_bytes: u64,
    pub temp_graph_bytes: u64,
    pub migration_staging_bytes: u64,
    pub kv_tokens_reserved: usize,
    pub kv_tokens_committed: usize,
    pub kv_tokens_capacity: usize,
    pub paged_kv: bool,
    pub active_output_buffer_items: usize,
    pub last_step: Option<StepTelemetry>,
}

/// Test-only deterministic fault-injection knobs (all disabled by default).
#[derive(Debug, Clone, Default)]
pub struct SchedulerFaultConfig {
    pub corrupt_req_to_seq_map: bool,
    pub inject_stale_seq_generation: bool,
    pub corrupt_output_routing: bool,
    pub inject_duplicate_token: bool,
    pub corrupt_prompt_position: bool,
    pub inject_invalid_state_transition: bool,
    pub fail_eval_on_step: Option<u64>,
    pub fail_seq_create_on_call: Option<u64>,
    pub fail_partial_batch_rollback: bool,
    pub inject_corrupt_shared_kv_detect: bool,
}
