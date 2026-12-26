//! Core types, request lifecycle state machine, configuration, and telemetry for Z3 scheduler.

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::TrySendError;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::engine::SamplingExParams;

use super::policy::PressureBand;
use super::preemption::PreemptionMode;
use super::prefix_cache::{PrefixCacheCompatKey, PrefixCacheTelemetry};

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

    /// Explicit opt-in preemption transition back to `Queued` (recompute or host-offload).
    /// Separate from `can_transition_to()` so the default 8-state lifecycle matrix stays strict.
    pub fn can_preempt_to_queued(self) -> bool {
        matches!(self, Self::Admitted | Self::Prefilling | Self::Decoding)
    }
}

/// Compact zero-allocation decision reason code recorded on scheduling events.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionReason {
    Admitted = 0,
    QueueHolSkip = 1,
    KvBudgetWait = 2,
    SlotCapWait = 3,
    SafetyFloorThrottle = 4,
    PrefillChunkShrunkItl = 5,
    PrefillChunkShrunkLoad = 6,
    PrefillChunkShrunkPressure = 7,
    AgingPriorityBoost = 8,
    PreemptRecompute = 9,
    PreemptHostOffload = 10,
    PreemptRefusedHybrid = 11,
    PreemptRefusedLivelock = 12,
    RejectedContextExceeded = 13,
    RejectedKvCapacity = 14,
    RejectedInvalid = 15,
    RejectedQueueFull = 16,
    ReclaimedCompleted = 17,
    ReclaimedCancelled = 18,
    ReclaimedFailed = 19,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulingDecision {
    pub reason: DecisionReason,
    pub req_id: u64,
    pub value: u32,
}

/// Fixed-size zero-allocation decision counters surfaced in `SchedulerSnapshot`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulingDecisionCounters {
    pub admitted: u64,
    pub queue_hol_skips: u64,
    pub kv_budget_waits: u64,
    pub slot_cap_waits: u64,
    pub safety_floor_throttles: u64,
    pub chunk_shrunk_itl: u64,
    pub chunk_shrunk_load: u64,
    pub chunk_shrunk_pressure: u64,
    pub aging_priority_boosts: u64,
    pub preempt_recompute: u64,
    pub preempt_host_offload: u64,
    pub preempt_refused_hybrid: u64,
    pub preempt_refused_livelock: u64,
    pub rejected_context_exceeded: u64,
    pub rejected_kv_capacity: u64,
    pub rejected_invalid: u64,
    pub rejected_queue_full: u64,
    pub reclaimed_completed: u64,
    pub reclaimed_cancelled: u64,
    pub reclaimed_failed: u64,
}

impl SchedulingDecisionCounters {
    #[inline]
    pub fn record(&mut self, reason: DecisionReason) {
        let slot = match reason {
            DecisionReason::Admitted => &mut self.admitted,
            DecisionReason::QueueHolSkip => &mut self.queue_hol_skips,
            DecisionReason::KvBudgetWait => &mut self.kv_budget_waits,
            DecisionReason::SlotCapWait => &mut self.slot_cap_waits,
            DecisionReason::SafetyFloorThrottle => &mut self.safety_floor_throttles,
            DecisionReason::PrefillChunkShrunkItl => &mut self.chunk_shrunk_itl,
            DecisionReason::PrefillChunkShrunkLoad => &mut self.chunk_shrunk_load,
            DecisionReason::PrefillChunkShrunkPressure => &mut self.chunk_shrunk_pressure,
            DecisionReason::AgingPriorityBoost => &mut self.aging_priority_boosts,
            DecisionReason::PreemptRecompute => &mut self.preempt_recompute,
            DecisionReason::PreemptHostOffload => &mut self.preempt_host_offload,
            DecisionReason::PreemptRefusedHybrid => &mut self.preempt_refused_hybrid,
            DecisionReason::PreemptRefusedLivelock => &mut self.preempt_refused_livelock,
            DecisionReason::RejectedContextExceeded => &mut self.rejected_context_exceeded,
            DecisionReason::RejectedKvCapacity => &mut self.rejected_kv_capacity,
            DecisionReason::RejectedInvalid => &mut self.rejected_invalid,
            DecisionReason::RejectedQueueFull => &mut self.rejected_queue_full,
            DecisionReason::ReclaimedCompleted => &mut self.reclaimed_completed,
            DecisionReason::ReclaimedCancelled => &mut self.reclaimed_cancelled,
            DecisionReason::ReclaimedFailed => &mut self.reclaimed_failed,
        };
        *slot = slot.saturating_add(1);
    }

    pub fn get(&self, reason: DecisionReason) -> u64 {
        match reason {
            DecisionReason::Admitted => self.admitted,
            DecisionReason::QueueHolSkip => self.queue_hol_skips,
            DecisionReason::KvBudgetWait => self.kv_budget_waits,
            DecisionReason::SlotCapWait => self.slot_cap_waits,
            DecisionReason::SafetyFloorThrottle => self.safety_floor_throttles,
            DecisionReason::PrefillChunkShrunkItl => self.chunk_shrunk_itl,
            DecisionReason::PrefillChunkShrunkLoad => self.chunk_shrunk_load,
            DecisionReason::PrefillChunkShrunkPressure => self.chunk_shrunk_pressure,
            DecisionReason::AgingPriorityBoost => self.aging_priority_boosts,
            DecisionReason::PreemptRecompute => self.preempt_recompute,
            DecisionReason::PreemptHostOffload => self.preempt_host_offload,
            DecisionReason::PreemptRefusedHybrid => self.preempt_refused_hybrid,
            DecisionReason::PreemptRefusedLivelock => self.preempt_refused_livelock,
            DecisionReason::RejectedContextExceeded => self.rejected_context_exceeded,
            DecisionReason::RejectedKvCapacity => self.rejected_kv_capacity,
            DecisionReason::RejectedInvalid => self.rejected_invalid,
            DecisionReason::RejectedQueueFull => self.rejected_queue_full,
            DecisionReason::ReclaimedCompleted => self.reclaimed_completed,
            DecisionReason::ReclaimedCancelled => self.reclaimed_cancelled,
            DecisionReason::ReclaimedFailed => self.reclaimed_failed,
        }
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
    /// Optional target ITL p95 SLO in milliseconds guiding dynamic prefill chunk shrinking.
    #[serde(default)]
    pub target_itl_ms: Option<f64>,
    /// Optional target TTFT SLO in milliseconds guiding adaptive chunk sizing.
    #[serde(default)]
    pub target_ttft_ms: Option<f64>,
    /// Queue wait threshold (ms) after which waiting requests gain monotonic aging priority boost.
    /// Set to `0` to disable time-based boost while keeping `max_hol_skips` active.
    #[serde(default = "default_aging_boost_interval_ms")]
    pub aging_boost_interval_ms: u64,
    /// Opt-in safe preemption under overcommit or critical pressure (default `false`).
    #[serde(default)]
    pub preemption_enabled: bool,
    /// Maximum preemptions allowed per request before anti-livelock refusal.
    #[serde(default = "default_max_preemptions_per_request")]
    pub max_preemptions_per_request: u32,
    /// Preferred preemption mechanism (`HostTierOffload` requires `paged_kv && paged_host_blocks > 0`).
    #[serde(default)]
    pub preemption_mode: PreemptionMode,
    /// True when the active model holds hybrid/recurrent state (forbids unverified preemption).
    #[serde(default)]
    pub is_hybrid_recurrent: bool,
    /// True only when hybrid/recurrent checkpoint restore has been verified end-to-end.
    #[serde(default)]
    pub hybrid_checkpoint_verified: bool,
    /// Number of host KV blocks available when `paged_kv == true` (gates `HostTierOffload`).
    #[serde(default)]
    pub paged_host_blocks: usize,
    /// Optional PCIe transfer cost weight (`0.0` disables penalty).
    #[serde(default)]
    pub pcie_transfer_cost_weight: f64,
    /// Fraction of KV capacity reserved for fragmentation overhead (`0.0..=0.95`).
    #[serde(default)]
    pub kv_fragmentation_overhead_ratio: f64,
}

fn default_aging_boost_interval_ms() -> u64 {
    2_000
}

fn default_max_preemptions_per_request() -> u32 {
    2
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
            target_itl_ms: None,
            target_ttft_ms: None,
            aging_boost_interval_ms: default_aging_boost_interval_ms(),
            preemption_enabled: false,
            max_preemptions_per_request: default_max_preemptions_per_request(),
            preemption_mode: PreemptionMode::default(),
            is_hybrid_recurrent: false,
            hybrid_checkpoint_verified: false,
            paged_host_blocks: 0,
            pcie_transfer_cost_weight: 0.0,
            kv_fragmentation_overhead_ratio: 0.0,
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
        if let Some(itl) = self.target_itl_ms {
            if !itl.is_finite() || itl <= 0.0 {
                return Err(format!("target_itl_ms must be finite and > 0; got {itl}"));
            }
        }
        if let Some(ttft) = self.target_ttft_ms {
            if !ttft.is_finite() || ttft <= 0.0 {
                return Err(format!("target_ttft_ms must be finite and > 0; got {ttft}"));
            }
        }
        if !self.kv_fragmentation_overhead_ratio.is_finite()
            || !(0.0..=0.95).contains(&self.kv_fragmentation_overhead_ratio)
        {
            return Err(format!(
                "kv_fragmentation_overhead_ratio must be in 0.0..=0.95; got {}",
                self.kv_fragmentation_overhead_ratio
            ));
        }
        if !self.pcie_transfer_cost_weight.is_finite() || self.pcie_transfer_cost_weight < 0.0 {
            return Err(format!(
                "pcie_transfer_cost_weight must be finite and >= 0.0; got {}",
                self.pcie_transfer_cost_weight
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
    /// Optional per-request prefix-cache compatibility key override (never bypasses isolation checks).
    pub prefix_compat_key: Option<PrefixCacheCompatKey>,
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
            prefix_compat_key: None,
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
    #[serde(default)]
    pub hol_skips: usize,
    #[serde(default)]
    pub preemption_count: u32,
    #[serde(default)]
    pub prefix_cache_hit: bool,
    #[serde(default)]
    pub prefix_reused_tokens: usize,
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
    #[serde(default)]
    pub effective_prefill_chunk_size: usize,
    #[serde(default)]
    pub aging_promoted_req_id: Option<u64>,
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
    #[serde(default)]
    pub decision_counters: SchedulingDecisionCounters,
    #[serde(default)]
    pub last_decision: Option<SchedulingDecision>,
    #[serde(default)]
    pub effective_prefill_chunk_size: usize,
    #[serde(default)]
    pub rolling_itl_p95_ms: f64,
    #[serde(default)]
    pub pressure_band: PressureBand,
    #[serde(default)]
    pub preemptions_total: u64,
    #[serde(default)]
    pub aging_promotions_total: u64,
    #[serde(default)]
    pub prefix_cache: PrefixCacheTelemetry,
}

/// Test/debug-only deterministic fault-injection knobs (compiled out in release builds, Z10B-08).
#[cfg(any(test, debug_assertions))]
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
