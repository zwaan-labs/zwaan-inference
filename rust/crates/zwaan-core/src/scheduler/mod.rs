//! Single authoritative continuous-batching scheduler & request lifecycle state machine (Z3).
//!
//! Ownership boundaries:
//! - `zwaan_core::scheduler` owns request state transitions, FIFO/fair admission control,
//!   resource budgeting, chunked prefill slicing, backpressure, cancellation, and step telemetry.
//! - The native engine (`libzwaan_native_engine.so`) remains a stateless-policy execution data plane
//!   exposing `eval_batch`, `seq_*`, `sample_next_ex`, and opt-in paged KV APIs over C99 ABI v1.
//! - `zwaand` is a thin HTTP/SSE adapter submitting requests to `SchedulerHandle` with bounded
//!   per-request event sinks; no global scheduler lock is ever held across network I/O.

pub mod admission;
pub mod backend;
pub mod core;
pub mod hardware;
pub mod policy;
pub mod preemption;
pub mod prefix_cache;
pub mod types;
pub mod worker;

pub use admission::{AdmissionController, AdmissionSnapshot, ResourceBudget};
pub use backend::{BatchEngine, EngineCapsSnapshot, ExecStatsSnapshot, NativeBatchEngine};
pub use core::Scheduler;
pub use hardware::{
    cached_hardware_snapshot, conservative_defaults_for, HardwareExecutionSnapshot,
};
pub use policy::{
    compute_dynamic_prefill_chunk, compute_dynamic_prefill_chunk_with_bw, derive_adaptive_policy,
    derive_sequence_policy_gate, AdaptivePolicyRecommendation, ChunkShrinkCause, ComputeTier,
    HardwarePolicyInput, PolicyOverrideFlags, PressureBand, SafetyFloorHeadroom,
    SafetyFloorHeadroomSnapshot, SchedulerOverrides, SequencePolicyGate, SloTargets,
};
pub use preemption::{
    resolve_preemption_action, select_preemption_victim, PreemptionCandidate, PreemptionDecision,
    PreemptionMode, PreemptionPolicy,
};
pub use prefix_cache::{
    evaluate_prefix_cache_support, validate_isolation_domain, PrefixCacheCompatKey,
    PrefixCacheConfig, PrefixCacheError, PrefixCacheSupport, PrefixCacheTelemetry, PrefixLookupHit,
    PrefixRadixCache, RESERVED_PRIVATE_SEQ_PREFIX,
};
#[cfg(any(test, debug_assertions))]
pub use types::SchedulerFaultConfig;
pub use types::{
    AdmissionError, DecisionReason, EventSink, FinishReason, PushResult, RequestId, RequestSpec,
    RequestState, RequestStats, SchedulerConfig, SchedulerEvent, SchedulerSnapshot,
    SchedulingDecision, SchedulingDecisionCounters, SeqSlot, SlowConsumerPolicy, StepTelemetry,
    SubmitError, SyncChannelSink,
};
pub use worker::{
    start_scheduler_worker, start_scheduler_worker_with_headroom, SchedulerHandle, SchedulerWorker,
};
