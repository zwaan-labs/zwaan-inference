//! Z7.5 closed-loop resource adaptation data model, observation builder, and bounded transition ring.
//!
//! All control structs are `Copy` with zero heap allocations on the observation/control path.
//! Platform invariants enforced here:
//! - Zero UMA double-counting: when `is_unified_memory == true`, discrete VRAM headroom/floors
//!   stay `None` and host RAM + VRAM are never summed.
//! - Unmeasurable platform signals stay `None` (never coerced to `0`).
//! - Windows commit limit (`ullTotalPageFile`/`ullAvailPageFile`) is isolated from Linux swap.
//! - Zero OS mutations (`sysctl`, `drop_caches`, swappiness, MGLRU).

mod controller;
mod sequence;

pub use controller::{
    ClosedLoopController, ControllerConfig, PSI_FULL_CRIT_ENTER, PSI_FULL_CRIT_EXIT,
    PSI_FULL_ELEV_ENTER, PSI_FULL_ELEV_EXIT, PSI_SOME_CRIT_ENTER, PSI_SOME_CRIT_EXIT,
    PSI_SOME_ELEV_ENTER, PSI_SOME_ELEV_EXIT, RESERVE_CRIT_EXIT_RATIO, RESERVE_ELEV_ENTER_RATIO,
    RESERVE_ELEV_EXIT_RATIO,
};
pub use sequence::{
    BoundaryEventKind, CapacityBreakdown, SequenceAdmissionAction, SequenceBoundaryDecision,
    SequenceDiagnosticCode, SequenceLifecycleEvent, SequenceResourceContext, SequenceTracker,
    BOUNDARY_CHECK_SCHEMA_VERSION, DEFAULT_RECLAIM_TIMEOUT_MS, HIGH_FRAGMENTATION_THRESHOLD,
};

use serde::{Deserialize, Serialize};

use crate::safety_floor::MemorySafetyFloorReport;
use crate::scheduler::{PressureBand, SafetyFloorHeadroomSnapshot, SchedulerSnapshot};
use crate::telemetry::HostTelemetry;

const MIB: u64 = 1024 * 1024;
pub const DEFAULT_TRANSITION_RING_CAP: usize = 64;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsKind {
    Linux = 0,
    Windows = 1,
    MacOs = 2,
    #[default]
    Other = 3,
}

impl OsKind {
    pub fn from_name(os: &str) -> Self {
        if os.eq_ignore_ascii_case("linux") {
            Self::Linux
        } else if os.eq_ignore_ascii_case("windows") {
            Self::Windows
        } else if os.eq_ignore_ascii_case("macos") || os.eq_ignore_ascii_case("darwin") {
            Self::MacOs
        } else {
            Self::Other
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PercentileSummary {
    pub p50: Option<f64>,
    pub p95: Option<f64>,
    pub p99: Option<f64>,
}

impl PercentileSummary {
    fn sanitized(self) -> Self {
        Self {
            p50: finite_non_neg(self.p50),
            p95: finite_non_neg(self.p95),
            p99: finite_non_neg(self.p99),
        }
    }
}

/// Cross-OS memory pressure signals kept strictly separated by OS semantics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct OsPressureSignals {
    pub linux_swap_total_bytes: Option<u64>,
    pub linux_swap_free_bytes: Option<u64>,
    pub linux_swap_floor_bytes: Option<u64>,
    pub linux_swap_headroom_bytes: Option<i64>,
    /// Interval delta in Linux swap usage (never populated on Windows/macOS).
    pub linux_swap_delta_bytes: Option<u64>,
    /// Linux cumulative major page faults (`/proc/self/stat` `majflt`).
    pub major_page_faults: Option<u64>,
    /// Linux interval major page fault delta when measured across polling ticks.
    pub major_page_faults_delta: Option<u64>,
    /// Linux cumulative process disk read bytes (`/proc/self/io` `read_bytes`).
    pub disk_read_bytes: Option<u64>,
    /// Linux PSI `memory` `some avg10` (0..=100).
    pub psi_some_avg10: Option<f64>,
    /// Linux PSI `memory` `full avg10` (0..=100).
    pub psi_full_avg10: Option<f64>,
    /// Windows `ullTotalPageFile` (commit limit, distinct from Linux swap).
    pub win_commit_total_bytes: Option<u64>,
    /// Windows `ullAvailPageFile` (available commit, distinct from Linux swap).
    pub win_commit_avail_bytes: Option<u64>,
    pub win_commit_floor_bytes: Option<u64>,
    pub win_commit_headroom_bytes: Option<i64>,
    /// Darwin `kern.memorystatus_vm_pressure_level`: `1=normal, 2=warn, 4=critical`.
    pub macos_memorystatus_level: Option<u32>,
}

/// Optional engine/runtime measurements not carried directly by `HostTelemetry` or `SchedulerSnapshot`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeControlExtras {
    pub kv_fragmentation_ratio: Option<f64>,
    pub expert_cache_hit_rate: Option<f64>,
    pub transfer_throughput_bytes_per_s: Option<f64>,
    pub cpu_step_ms: Option<f64>,
    pub gpu_step_ms: Option<f64>,
    pub ttft_ms: PercentileSummary,
    pub itl_ms: PercentileSummary,
    pub linux_swap_delta_bytes: Option<u64>,
    pub major_page_faults_delta: Option<u64>,
    pub win_commit_floor_bytes: Option<u64>,
    pub macos_memorystatus_level: Option<u32>,
}

/// Unified off-hot-path observation snapshot fed into `ClosedLoopController::observe`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeControlObservation {
    /// Monotonic caller-supplied observation timestamp (ms).
    pub timestamp_ms: u64,
    pub os_kind: OsKind,
    pub is_unified_memory: bool,
    pub has_discrete_vram: bool,
    pub host_total_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub host_floor_bytes: Option<u64>,
    pub host_headroom_bytes: Option<i64>,
    pub cgroup_limit_bytes: Option<u64>,
    /// Distinct `Some(0)` (cgroup exhausted) from `None` (no cgroup limit / unknown).
    pub cgroup_available_bytes: Option<u64>,
    /// Always `None` on UMA (`is_unified_memory == true`) or CPU-only hosts.
    pub vram_total_bytes: Option<u64>,
    /// Always `None` on UMA (`is_unified_memory == true`) or CPU-only hosts.
    pub vram_free_bytes: Option<u64>,
    /// Always `None` on UMA (`is_unified_memory == true`) or CPU-only hosts.
    pub vram_floor_bytes: Option<u64>,
    /// Always `None` on UMA (`is_unified_memory == true`) or CPU-only hosts.
    pub vram_headroom_bytes: Option<i64>,
    pub kv_occupancy_ratio: Option<f64>,
    pub kv_fragmentation_ratio: Option<f64>,
    pub expert_cache_hit_rate: Option<f64>,
    pub transfer_throughput_bytes_per_s: Option<f64>,
    pub cpu_step_ms: Option<f64>,
    pub gpu_step_ms: Option<f64>,
    pub queue_depth: Option<usize>,
    pub active_reqs: Option<usize>,
    pub ttft_ms: PercentileSummary,
    pub itl_ms: PercentileSummary,
    pub pressure: OsPressureSignals,
}

impl RuntimeControlObservation {
    /// Build a zero-allocation `RuntimeControlObservation` from existing `MemorySafetyFloorReport`,
    /// `HostTelemetry`, optional `SchedulerSnapshot`, and optional runtime extras.
    pub fn from_sources(
        timestamp_ms: u64,
        report: &MemorySafetyFloorReport,
        host: &HostTelemetry,
        scheduler: Option<&SchedulerSnapshot>,
        extras: Option<&RuntimeControlExtras>,
    ) -> Self {
        let os_kind = OsKind::from_name(&report.capabilities.os);
        let is_uma = host.gpu.available
            && !host.gpu.gpus.is_empty()
            && host.gpu.gpus.iter().all(|g| g.is_unified_memory);
        let has_discrete_vram = host.gpu.available && !is_uma;

        let floor_cfg = |name: &str| {
            report
                .floors
                .iter()
                .find(|f| f.name == name)
                .and_then(|f| f.configured)
        };

        let ram = host.ram.as_ref();
        let host_total_bytes =
            ram.and_then(|r| (r.total_mib > 0.0).then(|| mib_to_bytes(r.total_mib))?);
        let host_available_bytes = ram
            .filter(|r| r.total_mib > 0.0)
            .and_then(|r| mib_to_bytes(r.effective_available_mib()));
        let host_floor_bytes = floor_cfg("host_available_floor_bytes");
        let host_headroom_bytes = headroom_diff(host_available_bytes, host_floor_bytes);
        let cgroup_limit_bytes = ram.and_then(|r| r.cgroup_limit_mib).and_then(mib_to_bytes);
        let cgroup_available_bytes = ram
            .and_then(|r| r.cgroup_available_mib)
            .and_then(mib_to_bytes);

        // UMA invariant: never expose or check discrete VRAM pools when unified memory is active.
        // On hybrid iGPU+dGPU hosts, select the discrete device rather than index 0.
        let (vram_total_bytes, vram_free_bytes, vram_floor_bytes, vram_headroom_bytes) =
            if is_uma || !has_discrete_vram {
                (None, None, None, None)
            } else {
                let dgpu = host.gpu.select_gpu(None, None);
                let total = dgpu
                    .map(|g| g.total_mib)
                    .or_else(|| host.gpu.gpus.is_empty().then_some(host.gpu.total_mib))
                    .and_then(mib_to_bytes);
                let free = dgpu
                    .map(|g| g.free_mib)
                    .or_else(|| host.gpu.gpus.is_empty().then_some(host.gpu.free_mib))
                    .and_then(mib_to_bytes);
                let floor = floor_cfg("vram_free_floor_bytes");
                (total, free, floor, headroom_diff(free, floor))
            };

        let ex = extras.copied().unwrap_or_default();
        let pressure = build_os_pressure(os_kind, ram, report, floor_cfg, ex);

        let kv_occupancy_ratio = scheduler.and_then(|s| {
            (s.kv_tokens_capacity > 0).then(|| {
                (s.kv_tokens_reserved as f64 / s.kv_tokens_capacity as f64).clamp(0.0, 1.0)
            })
        });
        let kv_fragmentation_ratio = finite_ratio(ex.kv_fragmentation_ratio).or_else(|| {
            scheduler.and_then(|s| {
                (s.kv_live_bytes > 0).then(|| {
                    (1.0 - (s.kv_logical_bytes.min(s.kv_live_bytes) as f64
                        / s.kv_live_bytes as f64))
                        .clamp(0.0, 1.0)
                })
            })
        });

        let mut itl_ms = ex.itl_ms.sanitized();
        if itl_ms.p95.is_none() {
            itl_ms.p95 = scheduler.and_then(|s| {
                (s.rolling_itl_p95_ms.is_finite() && s.rolling_itl_p95_ms > 0.0)
                    .then_some(s.rolling_itl_p95_ms)
            });
        }

        Self {
            timestamp_ms,
            os_kind,
            is_unified_memory: is_uma,
            has_discrete_vram,
            host_total_bytes,
            host_available_bytes,
            host_floor_bytes,
            host_headroom_bytes,
            cgroup_limit_bytes,
            cgroup_available_bytes,
            vram_total_bytes,
            vram_free_bytes,
            vram_floor_bytes,
            vram_headroom_bytes,
            kv_occupancy_ratio,
            kv_fragmentation_ratio,
            expert_cache_hit_rate: finite_ratio(ex.expert_cache_hit_rate),
            transfer_throughput_bytes_per_s: finite_non_neg(ex.transfer_throughput_bytes_per_s),
            cpu_step_ms: finite_non_neg(ex.cpu_step_ms),
            gpu_step_ms: finite_non_neg(ex.gpu_step_ms),
            queue_depth: scheduler.map(|s| s.queued_reqs),
            active_reqs: scheduler.map(|s| s.active_reqs),
            ttft_ms: ex.ttft_ms.sanitized(),
            itl_ms,
            pressure,
        }
    }
}

fn build_os_pressure<'a>(
    os_kind: OsKind,
    ram: Option<&crate::telemetry::RamMetrics>,
    report: &MemorySafetyFloorReport,
    floor_cfg: impl Fn(&'a str) -> Option<u64>,
    ex: RuntimeControlExtras,
) -> OsPressureSignals {
    match os_kind {
        OsKind::Linux => {
            let swap_total_bytes = ram
                .filter(|r| r.swap_total_mib > 0.0)
                .and_then(|r| mib_to_bytes(r.swap_total_mib));
            let swap_free_bytes =
                swap_total_bytes.and_then(|_| ram.and_then(|r| mib_to_bytes(r.swap_free_mib)));
            let swap_floor_bytes =
                swap_total_bytes.and_then(|_| floor_cfg("swap_free_floor_bytes"));
            OsPressureSignals {
                linux_swap_total_bytes: swap_total_bytes,
                linux_swap_free_bytes: swap_free_bytes,
                linux_swap_floor_bytes: swap_floor_bytes,
                linux_swap_headroom_bytes: headroom_diff(swap_free_bytes, swap_floor_bytes),
                linux_swap_delta_bytes: ex.linux_swap_delta_bytes,
                major_page_faults: ram
                    .and_then(|r| r.major_page_faults)
                    .or(report.major_page_faults),
                major_page_faults_delta: ex.major_page_faults_delta,
                disk_read_bytes: ram
                    .and_then(|r| r.disk_read_bytes)
                    .or(report.disk_read_bytes),
                psi_some_avg10: finite_non_neg(ram.and_then(|r| r.psi_some_avg10)),
                psi_full_avg10: finite_non_neg(ram.and_then(|r| r.psi_full_avg10)),
                ..Default::default()
            }
        }
        OsKind::Windows => {
            let total = ram
                .and_then(|r| r.win_commit_total_mib)
                .and_then(mib_to_bytes);
            let avail = ram
                .and_then(|r| r.win_commit_avail_mib)
                .and_then(mib_to_bytes);
            let floor = floor_cfg("win_commit_avail_floor_bytes").or(ex.win_commit_floor_bytes);
            OsPressureSignals {
                win_commit_total_bytes: total,
                win_commit_avail_bytes: avail,
                win_commit_floor_bytes: floor,
                win_commit_headroom_bytes: headroom_diff(avail, floor),
                ..Default::default()
            }
        }
        OsKind::MacOs => {
            let level = ex
                .macos_memorystatus_level
                .or_else(|| ram.and_then(|r| r.memorystatus_pressure_level))
                .or_else(|| {
                    ram.and_then(|r| r.memory_pressure_level.as_deref())
                        .and_then(parse_macos_pressure_label)
                });
            OsPressureSignals {
                macos_memorystatus_level: level,
                ..Default::default()
            }
        }
        OsKind::Other => OsPressureSignals::default(),
    }
}

fn parse_macos_pressure_label(label: &str) -> Option<u32> {
    if label.eq_ignore_ascii_case("normal") {
        Some(1)
    } else if label.eq_ignore_ascii_case("warn") || label.eq_ignore_ascii_case("warning") {
        Some(2)
    } else if label.eq_ignore_ascii_case("critical") {
        Some(4)
    } else {
        None
    }
}

/// Explicit user-configured parameters and reserves; never silently rewritten by closed-loop control.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplicitControlBounds {
    pub num_ctx: Option<usize>,
    pub n_gpu_layers: Option<i32>,
    pub kv_cache_type_explicit: bool,
    pub threads: Option<usize>,
    pub vram_reserve_bytes: Option<u64>,
    pub ram_reserve_bytes: Option<u64>,
    pub max_active_seqs: Option<usize>,
    pub prefill_chunk_size: Option<usize>,
    pub max_batch_tokens: Option<usize>,
    pub n_ubatch: Option<usize>,
    pub expert_cache_budget_bytes: Option<u64>,
    pub prefix_cache_max_blocks: Option<usize>,
}

/// Structured reason explaining why admission paused fail-closed on a hard floor breach.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardFloorBreachReason {
    #[default]
    None = 0,
    ExplicitRamReserveBelowFloor = 1,
    ExplicitVramReserveBelowFloor = 2,
    ExplicitBoundConflict = 3,
    HostFloorBreached = 4,
    VramFloorBreached = 5,
    SwapFloorBreached = 6,
    WinCommitFloorBreached = 7,
    MacOsMemoryCritical = 8,
}

impl HardFloorBreachReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ExplicitRamReserveBelowFloor => "explicit_ram_reserve_below_dynamic_floor",
            Self::ExplicitVramReserveBelowFloor => "explicit_vram_reserve_below_dynamic_floor",
            Self::ExplicitBoundConflict => "explicit_batch_or_ubatch_bound_conflict",
            Self::HostFloorBreached => "host_available_below_safety_floor",
            Self::VramFloorBreached => "discrete_vram_below_safety_floor",
            Self::SwapFloorBreached => "linux_swap_free_below_safety_floor",
            Self::WinCommitFloorBreached => "windows_commit_avail_below_safety_floor",
            Self::MacOsMemoryCritical => "macos_memorystatus_critical",
        }
    }
}

/// Primary signal responsible for the current pressure band evaluation or transition.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerSignal {
    #[default]
    Healthy = 0,
    HostHeadroom = 1,
    VramHeadroom = 2,
    LinuxSwapHeadroom = 3,
    LinuxSwapDelta = 4,
    LinuxMajfltDelta = 5,
    LinuxPsiSome = 6,
    LinuxPsiFull = 7,
    WinCommitHeadroom = 8,
    MacOsMemoryStatus = 9,
    KvOccupancy = 10,
    KvFragmentation = 11,
    ItlSlo = 12,
    ExplicitFloorConflict = 13,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillDecodeBalance {
    pub recommended_max_batch_tokens: usize,
    pub recommended_n_ubatch: usize,
    pub decode_priority: bool,
    pub allow_mixed_batch: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheBudgetAction {
    pub retention_frozen: bool,
    pub reclaim_target_bytes: u64,
    pub expert_cache_budget_bytes: u64,
    pub prefix_cache_max_blocks: usize,
    /// True only when a quantized cache budget change cleared the cooldown guard on this tick.
    pub cache_update_applied: bool,
}

/// Bounded, monotone action emitted by `ClosedLoopController::observe`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveControlAction {
    pub pressure_band: PressureBand,
    pub admit_new_requests: bool,
    pub hard_floor_breach: bool,
    pub hard_floor_reason: HardFloorBreachReason,
    pub admission_concurrency_cap: usize,
    pub prefill_chunk_size: usize,
    pub batch_ubatch_guidance: PrefillDecodeBalance,
    pub cache_budget: CacheBudgetAction,
    /// Verbatim copy of user-supplied explicit bounds (never rewritten).
    pub preserved_explicit_bounds: ExplicitControlBounds,
    pub trigger_signal: TriggerSignal,
    pub dwell_remaining_ms: u64,
    pub consecutive_healthy_samples: u32,
    pub headroom_snapshot: SafetyFloorHeadroomSnapshot,
}

/// Fixed-size explainability entry recording band transitions and action deltas.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlTransitionRecord {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub from_band: PressureBand,
    pub to_band: PressureBand,
    pub trigger: TriggerSignal,
    pub hard_floor_reason: HardFloorBreachReason,
    pub dwell_remaining_ms: u64,
    pub prev_admit_new_requests: bool,
    pub new_admit_new_requests: bool,
    pub prev_concurrency_cap: usize,
    pub new_concurrency_cap: usize,
    pub prev_prefill_chunk_size: usize,
    pub new_prefill_chunk_size: usize,
    pub prev_expert_cache_budget_bytes: u64,
    pub new_expert_cache_budget_bytes: u64,
    pub prev_prefix_cache_max_blocks: usize,
    pub new_prefix_cache_max_blocks: usize,
}

/// Fixed-capacity stack ring buffer (zero unbounded `Vec` growth).
#[derive(Debug, Clone)]
pub struct TransitionRing<const N: usize = DEFAULT_TRANSITION_RING_CAP> {
    slots: [ControlTransitionRecord; N],
    head: usize,
    len: usize,
    total_recorded: u64,
}

impl<const N: usize> Default for TransitionRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> TransitionRing<N> {
    pub fn new() -> Self {
        Self {
            slots: [ControlTransitionRecord::default(); N],
            head: 0,
            len: 0,
            total_recorded: 0,
        }
    }

    pub fn push(&mut self, mut rec: ControlTransitionRecord) {
        if N == 0 {
            return;
        }
        self.total_recorded = self.total_recorded.saturating_add(1);
        rec.seq = self.total_recorded;
        self.slots[self.head] = rec;
        self.head = (self.head + 1) % N;
        if self.len < N {
            self.len += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        N
    }

    pub fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    pub fn dropped_count(&self) -> u64 {
        self.total_recorded.saturating_sub(self.len as u64)
    }

    pub fn latest(&self) -> Option<&ControlTransitionRecord> {
        if self.len == 0 || N == 0 {
            return None;
        }
        let idx = (self.head + N - 1) % N;
        Some(&self.slots[idx])
    }

    pub fn iter_oldest_first(&self) -> impl Iterator<Item = &ControlTransitionRecord> {
        let start = if self.len < N { 0 } else { self.head };
        (0..self.len).map(move |i| &self.slots[(start + i) % N])
    }
}

pub(crate) fn headroom_diff(avail: Option<u64>, floor: Option<u64>) -> Option<i64> {
    match (avail, floor) {
        (Some(a), Some(f)) => {
            let d = (a as i128 - f as i128).clamp((i64::MIN + 1) as i128, i64::MAX as i128);
            Some(d as i64)
        }
        _ => None,
    }
}

fn mib_to_bytes(mib: f64) -> Option<u64> {
    (mib.is_finite() && mib >= 0.0).then(|| (mib * MIB as f64).round() as u64)
}

fn finite_non_neg(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite() && *x >= 0.0)
}

fn finite_ratio(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite()).map(|x| x.clamp(0.0, 1.0))
}
