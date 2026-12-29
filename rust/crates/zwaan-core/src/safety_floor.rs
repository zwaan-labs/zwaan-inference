//! Dynamic memory safety floor definitions, breach accounting, and Markdown/JSON reporting.
//! Zero hardcoded HW thresholds: floors mirror `zwaan_admission.h`; unmeasurable values stay `None`.

use crate::telemetry::{GpuTelemetry, RamMetrics};
use serde::{Deserialize, Serialize};

const MIB: u64 = 1024 * 1024;
const HOST_MIN_RESERVE_BYTES: u64 = 256 * MIB;
const HOST_MAX_RESERVE_BYTES: u64 = 2048 * MIB;

/// Verbatim D-11 §3 invariant: sampled observations do not prove continuous floor compliance.
pub const UNOBSERVED_INTERVAL_CAVEAT: &str =
    "A sampled measurement is not proof that a resource floor was continuously maintained.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryOutcome {
    Succeeded,
    TimedOut,
    Failed,
    NotAttempted,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryOutcomeCounts {
    pub succeeded: u64,
    pub timed_out: u64,
    pub failed: u64,
    pub not_attempted: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnobservedIntervalSummary {
    pub interval_count: u64,
    pub max_gap_ms: u64,
    pub total_gap_ms: u64,
    pub event_driven_boundary_checks: u64,
    pub caveat: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryLatencySummary {
    pub max_detection_latency_ms: u64,
    pub total_eval_overhead_ns: u64,
    pub mean_eval_overhead_ns: Option<u64>,
    pub max_eval_overhead_ns: u64,
}

/// D-11 §3 observed-vs-enforced safety audit separating all 8 explicit distinctions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequenceSafetyAudit {
    pub configured_floors: Vec<SafetyFloorCheck>,
    pub predicted_violations: u64,
    pub observed_violations: u64,
    pub enforced_admission_limits: u64,
    pub watchdog_interventions: u64,
    pub aborted_workloads: u64,
    pub recovery_outcomes: RecoveryOutcomeCounts,
    pub unobserved_intervals: UnobservedIntervalSummary,
    pub detection_latency: BoundaryLatencySummary,
}

impl SequenceSafetyAudit {
    pub fn new(report: &MemorySafetyFloorReport) -> Self {
        Self {
            configured_floors: report.floors.clone(),
            predicted_violations: 0,
            observed_violations: 0,
            enforced_admission_limits: 0,
            watchdog_interventions: 0,
            aborted_workloads: 0,
            recovery_outcomes: RecoveryOutcomeCounts::default(),
            unobserved_intervals: UnobservedIntervalSummary {
                interval_count: 0,
                max_gap_ms: 0,
                total_gap_ms: 0,
                event_driven_boundary_checks: 0,
                caveat: UNOBSERVED_INTERVAL_CAVEAT.into(),
            },
            detection_latency: BoundaryLatencySummary::default(),
        }
    }

    pub fn record_boundary_outcome(
        &mut self,
        predicted_violation: bool,
        observed_violation: bool,
        enforced_limit: bool,
        watchdog_intervention: bool,
        eval_overhead_ns: u64,
    ) {
        self.unobserved_intervals.event_driven_boundary_checks = self
            .unobserved_intervals
            .event_driven_boundary_checks
            .saturating_add(1);
        if predicted_violation {
            self.predicted_violations = self.predicted_violations.saturating_add(1);
        }
        if observed_violation {
            self.observed_violations = self.observed_violations.saturating_add(1);
        }
        if enforced_limit {
            self.enforced_admission_limits = self.enforced_admission_limits.saturating_add(1);
        }
        if watchdog_intervention {
            self.watchdog_interventions = self.watchdog_interventions.saturating_add(1);
        }
        self.detection_latency.total_eval_overhead_ns = self
            .detection_latency
            .total_eval_overhead_ns
            .saturating_add(eval_overhead_ns);
        self.detection_latency.max_eval_overhead_ns = self
            .detection_latency
            .max_eval_overhead_ns
            .max(eval_overhead_ns);
    }

    pub fn record_sample_gap(&mut self, gap_ms: u64) {
        if gap_ms > 0 {
            self.unobserved_intervals.interval_count =
                self.unobserved_intervals.interval_count.saturating_add(1);
            self.unobserved_intervals.max_gap_ms = self.unobserved_intervals.max_gap_ms.max(gap_ms);
            self.unobserved_intervals.total_gap_ms = self
                .unobserved_intervals
                .total_gap_ms
                .saturating_add(gap_ms);
        }
    }

    pub fn record_recovery(&mut self, outcome: RecoveryOutcome) {
        match outcome {
            RecoveryOutcome::Succeeded => self.recovery_outcomes.succeeded += 1,
            RecoveryOutcome::TimedOut => self.recovery_outcomes.timed_out += 1,
            RecoveryOutcome::Failed => self.recovery_outcomes.failed += 1,
            RecoveryOutcome::NotAttempted => self.recovery_outcomes.not_attempted += 1,
        }
    }

    pub fn record_abort(&mut self) {
        self.aborted_workloads = self.aborted_workloads.saturating_add(1);
    }

    pub fn record_detection_latency_ms(&mut self, latency_ms: u64) {
        self.detection_latency.max_detection_latency_ms = self
            .detection_latency
            .max_detection_latency_ms
            .max(latency_ms);
    }

    pub fn finalize(mut self) -> Self {
        let checks = self.unobserved_intervals.event_driven_boundary_checks;
        self.detection_latency.mean_eval_overhead_ns =
            (checks > 0).then(|| self.detection_latency.total_eval_overhead_ns / checks);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FloorStatus {
    Pass,
    Breach,
    NotApplicable,
    Unavailable,
}

impl FloorStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Breach => "BREACH",
            Self::NotApplicable => "NOT_APPLICABLE",
            Self::Unavailable => "UNAVAILABLE",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloorEnforcementMode {
    RuntimeEnforced,
    BenchmarkObservational,
    Mixed,
}

impl FloorEnforcementMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RuntimeEnforced => "runtime_enforced",
            Self::BenchmarkObservational => "benchmark_observational",
            Self::Mixed => "mixed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformTelemetryCapabilities {
    pub os: String,
    pub has_host_ram_available: bool,
    pub has_linux_swap: bool,
    pub has_win_commit_limit: bool,
    pub has_discrete_vram: bool,
    pub is_unified_memory: bool,
    pub has_psi: bool,
    pub has_page_faults: bool,
    pub has_disk_io_bytes: bool,
}

impl PlatformTelemetryCapabilities {
    pub fn detect(os: &str, ram: Option<&RamMetrics>, gpu: &GpuTelemetry) -> Self {
        let is_linux = os.eq_ignore_ascii_case("linux");
        let is_uma =
            gpu.available && !gpu.gpus.is_empty() && gpu.gpus.iter().all(|g| g.is_unified_memory);
        Self {
            os: os.to_ascii_lowercase(),
            has_host_ram_available: ram.is_some_and(|r| r.total_mib > 0.0),
            has_linux_swap: is_linux && ram.is_some_and(|r| r.swap_total_mib > 0.0),
            has_win_commit_limit: os.eq_ignore_ascii_case("windows"),
            has_discrete_vram: gpu.available && !is_uma,
            is_unified_memory: is_uma,
            has_psi: is_linux
                && ram.is_some_and(|r| r.psi_some_avg10.is_some() || r.psi_full_avg10.is_some()),
            has_page_faults: is_linux,
            has_disk_io_bytes: is_linux,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyFloorCheck {
    pub name: String,
    pub unit: String,
    pub status: FloorStatus,
    pub enforcement_mode: FloorEnforcementMode,
    pub configured: Option<u64>,
    pub observed_min: Option<u64>,
    pub headroom: Option<i64>,
    pub breach_count: u64,
    pub breach_duration_ms: u64,
    pub max_breach_magnitude_bytes: Option<u64>,
    pub breach_phases: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemorySafetyFloorConfig {
    pub vram_reserve_bytes: Option<u64>,
    pub readiness_timeout_ms: Option<u64>,
    pub sampling_interval_ms: Option<u64>,
    pub win_commit_floor_bytes: Option<u64>,
    pub repack_strategy: Option<String>,
    pub expert_cache_status: Option<String>,
    pub fallback_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemorySafetyFloorReport {
    pub capabilities: PlatformTelemetryCapabilities,
    pub floors: Vec<SafetyFloorCheck>,
    pub peak_anon_bytes: Option<u64>,
    pub peak_rss_bytes: Option<u64>,
    pub peak_swap_bytes: Option<u64>,
    pub swap_peak_delta_bytes: Option<u64>,
    pub peak_file_backed_bytes: Option<u64>,
    pub major_page_faults: Option<u64>,
    pub disk_read_bytes: Option<u64>,
    pub psi_some_avg10: Option<f64>,
    pub psi_full_avg10: Option<f64>,
    pub repack_strategy: Option<String>,
    pub expert_cache_status: Option<String>,
    pub fallback_reason: Option<String>,
    pub telemetry_sampling_interval_ms: Option<u64>,
    pub sampling_caveat: String,
}

/// Mirror `zwaan_admission.h:101-112`: `clamp(6% effective_total_ram, 256 MiB, 2048 MiB)`.
pub fn compute_host_available_floor_bytes(ram: &RamMetrics) -> Option<u64> {
    let total_b = mib_to_bytes(ram.total_mib).filter(|&b| b > 0)?;
    let eff_total = match ram.cgroup_limit_mib.and_then(mib_to_bytes) {
        Some(cg) if cg > 0 && cg < total_b => cg,
        _ => total_b,
    };
    Some(
        ((eff_total / 100).saturating_mul(6)).clamp(HOST_MIN_RESERVE_BYTES, HOST_MAX_RESERVE_BYTES),
    )
}

fn mib_to_bytes(mib: f64) -> Option<u64> {
    (mib.is_finite() && mib >= 0.0).then(|| (mib * MIB as f64).round() as u64)
}

fn fmt_val(v: Option<u64>, unit: &str) -> String {
    match (v, unit) {
        (Some(n), "bytes") => format!("{:.1} MiB", n as f64 / MIB as f64),
        (Some(n), "ms") => format!("{n} ms"),
        (Some(n), _) => format!("{n}"),
        (None, _) => "UNAVAILABLE".into(),
    }
}

fn fmt_headroom(v: Option<i64>, unit: &str) -> String {
    match (v, unit) {
        (Some(n), "bytes") => format!("{:+.1} MiB", n as f64 / MIB as f64),
        (Some(n), "ms") => format!("{n:+} ms"),
        (Some(n), _) => format!("{n:+}"),
        (None, _) => "UNAVAILABLE".into(),
    }
}

impl MemorySafetyFloorReport {
    pub fn render_safety_floor_markdown(&self) -> String {
        let mut md = String::from(
            "\n#### Memory Safety Floors\n\n| Floor | Configured | Observed Min | Headroom | Breaches | Mode | Status |\n|---|---|---|---|---|---|---|\n",
        );
        for f in &self.floors {
            let br = if f.breach_count == 0 {
                "0".into()
            } else {
                let mag = f
                    .max_breach_magnitude_bytes
                    .map(|b| format!("{:.1} MiB", b as f64 / MIB as f64))
                    .unwrap_or_else(|| "n/a".into());
                let ph = if f.breach_phases.is_empty() {
                    "-".into()
                } else {
                    f.breach_phases.join(",")
                };
                format!(
                    "{} ({} ms, max {mag}, [{ph}])",
                    f.breach_count, f.breach_duration_ms
                )
            };
            md.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | `{}` | **{}** |\n",
                f.name,
                fmt_val(f.configured, &f.unit),
                fmt_val(f.observed_min, &f.unit),
                fmt_headroom(f.headroom, &f.unit),
                br,
                f.enforcement_mode.as_str(),
                f.status.as_str()
            ));
        }
        md.push_str(&format!("\n> {}\n", self.sampling_caveat));
        md
    }
}

#[derive(Default)]
struct FloorAccum {
    configured: Option<u64>,
    observed_min: Option<u64>,
    breach_count: u64,
    breach_duration_ms: u64,
    max_breach_mag: u64,
    phases: Vec<String>,
}

impl FloorAccum {
    fn observe(&mut self, value: u64, phase: &str, sample_dt_ms: u64) {
        self.observed_min = Some(self.observed_min.map_or(value, |m| m.min(value)));
        if let Some(floor) = self.configured.filter(|&f| value < f) {
            self.breach_count += 1;
            self.breach_duration_ms += sample_dt_ms;
            self.max_breach_mag = self.max_breach_mag.max(floor - value);
            if !self.phases.iter().any(|p| p == phase) {
                self.phases.push(phase.into());
            }
        }
    }

    fn finish(
        self,
        name: &str,
        unit: &str,
        mode: FloorEnforcementMode,
        na: Option<&str>,
    ) -> SafetyFloorCheck {
        let mk = |status, configured, observed_min, headroom, max_mag, note| SafetyFloorCheck {
            name: name.into(),
            unit: unit.into(),
            status,
            enforcement_mode: mode,
            configured,
            observed_min,
            headroom,
            breach_count: if na.is_some() { 0 } else { self.breach_count },
            breach_duration_ms: if na.is_some() {
                0
            } else {
                self.breach_duration_ms
            },
            max_breach_magnitude_bytes: max_mag,
            breach_phases: if na.is_some() {
                Vec::new()
            } else {
                self.phases.clone()
            },
            note,
        };
        if let Some(reason) = na {
            return mk(
                FloorStatus::NotApplicable,
                None,
                None,
                None,
                None,
                Some(reason.into()),
            );
        }
        let (Some(cfg), Some(obs)) = (self.configured, self.observed_min) else {
            return mk(
                FloorStatus::Unavailable,
                self.configured,
                self.observed_min,
                None,
                None,
                Some("required telemetry or floor unavailable".into()),
            );
        };
        let headroom = (obs as i128 - cfg as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        let status = if self.breach_count > 0 {
            FloorStatus::Breach
        } else {
            FloorStatus::Pass
        };
        let mag = (unit == "bytes" && self.breach_count > 0).then_some(self.max_breach_mag);
        mk(status, Some(cfg), Some(obs), Some(headroom), mag, None)
    }
}

/// Lightweight phase-tagged floor observer sampled outside the decode hot path.
pub struct SafetyFloorTracker {
    caps: PlatformTelemetryCapabilities,
    cfg: MemorySafetyFloorConfig,
    host: FloorAccum,
    swap: FloorAccum,
    win_commit: FloorAccum,
    vram: FloorAccum,
    readiness_ms: Option<u64>,
    peak_swap_bytes: Option<u64>,
    swap_start_bytes: Option<u64>,
    psi_some_max: Option<f64>,
    psi_full_max: Option<f64>,
}

impl SafetyFloorTracker {
    pub fn new(
        os: &str,
        ram0: Option<&RamMetrics>,
        gpu0: &GpuTelemetry,
        cfg: MemorySafetyFloorConfig,
    ) -> Self {
        let caps = PlatformTelemetryCapabilities::detect(os, ram0, gpu0);
        let swap_cfg = caps
            .has_linux_swap
            .then(|| {
                ram0.and_then(|r| mib_to_bytes(r.swap_total_mib))
                    .filter(|&b| b > 0)
                    .map(|b| b / 8)
            })
            .flatten();
        let swap0 = caps
            .has_linux_swap
            .then(|| {
                ram0.and_then(|r| {
                    mib_to_bytes(r.swap_total_mib - r.swap_free_mib.min(r.swap_total_mib))
                })
            })
            .flatten();
        let mut t = Self {
            host: FloorAccum {
                configured: ram0.and_then(compute_host_available_floor_bytes),
                ..Default::default()
            },
            swap: FloorAccum {
                configured: swap_cfg,
                ..Default::default()
            },
            win_commit: FloorAccum {
                configured: cfg.win_commit_floor_bytes,
                ..Default::default()
            },
            vram: FloorAccum {
                configured: caps
                    .has_discrete_vram
                    .then_some(cfg.vram_reserve_bytes)
                    .flatten(),
                ..Default::default()
            },
            caps,
            cfg,
            readiness_ms: None,
            peak_swap_bytes: swap0,
            swap_start_bytes: swap0,
            psi_some_max: None,
            psi_full_max: None,
        };
        t.record_sample(ram0, gpu0, "readiness", 0);
        t
    }

    pub fn record_readiness_ms(&mut self, elapsed_ms: u64) {
        self.readiness_ms = Some(elapsed_ms);
    }

    pub fn record_win_commit_avail(&mut self, avail_bytes: u64, phase: &str, dt_ms: u64) {
        if self.caps.has_win_commit_limit {
            self.win_commit.observe(avail_bytes, phase, dt_ms);
        }
    }

    pub fn record_sample(
        &mut self,
        ram: Option<&RamMetrics>,
        gpu: &GpuTelemetry,
        phase: &str,
        dt_ms: u64,
    ) {
        if let Some(r) = ram {
            if r.total_mib > 0.0 {
                if let Some(avail_b) = mib_to_bytes(r.effective_available_mib()) {
                    self.host.observe(avail_b, phase, dt_ms);
                }
            }
            if self.caps.has_linux_swap {
                if let Some(free_b) = mib_to_bytes(r.swap_free_mib) {
                    self.swap.observe(free_b, phase, dt_ms);
                }
                if let (Some(tot_b), Some(free_b)) = (
                    mib_to_bytes(r.swap_total_mib),
                    mib_to_bytes(r.swap_free_mib),
                ) {
                    let used = tot_b.saturating_sub(free_b);
                    self.peak_swap_bytes = Some(self.peak_swap_bytes.map_or(used, |p| p.max(used)));
                }
            }
            if let Some(ps) = r.psi_some_avg10 {
                self.psi_some_max = Some(self.psi_some_max.map_or(ps, |p| p.max(ps)));
            }
            if let Some(pf) = r.psi_full_avg10 {
                self.psi_full_max = Some(self.psi_full_max.map_or(pf, |p| p.max(pf)));
            }
        }
        if self.caps.has_discrete_vram {
            if let Some(free_mib) = gpu
                .select_gpu(None, None)
                .map(|g| g.free_mib)
                .or_else(|| gpu.gpus.is_empty().then_some(gpu.free_mib))
            {
                if let Some(free_b) = mib_to_bytes(free_mib) {
                    self.vram.observe(free_b, phase, dt_ms);
                }
            }
        }
    }

    pub fn finalize(self) -> MemorySafetyFloorReport {
        let swap_na = if self.caps.os == "windows" {
            Some("Windows commit limit (ullTotalPageFile) tracked separately from Linux swap")
        } else if !self.caps.has_linux_swap {
            Some("no active OS swap configured or swap telemetry unavailable")
        } else {
            None
        };
        let vram_na = if self.caps.is_unified_memory {
            Some("unified memory shares host RAM pool (RAM+VRAM never summed)")
        } else if !self.caps.has_discrete_vram {
            Some("CPU-only run; no discrete VRAM pool")
        } else {
            None
        };
        let mut floors = vec![
            self.host.finish(
                "host_available_floor_bytes",
                "bytes",
                FloorEnforcementMode::RuntimeEnforced,
                None,
            ),
            self.swap.finish(
                "swap_free_floor_bytes",
                "bytes",
                FloorEnforcementMode::RuntimeEnforced,
                swap_na,
            ),
            self.vram.finish(
                "vram_free_floor_bytes",
                "bytes",
                FloorEnforcementMode::RuntimeEnforced,
                vram_na,
            ),
        ];
        if self.caps.has_win_commit_limit {
            floors.push(self.win_commit.finish(
                "win_commit_avail_floor_bytes",
                "bytes",
                FloorEnforcementMode::RuntimeEnforced,
                None,
            ));
        }
        let rd_check = match (self.cfg.readiness_timeout_ms, self.readiness_ms) {
            (Some(lim), Some(obs)) => SafetyFloorCheck {
                name: "readiness_timeout_ms".into(),
                unit: "ms".into(),
                status: if obs <= lim {
                    FloorStatus::Pass
                } else {
                    FloorStatus::Breach
                },
                enforcement_mode: FloorEnforcementMode::BenchmarkObservational,
                configured: Some(lim),
                observed_min: Some(obs),
                headroom: Some(lim as i64 - obs as i64),
                breach_count: u64::from(obs > lim),
                breach_duration_ms: obs.saturating_sub(lim),
                max_breach_magnitude_bytes: None,
                breach_phases: if obs > lim {
                    vec!["readiness".into()]
                } else {
                    Vec::new()
                },
                note: Some("observational benchmark limit (not an engine runtime abort)".into()),
            },
            _ => SafetyFloorCheck {
                name: "readiness_timeout_ms".into(),
                unit: "ms".into(),
                status: FloorStatus::Unavailable,
                enforcement_mode: FloorEnforcementMode::BenchmarkObservational,
                configured: self.cfg.readiness_timeout_ms,
                observed_min: self.readiness_ms,
                headroom: None,
                breach_count: 0,
                breach_duration_ms: 0,
                max_breach_magnitude_bytes: None,
                breach_phases: Vec::new(),
                note: Some("readiness timeout or measurement not recorded".into()),
            },
        };
        floors.push(rd_check);
        let caveat = match self.cfg.sampling_interval_ms {
            Some(ms) => format!("Discrete polling at ~{ms} ms intervals (outside decode hot path); transient sub-interval dips may go unobserved."),
            None => "Coarse boundary sampling (start/per-repeat, outside decode hot path); transient intra-step dips are unobserved.".into(),
        };
        let swap_peak_delta_bytes = self
            .peak_swap_bytes
            .zip(self.swap_start_bytes)
            .map(|(pk, s0)| pk.saturating_sub(s0));
        MemorySafetyFloorReport {
            capabilities: self.caps,
            floors,
            peak_anon_bytes: None,
            peak_rss_bytes: None,
            peak_swap_bytes: self.peak_swap_bytes,
            swap_peak_delta_bytes,
            peak_file_backed_bytes: None,
            major_page_faults: None,
            disk_read_bytes: None,
            psi_some_avg10: self.psi_some_max,
            psi_full_avg10: self.psi_full_max,
            repack_strategy: self.cfg.repack_strategy,
            expert_cache_status: self.cfg.expert_cache_status,
            fallback_reason: self.cfg.fallback_reason,
            telemetry_sampling_interval_ms: self.cfg.sampling_interval_ms,
            sampling_caveat: caveat,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw_discovery::gpu::GpuBackendKind;

    fn ram_fx(total: f64, avail: f64, sw_tot: f64, sw_free: f64) -> RamMetrics {
        RamMetrics {
            total_mib: total,
            available_mib: avail,
            swap_total_mib: sw_tot,
            swap_free_mib: sw_free,
            ..Default::default()
        }
    }

    #[test]
    fn linux_discrete_pass_and_breach_accounting() {
        let r0 = ram_fx(32768.0, 16384.0, 4096.0, 2048.0);
        let g0 = GpuTelemetry::simulated(1024.0, GpuBackendKind::Cuda, false);
        let cfg = MemorySafetyFloorConfig {
            vram_reserve_bytes: Some(256 * MIB),
            readiness_timeout_ms: Some(60_000),
            sampling_interval_ms: Some(100),
            ..Default::default()
        };
        let mut tr = SafetyFloorTracker::new("linux", Some(&r0), &g0, cfg);
        let r1 = ram_fx(32768.0, 1024.0, 4096.0, 256.0);
        let g1 = GpuTelemetry::simulated(156.0, GpuBackendKind::Cuda, false);
        tr.record_sample(Some(&r1), &g1, "decode", 100);
        tr.record_readiness_ms(12_000);
        let rep = tr.finalize();
        let host = rep
            .floors
            .iter()
            .find(|f| f.name == "host_available_floor_bytes")
            .unwrap();
        let exp_host_floor = ((32768 * MIB) / 100) * 6;
        assert_eq!(host.configured, Some(exp_host_floor));
        assert_eq!(
            (host.status, host.breach_count, host.breach_duration_ms),
            (FloorStatus::Breach, 1, 100)
        );
        assert_eq!(
            host.max_breach_magnitude_bytes,
            Some(exp_host_floor - 1024 * MIB)
        );
        assert_eq!(host.breach_phases, vec!["decode".to_string()]);
        assert_eq!(host.enforcement_mode, FloorEnforcementMode::RuntimeEnforced);
        let vram = rep
            .floors
            .iter()
            .find(|f| f.name == "vram_free_floor_bytes")
            .unwrap();
        assert_eq!(
            (vram.status, vram.max_breach_magnitude_bytes),
            (FloorStatus::Breach, Some(100 * MIB))
        );
        let rd = rep
            .floors
            .iter()
            .find(|f| f.name == "readiness_timeout_ms")
            .unwrap();
        assert_eq!(
            (rd.status, rd.enforcement_mode),
            (
                FloorStatus::Pass,
                FloorEnforcementMode::BenchmarkObservational
            )
        );
        assert!(rep.render_safety_floor_markdown().contains("BREACH"));
    }

    #[test]
    fn hybrid_igpu_plus_dgpu_stays_discrete_vram() {
        let r = ram_fx(32768.0, 16384.0, 4096.0, 2048.0);
        let mut g = GpuTelemetry::simulated(4096.0, GpuBackendKind::Cuda, false);
        let mut igpu = g.gpus[0].clone();
        igpu.index = 0;
        igpu.is_unified_memory = true;
        igpu.backend = GpuBackendKind::Vulkan;
        g.gpus.insert(0, igpu); // iGPU first to ensure Optimus ordering does not mask dGPU
        let cfg = MemorySafetyFloorConfig {
            vram_reserve_bytes: Some(256 * MIB),
            ..Default::default()
        };
        let rep = SafetyFloorTracker::new("linux", Some(&r), &g, cfg).finalize();
        assert!(rep.capabilities.has_discrete_vram && !rep.capabilities.is_unified_memory);
        assert_eq!(
            rep.floors
                .iter()
                .find(|f| f.name == "vram_free_floor_bytes")
                .unwrap()
                .status,
            FloorStatus::Pass
        );
    }

    #[test]
    fn linux_no_swap_and_apple_uma_mark_not_applicable() {
        let r = ram_fx(16384.0, 8192.0, 0.0, 0.0);
        let g_uma = GpuTelemetry::simulated(12288.0, GpuBackendKind::Metal, true);
        let rep = SafetyFloorTracker::new(
            "macos",
            Some(&r),
            &g_uma,
            MemorySafetyFloorConfig::default(),
        )
        .finalize();
        assert_eq!(
            rep.floors
                .iter()
                .find(|f| f.name == "swap_free_floor_bytes")
                .unwrap()
                .status,
            FloorStatus::NotApplicable
        );
        assert_eq!(
            rep.floors
                .iter()
                .find(|f| f.name == "vram_free_floor_bytes")
                .unwrap()
                .status,
            FloorStatus::NotApplicable
        );
        assert_eq!(
            rep.floors
                .iter()
                .find(|f| f.name == "host_available_floor_bytes")
                .unwrap()
                .configured,
            Some(((16384 * MIB) / 100) * 6)
        );
        assert_eq!(rep.peak_swap_bytes, None);
    }

    #[test]
    fn windows_separates_commit_from_linux_swap_and_keeps_unknown_none() {
        let r = ram_fx(16384.0, 8192.0, 8192.0, 4096.0);
        let cfg = MemorySafetyFloorConfig {
            win_commit_floor_bytes: Some(1024 * MIB),
            ..Default::default()
        };
        let mut tr = SafetyFloorTracker::new("windows", Some(&r), &GpuTelemetry::cpu_only(), cfg);
        tr.record_win_commit_avail(2048 * MIB, "prefill", 50);
        let rep = tr.finalize();
        assert_eq!(
            rep.floors
                .iter()
                .find(|f| f.name == "swap_free_floor_bytes")
                .unwrap()
                .status,
            FloorStatus::NotApplicable
        );
        assert_eq!(
            rep.floors
                .iter()
                .find(|f| f.name == "win_commit_avail_floor_bytes")
                .unwrap()
                .status,
            FloorStatus::Pass
        );
        assert_eq!((rep.major_page_faults, rep.disk_read_bytes), (None, None));
        assert_eq!(
            rep.floors
                .iter()
                .find(|f| f.name == "readiness_timeout_ms")
                .unwrap()
                .status,
            FloorStatus::Unavailable
        );
    }

    #[test]
    fn cgroup_saturated_zero_breaches_host_floor_while_missing_ram_stays_unavailable() {
        let mut r_sat = ram_fx(32768.0, 16384.0, 0.0, 0.0);
        r_sat.cgroup_limit_mib = Some(4096.0);
        r_sat.cgroup_available_mib = Some(0.0);
        let rep_sat = SafetyFloorTracker::new(
            "linux",
            Some(&r_sat),
            &GpuTelemetry::cpu_only(),
            MemorySafetyFloorConfig::default(),
        )
        .finalize();
        let host_sat = rep_sat
            .floors
            .iter()
            .find(|f| f.name == "host_available_floor_bytes")
            .unwrap();
        assert_eq!(host_sat.status, FloorStatus::Breach);
        assert_eq!(host_sat.observed_min, Some(0));
        assert_eq!(host_sat.configured, Some(256 * MIB));

        let rep_unk = SafetyFloorTracker::new(
            "linux",
            None,
            &GpuTelemetry::cpu_only(),
            MemorySafetyFloorConfig::default(),
        )
        .finalize();
        let host_unk = rep_unk
            .floors
            .iter()
            .find(|f| f.name == "host_available_floor_bytes")
            .unwrap();
        assert_eq!(host_unk.status, FloorStatus::Unavailable);
        assert_eq!(host_unk.observed_min, None);
    }
}
