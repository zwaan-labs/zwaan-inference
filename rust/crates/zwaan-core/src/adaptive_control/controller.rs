//! Bounded 3-band hysteresis state machine (`Normal -> Elevated -> Critical`) for Z7.5 closed-loop
//! resource adaptation.
//!
//! Design invariants:
//! - Shed fast, grow slow: escalations apply immediately; recoveries require both elapsed dwell
//!   duration and consecutive healthy samples meeting stricter exit thresholds, stepping down one
//!   band at a time (`Critical -> Elevated -> Normal`).
//! - Explicit user settings always win and are never silently mutated; hard floor conflicts fail
//!   closed (`hard_floor_breach = true`, `admit_new_requests = false`).
//! - Cache budget updates are quantized and cooldown-guarded to prevent alloc/dealloc thrash
//!   (bypassing cooldown only on immediate shrink into `Critical`).

use serde::{Deserialize, Serialize};

use crate::scheduler::{
    compute_dynamic_prefill_chunk, PressureBand, SafetyFloorHeadroom, SafetyFloorHeadroomSnapshot,
};

use super::sequence::{
    BoundaryEventKind, SequenceBoundaryDecision, SequenceResourceContext, SequenceTracker,
};
use super::{
    headroom_diff, AdaptiveControlAction, CacheBudgetAction, ControlTransitionRecord,
    ExplicitControlBounds, HardFloorBreachReason, PrefillDecodeBalance, RuntimeControlObservation,
    TransitionRing, TriggerSignal, DEFAULT_TRANSITION_RING_CAP,
};

const MIB: u64 = 1024 * 1024;

// Canonical shared pressure thresholds synchronized 1:1 with `engine/include_internal/zwaan_admission.h` (Z10B-05).
pub const PSI_SOME_ELEV_ENTER: f64 = 15.0;
pub const PSI_SOME_ELEV_EXIT: f64 = 10.0;
pub const PSI_FULL_ELEV_ENTER: f64 = 5.0;
pub const PSI_FULL_ELEV_EXIT: f64 = 3.0;
pub const PSI_SOME_CRIT_ENTER: f64 = 35.0;
pub const PSI_SOME_CRIT_EXIT: f64 = 15.0;
pub const PSI_FULL_CRIT_ENTER: f64 = 15.0;
pub const PSI_FULL_CRIT_EXIT: f64 = 5.0;
pub const RESERVE_ELEV_ENTER_RATIO: f64 = 0.25;
pub const RESERVE_ELEV_EXIT_RATIO: f64 = 0.50;
pub const RESERVE_CRIT_EXIT_RATIO: f64 = 0.25;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControllerConfig {
    /// Configured baseline upper bounds (never exceeded by adaptive control).
    pub base_max_active_seqs: usize,
    pub base_prefill_chunk_size: usize,
    pub base_max_batch_tokens: usize,
    pub base_n_ubatch: usize,
    pub base_enable_mixed_batch: bool,
    pub base_expert_cache_budget_bytes: u64,
    pub base_prefix_cache_max_blocks: usize,
    pub target_itl_ms: Option<f64>,
    pub pcie_transfer_cost_weight: f64,
    /// Distinct enter/exit reserve margins (fraction of floor; `>= 0.20` gap prevents flapping).
    pub reserve_elevated_enter_margin_ratio: f64,
    pub reserve_elevated_exit_margin_ratio: f64,
    pub reserve_critical_exit_margin_ratio: f64,
    /// Linux PSI thresholds (`some_avg10`, `full_avg10`).
    pub psi_some_elevated_enter: f64,
    pub psi_some_elevated_exit: f64,
    pub psi_full_elevated_enter: f64,
    pub psi_full_elevated_exit: f64,
    pub psi_some_critical_enter: f64,
    pub psi_some_critical_exit: f64,
    pub psi_full_critical_enter: f64,
    pub psi_full_critical_exit: f64,
    /// Linux swap delta trigger as fraction of total swap (`0.0625` = 1/16).
    pub swap_delta_elevated_enter_ratio: f64,
    pub swap_delta_elevated_exit_ratio: f64,
    /// Linux major page fault interval delta thresholds.
    pub majflt_elevated_enter_delta: u64,
    pub majflt_elevated_exit_delta: u64,
    /// KV occupancy and fragmentation hysteresis thresholds.
    pub kv_occupancy_elevated_enter: f64,
    pub kv_occupancy_elevated_exit: f64,
    pub kv_occupancy_critical_enter: f64,
    pub kv_occupancy_critical_exit: f64,
    pub kv_frag_elevated_enter: f64,
    pub kv_frag_elevated_exit: f64,
    /// Decode ITL p95 ratio vs `target_itl_ms` entering/exiting `Elevated`.
    pub itl_elevated_enter_ratio: f64,
    pub itl_elevated_exit_ratio: f64,
    /// Minimum dwell hold duration before stepping down one band.
    pub critical_to_elevated_dwell_ms: u64,
    pub elevated_to_normal_dwell_ms: u64,
    /// Minimum consecutive healthy samples meeting exit thresholds before stepping down.
    pub min_healthy_samples_to_recover: u32,
    /// Quantization step sizes and cooldown guard for cache budget updates.
    pub expert_cache_quantum_bytes: u64,
    pub prefix_block_quantum: usize,
    pub cache_cooldown_ms: u64,
    /// Explicit user overrides preserved verbatim and checked fail-closed against hard floors.
    pub explicit_bounds: ExplicitControlBounds,
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            base_max_active_seqs: 4,
            base_prefill_chunk_size: 128,
            base_max_batch_tokens: 512,
            base_n_ubatch: 512,
            base_enable_mixed_batch: true,
            base_expert_cache_budget_bytes: 0,
            base_prefix_cache_max_blocks: 64,
            target_itl_ms: None,
            pcie_transfer_cost_weight: 0.0,
            reserve_elevated_enter_margin_ratio: RESERVE_ELEV_ENTER_RATIO,
            reserve_elevated_exit_margin_ratio: RESERVE_ELEV_EXIT_RATIO,
            reserve_critical_exit_margin_ratio: RESERVE_CRIT_EXIT_RATIO,
            psi_some_elevated_enter: PSI_SOME_ELEV_ENTER,
            psi_some_elevated_exit: PSI_SOME_ELEV_EXIT,
            psi_full_elevated_enter: PSI_FULL_ELEV_ENTER,
            psi_full_elevated_exit: PSI_FULL_ELEV_EXIT,
            psi_some_critical_enter: PSI_SOME_CRIT_ENTER,
            psi_some_critical_exit: PSI_SOME_CRIT_EXIT,
            psi_full_critical_enter: PSI_FULL_CRIT_ENTER,
            psi_full_critical_exit: PSI_FULL_CRIT_EXIT,
            swap_delta_elevated_enter_ratio: 0.0625,
            swap_delta_elevated_exit_ratio: 0.02,
            majflt_elevated_enter_delta: 64,
            majflt_elevated_exit_delta: 16,
            kv_occupancy_elevated_enter: 0.85,
            kv_occupancy_elevated_exit: 0.70,
            kv_occupancy_critical_enter: 0.95,
            kv_occupancy_critical_exit: 0.85,
            kv_frag_elevated_enter: 0.35,
            kv_frag_elevated_exit: 0.20,
            itl_elevated_enter_ratio: 0.90,
            itl_elevated_exit_ratio: 0.75,
            critical_to_elevated_dwell_ms: 5_000,
            elevated_to_normal_dwell_ms: 3_000,
            min_healthy_samples_to_recover: 5,
            expert_cache_quantum_bytes: 64 * MIB,
            prefix_block_quantum: 16,
            cache_cooldown_ms: 2_000,
            explicit_bounds: ExplicitControlBounds::default(),
        }
    }
}

impl ControllerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.base_max_active_seqs == 0 || self.base_max_active_seqs > 64 {
            return Err("base_max_active_seqs must be in 1..=64".into());
        }
        if self.base_n_ubatch == 0 || self.base_n_ubatch > 8192 {
            return Err("base_n_ubatch must be in 1..=8192".into());
        }
        if self.base_max_batch_tokens == 0 || self.base_max_batch_tokens > self.base_n_ubatch {
            return Err("base_max_batch_tokens must be in 1..=base_n_ubatch".into());
        }
        if self.base_prefill_chunk_size == 0
            || self.base_prefill_chunk_size > self.base_max_batch_tokens
        {
            return Err("base_prefill_chunk_size must be in 1..=base_max_batch_tokens".into());
        }
        if !self.reserve_elevated_enter_margin_ratio.is_finite()
            || !self.reserve_elevated_exit_margin_ratio.is_finite()
            || !self.reserve_critical_exit_margin_ratio.is_finite()
            || self.reserve_elevated_enter_margin_ratio < 0.0
            || self.reserve_critical_exit_margin_ratio < 0.0
            || self.reserve_elevated_exit_margin_ratio < self.reserve_elevated_enter_margin_ratio
        {
            return Err("reserve margin ratios must be finite, >= 0, and exit >= enter".into());
        }
        if self.psi_some_elevated_exit > self.psi_some_elevated_enter
            || self.psi_full_elevated_exit > self.psi_full_elevated_enter
            || self.psi_some_critical_exit > self.psi_some_critical_enter
            || self.psi_full_critical_exit > self.psi_full_critical_enter
            || self.psi_some_critical_enter < self.psi_some_elevated_enter
            || self.psi_full_critical_enter < self.psi_full_elevated_enter
        {
            return Err(
                "PSI thresholds must satisfy exit <= enter and critical_enter >= elevated_enter"
                    .into(),
            );
        }
        if !self.kv_occupancy_elevated_enter.is_finite()
            || !self.kv_occupancy_elevated_exit.is_finite()
            || !self.kv_occupancy_critical_enter.is_finite()
            || !self.kv_occupancy_critical_exit.is_finite()
            || !(0.0..=1.0).contains(&self.kv_occupancy_elevated_enter)
            || !(0.0..=1.0).contains(&self.kv_occupancy_elevated_exit)
            || !(0.0..=1.0).contains(&self.kv_occupancy_critical_enter)
            || !(0.0..=1.0).contains(&self.kv_occupancy_critical_exit)
            || self.kv_occupancy_elevated_exit > self.kv_occupancy_elevated_enter
            || self.kv_occupancy_critical_exit > self.kv_occupancy_critical_enter
            || self.kv_occupancy_critical_enter < self.kv_occupancy_elevated_enter
        {
            return Err(
                "KV occupancy thresholds must be in 0.0..=1.0 with exit <= enter and critical >= elevated"
                    .into(),
            );
        }
        if !self.kv_frag_elevated_enter.is_finite()
            || !self.kv_frag_elevated_exit.is_finite()
            || !(0.0..=1.0).contains(&self.kv_frag_elevated_enter)
            || !(0.0..=1.0).contains(&self.kv_frag_elevated_exit)
            || self.kv_frag_elevated_exit > self.kv_frag_elevated_enter
        {
            return Err(
                "KV fragmentation thresholds must be in 0.0..=1.0 with exit <= enter".into(),
            );
        }
        if !self.swap_delta_elevated_enter_ratio.is_finite()
            || !self.swap_delta_elevated_exit_ratio.is_finite()
            || self.swap_delta_elevated_exit_ratio > self.swap_delta_elevated_enter_ratio
            || self.majflt_elevated_exit_delta > self.majflt_elevated_enter_delta
            || !self.itl_elevated_enter_ratio.is_finite()
            || !self.itl_elevated_exit_ratio.is_finite()
            || self.itl_elevated_exit_ratio > self.itl_elevated_enter_ratio
        {
            return Err("swap/majflt/ITL exit thresholds must be finite and <= enter".into());
        }
        if self.min_healthy_samples_to_recover == 0 {
            return Err("min_healthy_samples_to_recover must be >= 1".into());
        }
        Ok(())
    }
}

struct EvalResult {
    demand: PressureBand,
    trigger: TriggerSignal,
    hard_floor_reason: HardFloorBreachReason,
    eff_host_headroom: Option<i64>,
    eff_vram_headroom: Option<i64>,
}

/// Closed-loop off-hot-path resource adaptation controller.
pub struct ClosedLoopController<const RING_CAP: usize = DEFAULT_TRANSITION_RING_CAP> {
    cfg: ControllerConfig,
    band: PressureBand,
    band_entered_at_ms: u64,
    initialized: bool,
    consecutive_healthy_samples: u32,
    expert_cache_budget_bytes: u64,
    prefix_cache_max_blocks: usize,
    last_cache_update_ms: Option<u64>,
    last_action: Option<AdaptiveControlAction>,
    transitions: TransitionRing<RING_CAP>,
    sequence: SequenceTracker,
}

impl ClosedLoopController<DEFAULT_TRANSITION_RING_CAP> {
    pub fn new(cfg: ControllerConfig) -> Result<Self, String> {
        Self::with_ring_capacity(cfg)
    }
}

impl<const RING_CAP: usize> ClosedLoopController<RING_CAP> {
    pub fn with_ring_capacity(cfg: ControllerConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            expert_cache_budget_bytes: cfg.base_expert_cache_budget_bytes,
            prefix_cache_max_blocks: cfg.base_prefix_cache_max_blocks,
            cfg,
            band: PressureBand::Normal,
            band_entered_at_ms: 0,
            initialized: false,
            consecutive_healthy_samples: 0,
            last_cache_update_ms: None,
            last_action: None,
            transitions: TransitionRing::new(),
            sequence: SequenceTracker::default(),
        })
    }

    pub fn sequence_tracker(&self) -> &SequenceTracker {
        &self.sequence
    }

    pub fn sequence_tracker_mut(&mut self) -> &mut SequenceTracker {
        &mut self.sequence
    }

    /// Event-driven D-11 boundary check reusing this controller's pressure evaluator (zero competing loops).
    pub fn evaluate_boundary(
        &mut self,
        event: BoundaryEventKind,
        obs: &RuntimeControlObservation,
        ctx: &SequenceResourceContext,
    ) -> SequenceBoundaryDecision {
        let eval = self.evaluate_pressure(obs);
        let hard_breach = eval.hard_floor_reason != HardFloorBreachReason::None;
        let bound_conflict = eval.hard_floor_reason == HardFloorBreachReason::ExplicitBoundConflict;
        let eff_band = if hard_breach {
            PressureBand::Critical
        } else if (eval.demand as u8) > (self.band as u8) {
            eval.demand
        } else {
            self.band
        };
        self.sequence
            .evaluate_boundary(event, obs, ctx, eff_band, hard_breach, bound_conflict)
    }

    pub fn config(&self) -> &ControllerConfig {
        &self.cfg
    }

    pub fn current_band(&self) -> PressureBand {
        self.band
    }

    pub fn transitions(&self) -> &TransitionRing<RING_CAP> {
        &self.transitions
    }

    pub fn last_action(&self) -> Option<&AdaptiveControlAction> {
        self.last_action.as_ref()
    }

    /// Wait-free publication helper feeding `zwaan_core::scheduler::SafetyFloorHeadroom`
    /// (even/odd seqlock) off the decode hot path.
    pub fn publish_headroom(&self, target: &SafetyFloorHeadroom, action: &AdaptiveControlAction) {
        target.update(action.headroom_snapshot);
    }

    /// Evaluate one off-hot-path observation and emit a bounded monotone control action.
    pub fn observe(&mut self, obs: &RuntimeControlObservation) -> AdaptiveControlAction {
        if !self.initialized {
            self.initialized = true;
            self.band_entered_at_ms = obs.timestamp_ms;
        }

        let eval = self.evaluate_pressure(obs);
        let from_band = self.band;
        let hard_breach = eval.hard_floor_reason != HardFloorBreachReason::None;

        // Shed fast on escalation; recover strictly one band at a time after dwell + healthy streak.
        let dwell_remaining_ms = if hard_breach || eval.demand as u8 > self.band as u8 {
            let next_band = if hard_breach {
                PressureBand::Critical
            } else {
                eval.demand
            };
            if next_band != self.band {
                self.band = next_band;
                self.band_entered_at_ms = obs.timestamp_ms;
            }
            self.consecutive_healthy_samples = 0;
            self.band_dwell_ms(self.band)
        } else if (eval.demand as u8) < (self.band as u8) {
            self.consecutive_healthy_samples = self.consecutive_healthy_samples.saturating_add(1);
            let required_dwell = self.band_dwell_ms(self.band);
            let elapsed = obs.timestamp_ms.saturating_sub(self.band_entered_at_ms);
            let rem = required_dwell.saturating_sub(elapsed);
            if rem == 0
                && self.consecutive_healthy_samples >= self.cfg.min_healthy_samples_to_recover
            {
                self.band = step_down_one_band(self.band);
                self.band_entered_at_ms = obs.timestamp_ms;
                self.consecutive_healthy_samples = 0;
                self.band_dwell_ms(self.band)
            } else {
                rem
            }
        } else {
            // Holding steady in Elevated/Critical below exit threshold resets recovery streak.
            if self.band != PressureBand::Normal {
                self.consecutive_healthy_samples = 0;
                self.band_dwell_ms(self.band)
            } else {
                0
            }
        };

        let admit_new_requests = self.band != PressureBand::Critical && !hard_breach;
        let base_seqs = self
            .cfg
            .explicit_bounds
            .max_active_seqs
            .map_or(self.cfg.base_max_active_seqs, |v| {
                v.min(self.cfg.base_max_active_seqs).max(1)
            });
        let admission_concurrency_cap = if !admit_new_requests {
            0
        } else if self.band == PressureBand::Elevated {
            (base_seqs / 2).max(1)
        } else {
            base_seqs
        };

        let base_ubatch = self
            .cfg
            .explicit_bounds
            .n_ubatch
            .map_or(self.cfg.base_n_ubatch, |v| {
                v.min(self.cfg.base_n_ubatch).max(1)
            });
        let base_batch = self
            .cfg
            .explicit_bounds
            .max_batch_tokens
            .map_or(self.cfg.base_max_batch_tokens, |v| {
                v.min(self.cfg.base_max_batch_tokens)
            })
            .min(base_ubatch)
            .max(1);
        let base_chunk = self
            .cfg
            .explicit_bounds
            .prefill_chunk_size
            .map_or(self.cfg.base_prefill_chunk_size, |v| {
                v.min(self.cfg.base_prefill_chunk_size)
            })
            .min(base_batch)
            .max(1);

        let (prefill_chunk_size, _) = compute_dynamic_prefill_chunk(
            base_chunk,
            base_batch,
            obs.active_reqs.unwrap_or(0),
            obs.itl_ms.p95,
            self.cfg.target_itl_ms,
            self.band,
            self.cfg.pcie_transfer_cost_weight,
        );

        let recommended_max_batch_tokens = match self.band {
            PressureBand::Normal => base_batch,
            PressureBand::Elevated => (base_batch * 3 / 4).max(prefill_chunk_size).min(base_batch),
            PressureBand::Critical => (base_batch / 2).max(prefill_chunk_size).min(base_batch),
        };
        let itl_near_target = obs
            .itl_ms
            .p95
            .zip(self.cfg.target_itl_ms)
            .is_some_and(|(itl, t)| {
                t.is_finite() && t > 0.0 && itl >= t * self.cfg.itl_elevated_enter_ratio
            });
        let batch_ubatch_guidance = PrefillDecodeBalance {
            recommended_max_batch_tokens,
            recommended_n_ubatch: base_ubatch,
            decode_priority: self.band != PressureBand::Normal || itl_near_target,
            allow_mixed_batch: self.cfg.base_enable_mixed_batch
                && self.band != PressureBand::Critical,
        };

        let urgent_shrink =
            self.band == PressureBand::Critical && from_band != PressureBand::Critical;
        let cache_budget = self.update_cache_budget(obs, urgent_shrink);

        let headroom_snapshot = SafetyFloorHeadroomSnapshot {
            pressure_band: self.band,
            host_headroom_bytes: eval.eff_host_headroom,
            // UMA invariant: never publish discrete VRAM headroom when unified memory is active.
            vram_headroom_bytes: if obs.is_unified_memory || !obs.has_discrete_vram {
                None
            } else {
                eval.eff_vram_headroom
            },
            swap_headroom_bytes: obs.pressure.linux_swap_headroom_bytes,
            is_unified_memory: obs.is_unified_memory,
            has_discrete_vram: obs.has_discrete_vram && !obs.is_unified_memory,
            update_seq: 0,
        };

        let action = AdaptiveControlAction {
            pressure_band: self.band,
            admit_new_requests,
            hard_floor_breach: hard_breach,
            hard_floor_reason: eval.hard_floor_reason,
            admission_concurrency_cap,
            prefill_chunk_size,
            batch_ubatch_guidance,
            cache_budget,
            preserved_explicit_bounds: self.cfg.explicit_bounds,
            trigger_signal: eval.trigger,
            dwell_remaining_ms,
            consecutive_healthy_samples: self.consecutive_healthy_samples,
            headroom_snapshot,
        };

        let should_log = match self.last_action {
            None => {
                self.band != PressureBand::Normal
                    || hard_breach
                    || cache_budget.cache_update_applied
            }
            Some(prev) => {
                prev.pressure_band != action.pressure_band
                    || prev.hard_floor_reason != action.hard_floor_reason
                    || prev.admit_new_requests != action.admit_new_requests
                    || cache_budget.cache_update_applied
            }
        };
        if should_log {
            let prev = self.last_action.unwrap_or_else(|| AdaptiveControlAction {
                admit_new_requests: true,
                admission_concurrency_cap: base_seqs,
                prefill_chunk_size: base_chunk,
                cache_budget: CacheBudgetAction {
                    expert_cache_budget_bytes: self.cfg.base_expert_cache_budget_bytes,
                    prefix_cache_max_blocks: self.cfg.base_prefix_cache_max_blocks,
                    ..Default::default()
                },
                ..Default::default()
            });
            self.transitions.push(ControlTransitionRecord {
                seq: 0,
                timestamp_ms: obs.timestamp_ms,
                from_band,
                to_band: action.pressure_band,
                trigger: eval.trigger,
                hard_floor_reason: eval.hard_floor_reason,
                dwell_remaining_ms,
                prev_admit_new_requests: prev.admit_new_requests,
                new_admit_new_requests: action.admit_new_requests,
                prev_concurrency_cap: prev.admission_concurrency_cap,
                new_concurrency_cap: action.admission_concurrency_cap,
                prev_prefill_chunk_size: prev.prefill_chunk_size,
                new_prefill_chunk_size: action.prefill_chunk_size,
                prev_expert_cache_budget_bytes: prev.cache_budget.expert_cache_budget_bytes,
                new_expert_cache_budget_bytes: action.cache_budget.expert_cache_budget_bytes,
                prev_prefix_cache_max_blocks: prev.cache_budget.prefix_cache_max_blocks,
                new_prefix_cache_max_blocks: action.cache_budget.prefix_cache_max_blocks,
            });
        }

        self.sequence.update_from_observation(obs, self.band);
        self.last_action = Some(action);
        action
    }

    fn band_dwell_ms(&self, band: PressureBand) -> u64 {
        match band {
            PressureBand::Normal => 0,
            PressureBand::Elevated => self.cfg.elevated_to_normal_dwell_ms,
            PressureBand::Critical => self.cfg.critical_to_elevated_dwell_ms,
        }
    }

    fn evaluate_pressure(&self, obs: &RuntimeControlObservation) -> EvalResult {
        let mut demand = PressureBand::Normal;
        let mut trigger = TriggerSignal::Healthy;
        let mut hard_floor_reason = HardFloorBreachReason::None;

        let mut raise = |next: PressureBand, sig: TriggerSignal| {
            if next as u8 > demand as u8 {
                demand = next;
                trigger = sig;
            }
        };

        // 1. Validate explicit bounds against hard safety invariants (fail-closed, zero silent rewrite).
        let ex = self.cfg.explicit_bounds;
        if let (Some(ch), Some(bt)) = (ex.prefill_chunk_size, ex.max_batch_tokens) {
            if ch > bt {
                hard_floor_reason = HardFloorBreachReason::ExplicitBoundConflict;
                raise(PressureBand::Critical, TriggerSignal::ExplicitFloorConflict);
            }
        }
        if hard_floor_reason == HardFloorBreachReason::None {
            if let (Some(bt), Some(ub)) = (ex.max_batch_tokens, ex.n_ubatch) {
                if bt > ub {
                    hard_floor_reason = HardFloorBreachReason::ExplicitBoundConflict;
                    raise(PressureBand::Critical, TriggerSignal::ExplicitFloorConflict);
                }
            }
        }
        if hard_floor_reason == HardFloorBreachReason::None {
            if let (Some(user_ram), Some(dyn_ram)) = (ex.ram_reserve_bytes, obs.host_floor_bytes) {
                if user_ram < dyn_ram {
                    hard_floor_reason = HardFloorBreachReason::ExplicitRamReserveBelowFloor;
                    raise(PressureBand::Critical, TriggerSignal::ExplicitFloorConflict);
                }
            }
        }
        // UMA invariant: never enforce discrete VRAM reserve floor when unified memory is active.
        if hard_floor_reason == HardFloorBreachReason::None
            && !obs.is_unified_memory
            && obs.has_discrete_vram
        {
            if let (Some(user_vram), Some(dyn_vram)) = (ex.vram_reserve_bytes, obs.vram_floor_bytes)
            {
                if user_vram < dyn_vram {
                    hard_floor_reason = HardFloorBreachReason::ExplicitVramReserveBelowFloor;
                    raise(PressureBand::Critical, TriggerSignal::ExplicitFloorConflict);
                }
            }
        }

        // Effective floors honor stricter user reserves without mutating user settings.
        let eff_host_floor = match (obs.host_floor_bytes, ex.ram_reserve_bytes) {
            (Some(d), Some(u)) => Some(d.max(u)),
            (Some(d), None) => Some(d),
            (None, Some(u)) => Some(u),
            (None, None) => None,
        };
        let eff_host_headroom = headroom_diff(obs.host_available_bytes, eff_host_floor);

        let eff_vram_floor = if obs.is_unified_memory || !obs.has_discrete_vram {
            None
        } else {
            match (obs.vram_floor_bytes, ex.vram_reserve_bytes) {
                (Some(d), Some(u)) => Some(d.max(u)),
                (Some(d), None) => Some(d),
                (None, Some(u)) => Some(u),
                (None, None) => None,
            }
        };
        let eff_vram_headroom = if obs.is_unified_memory || !obs.has_discrete_vram {
            None
        } else {
            headroom_diff(obs.vram_free_bytes, eff_vram_floor)
        };

        // 2. Hard floor headroom checks (host, discrete VRAM, Linux swap, Windows commit, macOS critical).
        if let (Some(hd), Some(fl)) = (eff_host_headroom, eff_host_floor) {
            let b = self.eval_reserve_band(hd, fl);
            if b == PressureBand::Critical && hard_floor_reason == HardFloorBreachReason::None {
                hard_floor_reason = HardFloorBreachReason::HostFloorBreached;
            }
            raise(b, TriggerSignal::HostHeadroom);
        }
        if let (Some(hd), Some(fl)) = (eff_vram_headroom, eff_vram_floor) {
            let b = self.eval_reserve_band(hd, fl);
            if b == PressureBand::Critical && hard_floor_reason == HardFloorBreachReason::None {
                hard_floor_reason = HardFloorBreachReason::VramFloorBreached;
            }
            raise(b, TriggerSignal::VramHeadroom);
        }
        let p = &obs.pressure;
        if let (Some(hd), Some(fl)) = (p.linux_swap_headroom_bytes, p.linux_swap_floor_bytes) {
            let b = self.eval_reserve_band(hd, fl);
            if b == PressureBand::Critical && hard_floor_reason == HardFloorBreachReason::None {
                hard_floor_reason = HardFloorBreachReason::SwapFloorBreached;
            }
            raise(b, TriggerSignal::LinuxSwapHeadroom);
        }
        if let (Some(hd), Some(fl)) = (p.win_commit_headroom_bytes, p.win_commit_floor_bytes) {
            let b = self.eval_reserve_band(hd, fl);
            if b == PressureBand::Critical && hard_floor_reason == HardFloorBreachReason::None {
                hard_floor_reason = HardFloorBreachReason::WinCommitFloorBreached;
            }
            raise(b, TriggerSignal::WinCommitHeadroom);
        }
        if let Some(level) = p.macos_memorystatus_level {
            if level == 4 {
                if hard_floor_reason == HardFloorBreachReason::None {
                    hard_floor_reason = HardFloorBreachReason::MacOsMemoryCritical;
                }
                raise(PressureBand::Critical, TriggerSignal::MacOsMemoryStatus);
            } else if level == 2 {
                raise(PressureBand::Elevated, TriggerSignal::MacOsMemoryStatus);
            }
        }

        // 3. Cross-OS soft pressure hysteresis (Linux PSI, swap delta, majflt delta).
        if let Some(psi_full) = p.psi_full_avg10 {
            raise(
                self.eval_upper_band(
                    psi_full,
                    self.cfg.psi_full_elevated_enter,
                    self.cfg.psi_full_elevated_exit,
                    self.cfg.psi_full_critical_enter,
                    self.cfg.psi_full_critical_exit,
                ),
                TriggerSignal::LinuxPsiFull,
            );
        }
        if let Some(psi_some) = p.psi_some_avg10 {
            raise(
                self.eval_upper_band(
                    psi_some,
                    self.cfg.psi_some_elevated_enter,
                    self.cfg.psi_some_elevated_exit,
                    self.cfg.psi_some_critical_enter,
                    self.cfg.psi_some_critical_exit,
                ),
                TriggerSignal::LinuxPsiSome,
            );
        }
        if let (Some(delta), Some(total)) = (p.linux_swap_delta_bytes, p.linux_swap_total_bytes) {
            if total > 0 {
                let ratio = delta as f64 / total as f64;
                let b = match self.band {
                    PressureBand::Normal => {
                        if ratio >= self.cfg.swap_delta_elevated_enter_ratio {
                            PressureBand::Elevated
                        } else {
                            PressureBand::Normal
                        }
                    }
                    PressureBand::Elevated | PressureBand::Critical => {
                        if ratio >= self.cfg.swap_delta_elevated_exit_ratio {
                            PressureBand::Elevated
                        } else {
                            PressureBand::Normal
                        }
                    }
                };
                raise(b, TriggerSignal::LinuxSwapDelta);
            }
        }
        if let Some(majflt_d) = p.major_page_faults_delta {
            let b = match self.band {
                PressureBand::Normal => {
                    if majflt_d >= self.cfg.majflt_elevated_enter_delta {
                        PressureBand::Elevated
                    } else {
                        PressureBand::Normal
                    }
                }
                PressureBand::Elevated | PressureBand::Critical => {
                    if majflt_d >= self.cfg.majflt_elevated_exit_delta {
                        PressureBand::Elevated
                    } else {
                        PressureBand::Normal
                    }
                }
            };
            raise(b, TriggerSignal::LinuxMajfltDelta);
        }

        // 4. KV occupancy, fragmentation, and ITL SLO hysteresis.
        if let Some(occ) = obs.kv_occupancy_ratio {
            raise(
                self.eval_upper_band(
                    occ,
                    self.cfg.kv_occupancy_elevated_enter,
                    self.cfg.kv_occupancy_elevated_exit,
                    self.cfg.kv_occupancy_critical_enter,
                    self.cfg.kv_occupancy_critical_exit,
                ),
                TriggerSignal::KvOccupancy,
            );
        }
        if let Some(frag) = obs.kv_fragmentation_ratio {
            let b = match self.band {
                PressureBand::Normal => {
                    if frag >= self.cfg.kv_frag_elevated_enter {
                        PressureBand::Elevated
                    } else {
                        PressureBand::Normal
                    }
                }
                PressureBand::Elevated | PressureBand::Critical => {
                    if frag >= self.cfg.kv_frag_elevated_exit {
                        PressureBand::Elevated
                    } else {
                        PressureBand::Normal
                    }
                }
            };
            raise(b, TriggerSignal::KvFragmentation);
        }
        if let (Some(itl_p95), Some(target_itl)) = (obs.itl_ms.p95, self.cfg.target_itl_ms) {
            if target_itl.is_finite() && target_itl > 0.0 {
                let ratio = itl_p95 / target_itl;
                let b = match self.band {
                    PressureBand::Normal => {
                        if ratio >= self.cfg.itl_elevated_enter_ratio {
                            PressureBand::Elevated
                        } else {
                            PressureBand::Normal
                        }
                    }
                    PressureBand::Elevated | PressureBand::Critical => {
                        if ratio >= self.cfg.itl_elevated_exit_ratio {
                            PressureBand::Elevated
                        } else {
                            PressureBand::Normal
                        }
                    }
                };
                raise(b, TriggerSignal::ItlSlo);
            }
        }

        EvalResult {
            demand,
            trigger,
            hard_floor_reason,
            eff_host_headroom,
            eff_vram_headroom,
        }
    }

    fn eval_reserve_band(&self, headroom: i64, floor: u64) -> PressureBand {
        if headroom < 0 {
            return PressureBand::Critical;
        }
        let elev_enter = ((floor as f64) * self.cfg.reserve_elevated_enter_margin_ratio) as i64;
        let elev_exit = ((floor as f64) * self.cfg.reserve_elevated_exit_margin_ratio) as i64;
        let crit_exit = ((floor as f64) * self.cfg.reserve_critical_exit_margin_ratio) as i64;
        match self.band {
            PressureBand::Normal => {
                if headroom <= elev_enter {
                    PressureBand::Elevated
                } else {
                    PressureBand::Normal
                }
            }
            PressureBand::Elevated => {
                if headroom < elev_exit {
                    PressureBand::Elevated
                } else {
                    PressureBand::Normal
                }
            }
            PressureBand::Critical => {
                if headroom < crit_exit {
                    PressureBand::Critical
                } else if headroom < elev_exit {
                    PressureBand::Elevated
                } else {
                    PressureBand::Normal
                }
            }
        }
    }

    fn eval_upper_band(
        &self,
        value: f64,
        elev_enter: f64,
        elev_exit: f64,
        crit_enter: f64,
        crit_exit: f64,
    ) -> PressureBand {
        if value >= crit_enter {
            return PressureBand::Critical;
        }
        match self.band {
            PressureBand::Normal => {
                if value >= elev_enter {
                    PressureBand::Elevated
                } else {
                    PressureBand::Normal
                }
            }
            PressureBand::Elevated => {
                if value >= elev_exit {
                    PressureBand::Elevated
                } else {
                    PressureBand::Normal
                }
            }
            PressureBand::Critical => {
                if value >= crit_exit {
                    PressureBand::Critical
                } else if value >= elev_exit {
                    PressureBand::Elevated
                } else {
                    PressureBand::Normal
                }
            }
        }
    }

    fn update_cache_budget(
        &mut self,
        obs: &RuntimeControlObservation,
        urgent_shrink: bool,
    ) -> CacheBudgetAction {
        let base_exp = self
            .cfg
            .explicit_bounds
            .expert_cache_budget_bytes
            .map_or(self.cfg.base_expert_cache_budget_bytes, |v| {
                v.min(self.cfg.base_expert_cache_budget_bytes)
            });
        let base_pfx = self
            .cfg
            .explicit_bounds
            .prefix_cache_max_blocks
            .map_or(self.cfg.base_prefix_cache_max_blocks, |v| {
                v.min(self.cfg.base_prefix_cache_max_blocks)
            });

        let (q_exp, q_pfx, retention_frozen) = match self.band {
            PressureBand::Normal => (base_exp, base_pfx, false),
            PressureBand::Elevated => (
                quantize_down_u64(base_exp / 2, self.cfg.expert_cache_quantum_bytes),
                quantize_down_usize(base_pfx / 2, self.cfg.prefix_block_quantum),
                true,
            ),
            PressureBand::Critical => (
                quantize_down_u64(base_exp / 4, self.cfg.expert_cache_quantum_bytes),
                0,
                true,
            ),
        };

        let cooldown_ready = match self.last_cache_update_ms {
            None => true,
            Some(prev) => obs.timestamp_ms.saturating_sub(prev) >= self.cfg.cache_cooldown_ms,
        };
        let changed =
            q_exp != self.expert_cache_budget_bytes || q_pfx != self.prefix_cache_max_blocks;
        let cache_update_applied = changed && (urgent_shrink || cooldown_ready);
        if cache_update_applied {
            self.expert_cache_budget_bytes = q_exp;
            self.prefix_cache_max_blocks = q_pfx;
            self.last_cache_update_ms = Some(obs.timestamp_ms);
        }

        let reclaim_target_bytes = match self.band {
            PressureBand::Normal => 0,
            PressureBand::Elevated | PressureBand::Critical => {
                base_exp.saturating_sub(self.expert_cache_budget_bytes)
            }
        };

        CacheBudgetAction {
            retention_frozen,
            reclaim_target_bytes,
            expert_cache_budget_bytes: self.expert_cache_budget_bytes,
            prefix_cache_max_blocks: self.prefix_cache_max_blocks,
            cache_update_applied,
        }
    }
}

fn step_down_one_band(band: PressureBand) -> PressureBand {
    match band {
        PressureBand::Critical => PressureBand::Elevated,
        PressureBand::Elevated | PressureBand::Normal => PressureBand::Normal,
    }
}

fn quantize_down_u64(value: u64, quantum: u64) -> u64 {
    value.checked_div(quantum).map_or(value, |q| q * quantum)
}

fn quantize_down_usize(value: usize, quantum: usize) -> usize {
    value.checked_div(quantum).map_or(value, |q| q * quantum)
}

#[cfg(test)]
mod validate_tests {
    use super::*;

    #[test]
    fn validates_extended_hysteresis_and_bounds() {
        assert!(ControllerConfig::default().validate().is_ok());

        let bad_psi = ControllerConfig {
            psi_some_critical_exit: 40.0,
            ..Default::default()
        };
        assert!(bad_psi.validate().is_err());

        let bad_psi_order = ControllerConfig {
            psi_full_critical_enter: 2.0,
            ..Default::default()
        };
        assert!(bad_psi_order.validate().is_err());

        let bad_kv = ControllerConfig {
            kv_occupancy_critical_enter: 1.2,
            ..Default::default()
        };
        assert!(bad_kv.validate().is_err());

        let bad_frag = ControllerConfig {
            kv_frag_elevated_exit: 0.5,
            ..Default::default()
        };
        assert!(bad_frag.validate().is_err());

        let bad_res = ControllerConfig {
            reserve_critical_exit_margin_ratio: -0.1,
            ..Default::default()
        };
        assert!(bad_res.validate().is_err());

        let bad_itl = ControllerConfig {
            itl_elevated_exit_ratio: 0.99,
            ..Default::default()
        };
        assert!(bad_itl.validate().is_err());
    }
}
