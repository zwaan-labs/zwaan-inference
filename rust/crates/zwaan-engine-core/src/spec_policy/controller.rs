//! Adaptive speculative execution controller and draft memory admission policy.
//! Exact deterministic port of `zwaan_spec_controller.cpp` backed by canonical
//! `crate::policy::admission::validate_resource_budget`.

use std::collections::BTreeMap;

use crate::policy::admission::{validate_resource_budget, ResourceBudget};
use crate::policy::host_mem::HostMemorySnapshot;

use super::{
    ZWAAN_SPEC_DEVICE_GPU, ZWAAN_SPEC_METHOD_NGRAM, ZWAAN_SPEC_METHOD_NONE, ZWAAN_SPEC_MODE_AUTO,
    ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_MODE_OFF,
};

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveSpecConfig {
    pub mode: u32,
    pub forced_method: u32,
    pub disabled_mask: u32,
    pub max_draft_tokens: i32,
    pub hysteresis_pct: i32,
    pub regression_pct: i32,
    pub compose_gain_pct: i32,
    pub window_tokens: u32,
    pub window_confirm: u32,
    pub explore_interval: u32,
    pub fallback_cooldown: u32,
    pub warmup_steps: u32,
    pub ema_alpha: f64,
    pub allow_composition: bool,
}

impl Default for AdaptiveSpecConfig {
    fn default() -> Self {
        Self {
            mode: ZWAAN_SPEC_MODE_OFF,
            forced_method: ZWAAN_SPEC_METHOD_NONE as u32,
            disabled_mask: 0,
            max_draft_tokens: 4,
            hysteresis_pct: 5,
            regression_pct: 3,
            compose_gain_pct: 3,
            window_tokens: 12,
            window_confirm: 2,
            explore_interval: 16,
            fallback_cooldown: 64,
            warmup_steps: 3,
            ema_alpha: 0.2,
            allow_composition: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AdaptiveDecision {
    pub method: u8,
    pub k: i32,
    pub compose_ngram_first: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StepCostTelemetry {
    pub draft_us: u64,
    pub verify_us: u64,
    pub rollback_us: u64,
    pub xfer_us: u64,
    pub sched_us: u64,
}

impl StepCostTelemetry {
    #[inline]
    pub fn total_us(self) -> u64 {
        self.draft_us
            .wrapping_add(self.verify_us)
            .wrapping_add(self.rollback_us)
            .wrapping_add(self.xfer_us)
            .wrapping_add(self.sched_us)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BucketStats {
    ema_tok_s: f64,
    steps: u64,
    accepted: u64,
    proposed: u64,
}

#[inline]
fn safe_tok_s(tokens: u64, us: u64) -> f64 {
    if tokens == 0 || us == 0 {
        0.0
    } else {
        (tokens as f64) * 1e6 / (us as f64)
    }
}

#[inline]
fn update_ema(prev: f64, sample: f64, steps: u64, alpha: f64) -> f64 {
    if steps <= 1 || prev <= 0.0 {
        sample
    } else {
        alpha * sample + (1.0 - alpha) * prev
    }
}

#[allow(clippy::too_many_arguments)]
pub fn check_draft_budget_admission(
    device_affinity: u8,
    estimated_weight_bytes: u64,
    estimated_kv_bytes: u64,
    estimated_scratch_bytes: u64,
    max_extra_vram_bytes: u64,
    max_extra_ram_bytes: u64,
    host_mem: &HostMemorySnapshot,
    free_vram_bytes: u64,
    total_vram_bytes: u64,
) -> (bool, &'static str) {
    if estimated_weight_bytes == 0 && estimated_kv_bytes == 0 && estimated_scratch_bytes == 0 {
        return (true, "");
    }
    let Some(total_need) = estimated_weight_bytes
        .checked_add(estimated_kv_bytes)
        .and_then(|s| s.checked_add(estimated_scratch_bytes))
    else {
        return (false, "draft memory estimate overflow");
    };

    let is_gpu = device_affinity == ZWAAN_SPEC_DEVICE_GPU;
    if is_gpu {
        if max_extra_vram_bytes > 0 && total_need > max_extra_vram_bytes {
            return (false, "draft exceeds max_extra_vram_bytes cap");
        }
    } else {
        if max_extra_ram_bytes > 0 && total_need > max_extra_ram_bytes {
            return (false, "draft exceeds max_extra_ram_bytes cap");
        }
        if max_extra_ram_bytes == 0 && max_extra_vram_bytes > 0 && total_need > max_extra_vram_bytes
        {
            return (false, "draft exceeds caller admission cap");
        }
    }

    let mut budget = ResourceBudget {
        is_unified_memory: false,
        kv_on_gpu: is_gpu,
        recurrent_on_gpu: false,
        file_residency_frac: 0.85,
        kv_cache_bytes: estimated_kv_bytes,
        compute_workspace_bytes: estimated_scratch_bytes,
        ..ResourceBudget::default()
    };
    if is_gpu {
        budget.gpu_weights_bytes = estimated_weight_bytes;
    } else {
        budget.resident_model_weights_bytes = estimated_weight_bytes;
    }

    let eff_free_vram = if is_gpu && max_extra_vram_bytes > 0 {
        free_vram_bytes.min(max_extra_vram_bytes)
    } else {
        free_vram_bytes
    };

    let v = validate_resource_budget(&budget, eff_free_vram, total_vram_bytes, host_mem);
    if !v.admitted {
        return (false, v.reason);
    }
    (true, "")
}

pub struct AdaptiveSpecController {
    cfg: AdaptiveSpecConfig,
    admitted: Vec<u8>,
    buckets: BTreeMap<(u8, i32), BucketStats>,
    comp_stats: BucketStats,

    active_method: u8,
    active_k: i32,
    native_baseline_tps: f64,
    native_steps: u64,

    win_tokens: u64,
    win_us: u64,
    regress_wins: u32,
    switch_wins: u32,
    comp_wins: u32,
    comp_drop_wins: u32,
    pending_method: u8,
    pending_k: i32,
    cooldown_remaining: u32,
    tokens_since_explore: u32,
    composition_active: bool,
    method_switches: u64,
    fallback_events: u64,
}

impl AdaptiveSpecController {
    pub fn new(mut cfg: AdaptiveSpecConfig) -> Self {
        cfg.max_draft_tokens = cfg.max_draft_tokens.clamp(1, 32);
        if cfg.hysteresis_pct < 1 {
            cfg.hysteresis_pct = 1;
        }
        if cfg.regression_pct < 1 {
            cfg.regression_pct = 1;
        }
        if cfg.compose_gain_pct < 1 {
            cfg.compose_gain_pct = 1;
        }
        if cfg.window_tokens == 0 {
            cfg.window_tokens = 12;
        }
        if cfg.window_confirm == 0 {
            cfg.window_confirm = 2;
        }
        if cfg.explore_interval == 0 {
            cfg.explore_interval = 16;
        }
        if cfg.ema_alpha <= 0.0 || cfg.ema_alpha > 1.0 {
            cfg.ema_alpha = 0.2;
        }
        Self {
            cfg,
            admitted: Vec::new(),
            buckets: BTreeMap::new(),
            comp_stats: BucketStats::default(),
            active_method: ZWAAN_SPEC_METHOD_NONE,
            active_k: 0,
            native_baseline_tps: 0.0,
            native_steps: 0,
            win_tokens: 0,
            win_us: 0,
            regress_wins: 0,
            switch_wins: 0,
            comp_wins: 0,
            comp_drop_wins: 0,
            pending_method: ZWAAN_SPEC_METHOD_NONE,
            pending_k: 0,
            cooldown_remaining: 0,
            tokens_since_explore: 0,
            composition_active: false,
            method_switches: 0,
            fallback_events: 0,
        }
    }

    pub fn set_admitted_methods(&mut self, methods: &[u8]) {
        let mut uniq = Vec::with_capacity(methods.len());
        for &m in methods {
            if m == ZWAAN_SPEC_METHOD_NONE || uniq.contains(&m) {
                continue;
            }
            uniq.push(m);
        }
        self.admitted = uniq;
        if self.cfg.mode == ZWAAN_SPEC_MODE_FORCE {
            let fm = self.cfg.forced_method as u8;
            if self.is_allowed(fm) {
                self.active_method = fm;
                self.active_k = self.cfg.max_draft_tokens;
            } else {
                self.active_method = ZWAAN_SPEC_METHOD_NONE;
                self.active_k = 0;
            }
        } else if self.cfg.mode == ZWAAN_SPEC_MODE_AUTO {
            self.active_method = ZWAAN_SPEC_METHOD_NONE;
            self.active_k = 0;
            for &m in &self.admitted {
                if self.is_allowed(m) {
                    self.active_method = m;
                    self.active_k = self.cfg.max_draft_tokens.min(2);
                    break;
                }
            }
        }
    }

    pub fn set_method_enabled(&mut self, id: u8, enabled: bool) {
        let bit = 1u32.wrapping_shl(u32::from(id));
        if enabled {
            self.cfg.disabled_mask &= !bit;
        } else {
            self.cfg.disabled_mask |= bit;
        }
        if !self.is_allowed(self.active_method) {
            self.active_method = ZWAAN_SPEC_METHOD_NONE;
            self.active_k = 0;
            self.composition_active = false;
        }
    }

    pub fn disable_method_on_error(&mut self, id: u8) {
        if id == ZWAAN_SPEC_METHOD_NONE {
            return;
        }
        let bit = 1u32.wrapping_shl(u32::from(id));
        if (self.cfg.disabled_mask & bit) == 0 {
            self.fallback_events += 1;
        }
        self.set_method_enabled(id, false);
    }

    pub fn is_allowed(&self, m: u8) -> bool {
        if m == ZWAAN_SPEC_METHOD_NONE {
            return false;
        }
        if (self.cfg.disabled_mask & 1u32.wrapping_shl(u32::from(m))) != 0 {
            return false;
        }
        self.admitted.contains(&m)
    }

    pub fn bucket_ema_tok_s(&self, method: u8, k: i32) -> f64 {
        self.buckets
            .get(&(method, k))
            .map_or(0.0, |bs| bs.ema_tok_s)
    }

    pub fn native_baseline_tok_s(&self) -> f64 {
        self.native_baseline_tps
    }
    pub fn method_switches(&self) -> u64 {
        self.method_switches
    }
    pub fn fallback_events(&self) -> u64 {
        self.fallback_events
    }
    pub fn in_fallback_cooldown(&self) -> bool {
        self.cooldown_remaining > 0
    }
    pub fn composition_active(&self) -> bool {
        self.composition_active
    }
    pub fn active_method(&self) -> u8 {
        self.active_method
    }
    pub fn active_k(&self) -> i32 {
        self.active_k
    }

    pub fn reset_runtime(&mut self) {
        self.buckets.clear();
        self.comp_stats = BucketStats::default();
        self.native_baseline_tps = 0.0;
        self.native_steps = 0;
        self.win_tokens = 0;
        self.win_us = 0;
        self.regress_wins = 0;
        self.switch_wins = 0;
        self.comp_wins = 0;
        self.comp_drop_wins = 0;
        self.pending_method = ZWAAN_SPEC_METHOD_NONE;
        self.pending_k = 0;
        self.cooldown_remaining = 0;
        self.tokens_since_explore = 0;
        self.composition_active = false;
        self.method_switches = 0;
        self.fallback_events = 0;
        let adm = self.admitted.clone();
        self.set_admitted_methods(&adm);
    }

    pub fn choose(&mut self, remaining_tokens: i32, max_k_cap: i32) -> AdaptiveDecision {
        if self.cfg.mode == ZWAAN_SPEC_MODE_OFF || remaining_tokens <= 1 || max_k_cap <= 0 {
            return AdaptiveDecision::default();
        }
        let k_lim = self
            .cfg
            .max_draft_tokens
            .min(max_k_cap)
            .min(remaining_tokens - 1);
        if k_lim <= 0 {
            return AdaptiveDecision::default();
        }

        if self.cfg.mode == ZWAAN_SPEC_MODE_FORCE {
            let fm = self.cfg.forced_method as u8;
            if !self.is_allowed(fm) {
                return AdaptiveDecision::default();
            }
            return AdaptiveDecision {
                method: fm,
                k: k_lim,
                compose_ngram_first: false,
            };
        }

        if self.cooldown_remaining > 0 || self.native_steps < u64::from(self.cfg.warmup_steps) {
            return AdaptiveDecision::default();
        }

        if !self.is_allowed(self.active_method) {
            for &m in &self.admitted {
                if self.is_allowed(m) {
                    self.active_method = m;
                    self.active_k = k_lim.min(2);
                    break;
                }
            }
            if !self.is_allowed(self.active_method) {
                return AdaptiveDecision::default();
            }
        }

        let clamped_k = self.active_k.min(k_lim).max(1);
        if self.tokens_since_explore >= self.cfg.explore_interval
            && self.native_steps >= u64::from(self.cfg.warmup_steps)
        {
            self.tokens_since_explore = 0;
            let warm = u64::from(self.cfg.warmup_steps);
            for &m in &self.admitted {
                if !self.is_allowed(m) {
                    continue;
                }
                let probe_k = k_lim.min(2);
                if self
                    .buckets
                    .get(&(m, probe_k))
                    .is_none_or(|b| b.steps < warm)
                {
                    return AdaptiveDecision {
                        method: m,
                        k: probe_k,
                        compose_ngram_first: false,
                    };
                }
            }
            if clamped_k < k_lim
                && self
                    .buckets
                    .get(&(self.active_method, clamped_k + 1))
                    .is_none_or(|b| b.steps < warm)
            {
                return AdaptiveDecision {
                    method: self.active_method,
                    k: clamped_k + 1,
                    compose_ngram_first: false,
                };
            }
            if clamped_k > 1
                && self
                    .buckets
                    .get(&(self.active_method, clamped_k - 1))
                    .is_none_or(|b| b.steps < warm)
            {
                return AdaptiveDecision {
                    method: self.active_method,
                    k: clamped_k - 1,
                    compose_ngram_first: false,
                };
            }
        }

        let compose = self.cfg.allow_composition
            && self.composition_active
            && self.is_allowed(ZWAAN_SPEC_METHOD_NGRAM)
            && self.active_method != ZWAAN_SPEC_METHOD_NGRAM;
        AdaptiveDecision {
            method: self.active_method,
            k: clamped_k,
            compose_ngram_first: compose,
        }
    }

    pub fn on_native_step(&mut self, emitted_tokens: u64, wall_us: u64) {
        if emitted_tokens == 0 || wall_us == 0 {
            return;
        }
        let tps = safe_tok_s(emitted_tokens, wall_us);
        self.native_steps += 1;
        self.native_baseline_tps = update_ema(
            self.native_baseline_tps,
            tps,
            self.native_steps,
            self.cfg.ema_alpha,
        );
        if self.cooldown_remaining > 0 {
            if emitted_tokens >= u64::from(self.cooldown_remaining) {
                self.cooldown_remaining = 0;
            } else {
                self.cooldown_remaining -= emitted_tokens as u32;
            }
            if self.cooldown_remaining == 0 && self.cfg.mode == ZWAAN_SPEC_MODE_AUTO {
                for &m in &self.admitted {
                    if self.is_allowed(m) {
                        self.active_method = m;
                        self.active_k = 1;
                        break;
                    }
                }
            }
        }
        self.maybe_advance_window(emitted_tokens, wall_us, false, false);
    }

    pub fn on_spec_step(
        &mut self,
        method: u8,
        k: i32,
        accepted_tokens: u64,
        proposed_tokens: u64,
        cost: StepCostTelemetry,
        from_composition: bool,
    ) {
        let emitted = 1u64.wrapping_add(accepted_tokens);
        let tot_us = cost.total_us();
        let tps = safe_tok_s(emitted, tot_us);
        if tps <= 0.0 || k <= 0 {
            return;
        }

        if from_composition {
            self.comp_stats.steps += 1;
            self.comp_stats.accepted += accepted_tokens;
            self.comp_stats.proposed += proposed_tokens;
            self.comp_stats.ema_tok_s = update_ema(
                self.comp_stats.ema_tok_s,
                tps,
                self.comp_stats.steps,
                self.cfg.ema_alpha,
            );
        } else {
            let bs = self.buckets.entry((method, k)).or_default();
            bs.steps += 1;
            bs.accepted += accepted_tokens;
            bs.proposed += proposed_tokens;
            bs.ema_tok_s = update_ema(bs.ema_tok_s, tps, bs.steps, self.cfg.ema_alpha);
        }

        self.tokens_since_explore = self
            .tokens_since_explore
            .wrapping_add(emitted.min(1024) as u32);
        self.maybe_advance_window(emitted, tot_us, from_composition, true);
    }

    fn maybe_advance_window(
        &mut self,
        emitted: u64,
        step_us: u64,
        is_composed: bool,
        is_spec: bool,
    ) {
        if self.cfg.mode != ZWAAN_SPEC_MODE_AUTO {
            return;
        }
        self.win_tokens += emitted;
        self.win_us += step_us;
        if self.win_tokens < u64::from(self.cfg.window_tokens) {
            return;
        }

        let win_tps = safe_tok_s(self.win_tokens, self.win_us);
        self.win_tokens = 0;
        self.win_us = 0;

        let warm = u64::from(self.cfg.warmup_steps);
        if is_spec && self.native_baseline_tps > 0.0 && self.native_steps >= warm {
            let floor_tps =
                self.native_baseline_tps * (1.0 - f64::from(self.cfg.regression_pct) / 100.0);
            if win_tps < floor_tps {
                self.regress_wins += 1;
                if self.regress_wins >= self.cfg.window_confirm {
                    self.active_method = ZWAAN_SPEC_METHOD_NONE;
                    self.active_k = 0;
                    self.composition_active = false;
                    self.cooldown_remaining = self.cfg.fallback_cooldown;
                    self.regress_wins = 0;
                    self.switch_wins = 0;
                    self.fallback_events += 1;
                    return;
                }
            } else {
                self.regress_wins = 0;
            }
        } else {
            self.regress_wins = 0;
        }

        let cur_ema = self.bucket_ema_tok_s(self.active_method, self.active_k);
        let mut best_m = self.active_method;
        let mut best_k = self.active_k;
        let mut best_tps = cur_ema;
        for (&(m, k), bs) in &self.buckets {
            if !self.is_allowed(m) || bs.steps < warm {
                continue;
            }
            if bs.ema_tok_s > best_tps {
                best_tps = bs.ema_tok_s;
                best_m = m;
                best_k = k;
            }
        }

        let hyst_mult = 1.0 + f64::from(self.cfg.hysteresis_pct) / 100.0;
        if (best_m != self.active_method || best_k != self.active_k)
            && (cur_ema <= 0.0 || best_tps >= cur_ema * hyst_mult)
        {
            if self.pending_method == best_m && self.pending_k == best_k {
                self.switch_wins += 1;
            } else {
                self.pending_method = best_m;
                self.pending_k = best_k;
                self.switch_wins = 1;
            }
            if self.switch_wins >= self.cfg.window_confirm {
                if self.active_method != best_m {
                    self.method_switches += 1;
                }
                self.active_method = best_m;
                self.active_k = best_k;
                self.switch_wins = 0;
            }
        } else {
            self.switch_wins = 0;
            self.pending_method = ZWAAN_SPEC_METHOD_NONE;
            self.pending_k = 0;
        }

        if self.cfg.allow_composition && self.comp_stats.steps >= warm && best_tps > 0.0 {
            let gain_mult = 1.0 + f64::from(self.cfg.compose_gain_pct) / 100.0;
            if self.comp_stats.ema_tok_s >= best_tps * gain_mult {
                self.comp_wins += 1;
                self.comp_drop_wins = 0;
                if !self.composition_active && self.comp_wins >= self.cfg.window_confirm {
                    self.composition_active = true;
                    self.comp_wins = 0;
                }
            } else if is_composed && self.comp_stats.ema_tok_s < best_tps {
                self.comp_drop_wins += 1;
                self.comp_wins = 0;
                if self.composition_active && self.comp_drop_wins >= self.cfg.window_confirm {
                    self.composition_active = false;
                    self.comp_drop_wins = 0;
                }
            } else {
                self.comp_wins = 0;
                self.comp_drop_wins = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec_policy::ZWAAN_SPEC_METHOD_DFLASH2;

    #[test]
    fn admission_checks_overflow_caps_and_budget() {
        let host = HostMemorySnapshot {
            mem_available_bytes: 16 << 30,
            mem_total_bytes: 16 << 30,
            ..HostMemorySnapshot::default()
        };
        assert!(check_draft_budget_admission(0, 0, 0, 0, 0, 0, &host, 0, 0).0);
        assert!(!check_draft_budget_admission(1, u64::MAX, 1, 0, 0, 0, &host, 0, 0).0);
        assert!(!check_draft_budget_admission(1, 512, 0, 0, 256, 0, &host, 1024, 1024).0);
        assert!(!check_draft_budget_admission(0, 512, 0, 0, 0, 256, &host, 0, 0).0);
        assert!(check_draft_budget_admission(0, 1 << 20, 0, 0, 0, 4 << 20, &host, 0, 0).0);
    }

    #[test]
    fn controller_warmup_hysteresis_regression_and_error_disable() {
        let cfg = AdaptiveSpecConfig {
            mode: ZWAAN_SPEC_MODE_AUTO,
            max_draft_tokens: 4,
            hysteresis_pct: 10,
            regression_pct: 5,
            window_tokens: 2,
            window_confirm: 2,
            warmup_steps: 2,
            fallback_cooldown: 4,
            explore_interval: 100,
            allow_composition: true,
            ..AdaptiveSpecConfig::default()
        };
        let mut c = AdaptiveSpecController::new(cfg);
        c.set_admitted_methods(&[ZWAAN_SPEC_METHOD_DFLASH2, ZWAAN_SPEC_METHOD_NGRAM]);
        // Warmup requires native baseline steps first.
        assert_eq!(c.choose(10, 4).method, ZWAAN_SPEC_METHOD_NONE);
        c.on_native_step(1, 10_000); // 100 tok/s
        c.on_native_step(1, 10_000);
        let d = c.choose(10, 4);
        assert_eq!(d.method, ZWAAN_SPEC_METHOD_DFLASH2);
        assert_eq!(d.k, 2);

        // Two slow spec windows (50 tok/s < 95 tok/s floor) trigger cooldown fallback.
        let slow = StepCostTelemetry {
            verify_us: 40_000,
            ..StepCostTelemetry::default()
        };
        c.on_spec_step(ZWAAN_SPEC_METHOD_DFLASH2, 2, 1, 2, slow, false);
        c.on_spec_step(ZWAAN_SPEC_METHOD_DFLASH2, 2, 1, 2, slow, false);
        assert!(c.in_fallback_cooldown());
        assert_eq!(c.fallback_events(), 1);
        assert_eq!(c.choose(10, 4).method, ZWAAN_SPEC_METHOD_NONE);

        // Cooldown expires after 4 emitted native tokens and restarts at k=1.
        c.on_native_step(4, 40_000);
        assert!(!c.in_fallback_cooldown());
        assert_eq!(c.active_k(), 1);

        c.disable_method_on_error(ZWAAN_SPEC_METHOD_DFLASH2);
        assert_eq!(c.fallback_events(), 2);
        assert!(!c.is_allowed(ZWAAN_SPEC_METHOD_DFLASH2));
        c.reset_runtime();
        assert_eq!(c.fallback_events(), 0);
    }
}
