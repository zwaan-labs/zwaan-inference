#pragma once
// Zwaan Meta-Adaptive Expert Cache Policy Controller (Z10-B.2 / D-02).
//
// Zero llama.cpp dependencies, zero per-token heap allocations, single-owner.
// Integrates with the existing residency/pressure snapshot (zwaan_residency.cpp)
// and ExpertCache — ZERO competing control loops.
//
// Hard D-02 invariants:
//   - Legacy naive dynamic LRU remains NO-GO (never default; only bounded candidate).
//   - Supports all 9 candidate policies and all 7 control parameters (+ breakeven M*).
//   - Explicit bounded ranges, safety clamps, hysteresis, minimum dwell tokens,
//     deterministic safe fallback (StaticResidency or LayerAwareFairPromo), and
//     explicit user overrides (policy pin, disable adaptation, manual budgets).

#include "zwaan_admission.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace zwaan::native {

// All 9 required D-02 candidate expert cache policies.
enum class ExpertCachePolicy : uint8_t {
    StaticResidency            = 0, // Zero-DMA pinned profile experts
    Lfu                        = 1, // Decayed LFU (global sequential)
    BoundedLruCandidate        = 2, // Bounded LRU candidate ONLY (never default!)
    RecencyFrequencyHybrid     = 3, // Weighted recency + decayed frequency score
    CostAwareAdmissionEviction = 4, // Admit only if expected reuse gain > M* breakeven
    LayerAwareFairPromo        = 5, // Rotating fair-RR layer window + decayed LFU (default safe dynamic)
    PhaseSpecificPrefillDecode = 6, // Freeze decode residency during prefill bursts + fair-RR decode
    DomainProfileInit          = 7, // Rank-normalized ARGETRC warm-start + low-churn LFU
    AdaptiveResidency          = 8, // Pressure- & shift-driven adaptive capacity/policy selection
};

inline const char * expert_cache_policy_name(ExpertCachePolicy p) {
    switch (p) {
        case ExpertCachePolicy::StaticResidency:            return "static_residency";
        case ExpertCachePolicy::Lfu:                        return "lfu";
        case ExpertCachePolicy::BoundedLruCandidate:        return "bounded_lru_candidate";
        case ExpertCachePolicy::RecencyFrequencyHybrid:     return "recency_frequency_hybrid";
        case ExpertCachePolicy::CostAwareAdmissionEviction: return "cost_aware_admission_eviction";
        case ExpertCachePolicy::LayerAwareFairPromo:        return "layer_aware_fair_promo";
        case ExpertCachePolicy::PhaseSpecificPrefillDecode: return "phase_specific_prefill_decode";
        case ExpertCachePolicy::DomainProfileInit:          return "domain_profile_init";
        case ExpertCachePolicy::AdaptiveResidency:          return "adaptive_residency";
    }
    return "unknown";
}

// All 7 D-02 control parameters + hardware transfer-vs-compute breakeven (M*).
struct ExpertCacheControlParams {
    double   recency_weight              = 0.15; // [0.0, 1.0] (1) recency weight
    double   frequency_weight            = 0.85; // [0.0, 1.0] (1) frequency weight
    uint32_t promotion_budget_per_tok    = 2u;   // [0, 8]     (2) promotion budget
    double   layer_capacity_balance      = 1.0;  // [0.0, 1.0] (3) 0=global skew, 1=uniform fair
    double   min_profitable_reuse_m      = 6.9;  // [1.0, 64]  (4) min profitable reuse threshold
    double   admission_aggressiveness    = 1.15; // [0.5, 4.0] (5) hysteresis / margin multiplier
    uint32_t capacity_slots              = 0u;   // [0, max]   (6) target cache capacity
    double   transfer_compute_breakeven_m = 6.9; // [0.5, 128] (7) t_xfer / dt_hit breakeven
};

// Safety-clamped bounds preventing runaway churn or unstable parameter oscillation.
struct ExpertCacheControlBounds {
    uint32_t min_capacity_slots          = 0u;
    uint32_t max_capacity_slots          = 0u;
    uint32_t max_promo_budget_per_tok    = 8u;
    double   min_hysteresis              = 1.0;
    double   max_hysteresis              = 4.0;
    double   min_reuse_m                 = 1.0;
    double   max_reuse_m                 = 64.0;
    double   min_breakeven_m             = 0.5;
    double   max_breakeven_m             = 128.0;
};

inline ExpertCacheControlParams clamp_control_params(
        ExpertCacheControlParams         p,
        const ExpertCacheControlBounds & b) {
    auto clamp_d = [](double v, double lo, double hi) -> double {
        if (!std::isfinite(v)) { return lo; }
        return std::max(lo, std::min(hi, v));
    };
    p.recency_weight               = clamp_d(p.recency_weight, 0.0, 1.0);
    p.frequency_weight             = clamp_d(p.frequency_weight, 0.0, 1.0);
    if (p.recency_weight + p.frequency_weight <= 1e-6) {
        p.recency_weight   = 0.0;
        p.frequency_weight = 1.0;
    }
    p.promotion_budget_per_tok     = std::min(p.promotion_budget_per_tok, std::min(b.max_promo_budget_per_tok, 8u));
    p.layer_capacity_balance       = clamp_d(p.layer_capacity_balance, 0.0, 1.0);
    p.min_profitable_reuse_m       = clamp_d(p.min_profitable_reuse_m, b.min_reuse_m, b.max_reuse_m);
    p.admission_aggressiveness     = clamp_d(p.admission_aggressiveness, b.min_hysteresis, b.max_hysteresis);
    p.transfer_compute_breakeven_m = clamp_d(p.transfer_compute_breakeven_m, b.min_breakeven_m, b.max_breakeven_m);
    if (b.max_capacity_slots > 0u) {
        p.capacity_slots = std::max(b.min_capacity_slots, std::min(p.capacity_slots, b.max_capacity_slots));
    } else {
        p.capacity_slots = 0u;
    }
    return p;
}

struct MetaCacheOverrides {
    bool              pin_policy            = false;
    ExpertCachePolicy pinned_policy         = ExpertCachePolicy::LayerAwareFairPromo;
    bool              disable_adaptation    = false;
    bool              override_promo_budget = false;
    uint32_t          manual_promo_budget   = 2u;
    bool              override_capacity     = false;
    uint32_t          manual_capacity_slots = 0u;
    // Bounded LRU candidate requires explicit opt-in; never selected automatically as default.
    bool              allow_bounded_lru_candidate = false;
};

struct MetaCacheSignals {
    uint64_t           step                  = 0;
    bool               is_prefill_burst      = false;
    bool               has_warm_profile      = false;
    ZwaanPressureLevel host_pressure         = ZWAAN_PRESSURE_NORMAL;
    double             moe_residency_frac    = 1.0; // from ResidencySnapshot [0..1]
    double             hit_rate_window       = 0.0; // recent decode hit rate [0..1]
    double             baseline_hit_rate     = 0.0; // warm/static reference hit rate
    double             churn_evicts_per_tok  = 0.0; // recent evictions / decode token
    double             reenter_lt50_frac     = 0.0; // thrash indicator [0..1]
    double             layer_hit_spread      = 0.0; // max - min layer hit rate [0..1]
    double             t_xfer_ms             = 1.073; // measured H2D transfer latency per expert
    double             dt_hit_ms             = 0.155; // measured compute savings per hit
    double             dma_budget_ms_per_tok = 0.0; // 0 = unknown/unconstrained
    uint32_t           admitted_max_slots    = 0u;
    uint32_t           total_model_experts   = 0u;
};

struct MetaPolicyDecision {
    ExpertCachePolicy        policy         = ExpertCachePolicy::LayerAwareFairPromo;
    ExpertCacheControlParams params{};
    bool                     switched       = false;
    bool                     fallback_used  = false;
    const char *             reason         = "init_safe_default";
};

// Zero-allocation meta-adaptive controller with hysteresis, minimum dwell, and safe fallbacks.
class MetaAdaptiveExpertController {
public:
    explicit MetaAdaptiveExpertController(
            const MetaCacheOverrides &       overrides = {},
            const ExpertCacheControlBounds & bounds    = {},
            uint64_t                         min_dwell_tokens = 64u,
            double                           switch_hysteresis_margin = 0.03)
        : overrides_(overrides),
          bounds_(bounds),
          min_dwell_tokens_(std::max<uint64_t>(1u, min_dwell_tokens)),
          switch_margin_(std::clamp(switch_hysteresis_margin, 0.0, 0.5)) {
        cur_policy_ = overrides_.pin_policy
            ? overrides_.pinned_policy
            : ExpertCachePolicy::LayerAwareFairPromo;
        if (cur_policy_ == ExpertCachePolicy::BoundedLruCandidate && !overrides_.allow_bounded_lru_candidate) {
            cur_policy_ = ExpertCachePolicy::LayerAwareFairPromo;
        }
        cur_params_.capacity_slots = bounds_.max_capacity_slots;
        cur_params_ = clamp_control_params(cur_params_, bounds_);
    }

    // Pure per-window update: zero heap allocations, deterministic safe fallback.
    MetaPolicyDecision update(const MetaCacheSignals & sig) {
        MetaPolicyDecision out{};
        ExpertCacheControlBounds eff_bounds = bounds_;
        if (sig.admitted_max_slots > 0u) {
            eff_bounds.max_capacity_slots = (bounds_.max_capacity_slots > 0u)
                ? std::min(bounds_.max_capacity_slots, sig.admitted_max_slots)
                : sig.admitted_max_slots;
        }

        // Compute hardware transfer-vs-compute breakeven M* = t_xfer / dt_hit.
        const double breakeven = (std::isfinite(sig.t_xfer_ms) && std::isfinite(sig.dt_hit_ms) && sig.dt_hit_ms > 1e-6)
            ? (sig.t_xfer_ms / sig.dt_hit_ms)
            : cur_params_.transfer_compute_breakeven_m;

        // Hard safety fallback: critical host pressure stops dynamic DMA churn immediately.
        if (sig.host_pressure == ZWAAN_PRESSURE_CRITICAL) {
            ExpertCacheControlParams safe_p = cur_params_;
            safe_p.promotion_budget_per_tok = 0u;
            safe_p.capacity_slots = 0u;
            safe_p.transfer_compute_breakeven_m = breakeven;
            safe_p.min_profitable_reuse_m = breakeven;
            eff_bounds.min_capacity_slots = 0u;
            eff_bounds.max_capacity_slots = 0u;
            safe_p = clamp_control_params(safe_p, eff_bounds);
            const bool changed = (cur_policy_ != ExpertCachePolicy::StaticResidency);
            cur_policy_ = ExpertCachePolicy::StaticResidency;
            cur_params_ = safe_p;
            last_switch_step_ = sig.step;
            out.policy = cur_policy_;
            out.params = cur_params_;
            out.switched = changed;
            out.fallback_used = true;
            out.reason = "fallback_host_pressure_critical";
            return out;
        }

        // Build target params from current hardware + overrides.
        ExpertCacheControlParams p = cur_params_;
        p.transfer_compute_breakeven_m = breakeven;
        p.min_profitable_reuse_m = breakeven;
        p.capacity_slots = eff_bounds.max_capacity_slots;

        if (overrides_.override_capacity) {
            p.capacity_slots = overrides_.manual_capacity_slots;
        } else if (sig.host_pressure == ZWAAN_PRESSURE_ELEVATED) {
            p.capacity_slots = eff_bounds.max_capacity_slots;
            p.promotion_budget_per_tok = std::min<uint32_t>(p.promotion_budget_per_tok, 1u);
            p.admission_aggressiveness = std::max(p.admission_aggressiveness, 1.5);
        }

        if (overrides_.override_promo_budget) {
            p.promotion_budget_per_tok = overrides_.manual_promo_budget;
        }

        // Explicit user pin or disabled adaptation short-circuits policy switching cleanly.
        if (overrides_.pin_policy || overrides_.disable_adaptation) {
            ExpertCachePolicy target = overrides_.pin_policy ? overrides_.pinned_policy : cur_policy_;
            if (target == ExpertCachePolicy::BoundedLruCandidate && !overrides_.allow_bounded_lru_candidate) {
                target = ExpertCachePolicy::LayerAwareFairPromo;
                out.fallback_used = true;
                out.reason = "lru_candidate_blocked_fallback";
            } else {
                out.reason = overrides_.pin_policy ? "user_pinned_policy" : "adaptation_disabled";
            }
            if (target == ExpertCachePolicy::StaticResidency && !overrides_.override_promo_budget) {
                p.promotion_budget_per_tok = 0u;
            }
            cur_policy_ = target;
            cur_params_ = clamp_control_params(p, eff_bounds);
            out.policy = cur_policy_;
            out.params = cur_params_;
            out.switched = false;
            return out;
        }

        // Select best candidate policy deterministically from workload + hardware regime.
        ExpertCachePolicy cand = cur_policy_;
        const char * reason = "hold_current";

        const bool thrashing = (sig.reenter_lt50_frac > 0.65 && sig.churn_evicts_per_tok > 2.5);
        const bool extreme_pcie_cost = (breakeven >= 12.0);
        const bool domain_drop = (sig.has_warm_profile && sig.baseline_hit_rate > 0.05 &&
                                  (sig.baseline_hit_rate - sig.hit_rate_window) > switch_margin_ + 0.05);
        const bool high_skew_unfair = (sig.layer_hit_spread > 0.35);

        if (sig.is_prefill_burst) {
            cand = ExpertCachePolicy::PhaseSpecificPrefillDecode;
            p.promotion_budget_per_tok = overrides_.override_promo_budget ? overrides_.manual_promo_budget : 0u;
            reason = "prefill_freeze_decode_residency";
        } else if (extreme_pcie_cost && sig.has_warm_profile && !domain_drop) {
            cand = ExpertCachePolicy::StaticResidency;
            p.promotion_budget_per_tok = overrides_.override_promo_budget ? overrides_.manual_promo_budget : 0u;
            reason = "pcie_breakeven_favors_static";
        } else if (thrashing) {
            cand = ExpertCachePolicy::CostAwareAdmissionEviction;
            p.admission_aggressiveness = 2.0;
            p.min_profitable_reuse_m = breakeven * 1.25;
            p.promotion_budget_per_tok = overrides_.override_promo_budget ? overrides_.manual_promo_budget : 1u;
            reason = "thrash_damping_cost_aware";
        } else if (domain_drop) {
            cand = ExpertCachePolicy::RecencyFrequencyHybrid;
            p.recency_weight = 0.35;
            p.frequency_weight = 0.65;
            p.layer_capacity_balance = 1.0;
            p.admission_aggressiveness = 1.15;
            if (!overrides_.override_promo_budget) { p.promotion_budget_per_tok = 2u; }
            reason = "domain_shift_hybrid_fair";
        } else if (high_skew_unfair) {
            cand = ExpertCachePolicy::LayerAwareFairPromo;
            p.layer_capacity_balance = 1.0;
            p.recency_weight = 0.10;
            p.frequency_weight = 0.90;
            p.admission_aggressiveness = 1.15;
            if (!overrides_.override_promo_budget) { p.promotion_budget_per_tok = 2u; }
            reason = "layer_starvation_fair_rr";
        } else if (sig.moe_residency_frac < 0.70 || sig.host_pressure == ZWAAN_PRESSURE_ELEVATED) {
            cand = ExpertCachePolicy::AdaptiveResidency;
            if (!overrides_.override_promo_budget) { p.promotion_budget_per_tok = 1u; }
            p.admission_aggressiveness = 1.35;
            reason = "adaptive_host_residency_guard";
        } else if (sig.has_warm_profile) {
            cand = ExpertCachePolicy::DomainProfileInit;
            p.recency_weight = 0.10;
            p.frequency_weight = 0.90;
            p.layer_capacity_balance = 1.0;
            p.admission_aggressiveness = 1.15;
            if (!overrides_.override_promo_budget) { p.promotion_budget_per_tok = 2u; }
            reason = "warm_profile_low_churn";
        } else {
            cand = ExpertCachePolicy::LayerAwareFairPromo;
            p.recency_weight = 0.10;
            p.frequency_weight = 0.90;
            p.layer_capacity_balance = 1.0;
            p.admission_aggressiveness = 1.15;
            if (!overrides_.override_promo_budget) { p.promotion_budget_per_tok = 2u; }
            reason = "default_fair_rr";
        }

        // Enforce bounded-LRU opt-in safety rule (never auto-selected).
        if (cand == ExpertCachePolicy::BoundedLruCandidate && !overrides_.allow_bounded_lru_candidate) {
            cand = ExpertCachePolicy::LayerAwareFairPromo;
            out.fallback_used = true;
        }

        // Enforce minimum dwell tokens before switching (except urgent prefill-freeze / thrash damping).
        const bool urgent = (cand == ExpertCachePolicy::PhaseSpecificPrefillDecode) || thrashing;
        const bool dwell_ok = (sig.step >= last_switch_step_) && ((sig.step - last_switch_step_) >= min_dwell_tokens_);
        if (cand != cur_policy_ && !urgent && !dwell_ok) {
            out.policy = cur_policy_;
            out.params = clamp_control_params(cur_params_, eff_bounds);
            out.switched = false;
            out.reason = "dwell_hold";
            return out;
        }

        out.switched = (cand != cur_policy_);
        if (out.switched) {
            last_switch_step_ = sig.step;
            ++switches_;
        }
        cur_policy_ = cand;
        cur_params_ = clamp_control_params(p, eff_bounds);
        out.policy = cur_policy_;
        out.params = cur_params_;
        out.reason = reason;
        return out;
    }

    void set_capacity_bounds(const ExpertCacheControlBounds & b) {
        bounds_ = b;
        cur_params_ = clamp_control_params(cur_params_, bounds_);
    }

    ExpertCachePolicy        current_policy() const { return cur_policy_; }
    ExpertCacheControlParams current_params() const { return cur_params_; }
    uint64_t                 switch_count() const { return switches_; }

private:
    MetaCacheOverrides       overrides_{};
    ExpertCacheControlBounds bounds_{};
    uint64_t                 min_dwell_tokens_ = 64u;
    double                   switch_margin_    = 0.03;
    ExpertCachePolicy        cur_policy_       = ExpertCachePolicy::LayerAwareFairPromo;
    ExpertCacheControlParams cur_params_{};
    uint64_t                 last_switch_step_ = 0u;
    uint64_t                 switches_         = 0u;
};

} // namespace zwaan::native
