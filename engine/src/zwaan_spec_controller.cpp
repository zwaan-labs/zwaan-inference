// Zwaan Adaptive Speculative Execution Controller & Budget Admission (Track C2).
// Pure deterministic policy optimizing committed output tokens/s (not raw acceptance rate).
// Zero libllama / libgomp / libpython dependencies.

#include "zwaan_internal_policy_abi.h"
#include "zwaan_spec_framework.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace zwaan::native::spec {

namespace {

inline double safe_tok_s(uint64_t tokens, uint64_t us) {
    if (tokens == 0 || us == 0) { return 0.0; }
    return static_cast<double>(tokens) * 1e6 / static_cast<double>(us);
}

inline double update_ema(double prev, double sample, uint64_t steps, double alpha) {
    if (steps <= 1 || prev <= 0.0) { return sample; }
    return alpha * sample + (1.0 - alpha) * prev;
}

} // namespace

SpecAdmissionResult check_draft_budget_admission(
        const SpecCapabilities &        caps,
        size_t                          max_extra_vram_bytes,
        size_t                          max_extra_ram_bytes,
        const ZwaanHostMemorySnapshot & host_mem,
        size_t                          free_vram_bytes,
        size_t                          total_vram_bytes) {
    if (caps.estimated_weight_bytes == 0 && caps.estimated_kv_bytes == 0 &&
        caps.estimated_scratch_bytes == 0) {
        return {true, {}};
    }
    const uint64_t umax = std::numeric_limits<uint64_t>::max();
    if (caps.estimated_weight_bytes > umax - caps.estimated_kv_bytes ||
        caps.estimated_weight_bytes + caps.estimated_kv_bytes > umax - caps.estimated_scratch_bytes) {
        return {false, "draft memory estimate overflow"};
    }
    const uint64_t total_need =
        caps.estimated_weight_bytes + caps.estimated_kv_bytes + caps.estimated_scratch_bytes;

    // Enforce caller-specified caps before global budget validation.
    if (caps.device_affinity == SpecDeviceAffinity::Gpu) {
        if (max_extra_vram_bytes > 0 && total_need > max_extra_vram_bytes) {
            return {false, "draft exceeds max_extra_vram_bytes cap"};
        }
    } else {
        if (max_extra_ram_bytes > 0 && total_need > max_extra_ram_bytes) {
            return {false, "draft exceeds max_extra_ram_bytes cap"};
        }
        // For backwards compatibility with v1 caps passed as max_draft_vram_bytes when host-bound.
        if (max_extra_ram_bytes == 0 && max_extra_vram_bytes > 0 && total_need > max_extra_vram_bytes) {
            return {false, "draft exceeds caller admission cap"};
        }
    }

    ZwaanResourceBudget budget{};
    budget.is_unified_memory = false;
    budget.kv_on_gpu         = (caps.device_affinity == SpecDeviceAffinity::Gpu);
    budget.recurrent_on_gpu  = false;
    if (caps.device_affinity == SpecDeviceAffinity::Gpu) {
        budget.gpu_weights_bytes = static_cast<size_t>(caps.estimated_weight_bytes);
    } else {
        budget.resident_model_weights_bytes = static_cast<size_t>(caps.estimated_weight_bytes);
    }
    budget.kv_cache_bytes          = static_cast<size_t>(caps.estimated_kv_bytes);
    budget.compute_workspace_bytes = static_cast<size_t>(caps.estimated_scratch_bytes);

    const size_t eff_free_vram = (caps.device_affinity == SpecDeviceAffinity::Gpu)
        ? (max_extra_vram_bytes > 0 ? std::min(free_vram_bytes, max_extra_vram_bytes) : free_vram_bytes)
        : free_vram_bytes;
    zwaan_policy_resource_budget_c_t bc{};
    bc.is_unified_memory            = budget.is_unified_memory ? 1u : 0u;
    bc.kv_on_gpu                    = budget.kv_on_gpu ? 1u : 0u;
    bc.recurrent_on_gpu             = budget.recurrent_on_gpu ? 1u : 0u;
    bc.file_residency_frac          = budget.file_residency_frac;
    bc.resident_model_weights_bytes = budget.resident_model_weights_bytes;
    bc.file_backed_tensor_bytes     = budget.file_backed_tensor_bytes;
    bc.gpu_weights_bytes            = budget.gpu_weights_bytes;
    bc.kv_cache_bytes               = budget.kv_cache_bytes;
    bc.recurrent_state_bytes        = budget.recurrent_state_bytes;
    bc.compute_workspace_bytes      = budget.compute_workspace_bytes;
    bc.transient_p3_arena_bytes     = budget.transient_p3_arena_bytes;
    bc.dma_staging_bytes            = budget.dma_staging_bytes;
    bc.pinned_host_bytes            = budget.pinned_host_bytes;
    bc.allocation_overhead_bytes    = budget.allocation_overhead_bytes;
    bc.os_user_reserve_bytes        = budget.os_user_reserve_bytes;

    zwaan_policy_host_mem_c_t hc{};
    hc.mem_total_bytes            = host_mem.mem_total_bytes;
    hc.mem_free_bytes             = host_mem.mem_free_bytes;
    hc.mem_available_bytes        = host_mem.mem_available_bytes;
    hc.file_cached_bytes          = host_mem.file_cached_bytes;
    hc.swap_total_bytes           = host_mem.swap_total_bytes;
    hc.swap_free_bytes            = host_mem.swap_free_bytes;
    hc.swap_breakdown_available   = host_mem.swap_breakdown_available ? 1u : 0u;
    hc.zram_swap_total_bytes      = host_mem.zram_swap_total_bytes;
    hc.zram_swap_free_bytes       = host_mem.zram_swap_free_bytes;
    hc.zram_compr_bytes           = host_mem.zram_compr_bytes;
    hc.disk_swap_total_bytes      = host_mem.disk_swap_total_bytes;
    hc.disk_swap_free_bytes       = host_mem.disk_swap_free_bytes;
    hc.proc_vmswap_bytes          = host_mem.proc_vmswap_bytes;
    hc.cgroup_limit_bytes         = host_mem.cgroup_limit_bytes;
    hc.cgroup_current_bytes       = host_mem.cgroup_current_bytes;
    hc.cgroup_inactive_file_bytes = host_mem.cgroup_inactive_file_bytes;
    hc.win_commit_limit_bytes     = host_mem.win_commit_limit_bytes;
    hc.win_commit_avail_bytes     = host_mem.win_commit_avail_bytes;
    hc.darwin_pressure_level      = host_mem.darwin_pressure_level;
    hc.psi_some_avg10             = host_mem.psi_some_avg10;
    hc.psi_full_avg10             = host_mem.psi_full_avg10;
    hc.psi_available              = host_mem.psi_available ? 1u : 0u;

    zwaan_policy_budget_validation_c_t v{};
    if (zwaan_internal_validate_resource_budget(&bc, eff_free_vram, total_vram_bytes, &hc, &v) != 0) {
        return {false, "ZwaanResourceBudget rejected draft"};
    }
    if (v.admitted == 0u) {
        return {false, v.reason ? v.reason : "ZwaanResourceBudget rejected draft"};
    }
    return {true, {}};
}

AdaptiveSpecController::AdaptiveSpecController(AdaptiveSpecConfig cfg) : cfg_(cfg) {
    if (cfg_.max_draft_tokens < 1) { cfg_.max_draft_tokens = 1; }
    if (cfg_.max_draft_tokens > 32) { cfg_.max_draft_tokens = 32; }
    if (cfg_.hysteresis_pct < 1) { cfg_.hysteresis_pct = 1; }
    if (cfg_.regression_pct < 1) { cfg_.regression_pct = 1; }
    if (cfg_.compose_gain_pct < 1) { cfg_.compose_gain_pct = 1; }
    if (cfg_.window_tokens == 0) { cfg_.window_tokens = 12; }
    if (cfg_.window_confirm == 0) { cfg_.window_confirm = 2; }
    if (cfg_.explore_interval == 0) { cfg_.explore_interval = 16; }
    if (cfg_.ema_alpha <= 0.0 || cfg_.ema_alpha > 1.0) { cfg_.ema_alpha = 0.2; }
}

void AdaptiveSpecController::set_admitted_methods(const std::vector<SpecMethodId> & methods) {
    std::vector<SpecMethodId> uniq;
    uniq.reserve(methods.size());
    for (SpecMethodId m : methods) {
        if (m == SpecMethodId::None) { continue; }
        if (std::find(uniq.begin(), uniq.end(), m) == uniq.end()) {
            uniq.push_back(m);
        }
    }
    admitted_ = std::move(uniq);
    if (cfg_.mode == ZWAAN_SPEC_MODE_FORCE) {
        const auto fm = static_cast<SpecMethodId>(cfg_.forced_method);
        if (is_allowed(fm)) {
            active_method_ = fm;
            active_k_      = cfg_.max_draft_tokens;
        } else {
            active_method_ = SpecMethodId::None;
            active_k_      = 0;
        }
    } else if (cfg_.mode == ZWAAN_SPEC_MODE_AUTO) {
        // Start with highest-priority admitted method at conservative k=min(2, max_draft_tokens).
        active_method_ = SpecMethodId::None;
        active_k_      = 0;
        for (SpecMethodId m : admitted_) {
            if (is_allowed(m)) {
                active_method_ = m;
                active_k_      = std::min<int32_t>(2, cfg_.max_draft_tokens);
                break;
            }
        }
    }
}

void AdaptiveSpecController::set_method_enabled(SpecMethodId id, bool enabled) {
    const uint32_t bit = 1u << static_cast<uint32_t>(id);
    if (enabled) { cfg_.disabled_mask &= ~bit; }
    else         { cfg_.disabled_mask |= bit; }
    if (!is_allowed(active_method_)) {
        active_method_ = SpecMethodId::None;
        active_k_      = 0;
        composition_active_ = false;
    }
}

void AdaptiveSpecController::disable_method_on_error(SpecMethodId id) {
    if (id == SpecMethodId::None) { return; }
    const uint32_t bit = 1u << static_cast<uint32_t>(id);
    if ((cfg_.disabled_mask & bit) == 0u) {
        fallback_events_++;
    }
    set_method_enabled(id, false);
}

bool AdaptiveSpecController::is_allowed(SpecMethodId m) const {
    if (m == SpecMethodId::None) { return false; }
    if ((cfg_.disabled_mask & (1u << static_cast<uint32_t>(m))) != 0u) { return false; }
    return std::find(admitted_.begin(), admitted_.end(), m) != admitted_.end();
}

double AdaptiveSpecController::bucket_ema_tok_s(SpecMethodId method, int32_t k) const {
    auto it = buckets_.find(BucketKey{static_cast<uint8_t>(method), k});
    return (it == buckets_.end()) ? 0.0 : it->second.ema_tok_s;
}

void AdaptiveSpecController::reset_runtime() {
    buckets_.clear();
    comp_stats_ = {};
    native_baseline_tps_ = 0.0;
    native_steps_ = 0;
    win_tokens_ = 0;
    win_us_ = 0;
    regress_wins_ = 0;
    switch_wins_ = 0;
    comp_wins_ = 0;
    comp_drop_wins_ = 0;
    pending_method_ = SpecMethodId::None;
    pending_k_ = 0;
    cooldown_remaining_ = 0;
    tokens_since_explore_ = 0;
    composition_active_ = false;
    method_switches_ = 0;
    fallback_events_ = 0;
    set_admitted_methods(admitted_);
}

AdaptiveDecision AdaptiveSpecController::choose(int32_t remaining_tokens, int32_t max_k_cap) {
    if (cfg_.mode == ZWAAN_SPEC_MODE_OFF || remaining_tokens <= 1 || max_k_cap <= 0) {
        return {};
    }
    const int32_t k_lim = std::min({cfg_.max_draft_tokens, max_k_cap, remaining_tokens - 1});
    if (k_lim <= 0) { return {}; }

    if (cfg_.mode == ZWAAN_SPEC_MODE_FORCE) {
        const auto fm = static_cast<SpecMethodId>(cfg_.forced_method);
        if (!is_allowed(fm)) { return {}; }
        return {fm, k_lim, false};
    }

    // Native fallback cooldown: decode at k=0 until cooldown expires.
    if (cooldown_remaining_ > 0) {
        return {SpecMethodId::None, 0, false};
    }
    // Always collect a live native baseline before entering AUTO speculation.
    if (native_steps_ < cfg_.warmup_steps) {
        return {SpecMethodId::None, 0, false};
    }

    if (!is_allowed(active_method_)) {
        for (SpecMethodId m : admitted_) {
            if (is_allowed(m)) {
                active_method_ = m;
                active_k_ = std::min<int32_t>(2, k_lim);
                break;
            }
        }
        if (!is_allowed(active_method_)) {
            return {};
        }
    }

    const int32_t clamped_k = std::max<int32_t>(1, std::min<int32_t>(active_k_, k_lim));
    // Bounded exploration: probe an adjacent k or unprobed admitted method at most once per explore_interval.
    if (tokens_since_explore_ >= cfg_.explore_interval && native_steps_ >= cfg_.warmup_steps) {
        tokens_since_explore_ = 0;
        for (SpecMethodId m : admitted_) {
            if (!is_allowed(m)) { continue; }
            const int32_t probe_k = std::min<int32_t>(2, k_lim);
            auto it = buckets_.find(BucketKey{static_cast<uint8_t>(m), probe_k});
            if (it == buckets_.end() || it->second.steps < cfg_.warmup_steps) {
                return {m, probe_k, false};
            }
        }
        if (clamped_k + 1 <= k_lim) {
            auto it_hi = buckets_.find(BucketKey{static_cast<uint8_t>(active_method_), clamped_k + 1});
            if (it_hi == buckets_.end() || it_hi->second.steps < cfg_.warmup_steps) {
                return {active_method_, clamped_k + 1, false};
            }
        }
        if (clamped_k > 1) {
            auto it_lo = buckets_.find(BucketKey{static_cast<uint8_t>(active_method_), clamped_k - 1});
            if (it_lo == buckets_.end() || it_lo->second.steps < cfg_.warmup_steps) {
                return {active_method_, clamped_k - 1, false};
            }
        }
    }

    const bool compose = cfg_.allow_composition && composition_active_ &&
        is_allowed(SpecMethodId::Ngram) && active_method_ != SpecMethodId::Ngram;
    return {active_method_, clamped_k, compose};
}

void AdaptiveSpecController::on_native_step(uint64_t emitted_tokens, uint64_t wall_us) {
    if (emitted_tokens == 0 || wall_us == 0) { return; }
    const double tps = safe_tok_s(emitted_tokens, wall_us);
    native_steps_++;
    native_baseline_tps_ = update_ema(native_baseline_tps_, tps, native_steps_, cfg_.ema_alpha);
    if (cooldown_remaining_ > 0) {
        cooldown_remaining_ = (emitted_tokens >= cooldown_remaining_)
            ? 0u : static_cast<uint32_t>(cooldown_remaining_ - emitted_tokens);
        if (cooldown_remaining_ == 0 && cfg_.mode == ZWAAN_SPEC_MODE_AUTO) {
            // Re-enter conservatively at k=1 after cooldown expires.
            for (SpecMethodId m : admitted_) {
                if (is_allowed(m)) {
                    active_method_ = m;
                    active_k_      = 1;
                    break;
                }
            }
        }
    }
    maybe_advance_window(emitted_tokens, wall_us, false, false);
}

void AdaptiveSpecController::on_spec_step(
        SpecMethodId              method,
        int32_t                   k,
        uint64_t                  accepted_tokens,
        uint64_t                  proposed_tokens,
        const StepCostTelemetry & cost,
        bool                      from_composition) {
    const uint64_t emitted = 1u + accepted_tokens;
    const uint64_t tot_us  = cost.total_us();
    const double tps       = safe_tok_s(emitted, tot_us);
    if (tps <= 0.0 || k <= 0) { return; }

    if (from_composition) {
        // Track composed performance separately so N-gram hits do not bias standalone buckets.
        comp_stats_.steps++;
        comp_stats_.accepted += accepted_tokens;
        comp_stats_.proposed += proposed_tokens;
        comp_stats_.ema_tok_s = update_ema(comp_stats_.ema_tok_s, tps, comp_stats_.steps, cfg_.ema_alpha);
    } else {
        auto & bs = buckets_[BucketKey{static_cast<uint8_t>(method), k}];
        bs.steps++;
        bs.accepted += accepted_tokens;
        bs.proposed += proposed_tokens;
        bs.ema_tok_s = update_ema(bs.ema_tok_s, tps, bs.steps, cfg_.ema_alpha);
    }

    tokens_since_explore_ += static_cast<uint32_t>(std::min<uint64_t>(emitted, 1024u));
    maybe_advance_window(emitted, tot_us, from_composition, true);
}

void AdaptiveSpecController::maybe_advance_window(
        uint64_t emitted,
        uint64_t step_us,
        bool     is_composed,
        bool     is_spec) {
    if (cfg_.mode != ZWAAN_SPEC_MODE_AUTO) { return; }
    win_tokens_ += emitted;
    win_us_     += step_us;
    if (win_tokens_ < cfg_.window_tokens) { return; }

    const double win_tps = safe_tok_s(win_tokens_, win_us_);
    win_tokens_ = 0;
    win_us_     = 0;

    // 1. Native regression fallback: if rolling committed tok/s falls >= regression_pct below baseline.
    if (is_spec && native_baseline_tps_ > 0.0 && native_steps_ >= cfg_.warmup_steps) {
        const double floor_tps = native_baseline_tps_ * (1.0 - static_cast<double>(cfg_.regression_pct) / 100.0);
        if (win_tps < floor_tps) {
            regress_wins_++;
            if (regress_wins_ >= cfg_.window_confirm) {
                active_method_      = SpecMethodId::None;
                active_k_           = 0;
                composition_active_ = false;
                cooldown_remaining_ = cfg_.fallback_cooldown;
                regress_wins_       = 0;
                switch_wins_        = 0;
                fallback_events_++;
                return;
            }
        } else {
            regress_wins_ = 0;
        }
    } else {
        regress_wins_ = 0;
    }

    // 2. Hysteresis-gated method / k switch among warmed buckets.
    const double cur_ema = bucket_ema_tok_s(active_method_, active_k_);
    SpecMethodId best_m  = active_method_;
    int32_t      best_k  = active_k_;
    double       best_tps = cur_ema;
    for (const auto & kv : buckets_) {
        const auto m = static_cast<SpecMethodId>(kv.first.method);
        if (!is_allowed(m)) { continue; }
        if (kv.second.steps < cfg_.warmup_steps) { continue; }
        if (kv.second.ema_tok_s > best_tps) {
            best_tps = kv.second.ema_tok_s;
            best_m   = m;
            best_k   = kv.first.k;
        }
    }
    const double hyst_mult = 1.0 + static_cast<double>(cfg_.hysteresis_pct) / 100.0;
    if ((best_m != active_method_ || best_k != active_k_) &&
        (cur_ema <= 0.0 || best_tps >= cur_ema * hyst_mult)) {
        if (pending_method_ == best_m && pending_k_ == best_k) {
            switch_wins_++;
        } else {
            pending_method_ = best_m;
            pending_k_      = best_k;
            switch_wins_    = 1;
        }
        if (switch_wins_ >= cfg_.window_confirm) {
            if (active_method_ != best_m) { method_switches_++; }
            active_method_ = best_m;
            active_k_      = best_k;
            switch_wins_   = 0;
        }
    } else {
        switch_wins_    = 0;
        pending_method_ = SpecMethodId::None;
        pending_k_      = 0;
    }

    // 3. Composition gate: enable Ngram+primary cascade ONLY on verified net gain >= compose_gain_pct.
    if (cfg_.allow_composition && comp_stats_.steps >= cfg_.warmup_steps && best_tps > 0.0) {
        const double gain_mult = 1.0 + static_cast<double>(cfg_.compose_gain_pct) / 100.0;
        if (comp_stats_.ema_tok_s >= best_tps * gain_mult) {
            comp_wins_++;
            comp_drop_wins_ = 0;
            if (!composition_active_ && comp_wins_ >= cfg_.window_confirm) {
                composition_active_ = true;
                comp_wins_ = 0;
            }
        } else if (is_composed && comp_stats_.ema_tok_s < best_tps) {
            comp_drop_wins_++;
            comp_wins_ = 0;
            if (composition_active_ && comp_drop_wins_ >= cfg_.window_confirm) {
                composition_active_ = false;
                comp_drop_wins_ = 0;
            }
        } else {
            comp_wins_ = 0;
            comp_drop_wins_ = 0;
        }
    }
}

} // namespace zwaan::native::spec
