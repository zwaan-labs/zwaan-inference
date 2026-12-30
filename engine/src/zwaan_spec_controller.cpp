// Thin C++ RAII adapter over canonical Rust `zwaan-engine-core::spec_policy` (R4c).
// Zero libllama / libgomp / libpython dependencies.

#include "zwaan_internal_spec_abi.h"
#include "zwaan_spec_framework.h"

namespace zwaan::native::spec {

SpecAdmissionResult check_draft_budget_admission(
        const SpecCapabilities &        caps,
        size_t                          max_extra_vram_bytes,
        size_t                          max_extra_ram_bytes,
        const ZwaanHostMemorySnapshot & host_mem,
        size_t                          free_vram_bytes,
        size_t                          total_vram_bytes) {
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

    char err_buf[256]{};
    const uint8_t ok = zwaan_internal_spec_check_draft_budget_admission(
        static_cast<uint8_t>(caps.device_affinity),
        caps.estimated_weight_bytes,
        caps.estimated_kv_bytes,
        caps.estimated_scratch_bytes,
        static_cast<uint64_t>(max_extra_vram_bytes),
        static_cast<uint64_t>(max_extra_ram_bytes),
        &hc,
        static_cast<uint64_t>(free_vram_bytes),
        static_cast<uint64_t>(total_vram_bytes),
        err_buf,
        sizeof(err_buf));
    if (ok != 0u) {
        return {true, {}};
    }
    return {false, err_buf[0] ? err_buf : "ZwaanResourceBudget rejected draft"};
}

AdaptiveSpecController::AdaptiveSpecController(AdaptiveSpecConfig cfg) {
    zwaan_internal_spec_ctrl_cfg_t c{};
    c.mode              = cfg.mode;
    c.forced_method     = cfg.forced_method;
    c.disabled_mask     = cfg.disabled_mask;
    c.max_draft_tokens  = cfg.max_draft_tokens;
    c.hysteresis_pct    = cfg.hysteresis_pct;
    c.regression_pct    = cfg.regression_pct;
    c.compose_gain_pct  = cfg.compose_gain_pct;
    c.window_tokens     = cfg.window_tokens;
    c.window_confirm    = cfg.window_confirm;
    c.explore_interval  = cfg.explore_interval;
    c.fallback_cooldown = cfg.fallback_cooldown;
    c.warmup_steps      = cfg.warmup_steps;
    c.ema_alpha         = cfg.ema_alpha;
    c.allow_composition = cfg.allow_composition ? 1u : 0u;
    handle_ = zwaan_internal_spec_ctrl_new(&c);
}

AdaptiveSpecController::~AdaptiveSpecController() {
    if (handle_) {
        zwaan_internal_spec_ctrl_free(handle_);
        handle_ = nullptr;
    }
}

AdaptiveSpecController::AdaptiveSpecController(AdaptiveSpecController && other) noexcept
    : handle_(other.handle_) {
    other.handle_ = nullptr;
}

AdaptiveSpecController & AdaptiveSpecController::operator=(AdaptiveSpecController && other) noexcept {
    if (this != &other) {
        if (handle_) { zwaan_internal_spec_ctrl_free(handle_); }
        handle_ = other.handle_;
        other.handle_ = nullptr;
    }
    return *this;
}

void AdaptiveSpecController::set_admitted_methods(const std::vector<SpecMethodId> & methods) {
    std::vector<uint8_t> raw;
    raw.reserve(methods.size());
    for (SpecMethodId m : methods) {
        raw.push_back(static_cast<uint8_t>(m));
    }
    zwaan_internal_spec_ctrl_set_admitted(handle_, raw.data(), raw.size());
}

void AdaptiveSpecController::set_method_enabled(SpecMethodId id, bool enabled) {
    zwaan_internal_spec_ctrl_set_enabled(handle_, static_cast<uint8_t>(id), enabled ? 1u : 0u);
}

void AdaptiveSpecController::disable_method_on_error(SpecMethodId id) {
    zwaan_internal_spec_ctrl_disable_on_error(handle_, static_cast<uint8_t>(id));
}

bool AdaptiveSpecController::is_allowed(SpecMethodId m) const {
    return zwaan_internal_spec_ctrl_is_allowed(handle_, static_cast<uint8_t>(m)) != 0u;
}

AdaptiveDecision AdaptiveSpecController::choose(int32_t remaining_tokens, int32_t max_k_cap) {
    const auto d = zwaan_internal_spec_ctrl_choose(handle_, remaining_tokens, max_k_cap);
    return AdaptiveDecision{static_cast<SpecMethodId>(d.method), d.k, d.compose_ngram_first != 0u};
}

void AdaptiveSpecController::on_native_step(uint64_t emitted_tokens, uint64_t wall_us) {
    zwaan_internal_spec_ctrl_on_native_step(handle_, emitted_tokens, wall_us);
}

void AdaptiveSpecController::on_spec_step(
        SpecMethodId              method,
        int32_t                   k,
        uint64_t                  accepted_tokens,
        uint64_t                  proposed_tokens,
        const StepCostTelemetry & cost,
        bool                      from_composition) {
    zwaan_internal_spec_cost_t c{};
    c.draft_us    = cost.draft_us;
    c.verify_us   = cost.verify_us;
    c.rollback_us = cost.rollback_us;
    c.xfer_us     = cost.xfer_us;
    c.sched_us    = cost.sched_us;
    zwaan_internal_spec_ctrl_on_spec_step(
        handle_, static_cast<uint8_t>(method), k, accepted_tokens, proposed_tokens,
        &c, from_composition ? 1u : 0u);
}

double AdaptiveSpecController::bucket_ema_tok_s(SpecMethodId method, int32_t k) const {
    return zwaan_internal_spec_ctrl_bucket_ema(handle_, static_cast<uint8_t>(method), k);
}

double AdaptiveSpecController::native_baseline_tok_s() const {
    double v = 0.0;
    zwaan_internal_spec_ctrl_stats(handle_, &v, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    return v;
}

uint64_t AdaptiveSpecController::method_switches() const {
    uint64_t v = 0;
    zwaan_internal_spec_ctrl_stats(handle_, nullptr, &v, nullptr, nullptr, nullptr, nullptr, nullptr);
    return v;
}

uint64_t AdaptiveSpecController::fallback_events() const {
    uint64_t v = 0;
    zwaan_internal_spec_ctrl_stats(handle_, nullptr, nullptr, &v, nullptr, nullptr, nullptr, nullptr);
    return v;
}

bool AdaptiveSpecController::in_fallback_cooldown() const {
    uint8_t v = 0;
    zwaan_internal_spec_ctrl_stats(handle_, nullptr, nullptr, nullptr, &v, nullptr, nullptr, nullptr);
    return v != 0u;
}

bool AdaptiveSpecController::composition_active() const {
    uint8_t v = 0;
    zwaan_internal_spec_ctrl_stats(handle_, nullptr, nullptr, nullptr, nullptr, &v, nullptr, nullptr);
    return v != 0u;
}

SpecMethodId AdaptiveSpecController::active_method() const {
    uint8_t v = 0;
    zwaan_internal_spec_ctrl_stats(handle_, nullptr, nullptr, nullptr, nullptr, nullptr, &v, nullptr);
    return static_cast<SpecMethodId>(v);
}

int32_t AdaptiveSpecController::active_k() const {
    int32_t v = 0;
    zwaan_internal_spec_ctrl_stats(handle_, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &v);
    return v;
}

void AdaptiveSpecController::reset_runtime() {
    zwaan_internal_spec_ctrl_reset_runtime(handle_);
}

} // namespace zwaan::native::spec
