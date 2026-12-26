#pragma once
// Zwaan Bounded, Reproducible Autotuning Framework (Z10B-26 / D-05 / RFC 08).
//
// Zero llama.cpp dependencies, zero new external deps (pure C++17 SHA-256 + atomic I/O).
// Schema: "zwaan.autotune.profile.v1".
// Guarantees:
//   - Full SHA-256 hardware/driver/runtime/power/model fingerprint (never FNV-1a, no PCI PII).
//   - Bounded T0 (<=250ms, 1), T1 (<=5s, <=6), T2 (<=60s, <=16) budgets.
//   - Thermal gate (<75C CPU / <72C GPU start; >=92C CPU or GPU throttle => tainted).
//   - Non-negotiable Class 0 / 1 / 2 parity guardrails.
//   - Atomic persistence (tmp + fsync + rename), corruption quarantine (.bad), TTL & drift checks.
//   - Explicit user overrides always win; deterministic fallback on any failure.

#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

enum class AutotuneTier : uint8_t {
    Off = 0,
    T0MicroProbe,
    T1Quick,
    T2Deep,
};

enum class QualityRiskClass : uint8_t {
    Class0Scheduling = 0,
    Class1GraphLaunch,
    Class2PrecisionCodec,
};

enum class AutotuneStatus : uint8_t {
    UserOverride = 0,
    CachedProfile,
    FreshTune,
    AnalyticalFallback,
};

const char * autotune_status_name(AutotuneStatus s);
const char * quality_risk_class_name(QualityRiskClass c);

struct AutotuneGpuKey {
    std::string backend;
    std::string vendor_id;
    std::string device_id;
    std::string sm_or_gfx_arch;
    int32_t     sm_count             = 0;
    uint32_t    vram_total_bucket_mib = 0; // rounded to 512 MiB
    bool        is_unified_memory    = false;
    double      pcie_eff_gts         = 0.0;
    uint32_t    pcie_eff_width       = 0;
};

struct AutotuneHardwareFingerprint {
    std::string                 os;
    std::string                 arch;
    std::string                 cpu_brand_norm;
    int32_t                     physical_cores      = 1;
    int32_t                     logical_cores       = 1;
    int32_t                     p_core_count        = 1;
    int32_t                     e_core_count        = 0;
    int32_t                     numa_nodes          = 1;
    uint64_t                    l1d_kib             = 0;
    uint64_t                    l2_kib              = 0;
    uint64_t                    l3_kib              = 0;
    uint32_t                    isa_verified_mask   = 0;
    uint32_t                    cpuid_lied_mask     = 0;
    uint32_t                    ram_total_bucket_gib = 0; // rounded to 4 GiB
    std::string                 storage_class       = "unknown";
    std::string                 power_profile       = "unknown"; // ac_perf | ac_balanced | battery | unknown
    std::vector<AutotuneGpuKey> gpus;
};

struct AutotuneRuntimeCompat {
    std::string zwaan_version;
    uint32_t    abi_version          = 1;
    std::string abi_symbols_sha256;
    std::string ggml_commit_sha;
    std::string cpu_plugin_variant;
    bool        openmp_enabled       = false;
    std::string gpu_backend;
    std::string gpu_driver_version;
    std::string gpu_runtime_version;
    std::string compiler_crt_tag;
};

struct AutotuneWorkloadKey {
    std::string model_id_basis = "sampled_fp_v1";
    std::string model_digest;
    std::string arch_family;
    std::string task_phase     = "decode_single";
    uint32_t    ctx_bucket     = 2048;
    std::string batch_bucket   = "1";
    std::string kv_type        = "f16";
    bool        flash_attn     = true;
    bool        paged_kv       = false;
    std::string quality_mode   = "exact";
};

struct AutotuneSelectedKnobs {
    int32_t decode_threads       = 1;
    int32_t batch_threads        = 1;
    uint32_t threadpool_poll     = 5;
    bool    pin_decode_p_cores   = true;
    int32_t prefill_chunk_tokens = 256;
    bool    graph_opt            = false;
    double  op_offload_margin    = 0.06;
};

struct AutotuneKnobOverrides {
    bool has_decode_threads = false; int32_t decode_threads = 1;
    bool has_batch_threads  = false; int32_t batch_threads  = 1;
    bool has_poll           = false; uint32_t poll          = 5;
    bool has_graph_opt      = false; bool graph_opt         = false;
    bool disable_autotune   = false;
};

struct AutotuneQualityMetrics {
    QualityRiskClass risk_class    = QualityRiskClass::Class0Scheduling;
    uint32_t         nan_inf_count = 0;
    double           max_abs       = 0.0;
    double           cosine_min    = 1.0;
    double           kl_mean       = 0.0;
    double           top1_match    = 1.0;
    double           top5_overlap  = 5.0;
    double           ppl_delta_pct = 0.0;
    bool             has_ppl       = false;
    bool             needle_ok     = true;
};

struct AutotuneThermalSample {
    double cpu_temp_c           = -1.0; // <0 = unavailable
    double gpu_temp_c           = -1.0;
    bool   gpu_throttle_flag    = false;
    double gpu_clock_drop_frac  = 0.0;
};

struct AutotuneBudget {
    AutotuneTier tier           = AutotuneTier::Off;
    double       max_wall_ms    = 0.0;
    uint32_t     max_candidates = 0;
    uint64_t     max_ram_bytes  = 0;
    uint64_t     max_vram_bytes = 0;
};

struct AutotuneProfile {
    std::string                 schema_version = "zwaan.autotune.profile.v1";
    std::string                 profile_key_sha256;
    std::string                 hw_fingerprint_sha256;
    int64_t                     created_epoch_s = 0;
    int64_t                     expires_epoch_s = 0;
    AutotuneRuntimeCompat       compat;
    AutotuneWorkloadKey         workload;
    AutotuneSelectedKnobs       knobs;
    bool                        thermal_verified = false;
    double                      baseline_tok_s   = 0.0;
    double                      winner_tok_s     = 0.0;
    double                      rel_iqr          = 0.0;
    double                      delta_pct        = 0.0;
    QualityRiskClass            risk_class       = QualityRiskClass::Class0Scheduling;
    bool                        quality_passed   = false;
};

struct AutotuneDecision {
    AutotuneStatus        status = AutotuneStatus::AnalyticalFallback;
    AutotuneSelectedKnobs knobs;
    std::string           profile_key_sha256;
    std::string           fallback_reason;
    double                winning_delta_pct = 0.0;
    bool                  thermal_verified  = false;
};

// Pure C++17 FIPS 180-4 SHA-256 returning lowercase 64-hex string (zero external crypto dep).
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

// Canonical SHA-256 fingerprints (battery never collides with ac_perf; multi-GPU sorted).
std::string compute_hw_fingerprint_sha256(const AutotuneHardwareFingerprint & hw);
std::string compute_profile_key_sha256(
    const AutotuneHardwareFingerprint & hw,
    const AutotuneRuntimeCompat &       compat,
    const AutotuneWorkloadKey &         wl);

AutotuneBudget budget_for_tier(AutotuneTier tier, uint64_t avail_ram_bytes = 0);

// Thermal start gate (<75C CPU, <72C GPU) & in-tune taint check (>=92C CPU or throttle).
bool thermal_can_start_tune(const AutotuneThermalSample & s);
bool thermal_sample_tainted(const AutotuneThermalSample & s);

// Minimum win margin: max(3.0%, 200% * max_rel_iqr), doubled base (6.0%) when !thermal_verified.
double autotune_min_win_pct(double max_rel_iqr, bool thermal_verified);

// Non-negotiable fail-closed parity gate for Class 0 / 1 / 2.
bool evaluate_quality_guardrail(const AutotuneQualityMetrics & m, std::string & out_reason);

// Checks strict driver/runtime/ABI/GGML/CPU-variant/CRT compatibility.
bool check_runtime_compat_match(
    const AutotuneRuntimeCompat & expected,
    const AutotuneRuntimeCompat & stored,
    std::string &                 out_mismatch_field);

// Drift invalidation: true when >=3 consecutive clean runs dropped >20% below baseline_tok_s.
bool should_invalidate_for_drift(
    double                     baseline_tok_s,
    const std::vector<double> & recent_clean_tok_s);

// Serialization & hardened atomic file cache (tmp + fsync + rename; corrupt files quarantined to .bad).
std::string serialize_autotune_profile_json(const AutotuneProfile & p);
bool parse_autotune_profile_json(const std::string & json, AutotuneProfile & out_p, std::string & out_err);
bool save_autotune_profile_atomic(const std::string & cache_dir, const AutotuneProfile & p, std::string & out_err);
AutotuneDecision load_autotune_profile_decision(
    const std::string &                 cache_dir,
    const AutotuneHardwareFingerprint & hw,
    const AutotuneRuntimeCompat &       compat,
    const AutotuneWorkloadKey &         wl,
    const AutotuneSelectedKnobs &       analytical_default,
    const AutotuneKnobOverrides &       overrides,
    int64_t                             now_epoch_s,
    const std::vector<double> &         recent_clean_tok_s = {});

} // namespace zwaan::native
