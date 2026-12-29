// Zwaan Bounded, Reproducible Autotuning Framework implementation (Z10B-26 / D-05 / RFC 08).
// Pure C++17 stdlib (embedded SHA-256, atomic tmp+fsync+rename, zero new dependencies).

#include "zwaan_autotune.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <unistd.h>
#endif

namespace zwaan::native {

namespace {

// Compact FIPS 180-4 SHA-256 (zero external OpenSSL dependency).
inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

bool extract_json_string(const std::string & j, const std::string & key, std::string & out) {
    const std::string pat = "\"" + key + "\":\"";
    const size_t pos = j.find(pat);
    if (pos == std::string::npos) { return false; }
    size_t i = pos + pat.size();
    std::string v;
    while (i < j.size()) {
        const char c = j[i++];
        if (c == '"') { out = std::move(v); return true; }
        if (c == '\\' && i < j.size()) {
            const char e = j[i++];
            if (e == '"' || e == '\\' || e == '/') { v.push_back(e); }
            else if (e == 'n') { v.push_back('\n'); }
            else if (e == 'r') { v.push_back('\r'); }
            else if (e == 't') { v.push_back('\t'); }
            else { return false; }
        } else {
            v.push_back(c);
        }
    }
    return false;
}

bool extract_json_token(const std::string & j, const std::string & key, std::string & out) {
    const std::string pat = "\"" + key + "\":";
    const size_t pos = j.find(pat);
    if (pos == std::string::npos) { return false; }
    size_t i = pos + pat.size();
    while (i < j.size() && (j[i] == ' ' || j[i] == '\t')) { ++i; }
    if (i >= j.size() || j[i] == '"') { return false; }
    size_t end = i;
    while (end < j.size() && j[end] != ',' && j[end] != '}' && j[end] != ']' && j[end] != '\n' && j[end] != '\r') {
        ++end;
    }
    out = j.substr(i, end - i);
    return !out.empty();
}

bool extract_json_bool(const std::string & j, const std::string & key, bool & out) {
    std::string tok;
    if (!extract_json_token(j, key, tok)) { return false; }
    if (tok == "true")  { out = true;  return true; }
    if (tok == "false") { out = false; return true; }
    return false;
}

bool extract_json_i64(const std::string & j, const std::string & key, int64_t & out) {
    std::string tok;
    if (!extract_json_token(j, key, tok)) { return false; }
    char * end = nullptr;
    const long long v = std::strtoll(tok.c_str(), &end, 10);
    if (end == tok.c_str() || *end != '\0') { return false; }
    out = static_cast<int64_t>(v);
    return true;
}

bool extract_json_f64(const std::string & j, const std::string & key, double & out) {
    std::string tok;
    if (!extract_json_token(j, key, tok)) { return false; }
    char * end = nullptr;
    const double v = std::strtod(tok.c_str(), &end);
    if (end == tok.c_str() || *end != '\0' || !std::isfinite(v)) { return false; }
    out = v;
    return true;
}

void apply_knob_overrides(AutotuneSelectedKnobs & k, const AutotuneKnobOverrides & ov) {
    if (ov.has_decode_threads) { k.decode_threads = ov.decode_threads; }
    if (ov.has_batch_threads)  { k.batch_threads  = ov.batch_threads; }
    if (ov.has_poll)           { k.threadpool_poll = ov.poll; }
    if (ov.has_graph_opt)      { k.graph_opt      = ov.graph_opt; }
}

} // namespace

const char * autotune_status_name(AutotuneStatus s) {
    switch (s) {
        case AutotuneStatus::UserOverride:       return "user_override";
        case AutotuneStatus::CachedProfile:      return "cached_profile";
        case AutotuneStatus::FreshTune:          return "fresh_tune";
        case AutotuneStatus::AnalyticalFallback: return "analytical_fallback";
    }
    return "unknown";
}

const char * quality_risk_class_name(QualityRiskClass c) {
    switch (c) {
        case QualityRiskClass::Class0Scheduling:     return "class_0";
        case QualityRiskClass::Class1GraphLaunch:    return "class_1";
        case QualityRiskClass::Class2PrecisionCodec: return "class_2";
    }
    return "unknown";
}

std::string sha256_hex(const void * data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const auto * src = static_cast<const uint8_t *>(data);
    std::vector<uint8_t> msg(src, src + len);
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) { msg.push_back(0u); }
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
    }
    uint32_t w[64]{};
    for (size_t off = 0; off < msg.size(); off += 64u) {
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[off + i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(msg[off + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> ((7 - j) * 4)) & 0xFu];
        }
    }
    return out;
}

std::string sha256_hex(const std::string & text) {
    return sha256_hex(text.data(), text.size());
}

std::string compute_hw_fingerprint_sha256(const AutotuneHardwareFingerprint & hw) {
    std::vector<AutotuneGpuKey> gpus = hw.gpus;
    std::sort(gpus.begin(), gpus.end(), [](const AutotuneGpuKey & a, const AutotuneGpuKey & b) {
        if (a.backend != b.backend) return a.backend < b.backend;
        if (a.vendor_id != b.vendor_id) return a.vendor_id < b.vendor_id;
        if (a.device_id != b.device_id) return a.device_id < b.device_id;
        return a.vram_total_bucket_mib < b.vram_total_bucket_mib;
    });
    std::ostringstream oss;
    oss << "{\"arch\":\"" << json_escape(hw.arch) << "\""
        << ",\"brand\":\"" << json_escape(hw.cpu_brand_norm) << "\""
        << ",\"e_cores\":" << hw.e_core_count
        << ",\"gpus\":[";
    for (size_t i = 0; i < gpus.size(); ++i) {
        if (i > 0) { oss << ","; }
        oss << "{\"arch\":\"" << json_escape(gpus[i].sm_or_gfx_arch) << "\""
            << ",\"be\":\"" << json_escape(gpus[i].backend) << "\""
            << ",\"dev\":\"" << json_escape(gpus[i].device_id) << "\""
            << ",\"gts\":" << std::fixed << std::setprecision(1) << gpus[i].pcie_eff_gts
            << ",\"sms\":" << gpus[i].sm_count
            << ",\"uma\":" << (gpus[i].is_unified_memory ? "true" : "false")
            << ",\"ven\":\"" << json_escape(gpus[i].vendor_id) << "\""
            << ",\"vram\":" << gpus[i].vram_total_bucket_mib
            << ",\"w\":" << gpus[i].pcie_eff_width << "}";
    }
    oss << "],\"isa\":" << hw.isa_verified_mask
        << ",\"l1\":" << hw.l1d_kib << ",\"l2\":" << hw.l2_kib << ",\"l3\":" << hw.l3_kib
        << ",\"lied\":" << hw.cpuid_lied_mask
        << ",\"log\":" << hw.logical_cores
        << ",\"numa\":" << hw.numa_nodes
        << ",\"os\":\"" << json_escape(hw.os) << "\""
        << ",\"p_cores\":" << hw.p_core_count
        << ",\"phys\":" << hw.physical_cores
        << ",\"power\":\"" << json_escape(hw.power_profile) << "\""
        << ",\"ram\":" << hw.ram_total_bucket_gib
        << ",\"storage\":\"" << json_escape(hw.storage_class) << "\"}";
    return sha256_hex(oss.str());
}

std::string compute_profile_key_sha256(
        const AutotuneHardwareFingerprint & hw,
        const AutotuneRuntimeCompat &       compat,
        const AutotuneWorkloadKey &         wl) {
    std::ostringstream oss;
    oss << "{\"abi\":" << compat.abi_version
        << ",\"arch\":\"" << json_escape(wl.arch_family) << "\""
        << ",\"batch\":\"" << json_escape(wl.batch_bucket) << "\""
        << ",\"crt\":\"" << json_escape(compat.compiler_crt_tag) << "\""
        << ",\"ctx\":" << wl.ctx_bucket
        << ",\"drv\":\"" << json_escape(compat.gpu_driver_version) << "\""
        << ",\"fa\":" << (wl.flash_attn ? "true" : "false")
        << ",\"ggml\":\"" << json_escape(compat.ggml_commit_sha) << "\""
        << ",\"hw\":\"" << compute_hw_fingerprint_sha256(hw) << "\""
        << ",\"kv\":\"" << json_escape(wl.kv_type) << "\""
        << ",\"model\":\"" << json_escape(wl.model_digest) << "\""
        << ",\"paged\":" << (wl.paged_kv ? "true" : "false")
        << ",\"phase\":\"" << json_escape(wl.task_phase) << "\""
        << ",\"qmode\":\"" << json_escape(wl.quality_mode) << "\""
        << ",\"rt\":\"" << json_escape(compat.gpu_runtime_version) << "\""
        << ",\"var\":\"" << json_escape(compat.cpu_plugin_variant) << "\""
        << ",\"zv\":\"" << json_escape(compat.zwaan_version) << "\"}";
    return sha256_hex(oss.str());
}

AutotuneBudget budget_for_tier(AutotuneTier tier, uint64_t avail_ram_bytes) {
    const uint64_t t0_ram_cap = (avail_ram_bytes > 0)
        ? std::min<uint64_t>(256ULL << 20, avail_ram_bytes / 8ULL)
        : (256ULL << 20);
    switch (tier) {
        case AutotuneTier::Off:          return {tier, 0.0, 0, 0, 0};
        case AutotuneTier::T0MicroProbe: return {tier, 250.0, 1, t0_ram_cap, 32ULL << 20};
        case AutotuneTier::T1Quick:      return {tier, 5000.0, 6, t0_ram_cap, 32ULL << 20};
        case AutotuneTier::T2Deep:       return {tier, 60000.0, 16, t0_ram_cap, 32ULL << 20};
    }
    return {AutotuneTier::Off, 0.0, 0, 0, 0};
}

bool thermal_can_start_tune(const AutotuneThermalSample & s) {
    if (s.cpu_temp_c >= 0.0 && s.cpu_temp_c >= 75.0) { return false; }
    if (s.gpu_temp_c >= 0.0 && s.gpu_temp_c >= 72.0) { return false; }
    if (s.gpu_throttle_flag) { return false; }
    return true;
}

bool thermal_sample_tainted(const AutotuneThermalSample & s) {
    if (s.cpu_temp_c >= 92.0) { return true; }
    if (s.gpu_temp_c >= 92.0) { return true; }
    if (s.gpu_throttle_flag) { return true; }
    if (s.gpu_clock_drop_frac > 0.10) { return true; }
    return false;
}

double autotune_min_win_pct(double max_rel_iqr, bool thermal_verified) {
    const double base_pct = thermal_verified ? 3.0 : 6.0;
    const double noise_pct = 200.0 * std::clamp(max_rel_iqr, 0.0, 1.0);
    return std::max(base_pct, noise_pct);
}

bool evaluate_quality_guardrail(const AutotuneQualityMetrics & m, std::string & out_reason) {
    if (m.nan_inf_count > 0) {
        out_reason = "quality_nan_inf_detected";
        return false;
    }
    switch (m.risk_class) {
        case QualityRiskClass::Class0Scheduling:
            if (m.max_abs == 0.0 && m.cosine_min == 1.0 && m.kl_mean == 0.0) { return true; }
            out_reason = "class_0_bit_exact_parity_failed";
            return false;
        case QualityRiskClass::Class1GraphLaunch:
            if (m.cosine_min >= 0.9999 && m.kl_mean <= 0.001 &&
                m.top1_match >= 0.99 && m.top5_overlap >= 4.9) { return true; }
            out_reason = "class_1_parity_failed";
            return false;
        case QualityRiskClass::Class2PrecisionCodec:
            if (m.cosine_min >= 0.995 && m.kl_mean <= 0.025 &&
                (!m.has_ppl || m.ppl_delta_pct <= 4.0) &&
                m.top1_match >= 0.90 && m.needle_ok) { return true; }
            out_reason = "class_2_precision_guardrail_failed";
            return false;
    }
    out_reason = "unknown_risk_class";
    return false;
}

bool check_runtime_compat_match(
        const AutotuneRuntimeCompat & expected,
        const AutotuneRuntimeCompat & stored,
        std::string &                 out_mismatch_field) {
    if (expected.zwaan_version != stored.zwaan_version) { out_mismatch_field = "zwaan_version"; return false; }
    if (expected.abi_version != stored.abi_version) { out_mismatch_field = "abi_version"; return false; }
    if (expected.abi_symbols_sha256 != stored.abi_symbols_sha256) { out_mismatch_field = "abi_symbols_sha256"; return false; }
    if (expected.ggml_commit_sha != stored.ggml_commit_sha) { out_mismatch_field = "ggml_commit_sha"; return false; }
    if (expected.cpu_plugin_variant != stored.cpu_plugin_variant) { out_mismatch_field = "cpu_plugin_variant"; return false; }
    if (expected.openmp_enabled != stored.openmp_enabled) { out_mismatch_field = "openmp_enabled"; return false; }
    if (expected.gpu_backend != stored.gpu_backend) { out_mismatch_field = "gpu_backend"; return false; }
    if (expected.gpu_driver_version != stored.gpu_driver_version) { out_mismatch_field = "gpu_driver_version"; return false; }
    if (expected.gpu_runtime_version != stored.gpu_runtime_version) { out_mismatch_field = "gpu_runtime_version"; return false; }
    if (expected.compiler_crt_tag != stored.compiler_crt_tag) { out_mismatch_field = "compiler_crt_tag"; return false; }
    return true;
}

bool should_invalidate_for_drift(double baseline_tok_s, const std::vector<double> & recent_clean_tok_s) {
    if (baseline_tok_s <= 0.0 || recent_clean_tok_s.size() < 3) { return false; }
    const size_t start = recent_clean_tok_s.size() - 3;
    for (size_t i = start; i < recent_clean_tok_s.size(); ++i) {
        if (recent_clean_tok_s[i] >= baseline_tok_s * 0.80) { return false; }
    }
    return true;
}

std::string serialize_autotune_profile_json(const AutotuneProfile & p) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{"
        << "\"schema_version\":\"" << json_escape(p.schema_version) << "\","
        << "\"profile_key_sha256\":\"" << json_escape(p.profile_key_sha256) << "\","
        << "\"hw_fingerprint_sha256\":\"" << json_escape(p.hw_fingerprint_sha256) << "\","
        << "\"created_epoch_s\":" << p.created_epoch_s << ","
        << "\"expires_epoch_s\":" << p.expires_epoch_s << ","
        << "\"zwaan_version\":\"" << json_escape(p.compat.zwaan_version) << "\","
        << "\"abi_version\":" << p.compat.abi_version << ","
        << "\"abi_symbols_sha256\":\"" << json_escape(p.compat.abi_symbols_sha256) << "\","
        << "\"ggml_commit_sha\":\"" << json_escape(p.compat.ggml_commit_sha) << "\","
        << "\"cpu_plugin_variant\":\"" << json_escape(p.compat.cpu_plugin_variant) << "\","
        << "\"openmp_enabled\":" << (p.compat.openmp_enabled ? "true" : "false") << ","
        << "\"gpu_backend\":\"" << json_escape(p.compat.gpu_backend) << "\","
        << "\"gpu_driver_version\":\"" << json_escape(p.compat.gpu_driver_version) << "\","
        << "\"gpu_runtime_version\":\"" << json_escape(p.compat.gpu_runtime_version) << "\","
        << "\"compiler_crt_tag\":\"" << json_escape(p.compat.compiler_crt_tag) << "\","
        << "\"decode_threads\":" << p.knobs.decode_threads << ","
        << "\"batch_threads\":" << p.knobs.batch_threads << ","
        << "\"threadpool_poll\":" << p.knobs.threadpool_poll << ","
        << "\"pin_decode_p_cores\":" << (p.knobs.pin_decode_p_cores ? "true" : "false") << ","
        << "\"prefill_chunk_tokens\":" << p.knobs.prefill_chunk_tokens << ","
        << "\"graph_opt\":" << (p.knobs.graph_opt ? "true" : "false") << ","
        << "\"op_offload_margin\":" << p.knobs.op_offload_margin << ","
        << "\"thermal_verified\":" << (p.thermal_verified ? "true" : "false") << ","
        << "\"baseline_tok_s\":" << p.baseline_tok_s << ","
        << "\"winner_tok_s\":" << p.winner_tok_s << ","
        << "\"rel_iqr\":" << p.rel_iqr << ","
        << "\"delta_pct\":" << p.delta_pct << ","
        << "\"risk_class\":\"" << quality_risk_class_name(p.risk_class) << "\","
        << "\"quality_passed\":" << (p.quality_passed ? "true" : "false")
        << "}";
    return oss.str();
}

bool parse_autotune_profile_json(const std::string & j, AutotuneProfile & out_p, std::string & out_err) {
    out_p = AutotuneProfile{};
    if (j.size() < 2 || j.front() != '{' || j.back() != '}') {
        out_err = "profile_json_not_object";
        return false;
    }
    int64_t iv = 0;
    std::string rc;
    if (!extract_json_string(j, "schema_version", out_p.schema_version) ||
        !extract_json_string(j, "profile_key_sha256", out_p.profile_key_sha256) ||
        !extract_json_string(j, "hw_fingerprint_sha256", out_p.hw_fingerprint_sha256) ||
        !extract_json_i64(j, "created_epoch_s", out_p.created_epoch_s) ||
        !extract_json_i64(j, "expires_epoch_s", out_p.expires_epoch_s) ||
        !extract_json_string(j, "zwaan_version", out_p.compat.zwaan_version) ||
        !extract_json_i64(j, "abi_version", iv) ||
        !extract_json_string(j, "abi_symbols_sha256", out_p.compat.abi_symbols_sha256) ||
        !extract_json_string(j, "ggml_commit_sha", out_p.compat.ggml_commit_sha) ||
        !extract_json_string(j, "cpu_plugin_variant", out_p.compat.cpu_plugin_variant) ||
        !extract_json_bool(j, "openmp_enabled", out_p.compat.openmp_enabled) ||
        !extract_json_string(j, "gpu_backend", out_p.compat.gpu_backend) ||
        !extract_json_string(j, "gpu_driver_version", out_p.compat.gpu_driver_version) ||
        !extract_json_string(j, "gpu_runtime_version", out_p.compat.gpu_runtime_version) ||
        !extract_json_string(j, "compiler_crt_tag", out_p.compat.compiler_crt_tag)) {
        out_err = "profile_missing_required_fields";
        return false;
    }
    out_p.compat.abi_version = static_cast<uint32_t>(std::max<int64_t>(0, iv));
    if (!extract_json_i64(j, "decode_threads", iv)) { out_err = "missing_decode_threads"; return false; }
    out_p.knobs.decode_threads = static_cast<int32_t>(iv);
    if (!extract_json_i64(j, "batch_threads", iv)) { out_err = "missing_batch_threads"; return false; }
    out_p.knobs.batch_threads = static_cast<int32_t>(iv);
    if (!extract_json_i64(j, "threadpool_poll", iv)) { out_err = "missing_threadpool_poll"; return false; }
    out_p.knobs.threadpool_poll = static_cast<uint32_t>(std::max<int64_t>(0, iv));
    if (!extract_json_bool(j, "pin_decode_p_cores", out_p.knobs.pin_decode_p_cores) ||
        !extract_json_i64(j, "prefill_chunk_tokens", iv) ||
        !extract_json_bool(j, "graph_opt", out_p.knobs.graph_opt) ||
        !extract_json_f64(j, "op_offload_margin", out_p.knobs.op_offload_margin) ||
        !extract_json_bool(j, "thermal_verified", out_p.thermal_verified) ||
        !extract_json_f64(j, "baseline_tok_s", out_p.baseline_tok_s) ||
        !extract_json_f64(j, "winner_tok_s", out_p.winner_tok_s) ||
        !extract_json_f64(j, "rel_iqr", out_p.rel_iqr) ||
        !extract_json_f64(j, "delta_pct", out_p.delta_pct) ||
        !extract_json_string(j, "risk_class", rc) ||
        !extract_json_bool(j, "quality_passed", out_p.quality_passed)) {
        out_err = "profile_missing_knob_or_quality_fields";
        return false;
    }
    out_p.knobs.prefill_chunk_tokens = static_cast<int32_t>(iv);
    if (rc == "class_0")      { out_p.risk_class = QualityRiskClass::Class0Scheduling; }
    else if (rc == "class_1") { out_p.risk_class = QualityRiskClass::Class1GraphLaunch; }
    else if (rc == "class_2") { out_p.risk_class = QualityRiskClass::Class2PrecisionCodec; }
    else { out_err = "invalid_risk_class"; return false; }
    return true;
}

bool save_autotune_profile_atomic(const std::string & cache_dir, const AutotuneProfile & p, std::string & out_err) {
    if (cache_dir.empty() || p.profile_key_sha256.size() != 64) {
        out_err = "invalid_cache_dir_or_profile_key";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    if (ec) { out_err = "mkdir_failed: " + ec.message(); return false; }
    const std::string final_path = (std::filesystem::path(cache_dir) / (p.profile_key_sha256 + ".json")).string();
    const std::string tmp_path = final_path + ".tmp";
    const std::string payload = serialize_autotune_profile_json(p);
#if !defined(_WIN32)
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { out_err = "open_tmp_failed"; return false; }
    size_t off = 0;
    while (off < payload.size()) {
        const ssize_t w = ::write(fd, payload.data() + off, payload.size() - off);
        if (w <= 0) { ::close(fd); ::unlink(tmp_path.c_str()); out_err = "write_tmp_failed"; return false; }
        off += static_cast<size_t>(w);
    }
    (void) ::fsync(fd);
    ::close(fd);
#else
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f.good()) { out_err = "open_tmp_failed"; return false; }
    f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    f.flush();
    if (!f.good()) { out_err = "write_tmp_failed"; return false; }
    f.close();
#endif
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        out_err = "rename_failed";
        return false;
    }
    return true;
}

AutotuneDecision load_autotune_profile_decision(
        const std::string &                 cache_dir,
        const AutotuneHardwareFingerprint & hw,
        const AutotuneRuntimeCompat &       compat,
        const AutotuneWorkloadKey &         wl,
        const AutotuneSelectedKnobs &       analytical_default,
        const AutotuneKnobOverrides &       overrides,
        int64_t                             now_epoch_s,
        const std::vector<double> &         recent_clean_tok_s) {
    AutotuneDecision dec{};
    dec.knobs = analytical_default;
    apply_knob_overrides(dec.knobs, overrides);
    dec.profile_key_sha256 = compute_profile_key_sha256(hw, compat, wl);

    if (overrides.disable_autotune) {
        dec.status = AutotuneStatus::UserOverride;
        dec.fallback_reason = "autotune_disabled_by_user";
        return dec;
    }
    const std::filesystem::path path = std::filesystem::path(cache_dir) / (dec.profile_key_sha256 + ".json");
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "cache_miss";
        return dec;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) {
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "cache_read_error";
        return dec;
    }
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    f.close();

    AutotuneProfile p{};
    std::string perr;
    if (!parse_autotune_profile_json(raw, p, perr)) {
        std::filesystem::rename(path, path.string() + ".bad", ec);
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "corrupt_profile_quarantined:" + perr;
        return dec;
    }
    if (p.schema_version != "zwaan.autotune.profile.v1") {
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "schema_version_mismatch";
        return dec;
    }
    if (p.profile_key_sha256 != dec.profile_key_sha256) {
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "profile_key_mismatch";
        return dec;
    }
    std::string mismatch;
    if (!check_runtime_compat_match(compat, p.compat, mismatch)) {
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "runtime_compat_mismatch:" + mismatch;
        return dec;
    }
    if (p.expires_epoch_s > 0 && now_epoch_s > p.expires_epoch_s) {
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "profile_ttl_expired";
        return dec;
    }
    if (!p.quality_passed) {
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "quality_guardrail_not_passed";
        return dec;
    }
    if (should_invalidate_for_drift(p.baseline_tok_s, recent_clean_tok_s)) {
        dec.status = AutotuneStatus::AnalyticalFallback;
        dec.fallback_reason = "drift_revalidation_needed";
        return dec;
    }
    dec.status            = AutotuneStatus::CachedProfile;
    dec.knobs             = p.knobs;
    apply_knob_overrides(dec.knobs, overrides);
    dec.winning_delta_pct = p.delta_pct;
    dec.thermal_verified  = p.thermal_verified;
    return dec;
}

} // namespace zwaan::native
