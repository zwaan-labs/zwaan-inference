//! Bounded, reproducible autotuning policy & atomic profile cache
//! (ported from `zwaan_autotune.cpp`, schema `"zwaan.autotune.profile.v1"`).
//!
//! Uses pure stdlib FIPS 180-4 SHA-256 (zero external crypto crates).

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const AUTOTUNE_SCHEMA_VERSION: &str = "zwaan.autotune.profile.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AutotuneTier {
    #[default]
    Off,
    T0MicroProbe,
    T1Quick,
    T2Deep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum QualityRiskClass {
    #[default]
    #[serde(rename = "class_0")]
    Class0Scheduling,
    #[serde(rename = "class_1")]
    Class1GraphLaunch,
    #[serde(rename = "class_2")]
    Class2PrecisionCodec,
}

impl QualityRiskClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Class0Scheduling => "class_0",
            Self::Class1GraphLaunch => "class_1",
            Self::Class2PrecisionCodec => "class_2",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AutotuneStatus {
    UserOverride,
    CachedProfile,
    FreshTune,
    #[default]
    AnalyticalFallback,
}

impl AutotuneStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UserOverride => "user_override",
            Self::CachedProfile => "cached_profile",
            Self::FreshTune => "fresh_tune",
            Self::AnalyticalFallback => "analytical_fallback",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AutotuneGpuKey {
    pub backend: String,
    pub vendor_id: String,
    pub device_id: String,
    pub sm_or_gfx_arch: String,
    pub sm_count: i32,
    pub vram_total_bucket_mib: u32,
    pub is_unified_memory: bool,
    pub pcie_eff_gts: f64,
    pub pcie_eff_width: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutotuneHardwareFingerprint {
    pub os: String,
    pub arch: String,
    pub cpu_brand_norm: String,
    pub physical_cores: i32,
    pub logical_cores: i32,
    pub p_core_count: i32,
    pub e_core_count: i32,
    pub numa_nodes: i32,
    pub l1d_kib: u64,
    pub l2_kib: u64,
    pub l3_kib: u64,
    pub isa_verified_mask: u32,
    pub cpuid_lied_mask: u32,
    pub ram_total_bucket_gib: u32,
    pub storage_class: String,
    pub power_profile: String,
    pub gpus: Vec<AutotuneGpuKey>,
}

impl Default for AutotuneHardwareFingerprint {
    fn default() -> Self {
        Self {
            os: String::new(),
            arch: String::new(),
            cpu_brand_norm: String::new(),
            physical_cores: 1,
            logical_cores: 1,
            p_core_count: 1,
            e_core_count: 0,
            numa_nodes: 1,
            l1d_kib: 0,
            l2_kib: 0,
            l3_kib: 0,
            isa_verified_mask: 0,
            cpuid_lied_mask: 0,
            ram_total_bucket_gib: 0,
            storage_class: "unknown".to_string(),
            power_profile: "unknown".to_string(),
            gpus: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutotuneRuntimeCompat {
    pub zwaan_version: String,
    pub abi_version: u32,
    pub abi_symbols_sha256: String,
    pub ggml_commit_sha: String,
    pub cpu_plugin_variant: String,
    pub openmp_enabled: bool,
    pub gpu_backend: String,
    pub gpu_driver_version: String,
    pub gpu_runtime_version: String,
    pub compiler_crt_tag: String,
}

impl Default for AutotuneRuntimeCompat {
    fn default() -> Self {
        Self {
            zwaan_version: String::new(),
            abi_version: 1,
            abi_symbols_sha256: String::new(),
            ggml_commit_sha: String::new(),
            cpu_plugin_variant: String::new(),
            openmp_enabled: false,
            gpu_backend: String::new(),
            gpu_driver_version: String::new(),
            gpu_runtime_version: String::new(),
            compiler_crt_tag: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutotuneWorkloadKey {
    pub model_id_basis: String,
    pub model_digest: String,
    pub arch_family: String,
    pub task_phase: String,
    pub ctx_bucket: u32,
    pub batch_bucket: String,
    pub kv_type: String,
    pub flash_attn: bool,
    pub paged_kv: bool,
    pub quality_mode: String,
}

impl Default for AutotuneWorkloadKey {
    fn default() -> Self {
        Self {
            model_id_basis: "sampled_fp_v1".to_string(),
            model_digest: String::new(),
            arch_family: String::new(),
            task_phase: "decode_single".to_string(),
            ctx_bucket: 2048,
            batch_bucket: "1".to_string(),
            kv_type: "f16".to_string(),
            flash_attn: true,
            paged_kv: false,
            quality_mode: "exact".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutotuneSelectedKnobs {
    pub decode_threads: i32,
    pub batch_threads: i32,
    pub threadpool_poll: u32,
    pub pin_decode_p_cores: bool,
    pub prefill_chunk_tokens: i32,
    pub graph_opt: bool,
    pub op_offload_margin: f64,
}

impl Default for AutotuneSelectedKnobs {
    fn default() -> Self {
        Self {
            decode_threads: 1,
            batch_threads: 1,
            threadpool_poll: 5,
            pin_decode_p_cores: true,
            prefill_chunk_tokens: 256,
            graph_opt: false,
            op_offload_margin: 0.06,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AutotuneKnobOverrides {
    pub decode_threads: Option<i32>,
    pub batch_threads: Option<i32>,
    pub poll: Option<u32>,
    pub graph_opt: Option<bool>,
    pub disable_autotune: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutotuneQualityMetrics {
    pub risk_class: QualityRiskClass,
    pub nan_inf_count: u32,
    pub max_abs: f64,
    pub cosine_min: f64,
    pub kl_mean: f64,
    pub top1_match: f64,
    pub top5_overlap: f64,
    pub ppl_delta_pct: f64,
    pub has_ppl: bool,
    pub needle_ok: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutotuneThermalSample {
    pub cpu_temp_c: f64,
    pub gpu_temp_c: f64,
    pub gpu_throttle_flag: bool,
    pub gpu_clock_drop_frac: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutotuneBudget {
    pub tier: AutotuneTier,
    pub max_wall_ms: f64,
    pub max_candidates: u32,
    pub max_ram_bytes: u64,
    pub max_vram_bytes: u64,
}

/// Flat JSON schema matching `zwaan.autotune.profile.v1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutotuneProfile {
    pub schema_version: String,
    pub profile_key_sha256: String,
    pub hw_fingerprint_sha256: String,
    pub created_epoch_s: i64,
    pub expires_epoch_s: i64,
    pub zwaan_version: String,
    pub abi_version: u32,
    pub abi_symbols_sha256: String,
    pub ggml_commit_sha: String,
    pub cpu_plugin_variant: String,
    pub openmp_enabled: bool,
    pub gpu_backend: String,
    pub gpu_driver_version: String,
    pub gpu_runtime_version: String,
    pub compiler_crt_tag: String,
    pub decode_threads: i32,
    pub batch_threads: i32,
    pub threadpool_poll: u32,
    pub pin_decode_p_cores: bool,
    pub prefill_chunk_tokens: i32,
    pub graph_opt: bool,
    pub op_offload_margin: f64,
    pub thermal_verified: bool,
    pub baseline_tok_s: f64,
    pub winner_tok_s: f64,
    pub rel_iqr: f64,
    pub delta_pct: f64,
    pub risk_class: QualityRiskClass,
    pub quality_passed: bool,
}

impl AutotuneProfile {
    pub fn from_parts(
        profile_key_sha256: String,
        hw_fingerprint_sha256: String,
        created_epoch_s: i64,
        expires_epoch_s: i64,
        compat: &AutotuneRuntimeCompat,
        knobs: &AutotuneSelectedKnobs,
    ) -> Self {
        Self {
            schema_version: AUTOTUNE_SCHEMA_VERSION.to_string(),
            profile_key_sha256,
            hw_fingerprint_sha256,
            created_epoch_s,
            expires_epoch_s,
            zwaan_version: compat.zwaan_version.clone(),
            abi_version: compat.abi_version,
            abi_symbols_sha256: compat.abi_symbols_sha256.clone(),
            ggml_commit_sha: compat.ggml_commit_sha.clone(),
            cpu_plugin_variant: compat.cpu_plugin_variant.clone(),
            openmp_enabled: compat.openmp_enabled,
            gpu_backend: compat.gpu_backend.clone(),
            gpu_driver_version: compat.gpu_driver_version.clone(),
            gpu_runtime_version: compat.gpu_runtime_version.clone(),
            compiler_crt_tag: compat.compiler_crt_tag.clone(),
            decode_threads: knobs.decode_threads,
            batch_threads: knobs.batch_threads,
            threadpool_poll: knobs.threadpool_poll,
            pin_decode_p_cores: knobs.pin_decode_p_cores,
            prefill_chunk_tokens: knobs.prefill_chunk_tokens,
            graph_opt: knobs.graph_opt,
            op_offload_margin: knobs.op_offload_margin,
            thermal_verified: false,
            baseline_tok_s: 0.0,
            winner_tok_s: 0.0,
            rel_iqr: 0.0,
            delta_pct: 0.0,
            risk_class: QualityRiskClass::Class0Scheduling,
            quality_passed: false,
        }
    }

    pub fn runtime_compat(&self) -> AutotuneRuntimeCompat {
        AutotuneRuntimeCompat {
            zwaan_version: self.zwaan_version.clone(),
            abi_version: self.abi_version,
            abi_symbols_sha256: self.abi_symbols_sha256.clone(),
            ggml_commit_sha: self.ggml_commit_sha.clone(),
            cpu_plugin_variant: self.cpu_plugin_variant.clone(),
            openmp_enabled: self.openmp_enabled,
            gpu_backend: self.gpu_backend.clone(),
            gpu_driver_version: self.gpu_driver_version.clone(),
            gpu_runtime_version: self.gpu_runtime_version.clone(),
            compiler_crt_tag: self.compiler_crt_tag.clone(),
        }
    }

    pub fn selected_knobs(&self) -> AutotuneSelectedKnobs {
        AutotuneSelectedKnobs {
            decode_threads: self.decode_threads,
            batch_threads: self.batch_threads,
            threadpool_poll: self.threadpool_poll,
            pin_decode_p_cores: self.pin_decode_p_cores,
            prefill_chunk_tokens: self.prefill_chunk_tokens,
            graph_opt: self.graph_opt,
            op_offload_margin: self.op_offload_margin,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutotuneDecision {
    pub status: AutotuneStatus,
    pub knobs: AutotuneSelectedKnobs,
    pub profile_key_sha256: String,
    pub fallback_reason: String,
    pub winning_delta_pct: f64,
    pub thermal_verified: bool,
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-hex characters.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let big_s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(big_s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let big_s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = big_s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Canonical order-invariant hardware fingerprint SHA-256 (multi-GPU sorted; power separated).
pub fn compute_hw_fingerprint_sha256(hw: &AutotuneHardwareFingerprint) -> String {
    let mut gpus = hw.gpus.clone();
    gpus.sort_by(|a, b| {
        a.backend
            .cmp(&b.backend)
            .then_with(|| a.vendor_id.cmp(&b.vendor_id))
            .then_with(|| a.device_id.cmp(&b.device_id))
            .then_with(|| a.vram_total_bucket_mib.cmp(&b.vram_total_bucket_mib))
    });
    let mut s = format!(
        "{{\"arch\":\"{}\",\"brand\":\"{}\",\"e_cores\":{},\"gpus\":[",
        json_escape(&hw.arch),
        json_escape(&hw.cpu_brand_norm),
        hw.e_core_count
    );
    for (i, g) in gpus.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            &mut s,
            "{{\"arch\":\"{}\",\"be\":\"{}\",\"dev\":\"{}\",\"gts\":{:.1},\"sms\":{},\"uma\":{},\"ven\":\"{}\",\"vram\":{},\"w\":{}}}",
            json_escape(&g.sm_or_gfx_arch),
            json_escape(&g.backend),
            json_escape(&g.device_id),
            g.pcie_eff_gts,
            g.sm_count,
            if g.is_unified_memory { "true" } else { "false" },
            json_escape(&g.vendor_id),
            g.vram_total_bucket_mib,
            g.pcie_eff_width
        );
    }
    let _ = write!(
        &mut s,
        "],\"isa\":{},\"l1\":{},\"l2\":{},\"l3\":{},\"lied\":{},\"log\":{},\"numa\":{},\"os\":\"{}\",\"p_cores\":{},\"phys\":{},\"power\":\"{}\",\"ram\":{},\"storage\":\"{}\"}}",
        hw.isa_verified_mask,
        hw.l1d_kib,
        hw.l2_kib,
        hw.l3_kib,
        hw.cpuid_lied_mask,
        hw.logical_cores,
        hw.numa_nodes,
        json_escape(&hw.os),
        hw.p_core_count,
        hw.physical_cores,
        json_escape(&hw.power_profile),
        hw.ram_total_bucket_gib,
        json_escape(&hw.storage_class)
    );
    sha256_hex(s.as_bytes())
}

pub fn compute_profile_key_sha256(
    hw: &AutotuneHardwareFingerprint,
    compat: &AutotuneRuntimeCompat,
    wl: &AutotuneWorkloadKey,
) -> String {
    let hw_fp = compute_hw_fingerprint_sha256(hw);
    let s = format!(
        "{{\"abi\":{},\"arch\":\"{}\",\"batch\":\"{}\",\"crt\":\"{}\",\"ctx\":{},\"drv\":\"{}\",\"fa\":{},\"ggml\":\"{}\",\"hw\":\"{}\",\"kv\":\"{}\",\"model\":\"{}\",\"paged\":{},\"phase\":\"{}\",\"qmode\":\"{}\",\"rt\":\"{}\",\"var\":\"{}\",\"zv\":\"{}\"}}",
        compat.abi_version,
        json_escape(&wl.arch_family),
        json_escape(&wl.batch_bucket),
        json_escape(&compat.compiler_crt_tag),
        wl.ctx_bucket,
        json_escape(&compat.gpu_driver_version),
        if wl.flash_attn { "true" } else { "false" },
        json_escape(&compat.ggml_commit_sha),
        hw_fp,
        json_escape(&wl.kv_type),
        json_escape(&wl.model_digest),
        if wl.paged_kv { "true" } else { "false" },
        json_escape(&wl.task_phase),
        json_escape(&wl.quality_mode),
        json_escape(&compat.gpu_runtime_version),
        json_escape(&compat.cpu_plugin_variant),
        json_escape(&compat.zwaan_version)
    );
    sha256_hex(s.as_bytes())
}

pub fn budget_for_tier(tier: AutotuneTier, avail_ram_bytes: u64) -> AutotuneBudget {
    let t0_ram_cap = if avail_ram_bytes > 0 {
        (256u64 << 20).min(avail_ram_bytes / 8)
    } else {
        256u64 << 20
    };
    match tier {
        AutotuneTier::Off => AutotuneBudget {
            tier,
            max_wall_ms: 0.0,
            max_candidates: 0,
            max_ram_bytes: 0,
            max_vram_bytes: 0,
        },
        AutotuneTier::T0MicroProbe => AutotuneBudget {
            tier,
            max_wall_ms: 250.0,
            max_candidates: 1,
            max_ram_bytes: t0_ram_cap,
            max_vram_bytes: 32u64 << 20,
        },
        AutotuneTier::T1Quick => AutotuneBudget {
            tier,
            max_wall_ms: 5000.0,
            max_candidates: 6,
            max_ram_bytes: t0_ram_cap,
            max_vram_bytes: 32u64 << 20,
        },
        AutotuneTier::T2Deep => AutotuneBudget {
            tier,
            max_wall_ms: 60000.0,
            max_candidates: 16,
            max_ram_bytes: t0_ram_cap,
            max_vram_bytes: 32u64 << 20,
        },
    }
}

pub fn thermal_can_start_tune(s: &AutotuneThermalSample) -> bool {
    if s.cpu_temp_c >= 0.0 && s.cpu_temp_c >= 75.0 {
        return false;
    }
    if s.gpu_temp_c >= 0.0 && s.gpu_temp_c >= 72.0 {
        return false;
    }
    !s.gpu_throttle_flag
}

pub fn thermal_sample_tainted(s: &AutotuneThermalSample) -> bool {
    s.cpu_temp_c >= 92.0
        || s.gpu_temp_c >= 92.0
        || s.gpu_throttle_flag
        || s.gpu_clock_drop_frac > 0.10
}

pub fn autotune_min_win_pct(max_rel_iqr: f64, thermal_verified: bool) -> f64 {
    let base_pct: f64 = if thermal_verified { 3.0 } else { 6.0 };
    let noise_pct = 200.0 * max_rel_iqr.clamp(0.0, 1.0);
    base_pct.max(noise_pct)
}

pub fn evaluate_quality_guardrail(m: &AutotuneQualityMetrics) -> Result<(), &'static str> {
    if m.nan_inf_count > 0 {
        return Err("quality_nan_inf_detected");
    }
    match m.risk_class {
        QualityRiskClass::Class0Scheduling => {
            if m.max_abs == 0.0 && m.cosine_min == 1.0 && m.kl_mean == 0.0 {
                Ok(())
            } else {
                Err("class_0_bit_exact_parity_failed")
            }
        }
        QualityRiskClass::Class1GraphLaunch => {
            if m.cosine_min >= 0.9999
                && m.kl_mean <= 0.001
                && m.top1_match >= 0.99
                && m.top5_overlap >= 4.9
            {
                Ok(())
            } else {
                Err("class_1_parity_failed")
            }
        }
        QualityRiskClass::Class2PrecisionCodec => {
            if m.cosine_min >= 0.995
                && m.kl_mean <= 0.025
                && (!m.has_ppl || m.ppl_delta_pct <= 4.0)
                && m.top1_match >= 0.90
                && m.needle_ok
            {
                Ok(())
            } else {
                Err("class_2_precision_guardrail_failed")
            }
        }
    }
}

pub fn check_runtime_compat_match(
    expected: &AutotuneRuntimeCompat,
    stored: &AutotuneRuntimeCompat,
) -> Result<(), &'static str> {
    if expected.zwaan_version != stored.zwaan_version {
        return Err("zwaan_version");
    }
    if expected.abi_version != stored.abi_version {
        return Err("abi_version");
    }
    if expected.abi_symbols_sha256 != stored.abi_symbols_sha256 {
        return Err("abi_symbols_sha256");
    }
    if expected.ggml_commit_sha != stored.ggml_commit_sha {
        return Err("ggml_commit_sha");
    }
    if expected.cpu_plugin_variant != stored.cpu_plugin_variant {
        return Err("cpu_plugin_variant");
    }
    if expected.openmp_enabled != stored.openmp_enabled {
        return Err("openmp_enabled");
    }
    if expected.gpu_backend != stored.gpu_backend {
        return Err("gpu_backend");
    }
    if expected.gpu_driver_version != stored.gpu_driver_version {
        return Err("gpu_driver_version");
    }
    if expected.gpu_runtime_version != stored.gpu_runtime_version {
        return Err("gpu_runtime_version");
    }
    if expected.compiler_crt_tag != stored.compiler_crt_tag {
        return Err("compiler_crt_tag");
    }
    Ok(())
}

pub fn should_invalidate_for_drift(baseline_tok_s: f64, recent_clean_tok_s: &[f64]) -> bool {
    if baseline_tok_s <= 0.0 || recent_clean_tok_s.len() < 3 {
        return false;
    }
    recent_clean_tok_s[recent_clean_tok_s.len() - 3..]
        .iter()
        .all(|&v| v < baseline_tok_s * 0.80)
}

fn apply_knob_overrides(k: &mut AutotuneSelectedKnobs, ov: &AutotuneKnobOverrides) {
    if let Some(v) = ov.decode_threads {
        k.decode_threads = v;
    }
    if let Some(v) = ov.batch_threads {
        k.batch_threads = v;
    }
    if let Some(v) = ov.poll {
        k.threadpool_poll = v;
    }
    if let Some(v) = ov.graph_opt {
        k.graph_opt = v;
    }
}

pub fn save_autotune_profile_atomic(cache_dir: &Path, p: &AutotuneProfile) -> Result<(), String> {
    if cache_dir.as_os_str().is_empty() || p.profile_key_sha256.len() != 64 {
        return Err("invalid_cache_dir_or_profile_key".to_string());
    }
    fs::create_dir_all(cache_dir).map_err(|e| format!("mkdir_failed: {e}"))?;
    let final_path = cache_dir.join(format!("{}.json", p.profile_key_sha256));
    let tmp_path = cache_dir.join(format!("{}.json.tmp", p.profile_key_sha256));
    let payload = serde_json::to_vec(p).map_err(|e| format!("serialize_failed: {e}"))?;

    let mut f = File::create(&tmp_path).map_err(|_| "open_tmp_failed".to_string())?;
    if f.write_all(&payload).is_err() || f.sync_all().is_err() {
        let _ = fs::remove_file(&tmp_path);
        return Err("write_tmp_failed".to_string());
    }
    drop(f);

    if fs::rename(&tmp_path, &final_path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return Err("rename_failed".to_string());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn load_autotune_profile_decision(
    cache_dir: &Path,
    hw: &AutotuneHardwareFingerprint,
    compat: &AutotuneRuntimeCompat,
    wl: &AutotuneWorkloadKey,
    analytical_default: AutotuneSelectedKnobs,
    overrides: &AutotuneKnobOverrides,
    now_epoch_s: i64,
    recent_clean_tok_s: &[f64],
) -> AutotuneDecision {
    let mut knobs = analytical_default;
    apply_knob_overrides(&mut knobs, overrides);
    let profile_key_sha256 = compute_profile_key_sha256(hw, compat, wl);

    let fallback = |reason: String| AutotuneDecision {
        status: AutotuneStatus::AnalyticalFallback,
        knobs,
        profile_key_sha256: profile_key_sha256.clone(),
        fallback_reason: reason,
        winning_delta_pct: 0.0,
        thermal_verified: false,
    };

    if overrides.disable_autotune {
        return AutotuneDecision {
            status: AutotuneStatus::UserOverride,
            knobs,
            profile_key_sha256,
            fallback_reason: "autotune_disabled_by_user".to_string(),
            winning_delta_pct: 0.0,
            thermal_verified: false,
        };
    }

    let path = cache_dir.join(format!("{profile_key_sha256}.json"));
    if !path.exists() {
        return fallback("cache_miss".to_string());
    }
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(_) => return fallback("cache_read_error".to_string()),
    };
    let p: AutotuneProfile = match serde_json::from_str(&raw) {
        Ok(p) => p,
        Err(e) => {
            let mut bad_name = path.as_os_str().to_os_string();
            bad_name.push(".bad");
            let _ = fs::rename(&path, bad_name);
            return fallback(format!("corrupt_profile_quarantined:{e}"));
        }
    };
    if p.schema_version != AUTOTUNE_SCHEMA_VERSION {
        return fallback("schema_version_mismatch".to_string());
    }
    if p.profile_key_sha256 != profile_key_sha256 {
        return fallback("profile_key_mismatch".to_string());
    }
    if let Err(field) = check_runtime_compat_match(compat, &p.runtime_compat()) {
        return fallback(format!("runtime_compat_mismatch:{field}"));
    }
    if p.expires_epoch_s > 0 && now_epoch_s > p.expires_epoch_s {
        return fallback("profile_ttl_expired".to_string());
    }
    if !p.quality_passed {
        return fallback("quality_guardrail_not_passed".to_string());
    }
    if should_invalidate_for_drift(p.baseline_tok_s, recent_clean_tok_s) {
        return fallback("drift_revalidation_needed".to_string());
    }

    let mut chosen = p.selected_knobs();
    apply_knob_overrides(&mut chosen, overrides);
    AutotuneDecision {
        status: AutotuneStatus::CachedProfile,
        knobs: chosen,
        profile_key_sha256,
        fallback_reason: String::new(),
        winning_delta_pct: p.delta_pct,
        thermal_verified: p.thermal_verified,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hw() -> AutotuneHardwareFingerprint {
        AutotuneHardwareFingerprint {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            physical_cores: 4,
            logical_cores: 8,
            ram_total_bucket_gib: 32,
            power_profile: "ac_perf".to_string(),
            gpus: vec![
                AutotuneGpuKey {
                    backend: "cuda".to_string(),
                    vendor_id: "0x10de".to_string(),
                    device_id: "0x25a0".to_string(),
                    sm_or_gfx_arch: "8.6".to_string(),
                    sm_count: 20,
                    vram_total_bucket_mib: 4096,
                    is_unified_memory: false,
                    pcie_eff_gts: 8.0,
                    pcie_eff_width: 4,
                },
                AutotuneGpuKey {
                    backend: "vulkan".to_string(),
                    vendor_id: "0x8086".to_string(),
                    device_id: "0x9a49".to_string(),
                    sm_or_gfx_arch: "gen12".to_string(),
                    sm_count: 0,
                    vram_total_bucket_mib: 0,
                    is_unified_memory: true,
                    pcie_eff_gts: 0.0,
                    pcie_eff_width: 0,
                },
            ],
            ..AutotuneHardwareFingerprint::default()
        }
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn fingerprint_order_invariant_and_power_separated() {
        let hw1 = sample_hw();
        let mut hw2 = hw1.clone();
        hw2.gpus.swap(0, 1);
        assert_eq!(
            compute_hw_fingerprint_sha256(&hw1),
            compute_hw_fingerprint_sha256(&hw2)
        );
        hw2.power_profile = "battery".to_string();
        assert_ne!(
            compute_hw_fingerprint_sha256(&hw1),
            compute_hw_fingerprint_sha256(&hw2)
        );
    }

    #[test]
    fn budgets_thermal_gates_and_guardrails_match_z10b26() {
        assert_eq!(budget_for_tier(AutotuneTier::T0MicroProbe, 0).max_wall_ms, 250.0);
        assert_eq!(budget_for_tier(AutotuneTier::T1Quick, 0).max_candidates, 6);
        assert_eq!(budget_for_tier(AutotuneTier::T2Deep, 0).max_candidates, 16);

        assert!(thermal_can_start_tune(&AutotuneThermalSample {
            cpu_temp_c: 60.0,
            gpu_temp_c: 55.0,
            gpu_throttle_flag: false,
            gpu_clock_drop_frac: 0.0,
        }));
        assert!(!thermal_can_start_tune(&AutotuneThermalSample {
            cpu_temp_c: 75.0,
            gpu_temp_c: 55.0,
            gpu_throttle_flag: false,
            gpu_clock_drop_frac: 0.0,
        }));
        assert!(!thermal_can_start_tune(&AutotuneThermalSample {
            cpu_temp_c: 60.0,
            gpu_temp_c: 72.0,
            gpu_throttle_flag: false,
            gpu_clock_drop_frac: 0.0,
        }));
        assert!(thermal_sample_tainted(&AutotuneThermalSample {
            cpu_temp_c: 92.0,
            gpu_temp_c: 60.0,
            gpu_throttle_flag: false,
            gpu_clock_drop_frac: 0.0,
        }));
        assert!(thermal_sample_tainted(&AutotuneThermalSample {
            cpu_temp_c: 60.0,
            gpu_temp_c: 60.0,
            gpu_throttle_flag: false,
            gpu_clock_drop_frac: 0.15,
        }));

        assert_eq!(autotune_min_win_pct(0.01, true), 3.0);
        assert_eq!(autotune_min_win_pct(0.01, false), 6.0);
        assert_eq!(autotune_min_win_pct(0.04, true), 8.0);

        let mut q0 = AutotuneQualityMetrics {
            risk_class: QualityRiskClass::Class0Scheduling,
            nan_inf_count: 0,
            max_abs: 0.0,
            cosine_min: 1.0,
            kl_mean: 0.0,
            top1_match: 1.0,
            top5_overlap: 5.0,
            ppl_delta_pct: 0.0,
            has_ppl: false,
            needle_ok: true,
        };
        assert!(evaluate_quality_guardrail(&q0).is_ok());
        q0.max_abs = 1e-6;
        assert!(evaluate_quality_guardrail(&q0).is_err());

        let q1 = AutotuneQualityMetrics {
            risk_class: QualityRiskClass::Class1GraphLaunch,
            nan_inf_count: 0,
            max_abs: 1e-3,
            cosine_min: 0.99995,
            kl_mean: 0.0005,
            top1_match: 0.995,
            top5_overlap: 4.95,
            ppl_delta_pct: 0.0,
            has_ppl: false,
            needle_ok: true,
        };
        assert!(evaluate_quality_guardrail(&q1).is_ok());

        let mut q2 = AutotuneQualityMetrics {
            risk_class: QualityRiskClass::Class2PrecisionCodec,
            nan_inf_count: 0,
            max_abs: 0.1,
            cosine_min: 0.996,
            kl_mean: 0.01,
            top1_match: 0.92,
            top5_overlap: 4.5,
            ppl_delta_pct: 2.0,
            has_ppl: true,
            needle_ok: true,
        };
        assert!(evaluate_quality_guardrail(&q2).is_ok());
        q2.ppl_delta_pct = 74.8;
        assert!(evaluate_quality_guardrail(&q2).is_err());
    }

    #[test]
    fn atomic_cache_lifecycle_and_quarantine() {
        let dir = std::env::temp_dir().join(format!(
            "zwaan_at_rs_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let hw1 = sample_hw();
        let mut hw2 = hw1.clone();
        hw2.power_profile = "battery".to_string();

        let compat = AutotuneRuntimeCompat {
            zwaan_version: "0.1.0-beta.5".to_string(),
            abi_version: 1,
            abi_symbols_sha256: "abc".to_string(),
            ggml_commit_sha: "1579b02".to_string(),
            cpu_plugin_variant: "icelake".to_string(),
            openmp_enabled: false,
            gpu_backend: "cuda".to_string(),
            gpu_driver_version: "620.85.02".to_string(),
            gpu_runtime_version: "13.5.79".to_string(),
            compiler_crt_tag: "gcc-16.2".to_string(),
        };
        let wl = AutotuneWorkloadKey {
            model_digest: "deadbeef".to_string(),
            arch_family: "gemma4_moe".to_string(),
            ..AutotuneWorkloadKey::default()
        };
        let def_k = AutotuneSelectedKnobs {
            decode_threads: 4,
            batch_threads: 4,
            threadpool_poll: 5,
            pin_decode_p_cores: true,
            prefill_chunk_tokens: 256,
            graph_opt: false,
            op_offload_margin: 0.06,
        };
        let mut prof = AutotuneProfile::from_parts(
            compute_profile_key_sha256(&hw1, &compat, &wl),
            compute_hw_fingerprint_sha256(&hw1),
            1000,
            2000,
            &compat,
            &AutotuneSelectedKnobs {
                decode_threads: 4,
                batch_threads: 6,
                threadpool_poll: 5,
                pin_decode_p_cores: true,
                prefill_chunk_tokens: 512,
                graph_opt: false,
                op_offload_margin: 0.08,
            },
        );
        prof.thermal_verified = true;
        prof.baseline_tok_s = 30.0;
        prof.winner_tok_s = 33.0;
        prof.delta_pct = 10.0;
        prof.quality_passed = true;

        save_autotune_profile_atomic(&dir, &prof).expect("atomic save");

        let hit = load_autotune_profile_decision(&dir, &hw1, &compat, &wl, def_k, &AutotuneKnobOverrides::default(), 1500, &[]);
        assert_eq!(hit.status, AutotuneStatus::CachedProfile);
        assert_eq!(hit.knobs.batch_threads, 6);

        let ov = AutotuneKnobOverrides {
            batch_threads: Some(2),
            ..AutotuneKnobOverrides::default()
        };
        let ov_hit = load_autotune_profile_decision(&dir, &hw1, &compat, &wl, def_k, &ov, 1500, &[]);
        assert_eq!(ov_hit.status, AutotuneStatus::CachedProfile);
        assert_eq!(ov_hit.knobs.batch_threads, 2);

        let exp_miss = load_autotune_profile_decision(&dir, &hw1, &compat, &wl, def_k, &AutotuneKnobOverrides::default(), 2500, &[]);
        assert_eq!(exp_miss.status, AutotuneStatus::AnalyticalFallback);
        assert_eq!(exp_miss.fallback_reason, "profile_ttl_expired");

        let drift_miss = load_autotune_profile_decision(&dir, &hw1, &compat, &wl, def_k, &AutotuneKnobOverrides::default(), 1500, &[22.0, 21.5, 20.0]);
        assert_eq!(drift_miss.status, AutotuneStatus::AnalyticalFallback);
        assert_eq!(drift_miss.fallback_reason, "drift_revalidation_needed");

        let mut compat_drv = compat.clone();
        compat_drv.gpu_driver_version = "630.00.00".to_string();
        let drv_miss = load_autotune_profile_decision(&dir, &hw1, &compat_drv, &wl, def_k, &AutotuneKnobOverrides::default(), 1500, &[]);
        assert_eq!(drv_miss.status, AutotuneStatus::AnalyticalFallback);

        let bad_key = compute_profile_key_sha256(&hw2, &compat, &wl);
        let bad_path = dir.join(format!("{bad_key}.json"));
        fs::write(&bad_path, "{corrupt").expect("write corrupt");
        let q_res = load_autotune_profile_decision(&dir, &hw2, &compat, &wl, def_k, &AutotuneKnobOverrides::default(), 1500, &[]);
        assert_eq!(q_res.status, AutotuneStatus::AnalyticalFallback);
        assert!(dir.join(format!("{bad_key}.json.bad")).exists());
        assert!(!bad_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
