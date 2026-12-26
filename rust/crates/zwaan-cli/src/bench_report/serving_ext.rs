//! Additive `zwaan.nootxlm.serving.v1` schema extending `docs/benchmarks/nootxlm-matched-comparison-protocol.md`
//! without duplicating the benchmark framework or altering `zwaan.hardware_report.v1`.
//!
//! Enforces:
//! - Strict `physical_gpu` vs `synthetic_test` vs `hardware_only` tagging (no mixed tables).
//! - Explicit `NOT_RUN` null semantics (never coerce unmeasured metrics to `0` or `false`).
//! - Disjoint prompt-set SHA-256 hygiene for optional Benny Labs expert-residency validation.
//! - PII/path/token/PCI-BDF scrubbing for shareable outputs.

#![allow(dead_code)] // Additive schema surface for optional `benchmark.serving_extension` producers.

use serde::{Deserialize, Serialize};

use super::sanitize::sanitize_gpu_name;

pub const SERVING_EXTENSION_SCHEMA_VERSION: &str = "zwaan.nootxlm.serving.v1";
pub const DEFAULT_SAMPLING_CAVEAT: &str =
    "Discrete polling outside decode hot path; sub-interval dips may go unobserved.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadKind {
    PhysicalGpu,
    SyntheticTest,
    HardwareOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GateStatus {
    Pass,
    Fail,
    NotRun,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrivalPattern {
    ClosedLoop,
    PoissonRps,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PercentileTriplet {
    pub p50: Option<f64>,
    pub p95: Option<f64>,
    pub p99: Option<f64>,
}

impl PercentileTriplet {
    pub fn all_none(&self) -> bool {
        self.p50.is_none() && self.p95.is_none() && self.p99.is_none()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchedZ6SingleReqGate {
    pub status: GateStatus,
    pub baseline_ref: String,
    pub model_sha256: Option<String>,
    pub decode_span_tok_s_delta_pct: Option<f64>,
    pub prefill_tok_s_delta_pct: Option<f64>,
    pub peak_rss_delta_mib: Option<f64>,
    pub peak_vram_delta_mib: Option<f64>,
    pub logit_parity_ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_run_reason: Option<String>,
}

impl MatchedZ6SingleReqGate {
    pub fn not_run(baseline_ref: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            status: GateStatus::NotRun,
            baseline_ref: baseline_ref.into(),
            model_sha256: None,
            decode_span_tok_s_delta_pct: None,
            prefill_tok_s_delta_pct: None,
            peak_rss_delta_mib: None,
            peak_vram_delta_mib: None,
            logit_parity_ok: None,
            not_run_reason: Some(reason.into()),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SloConfig {
    pub ttft_p95_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    pub e2e_p99_ms: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PrefixCacheSummary {
    pub hits: u64,
    pub misses: u64,
    pub compatible_hits: u64,
    pub reused_tokens: u64,
    pub evictions: u64,
    pub cow_copies: u64,
    pub cow_bytes: u64,
    pub lookup_us_mean: Option<f64>,
    pub restore_us_mean: Option<f64>,
    pub amortized_e2e_ratio_vs_cold: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VramHeadroomSummary {
    pub measurement_phase: String,
    pub pre_init_free_bytes: Option<u64>,
    pub post_init_free_bytes: Option<u64>,
    pub headroom_delta_bytes: Option<i64>,
}

impl Default for VramHeadroomSummary {
    fn default() -> Self {
        Self {
            measurement_phase: "post_cuda_init".into(),
            pre_init_free_bytes: None,
            post_init_free_bytes: None,
            headroom_delta_bytes: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConcurrencyMatrixEntry {
    pub clients: u32,
    #[serde(default = "default_pass")]
    pub status: GateStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_run_reason: Option<String>,
    pub arrival_pattern: ArrivalPattern,
    pub target_rps: Option<f64>,
    pub requests_total: u64,
    pub requests_completed: u64,
    pub requests_rejected_429: u64,
    pub requests_cancelled: u64,
    pub requests_timed_out_504: u64,
    pub requests_failed: u64,
    pub throughput_tok_s_total: Option<f64>,
    pub slo_config: SloConfig,
    pub slo_goodput_req_s: Option<f64>,
    pub slo_goodput_pct: Option<f64>,
    pub ttft_with_queue_ms: PercentileTriplet,
    pub ttft_without_queue_ms: PercentileTriplet,
    pub queue_wait_ms: PercentileTriplet,
    pub itl_ms: PercentileTriplet,
    pub e2e_ms: PercentileTriplet,
    pub prefix_cache: PrefixCacheSummary,
    pub vram_headroom: VramHeadroomSummary,
    pub safety_floors_ref: String,
}

fn default_pass() -> GateStatus {
    GateStatus::Pass
}

impl ConcurrencyMatrixEntry {
    pub fn not_run(clients: u32, reason: impl Into<String>) -> Self {
        Self {
            clients,
            status: GateStatus::NotRun,
            not_run_reason: Some(reason.into()),
            arrival_pattern: ArrivalPattern::ClosedLoop,
            target_rps: None,
            requests_total: 0,
            requests_completed: 0,
            requests_rejected_429: 0,
            requests_cancelled: 0,
            requests_timed_out_504: 0,
            requests_failed: 0,
            throughput_tok_s_total: None,
            slo_config: SloConfig::default(),
            slo_goodput_req_s: None,
            slo_goodput_pct: None,
            ttft_with_queue_ms: PercentileTriplet::default(),
            ttft_without_queue_ms: PercentileTriplet::default(),
            queue_wait_ms: PercentileTriplet::default(),
            itl_ms: PercentileTriplet::default(),
            e2e_ms: PercentileTriplet::default(),
            prefix_cache: PrefixCacheSummary::default(),
            vram_headroom: VramHeadroomSummary::default(),
            safety_floors_ref: "benchmark.safety_floors".into(),
        }
    }
}

/// Optional §9.3 expert-residency generalization validation record (credit: Benny Labs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertResidencyValidation {
    pub status: GateStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_run_reason: Option<String>,
    pub attribution: String,
    pub strategy: Option<String>,
    pub cache_capacity_slots: Option<u64>,
    pub prefill_hit_rate: Option<f64>,
    pub decode_hit_rate: Option<f64>,
    pub profile_prompt_set_sha256: Option<String>,
    pub eval_in_domain_sha256: Option<String>,
    pub eval_out_of_domain_sha256: Option<String>,
    pub h2d_bytes: Option<u64>,
    pub d2h_bytes: Option<u64>,
    pub transfer_ms: Option<f64>,
    pub saved_compute_ms: Option<f64>,
}

impl ExpertResidencyValidation {
    pub fn not_run(reason: impl Into<String>) -> Self {
        Self {
            status: GateStatus::NotRun,
            not_run_reason: Some(reason.into()),
            attribution: "Benny Labs".into(),
            strategy: None,
            cache_capacity_slots: None,
            prefill_hit_rate: None,
            decode_hit_rate: None,
            profile_prompt_set_sha256: None,
            eval_in_domain_sha256: None,
            eval_out_of_domain_sha256: None,
            h2d_bytes: None,
            d2h_bytes: None,
            transfer_ms: None,
            saved_compute_ms: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServingExtension {
    pub schema_version: String,
    pub workload_kind: WorkloadKind,
    pub status: GateStatus,
    pub not_run_reason: Option<String>,
    pub matched_z6_single_req_gate: MatchedZ6SingleReqGate,
    pub concurrency_matrix: Vec<ConcurrencyMatrixEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_residency_validation: Option<ExpertResidencyValidation>,
    pub sampling_caveat: String,
}

impl ServingExtension {
    pub fn not_run(
        workload_kind: WorkloadKind,
        baseline_ref: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        let reason = reason.into();
        Self {
            schema_version: SERVING_EXTENSION_SCHEMA_VERSION.into(),
            workload_kind,
            status: GateStatus::NotRun,
            not_run_reason: Some(reason.clone()),
            matched_z6_single_req_gate: MatchedZ6SingleReqGate::not_run(baseline_ref, reason),
            concurrency_matrix: Vec::new(),
            expert_residency_validation: None,
            sampling_caveat: DEFAULT_SAMPLING_CAVEAT.into(),
        }
    }

    /// True only when this record represents physical GPU measurements (never synthetic fixtures).
    pub fn is_physical_gpu_evidence(&self) -> bool {
        self.workload_kind == WorkloadKind::PhysicalGpu && self.status != GateStatus::NotRun
    }

    /// Reject combining `synthetic_test` and `physical_gpu` records in a single table.
    pub fn validate_homogeneous_table(records: &[&Self]) -> Result<(), String> {
        let mut saw_physical = false;
        let mut saw_synthetic = false;
        for rec in records {
            match rec.workload_kind {
                WorkloadKind::PhysicalGpu => saw_physical = true,
                WorkloadKind::SyntheticTest => saw_synthetic = true,
                WorkloadKind::HardwareOnly => {}
            }
        }
        if saw_physical && saw_synthetic {
            return Err(
                "cannot mix workload_kind=synthetic_test with physical_gpu in one table".into(),
            );
        }
        Ok(())
    }

    /// Validate schema tag, `NOT_RUN` null semantics, and disjoint expert-residency dataset digests.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errs = Vec::new();
        if self.schema_version != SERVING_EXTENSION_SCHEMA_VERSION {
            errs.push(format!(
                "invalid schema_version '{}' (expected '{SERVING_EXTENSION_SCHEMA_VERSION}')",
                self.schema_version
            ));
        }
        if self.sampling_caveat.trim().is_empty() {
            errs.push("sampling_caveat must be non-empty".into());
        }

        if self.status == GateStatus::NotRun {
            if !has_non_empty(self.not_run_reason.as_deref()) {
                errs.push("top-level status=NOT_RUN requires non-empty not_run_reason".into());
            }
            if self
                .concurrency_matrix
                .iter()
                .any(|e| e.status != GateStatus::NotRun)
            {
                errs.push(
                    "top-level status=NOT_RUN cannot contain executed concurrency_matrix entries"
                        .into(),
                );
            }
        }

        let g = &self.matched_z6_single_req_gate;
        if g.baseline_ref.trim().is_empty() {
            errs.push("matched_z6_single_req_gate.baseline_ref must be non-empty".into());
        }
        if g.status == GateStatus::NotRun {
            if !has_non_empty(g.not_run_reason.as_deref()) {
                errs.push("matched_z6_single_req_gate NOT_RUN requires not_run_reason".into());
            }
            if g.decode_span_tok_s_delta_pct.is_some()
                || g.prefill_tok_s_delta_pct.is_some()
                || g.peak_rss_delta_mib.is_some()
                || g.peak_vram_delta_mib.is_some()
                || g.logit_parity_ok.is_some()
            {
                errs.push(
                    "matched_z6_single_req_gate NOT_RUN must keep metric fields null (never 0/false)"
                        .into(),
                );
            }
        }

        for (idx, entry) in self.concurrency_matrix.iter().enumerate() {
            if entry.clients == 0 {
                errs.push(format!("concurrency_matrix[{idx}].clients must be >= 1"));
            }
            if entry.status == GateStatus::NotRun {
                if !has_non_empty(entry.not_run_reason.as_deref()) {
                    errs.push(format!(
                        "concurrency_matrix[{idx}] NOT_RUN requires non-empty not_run_reason"
                    ));
                }
                let has_data = entry.requests_total != 0
                    || entry.requests_completed != 0
                    || entry.requests_rejected_429 != 0
                    || entry.requests_cancelled != 0
                    || entry.requests_timed_out_504 != 0
                    || entry.requests_failed != 0
                    || entry.throughput_tok_s_total.is_some()
                    || entry.slo_goodput_req_s.is_some()
                    || entry.slo_goodput_pct.is_some()
                    || !entry.ttft_with_queue_ms.all_none()
                    || !entry.ttft_without_queue_ms.all_none()
                    || !entry.queue_wait_ms.all_none()
                    || !entry.itl_ms.all_none()
                    || !entry.e2e_ms.all_none()
                    || entry.prefix_cache.lookup_us_mean.is_some()
                    || entry.prefix_cache.restore_us_mean.is_some()
                    || entry.prefix_cache.amortized_e2e_ratio_vs_cold.is_some();
                if has_data {
                    errs.push(format!(
                        "concurrency_matrix[{idx}] NOT_RUN must keep unmeasured metrics null and counts 0"
                    ));
                }
            }
        }

        if let Some(ev) = &self.expert_residency_validation {
            if ev.status == GateStatus::NotRun {
                if !has_non_empty(ev.not_run_reason.as_deref()) {
                    errs.push(
                        "expert_residency_validation NOT_RUN requires non-empty not_run_reason"
                            .into(),
                    );
                }
                if ev.prefill_hit_rate.is_some()
                    || ev.decode_hit_rate.is_some()
                    || ev.h2d_bytes.is_some()
                    || ev.d2h_bytes.is_some()
                    || ev.transfer_ms.is_some()
                    || ev.saved_compute_ms.is_some()
                {
                    errs.push("expert_residency_validation NOT_RUN must keep metrics null".into());
                }
            } else {
                let norm = |s: Option<&str>| {
                    s.map(str::trim)
                        .filter(|v| !v.is_empty())
                        .map(str::to_ascii_lowercase)
                };
                let prof = norm(ev.profile_prompt_set_sha256.as_deref());
                let in_dom = norm(ev.eval_in_domain_sha256.as_deref());
                let out_dom = norm(ev.eval_out_of_domain_sha256.as_deref());
                if let Some(ref p) = prof {
                    if in_dom.as_ref() == Some(p) || out_dom.as_ref() == Some(p) {
                        errs.push(
                            "expert_residency_validation profile and eval prompt sets must be disjoint"
                                .into(),
                        );
                    }
                }
                if let (Some(ref i), Some(ref o)) = (&in_dom, &out_dom) {
                    if i == o {
                        errs.push(
                            "expert_residency_validation eval_in_domain and eval_out_of_domain prompt sets must be disjoint"
                                .into(),
                        );
                    }
                }
            }
        }

        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs)
        }
    }

    /// Scrub filesystem paths, usernames, PCI bus IDs, and bearer/API tokens in-place.
    pub fn scrub_pii(&mut self) {
        scrub_opt(&mut self.not_run_reason);
        self.matched_z6_single_req_gate.baseline_ref =
            scrub_text(&self.matched_z6_single_req_gate.baseline_ref);
        scrub_opt(&mut self.matched_z6_single_req_gate.not_run_reason);
        self.sampling_caveat = scrub_text(&self.sampling_caveat);
        for entry in &mut self.concurrency_matrix {
            scrub_opt(&mut entry.not_run_reason);
            entry.safety_floors_ref = scrub_text(&entry.safety_floors_ref);
            entry.vram_headroom.measurement_phase =
                scrub_text(&entry.vram_headroom.measurement_phase);
        }
        if let Some(ev) = &mut self.expert_residency_validation {
            scrub_opt(&mut ev.not_run_reason);
            scrub_opt(&mut ev.strategy);
            ev.attribution = scrub_text(&ev.attribution);
        }
    }
}

fn has_non_empty(s: Option<&str>) -> bool {
    s.is_some_and(|v| !v.trim().is_empty())
}

fn scrub_opt(field: &mut Option<String>) {
    if let Some(ref mut s) = field {
        *s = scrub_text(s);
    }
}

fn is_sensitive_path(s: &str) -> bool {
    let trimmed = s.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | '\'' | '"' | ',' | ';'));
    let is_posix = trimmed.starts_with("/home/")
        || trimmed.starts_with("/Users/")
        || trimmed.starts_with("/root/")
        || trimmed.starts_with("/tmp/")
        || trimmed.starts_with("/var/");
    let is_win = trimmed.len() >= 3
        && trimmed.as_bytes()[0].is_ascii_alphabetic()
        && trimmed.as_bytes()[1] == b':'
        && (trimmed.as_bytes()[2] == b'\\' || trimmed.as_bytes()[2] == b'/');
    is_posix || is_win
}

fn is_token_value(s: &str) -> bool {
    let trimmed = s.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | '\'' | '"' | ',' | ';'));
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("ghp_")
        || lower.starts_with("gho_")
        || lower.starts_with("hf_")
        || lower.starts_with("sk-")
}

fn is_secret_key(k: &str) -> bool {
    let key = k
        .trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | '\'' | '"' | ',' | ';' | '-'))
        .to_ascii_lowercase();
    matches!(
        key.as_str(),
        "api_token"
            | "api_key"
            | "apikey"
            | "authorization"
            | "auth"
            | "token"
            | "secret"
            | "password"
            | "bearer"
    )
}

fn scrub_segment(seg: &str) -> String {
    if is_token_value(seg) {
        return "[redacted]".to_string();
    }
    if is_sensitive_path(seg) {
        return "[path]".to_string();
    }
    if let Some((k, v)) = seg.split_once('=') {
        if is_secret_key(k) {
            return "[redacted]".to_string();
        }
        if is_token_value(v) {
            return format!("{k}=[redacted]");
        }
        if is_sensitive_path(v) {
            return format!("{k}=[path]");
        }
    }
    if let Some((k, v)) = seg.split_once(':') {
        if k.len() > 1 {
            if is_secret_key(k) && !v.trim().is_empty() {
                return "[redacted]".to_string();
            }
            if is_token_value(v) {
                return format!("{k}:[redacted]");
            }
            if is_sensitive_path(v) {
                return format!("{k}:[path]");
            }
        }
    }
    seg.to_string()
}

/// Remove absolute POSIX/Windows paths, PCI bus IDs, and common bearer/API token patterns.
pub fn scrub_text(raw: &str) -> String {
    let no_bdf = sanitize_gpu_name(raw);
    let mut out = Vec::new();
    let mut redact_next = false;
    for tok in no_bdf.split_whitespace() {
        if redact_next {
            out.push("[redacted]".to_string());
            redact_next = false;
            continue;
        }
        let clean_lower = tok
            .trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | '\'' | '"' | ',' | ';' | ':'))
            .to_ascii_lowercase();
        if clean_lower == "bearer" {
            out.push("Bearer".to_string());
            redact_next = true;
            continue;
        }
        if tok.contains(',') {
            let parts: Vec<String> = tok.split(',').map(scrub_segment).collect();
            out.push(parts.join(","));
        } else {
            out.push(scrub_segment(tok));
        }
    }
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_roundtrip_preserves_serving_v1_contract() {
        let mut ext = ServingExtension::not_run(
            WorkloadKind::PhysicalGpu,
            "d0ec16d6",
            "80 GB GPU unavailable on test host",
        );
        ext.concurrency_matrix
            .push(ConcurrencyMatrixEntry::not_run(32, "exceeds 4 GB VRAM"));
        ext.expert_residency_validation = Some(ExpertResidencyValidation::not_run(
            "4-way Benny Labs sweep queued for Z7.6 follow-up",
        ));
        assert!(ext.validate().is_ok());

        let json = serde_json::to_value(&ext).unwrap();
        assert_eq!(json["schema_version"], "zwaan.nootxlm.serving.v1");
        assert_eq!(json["workload_kind"], "physical_gpu");
        assert_eq!(json["status"], "NOT_RUN");
        assert!(json["matched_z6_single_req_gate"]["decode_span_tok_s_delta_pct"].is_null());
        assert!(json["concurrency_matrix"][0]["throughput_tok_s_total"].is_null());
        assert_eq!(
            json["expert_residency_validation"]["attribution"],
            "Benny Labs"
        );
        let decoded: ServingExtension = serde_json::from_value(json).unwrap();
        assert_eq!(decoded, ext);
    }

    #[test]
    fn not_run_rejects_coerced_zero_and_missing_reason() {
        let mut ext = ServingExtension::not_run(WorkloadKind::PhysicalGpu, "d0ec16d6", "unrun");
        ext.matched_z6_single_req_gate.decode_span_tok_s_delta_pct = Some(0.0);
        ext.matched_z6_single_req_gate.logit_parity_ok = Some(false);
        ext.not_run_reason = Some("   ".into());
        let mut bad_entry = ConcurrencyMatrixEntry::not_run(16, "");
        bad_entry.throughput_tok_s_total = Some(0.0);
        ext.concurrency_matrix.push(bad_entry);

        let errs = ext.validate().unwrap_err();
        assert!(errs.len() >= 4, "unexpected errs: {errs:?}");
    }

    #[test]
    fn synthetic_test_cannot_mix_with_physical_gpu_or_claim_physical_evidence() {
        let mut syn = ServingExtension::not_run(WorkloadKind::SyntheticTest, "d0ec16d6", "ci");
        syn.status = GateStatus::Pass;
        syn.not_run_reason = None;
        assert!(!syn.is_physical_gpu_evidence());

        let mut phys = ServingExtension::not_run(WorkloadKind::PhysicalGpu, "d0ec16d6", "host");
        phys.status = GateStatus::Pass;
        phys.not_run_reason = None;
        assert!(phys.is_physical_gpu_evidence());

        assert!(ServingExtension::validate_homogeneous_table(&[&syn, &phys]).is_err());
        assert!(ServingExtension::validate_homogeneous_table(&[&syn]).is_ok());
        assert!(ServingExtension::validate_homogeneous_table(&[&phys]).is_ok());
    }

    #[test]
    fn scrub_pii_strips_paths_tokens_and_pci_bdf() {
        let mut ext = ServingExtension::not_run(
            WorkloadKind::PhysicalGpu,
            "d0ec16d6",
            r#"failed at /home/alice/models/foo.gguf key=/home/charlie/k.gguf model="/tmp/secret.gguf" win="C:\Users\bob\m.gguf" path='/var/run/x',ok=1 and "auth":"hf_quoted123" on 0000:01:00.0 with Bearer "supersecret123" hf_abc123 ghp_xyz999 api_token=secret key=sk-embed456"#,
        );
        ext.scrub_pii();
        let dumped = serde_json::to_string(&ext).unwrap();
        for forbidden in [
            "alice",
            "charlie",
            "/home/",
            "/tmp/",
            "/var/",
            "C:\\Users",
            "bob",
            "0000:01:00.0",
            "supersecret123",
            "hf_abc123",
            "hf_quoted123",
            "ghp_xyz999",
            "sk-embed456",
            "api_token=secret",
        ] {
            assert!(
                !dumped.contains(forbidden),
                "leaked '{forbidden}' in {dumped}"
            );
        }
        assert!(
            dumped.contains("ok=1"),
            "non-sensitive segment must survive: {dumped}"
        );
    }

    #[test]
    fn expert_residency_rejects_overlapping_profile_and_eval_digests() {
        let mut ext = ServingExtension::not_run(WorkloadKind::PhysicalGpu, "d0ec16d6", "host");
        ext.status = GateStatus::Pass;
        ext.not_run_reason = None;
        let mut ev = ExpertResidencyValidation::not_run("done");
        ev.status = GateStatus::Pass;
        ev.not_run_reason = None;
        ev.profile_prompt_set_sha256 = Some("aaa".into());
        ev.eval_in_domain_sha256 = Some("aaa".into());
        ev.eval_out_of_domain_sha256 = Some("bbb".into());
        ext.expert_residency_validation = Some(ev);
        assert!(ext.validate().is_err());

        // Overlapping eval_in_domain and eval_out_of_domain must fail even with distinct/absent profile.
        {
            let ev_mut = ext.expert_residency_validation.as_mut().unwrap();
            ev_mut.profile_prompt_set_sha256 = None;
            ev_mut.eval_in_domain_sha256 = Some("BBB".into());
            ev_mut.eval_out_of_domain_sha256 = Some("bbb".into());
        }
        assert!(ext.validate().is_err());

        let ev_mut = ext.expert_residency_validation.as_mut().unwrap();
        ev_mut.profile_prompt_set_sha256 = Some("aaa".into());
        ev_mut.eval_in_domain_sha256 = Some("ccc".into());
        assert!(ext.validate().is_ok());
    }
}
