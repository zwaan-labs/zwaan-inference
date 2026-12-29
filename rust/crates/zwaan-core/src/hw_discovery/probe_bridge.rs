//! Bridge for `zwaan.hw_probe.v1` JSON output emitted by the C++ P3 live hardware probe
//! (`engine/include_internal/zwaan_adaptive_exec.h`).
//!
//! When `!pcie.measured` or `rel_iqr > MAX_PROBE_REL_IQR`, callers must fall back to
//! `estimate_pcie_bw_gbs()` with `pcie_bw_measured = false` (skipping UMA / D3cold GPUs).

use serde::{Deserialize, Serialize};

pub const HW_PROBE_SCHEMA_VERSION: &str = "zwaan.hw_probe.v1";
pub const MAX_PROBE_REL_IQR: f64 = 0.35;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PcieProbeMetrics {
    pub measured: bool,
    pub skipped_reason: String,
    #[serde(default)]
    pub transfer_bytes: u64,
    #[serde(default)]
    pub pinned_h2d_gbs: f64,
    #[serde(default)]
    pub pinned_d2h_gbs: f64,
    #[serde(default)]
    pub pageable_h2d_gbs: f64,
    #[serde(default)]
    pub pageable_d2h_gbs: f64,
    #[serde(default)]
    pub lat_4k_h2d_us: f64,
    #[serde(default)]
    pub lat_4k_d2h_us: f64,
    #[serde(default)]
    pub pinned_h2d_rel_iqr: f64,
    #[serde(default)]
    pub pinned_d2h_rel_iqr: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DdrSweepPoint {
    pub threads: i32,
    pub bw_gbs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DdrProbeMetrics {
    #[serde(default)]
    pub l3_bytes_reported: u64,
    #[serde(default)]
    pub working_set_bytes: u64,
    #[serde(default)]
    pub probe_threads: i32,
    #[serde(default)]
    pub peak_bw_gbs: f64,
    #[serde(default)]
    pub rel_iqr: f64,
    #[serde(default)]
    pub sweep: Vec<DdrSweepPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ComputeProbeMetrics {
    #[serde(default)]
    pub cpu_moe_gflops: f64,
    #[serde(default)]
    pub gpu_moe_gflops: f64,
    #[serde(default)]
    pub cpu_moe_rel_iqr: f64,
    #[serde(default)]
    pub gpu_moe_rel_iqr: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdaptiveProbeReport {
    pub schema_version: String,
    pub probed: bool,
    #[serde(default)]
    pub probe_elapsed_ms: f64,
    pub pcie: PcieProbeMetrics,
    pub ddr: DdrProbeMetrics,
    #[serde(default)]
    pub compute: ComputeProbeMetrics,
}

impl AdaptiveProbeReport {
    /// Parse a `zwaan.hw_probe.v1` JSON payload, rejecting unexpected schema versions.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let rep: Self =
            serde_json::from_str(raw).map_err(|e| format!("invalid hw probe JSON: {e}"))?;
        if rep.schema_version != HW_PROBE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported hw probe schema {:?} (expected {:?})",
                rep.schema_version, HW_PROBE_SCHEMA_VERSION
            ));
        }
        Ok(rep)
    }

    /// Return validated measured pinned PCIe `(h2d_gbs, d2h_gbs, pageable_h2d_gbs)`, or `None`
    /// when probe was skipped, failed, non-finite, or exceeded `MAX_PROBE_REL_IQR`.
    pub fn reliable_pcie_gbs(&self, is_uma: bool, runtime_status: &str) -> Option<(f64, f64, f64)> {
        if is_uma || runtime_status.eq_ignore_ascii_case("suspended") || !self.pcie.measured {
            return None;
        }
        if !self.pcie.pinned_h2d_rel_iqr.is_finite()
            || !self.pcie.pinned_d2h_rel_iqr.is_finite()
            || self.pcie.pinned_h2d_rel_iqr > MAX_PROBE_REL_IQR
            || self.pcie.pinned_d2h_rel_iqr > MAX_PROBE_REL_IQR
        {
            return None;
        }
        let h2d = self.pcie.pinned_h2d_gbs;
        let d2h = self.pcie.pinned_d2h_gbs;
        let pg = self.pcie.pageable_h2d_gbs;
        if !h2d.is_finite() || h2d <= 0.0 || !d2h.is_finite() || d2h <= 0.0 {
            return None;
        }
        let pg_clean = if pg.is_finite() && pg > 0.0 {
            pg
        } else {
            h2d * 0.55
        };
        Some((h2d, d2h, pg_clean))
    }

    /// Return validated measured DDR peak bandwidth (GB/s) when variance is within bounds.
    pub fn reliable_ddr_peak_gbs(&self) -> Option<(f64, usize)> {
        let bw = self.ddr.peak_bw_gbs;
        if !self.probed
            || !bw.is_finite()
            || bw <= 0.0
            || !self.ddr.rel_iqr.is_finite()
            || self.ddr.rel_iqr > MAX_PROBE_REL_IQR
        {
            return None;
        }
        Some((bw, self.ddr.probe_threads.max(1) as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_probe_and_enforces_iqr_uma_d3cold_guards() {
        let raw = r#"{
            "schema_version": "zwaan.hw_probe.v1",
            "probed": true,
            "probe_elapsed_ms": 34.2,
            "pcie": {
                "measured": true,
                "skipped_reason": "none",
                "transfer_bytes": 4194304,
                "pinned_h2d_gbs": 3.12,
                "pinned_d2h_gbs": 3.09,
                "pageable_h2d_gbs": 2.1,
                "pageable_d2h_gbs": 2.0,
                "lat_4k_h2d_us": 4.2,
                "lat_4k_d2h_us": 4.5,
                "pinned_h2d_rel_iqr": 0.04,
                "pinned_d2h_rel_iqr": 0.05
            },
            "ddr": {
                "l3_bytes_reported": 8388608,
                "working_set_bytes": 134217728,
                "probe_threads": 4,
                "peak_bw_gbs": 38.5,
                "rel_iqr": 0.02,
                "sweep": [{"threads": 1, "bw_gbs": 16.6}, {"threads": 4, "bw_gbs": 38.5}]
            }
        }"#;
        let rep = AdaptiveProbeReport::from_json_str(raw).unwrap();
        assert_eq!(
            rep.reliable_pcie_gbs(false, "active"),
            Some((3.12, 3.09, 2.1))
        );
        assert_eq!(rep.reliable_pcie_gbs(true, "active"), None);
        assert_eq!(rep.reliable_pcie_gbs(false, "suspended"), None);
        assert_eq!(rep.reliable_ddr_peak_gbs(), Some((38.5, 4)));

        let mut noisy = rep.clone();
        noisy.pcie.pinned_h2d_rel_iqr = 0.50;
        assert_eq!(noisy.reliable_pcie_gbs(false, "active"), None);
    }
}
