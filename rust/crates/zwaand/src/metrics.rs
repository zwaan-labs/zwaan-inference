//! Lock-free operational metrics off the inference hot path (`/api/metrics` JSON and `/metrics`
//! Prometheus 0.0.4 exposition). Never acquires scheduler or execution locks.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::extract::{Query, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use zwaan_core::safety_floor::{compute_host_available_floor_bytes, PlatformTelemetryCapabilities};

use crate::api::AppState;
use crate::request_id::current_request_id;

const MIB: f64 = 1_048_576.0;
const HIST_BUCKETS: usize = 10;

pub const TTFT_BOUNDS_MS: [u64; HIST_BUCKETS] =
    [10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 15000];
pub const ITL_BOUNDS_MS: [u64; HIST_BUCKETS] = [5, 10, 20, 35, 50, 75, 100, 200, 500, 1000];
pub const E2E_BOUNDS_MS: [u64; HIST_BUCKETS] =
    [50, 100, 250, 500, 1000, 2500, 5000, 15000, 30000, 60000];

/// Fixed-bucket lock-free latency histogram (zero allocation, zero mutex).
pub struct AtomicHistogram {
    bounds_ms: [u64; HIST_BUCKETS],
    buckets: [AtomicU64; HIST_BUCKETS + 1],
    count: AtomicU64,
    sum_us: AtomicU64,
    max_us: AtomicU64,
}

impl AtomicHistogram {
    pub const fn new(bounds_ms: [u64; HIST_BUCKETS]) -> Self {
        Self {
            bounds_ms,
            buckets: [const { AtomicU64::new(0) }; HIST_BUCKETS + 1],
            count: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
        }
    }

    pub fn observe_ms(&self, value_ms: f64) {
        if !value_ms.is_finite() || value_ms < 0.0 {
            return;
        }
        let us = (value_ms * 1000.0).round() as u64;
        let idx = self
            .bounds_ms
            .iter()
            .position(|&b| value_ms <= b as f64)
            .unwrap_or(HIST_BUCKETS);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(us, Ordering::Relaxed);
        self.max_us.fetch_max(us, Ordering::Relaxed);
    }

    fn quantile_upper_bound_ms(&self, q: f64) -> Option<f64> {
        let total = self.count.load(Ordering::Relaxed);
        if total == 0 {
            return None;
        }
        let target = ((total as f64) * q).ceil().max(1.0) as u64;
        let mut cum = 0u64;
        for (i, slot) in self.buckets.iter().enumerate() {
            cum += slot.load(Ordering::Relaxed);
            if cum >= target {
                return Some(if i < HIST_BUCKETS {
                    self.bounds_ms[i] as f64
                } else {
                    self.max_us.load(Ordering::Relaxed) as f64 / 1000.0
                });
            }
        }
        None
    }

    pub fn snapshot(&self) -> Value {
        let count = self.count.load(Ordering::Relaxed);
        let sum_ms = self.sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let mean_ms = (count > 0).then_some(sum_ms / count as f64);
        let max_ms = (count > 0).then(|| self.max_us.load(Ordering::Relaxed) as f64 / 1000.0);
        json!({
            "count": count,
            "sum_ms": sum_ms,
            "mean_ms": mean_ms,
            "max_ms": max_ms,
            "p50_le_ms": self.quantile_upper_bound_ms(0.50),
            "p95_le_ms": self.quantile_upper_bound_ms(0.95),
            "p99_le_ms": self.quantile_upper_bound_ms(0.99),
        })
    }

    fn write_prometheus(&self, out: &mut String, name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        let mut cum = 0u64;
        for (i, &bound) in self.bounds_ms.iter().enumerate() {
            cum += self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {cum}");
        }
        cum += self.buckets[HIST_BUCKETS].load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {cum}");
        let sum_ms = self.sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let _ = writeln!(out, "{name}_sum {sum_ms:.3}");
        let _ = writeln!(out, "{name}_count {cum}");
    }
}

pub struct DaemonMetrics {
    pub requests_admitted: AtomicU64,
    pub requests_completed: AtomicU64,
    pub requests_cancelled: AtomicU64,
    pub requests_timed_out: AtomicU64,
    pub requests_failed: AtomicU64,
    pub rejected_queue_full: AtomicU64,
    pub rejected_invalid: AtomicU64,
    pub rejected_not_ready: AtomicU64,
    pub rejected_too_large: AtomicU64,
    pub rejected_auth: AtomicU64,
    pub rejected_resource: AtomicU64,
    pub ttft_ms: AtomicHistogram,
    pub itl_ms: AtomicHistogram,
    pub e2e_ms: AtomicHistogram,
}

impl Default for DaemonMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl DaemonMetrics {
    pub const fn new() -> Self {
        Self {
            requests_admitted: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            requests_timed_out: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            rejected_queue_full: AtomicU64::new(0),
            rejected_invalid: AtomicU64::new(0),
            rejected_not_ready: AtomicU64::new(0),
            rejected_too_large: AtomicU64::new(0),
            rejected_auth: AtomicU64::new(0),
            rejected_resource: AtomicU64::new(0),
            ttft_ms: AtomicHistogram::new(TTFT_BOUNDS_MS),
            itl_ms: AtomicHistogram::new(ITL_BOUNDS_MS),
            e2e_ms: AtomicHistogram::new(E2E_BOUNDS_MS),
        }
    }

    pub fn record_admitted(&self) {
        self.requests_admitted.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_completed(&self, ttft_ms: f64, itl_ms: f64, e2e_ms: f64) {
        self.requests_completed.fetch_add(1, Ordering::Relaxed);
        if ttft_ms > 0.0 {
            self.ttft_ms.observe_ms(ttft_ms);
        }
        if itl_ms > 0.0 {
            self.itl_ms.observe_ms(itl_ms);
        }
        if e2e_ms > 0.0 {
            self.e2e_ms.observe_ms(e2e_ms);
        }
    }
    pub fn record_cancelled(&self) {
        self.requests_cancelled.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_timed_out(&self) {
        self.requests_timed_out.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_failed(&self) {
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_queue_full(&self) {
        self.rejected_queue_full.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_invalid(&self) {
        self.rejected_invalid.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_not_ready(&self) {
        self.rejected_not_ready.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_too_large(&self) {
        self.rejected_too_large.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_auth_reject(&self) {
        self.rejected_auth.fetch_add(1, Ordering::Relaxed);
    }
    pub fn record_resource_reject(&self) {
        self.rejected_resource.fetch_add(1, Ordering::Relaxed);
    }

    pub fn rejected_total(&self) -> u64 {
        self.rejected_queue_full.load(Ordering::Relaxed)
            + self.rejected_invalid.load(Ordering::Relaxed)
            + self.rejected_not_ready.load(Ordering::Relaxed)
            + self.rejected_too_large.load(Ordering::Relaxed)
            + self.rejected_auth.load(Ordering::Relaxed)
            + self.rejected_resource.load(Ordering::Relaxed)
    }
}

/// Non-blocking snapshot built strictly from atomics and `try_read()` on cached state.
pub fn build_metrics_snapshot(state: &AppState) -> Value {
    let m = &state.metrics;
    let draining = state.draining.load(Ordering::Acquire);
    let active_requests = state.active_requests.load(Ordering::Relaxed);
    let max_q = state.max_queue_depth;
    let queue_depth = max_q.saturating_sub(state.queue_permits.available_permits());

    let (model_ready, model_state, sched_snap) = if let Some(ref rt) = state.inprocess {
        let st = rt.try_status();
        let ready = !draining && st.as_ref().is_some_and(|s| s.ready && s.state == "READY");
        let state_label = if draining {
            "DRAINING".to_string()
        } else {
            st.map(|s| s.state).unwrap_or_else(|| "BUSY".to_string())
        };
        (ready, state_label, rt.try_scheduler_snapshot())
    } else {
        let ok = !draining && state.backend_healthy.load(Ordering::Relaxed);
        (
            ok,
            if draining {
                "DRAINING"
            } else if ok {
                "READY"
            } else {
                "NOT_READY"
            }
            .to_string(),
            None,
        )
    };

    let (mem_snapshot, safety_snapshot) = if let Ok(tel) = state.telemetry.try_read() {
        let caps =
            PlatformTelemetryCapabilities::detect(std::env::consts::OS, tel.ram.as_ref(), &tel.gpu);
        let ram_floor_bytes = tel
            .ram
            .as_ref()
            .and_then(compute_host_available_floor_bytes);
        let ram_avail_mib = tel.ram.as_ref().map(|r| r.effective_available_mib());
        let ram_floor_mib = ram_floor_bytes.map(|b| b as f64 / MIB);
        let ram_headroom_mib = match (ram_avail_mib, ram_floor_mib) {
            (Some(a), Some(f)) => Some(a - f),
            _ => None,
        };
        let ram_floor_breached = ram_headroom_mib.is_some_and(|h| h < 0.0);
        (
            json!({
                "host_ram_available_mib": ram_avail_mib,
                "host_ram_total_mib": tel.ram.as_ref().map(|r| r.total_mib),
                "gpu_available": tel.gpu.available,
                "gpu_vram_free_mib": tel.gpu.available.then_some(tel.gpu.free_mib),
                "gpu_vram_total_mib": tel.gpu.available.then_some(tel.gpu.total_mib),
                "is_unified_memory": caps.is_unified_memory,
            }),
            json!({
                "host_ram_floor_mib": ram_floor_mib,
                "host_ram_headroom_mib": ram_headroom_mib,
                "host_ram_floor_breached": ram_floor_breached,
                "has_psi": caps.has_psi,
            }),
        )
    } else {
        (Value::Null, Value::Null)
    };

    let mut out = json!({
        "model_ready": model_ready,
        "model_state": model_state,
        "draining": draining,
        "queue_depth": queue_depth,
        "max_queue_depth": max_q,
        "active_requests": active_requests,
        "requests": {
            "admitted_total": m.requests_admitted.load(Ordering::Relaxed),
            "completed_total": m.requests_completed.load(Ordering::Relaxed),
            "cancelled_total": m.requests_cancelled.load(Ordering::Relaxed),
            "timed_out_total": m.requests_timed_out.load(Ordering::Relaxed),
            "failed_total": m.requests_failed.load(Ordering::Relaxed),
            "rejected_total": m.rejected_total(),
            "rejected_queue_full_total": m.rejected_queue_full.load(Ordering::Relaxed),
            "rejected_invalid_total": m.rejected_invalid.load(Ordering::Relaxed),
            "rejected_not_ready_total": m.rejected_not_ready.load(Ordering::Relaxed),
            "rejected_too_large_total": m.rejected_too_large.load(Ordering::Relaxed),
            "rejected_auth_total": m.rejected_auth.load(Ordering::Relaxed),
            "rejected_resource_total": m.rejected_resource.load(Ordering::Relaxed),
        },
        "latency": {
            "ttft_ms": m.ttft_ms.snapshot(),
            "itl_ms": m.itl_ms.snapshot(),
            "e2e_ms": m.e2e_ms.snapshot(),
        },
        "memory": mem_snapshot,
        "safety_floor": safety_snapshot,
        "scheduler": sched_snap,
    });
    if let Some(id) = current_request_id() {
        out["request_id"] = json!(id);
    }
    out
}

pub fn render_prometheus(state: &AppState, snap: &Value) -> String {
    let mut out = String::with_capacity(2048);
    let ready = u64::from(snap["model_ready"].as_bool().unwrap_or(false));
    let draining = u64::from(snap["draining"].as_bool().unwrap_or(false));
    let qd = snap["queue_depth"].as_u64().unwrap_or(0);
    let max_qd = snap["max_queue_depth"].as_u64().unwrap_or(0);
    let active = snap["active_requests"].as_u64().unwrap_or(0);
    let reqs = &snap["requests"];

    let _ = writeln!(out, "# HELP zwaand_model_ready 1 when model is loaded and admission-ready.\n# TYPE zwaand_model_ready gauge\nzwaand_model_ready {ready}");
    let _ = writeln!(out, "# HELP zwaand_draining 1 during graceful shutdown drain.\n# TYPE zwaand_draining gauge\nzwaand_draining {draining}");
    let _ = writeln!(out, "# HELP zwaand_queue_depth Current in-flight/queued gateway permits.\n# TYPE zwaand_queue_depth gauge\nzwaand_queue_depth {qd}");
    let _ = writeln!(out, "# HELP zwaand_queue_capacity Configured maximum gateway queue depth.\n# TYPE zwaand_queue_capacity gauge\nzwaand_queue_capacity {max_qd}");
    let _ = writeln!(out, "# HELP zwaand_active_requests Active HTTP inference requests.\n# TYPE zwaand_active_requests gauge\nzwaand_active_requests {active}");

    let _ = writeln!(
        out,
        "# HELP zwaand_requests_total Request lifecycle counts.\n# TYPE zwaand_requests_total counter"
    );
    for (label, key) in [
        ("admitted", "admitted_total"),
        ("completed", "completed_total"),
        ("cancelled", "cancelled_total"),
        ("timed_out", "timed_out_total"),
        ("failed", "failed_total"),
    ] {
        let v = reqs[key].as_u64().unwrap_or(0);
        let _ = writeln!(out, "zwaand_requests_total{{outcome=\"{label}\"}} {v}");
    }
    let _ = writeln!(
        out,
        "# HELP zwaand_requests_rejected_total Rejected request counts by reason.\n# TYPE zwaand_requests_rejected_total counter"
    );
    for (label, key) in [
        ("queue_full", "rejected_queue_full_total"),
        ("invalid", "rejected_invalid_total"),
        ("not_ready", "rejected_not_ready_total"),
        ("too_large", "rejected_too_large_total"),
        ("auth", "rejected_auth_total"),
        ("resource", "rejected_resource_total"),
    ] {
        let v = reqs[key].as_u64().unwrap_or(0);
        let _ = writeln!(
            out,
            "zwaand_requests_rejected_total{{reason=\"{label}\"}} {v}"
        );
    }

    state.metrics.ttft_ms.write_prometheus(
        &mut out,
        "zwaand_ttft_ms",
        "Time to first token in milliseconds.",
    );
    state.metrics.itl_ms.write_prometheus(
        &mut out,
        "zwaand_itl_ms",
        "Mean inter-token latency per request in milliseconds.",
    );
    state.metrics.e2e_ms.write_prometheus(
        &mut out,
        "zwaand_request_duration_ms",
        "End-to-end request duration in milliseconds.",
    );

    if let Some(avail) = snap["memory"]["host_ram_available_mib"].as_f64() {
        let _ = writeln!(out, "# HELP zwaand_host_ram_available_mib Cached host RAM available (MiB).\n# TYPE zwaand_host_ram_available_mib gauge\nzwaand_host_ram_available_mib {avail:.1}");
    }
    if let Some(floor) = snap["safety_floor"]["host_ram_floor_mib"].as_f64() {
        let _ = writeln!(out, "# HELP zwaand_host_ram_floor_mib Dynamic host RAM safety floor (MiB).\n# TYPE zwaand_host_ram_floor_mib gauge\nzwaand_host_ram_floor_mib {floor:.1}");
    }
    if let Some(vram) = snap["memory"]["gpu_vram_free_mib"].as_f64() {
        let _ = writeln!(out, "# HELP zwaand_gpu_vram_free_mib Cached GPU VRAM free (MiB).\n# TYPE zwaand_gpu_vram_free_mib gauge\nzwaand_gpu_vram_free_mib {vram:.1}");
    }
    if let Some(s) = snap.get("scheduler").filter(|v| v.is_object()) {
        for (metric, key) in [
            ("zwaand_scheduler_queued_requests", "queued_reqs"),
            ("zwaand_scheduler_active_requests", "active_reqs"),
            (
                "zwaand_scheduler_tokens_prefilled_total",
                "tokens_prefilled_total",
            ),
            (
                "zwaand_scheduler_tokens_decoded_total",
                "tokens_decoded_total",
            ),
        ] {
            if let Some(v) = s[key].as_u64() {
                let _ = writeln!(out, "{metric} {v}");
            }
        }
    }
    out
}

#[derive(Debug, Deserialize)]
pub struct MetricsQuery {
    format: Option<String>,
}

pub async fn api_metrics(State(state): State<AppState>) -> Json<Value> {
    Json(build_metrics_snapshot(&state))
}

pub async fn prometheus_metrics(
    State(state): State<AppState>,
    Query(query): Query<MetricsQuery>,
    req: Request,
) -> Response {
    let snap = build_metrics_snapshot(&state);
    let wants_json = query
        .format
        .as_deref()
        .is_some_and(|f| f.eq_ignore_ascii_case("json"))
        || req
            .headers()
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|a| a.contains("application/json"));
    if wants_json {
        return (StatusCode::OK, Json(snap)).into_response();
    }
    let body = render_prometheus(&state, &snap);
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}
