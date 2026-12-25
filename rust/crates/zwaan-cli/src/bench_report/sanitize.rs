//! Strict allow-list anonymization and GitHub Discussions Markdown rendering for
//! `zwaan bench --share` (`zwaan.hardware_report.v1`).

use std::path::Path;

use serde_json::{json, Map, Value};
use zwaan_core::command::LaunchPlan;
use zwaan_core::gguf::GgufLayout;
use zwaan_core::hw_discovery::HardwareProfile;
use zwaan_core::planner::{NativeExecutionPlan, PlanExplainability};

pub const REPORT_SCHEMA: &str = "zwaan.hardware_report.v1";
pub const DISCUSSIONS_URL: &str =
    "https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports";

pub(crate) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub(crate) fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Convert Unix epoch seconds to UTC `YYYY-MM-DD` using Howard Hinnant's civil-from-days formula
/// (stdlib-only, zero external date crates).
pub fn utc_date_from_unix(unix_secs: u64) -> String {
    let z = (unix_secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}")
}

/// Return ONLY the basename of a model path (stripping POSIX & Windows directory prefixes).
pub fn sanitize_model_name(raw: Option<&Path>) -> Option<String> {
    let raw_str = raw?.to_string_lossy();
    let base = raw_str.rsplit(['/', '\\']).next().unwrap_or("").trim();
    if base.is_empty() {
        return None;
    }
    let clean: String = base.chars().filter(|c| !c.is_control()).take(120).collect();
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

fn sanitize_driver_version(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("none") {
        return None;
    }
    let clean: String = s
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        .take(48)
        .collect();
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

/// Strip embedded PCI bus addresses (e.g. `0000:00:02.0`) from synthesized GPU display names.
pub fn sanitize_gpu_name(raw: &str) -> String {
    let tokens: Vec<String> = raw
        .split_whitespace()
        .filter_map(|tok| {
            let trimmed = tok.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | ','));
            let looks_like_bdf = trimmed.len() == 12
                && trimmed.as_bytes().get(4) == Some(&b':')
                && trimmed.as_bytes().get(7) == Some(&b':')
                && trimmed.as_bytes().get(10) == Some(&b'.')
                && trimmed
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() || matches!(c, ':' | '.'));
            if looks_like_bdf {
                let prefix: String = tok
                    .chars()
                    .take_while(|&c| matches!(c, '(' | '['))
                    .collect();
                let suffix: String = tok
                    .chars()
                    .rev()
                    .take_while(|&c| matches!(c, ')' | ']' | ','))
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                if prefix.is_empty() && suffix.is_empty() {
                    None
                } else {
                    Some(format!("{prefix}{suffix}"))
                }
            } else {
                Some(tok.to_string())
            }
        })
        .collect();
    tokens
        .join(" ")
        .replace("( ", "(")
        .replace(" )", ")")
        .replace("()", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Strict allow-list hardware summary: omits PCI bus IDs, host fingerprints, core ID lists,
/// hostnames, usernames, and exact memory usage snapshots.
pub fn sanitize_hardware(hw: &HardwareProfile, ddr_bw_gbs: f64) -> Value {
    let gpus: Vec<Value> = hw
        .gpus
        .iter()
        .map(|g| {
            let backends: Vec<&'static str> =
                g.supported_backends.iter().map(|b| b.as_str()).collect();
            json!({
                "vendor": g.vendor_name,
                "name": sanitize_gpu_name(&g.name),
                "backend": g.backend.as_str(),
                "supported_backends": backends,
                "usable": g.usable,
                "is_unified_memory": g.is_unified_memory,
                "total_vram_mib": round1(g.total_vram_mib),
                "driver_version": sanitize_driver_version(g.driver_version.as_deref()),
                "pcie_max_speed_gts": round1(g.pcie_max_speed_gts),
                "pcie_max_width": g.pcie_max_width,
                "pcie_max_bw_gbs": round1(g.pcie_max_bw_gbs),
            })
        })
        .collect();

    json!({
        "os": hw.os,
        "arch": hw.cpu.arch,
        "cpu": {
            "model_name": hw.cpu.model_name,
            "physical_cores": hw.cpu.physical_cores,
            "logical_cores": hw.cpu.logical_cores,
            "smt_enabled": hw.cpu.smt_enabled,
            "is_hybrid_pe": hw.cpu.is_hybrid_pe,
            "p_cores": hw.cpu.p_core_logical_ids.len(),
            "e_cores": hw.cpu.e_core_logical_ids.len(),
            "numa_nodes": hw.cpu.numa_nodes,
            "isa": hw.cpu.isa.summary_tag(),
            "l1d_kib": hw.cpu.caches.l1d_kib,
            "l2_kib": hw.cpu.caches.l2_kib,
            "l3_kib": hw.cpu.caches.l3_kib,
            "measured_ddr_bw_gbs": round2(ddr_bw_gbs),
        },
        "memory": {
            "ram_total_gib": round1(hw.system.ram_total_mib / 1024.0),
            "swap_total_gib": round1(hw.system.swap_total_mib / 1024.0),
            "desktop_session": hw.system.desktop_session,
        },
        "primary_backend": hw.primary_backend.as_str(),
        "usable_gpu_count": hw.usable_gpu_count,
        "gpus": gpus,
    })
}

/// Strict allow-list model summary: filename basename + structural GGUF capabilities only.
pub fn sanitize_model(
    layout: Option<&GgufLayout>,
    model_path: Option<&Path>,
    arch_class: &str,
    has_routed_moe: bool,
    is_embedding_only: bool,
) -> Value {
    let name = sanitize_model_name(model_path);
    if let Some(l) = layout {
        let caps = &l.capabilities;
        json!({
            "name": name,
            "architecture": l.architecture,
            "architecture_class": caps.architecture_class_label(),
            "quantization": caps.quants.primary_weight_tag(),
            "weight_size_gib": round2(caps.total_weight_mib / 1024.0),
            "shard_count": l.shard_count.max(1),
            "n_layers": caps.n_layers,
            "ctx_train": caps.structure.context_length_train,
            "has_routed_moe": caps.has_routed_moe(),
            "expert_count": caps.experts.expert_count,
            "expert_used_default": caps.experts.expert_used_default,
            "is_hybrid_recurrent": caps.is_hybrid_recurrent(),
            "has_sparse_indexer": caps.attention.has_sparse_indexer,
            "is_embedding_only": caps.embedding.is_embedding_only,
        })
    } else if name.is_some() || arch_class != "Unknown" {
        json!({
            "name": name,
            "architecture_class": arch_class,
            "has_routed_moe": has_routed_moe,
            "is_embedding_only": is_embedding_only,
        })
    } else {
        Value::Null
    }
}

/// Strict allow-list execution plan summary (omits binary path, argv, env, LoRA paths).
pub fn sanitize_plan(
    plan: Option<&LaunchPlan>,
    allocated_ctx: Option<u32>,
    kv_cache_type: Option<&str>,
) -> Value {
    if let Some(lp) = plan {
        let eff_ctx =
            allocated_ctx.or_else(|| lp.effective_memory_config.as_ref().map(|e| e.num_ctx));
        let eff_kv = kv_cache_type.map(str::to_string).or_else(|| {
            lp.effective_memory_config
                .as_ref()
                .map(|e| e.kv_cache_type.clone())
        });
        if let Some(ref p) = lp.placement {
            return json!({
                "regime": p.memory_regime.as_str(),
                "mode": p.mode.as_str(),
                "allocated_ctx": eff_ctx,
                "kv_cache_type": eff_kv,
                "kv_placement": p.kv_placement,
                "n_gpu_layers": p.n_gpu_layers,
                "total_layers": p.total_layers,
                "gpu_moe_layers": p.gpu_moe_layers,
                "total_moe_layers": p.total_moe_layers,
                "load_mode": lp.load_mode.as_deref().or(p.load_mode.as_deref()),
                "p3_buffers": p.p3_buffers,
                "has_ref_extensions": lp.has_ref_extensions,
            });
        }
        return json!({
            "allocated_ctx": eff_ctx,
            "kv_cache_type": eff_kv,
            "load_mode": lp.load_mode,
            "has_ref_extensions": lp.has_ref_extensions,
        });
    }
    if allocated_ctx.is_some() || kv_cache_type.is_some() {
        json!({
            "allocated_ctx": allocated_ctx,
            "kv_cache_type": kv_cache_type,
        })
    } else {
        Value::Null
    }
}

/// Strict allow-list summary of a `NativeExecutionPlan` (omits PCI bus IDs, file paths, argv, env).
pub fn sanitize_native_plan(np: &NativeExecutionPlan) -> Value {
    let p = &np.placement;
    json!({
        "regime": p.memory_regime.as_str(),
        "mode": p.mode.as_str(),
        "allocated_ctx": np.effective_num_ctx,
        "kv_cache_type": np.effective_kv_cache_type,
        "kv_placement": p.kv_placement,
        "n_gpu_layers": p.n_gpu_layers,
        "total_layers": p.total_layers,
        "gpu_moe_layers": p.gpu_moe_layers,
        "total_moe_layers": p.total_moe_layers,
        "load_mode": p.load_mode,
        "lazy_mode": p.lazy_mode,
        "no_host": p.no_host,
        "p3_buffers": p.p3_buffers,
        "vram_reserve_mib": p.vram_reserve_mib,
        "threads": np.threads,
        "threads_batch": np.threads_batch,
        "has_ref_extensions": false,
    })
}

/// Serialize `PlanExplainability` (contains no paths, bus IDs, tokens, or prompts).
/// Explicitly separated from measured `benchmark.profiles.native.*` metrics.
pub fn sanitize_explainability(exp: Option<&PlanExplainability>) -> Value {
    exp.and_then(|e| serde_json::to_value(e).ok())
        .unwrap_or(Value::Null)
}

/// Strict allow-list sanitizer for `/props` -> `argus` runtime + Level-1 decode profile metrics.
pub fn sanitize_zwaan_runtime(zwaan_val: &Value) -> Value {
    let Some(obj) = zwaan_val.as_object() else {
        return Value::Null;
    };
    let mut out = Map::new();
    for &key in &[
        "enabled",
        "auto",
        "k1",
        "p3_ready",
        "p3_coalesce",
        "hea_parallel",
    ] {
        if let Some(v) = obj.get(key).and_then(Value::as_bool) {
            out.insert(key.into(), Value::Bool(v));
        }
    }
    for &key in &["backend", "hea_mode"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            let clean: String = s
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .take(32)
                .collect();
            if !clean.is_empty() {
                out.insert(key.into(), Value::String(clean));
            }
        }
    }
    for &key in &[
        "p3_calls",
        "kv_mirror_cells",
        "kv_total_cells",
        "s1_gpu_calls",
        "s1_split_calls",
        "s1_parallel_calls",
        "s1_serial_calls",
        "hea_last_gpu_cells",
        "hea_last_total_cells",
        "hea_equilibrium_cells",
        "k1_cpu_calls",
    ] {
        if let Some(n) = obj.get(key).and_then(Value::as_u64) {
            out.insert(key.into(), json!(n));
        }
    }
    if let Some(dp) = obj
        .get("profile")
        .or_else(|| obj.get("decode_profile"))
        .and_then(Value::as_object)
    {
        let mut prof = Map::new();
        for &key in &["level", "decode_tokens", "hea_merge_samples"] {
            if let Some(n) = dp.get(key).and_then(Value::as_u64) {
                prof.insert(key.into(), json!(n));
            }
        }
        for &key in &[
            "decode_wall_ms",
            "d2h_sync_ms",
            "h2d_kib_per_tok",
            "d2h_kib_per_tok",
            "gpu_active_hw_ms",
            "gpu_idle_ms",
            "overlap_upper_bound_ms",
            "hea_gpu_pre_hw_ms",
            "hea_cpu_paired_ms",
            "hea_overlap_upper_bound_ms",
            "hea_overlap_launches_per_tok",
            "hea_merge_hw_ms",
            "splits_per_tok",
            "cpu_mm_compute_ms",
            "cpu_mmid_compute_ms",
        ] {
            if let Some(f) = dp.get(key).and_then(Value::as_f64) {
                prof.insert(key.into(), json!(round2(f)));
            }
        }
        if !prof.is_empty() {
            out.insert("decode_profile".into(), Value::Object(prof));
        }
    }
    if out.is_empty() {
        Value::Null
    } else {
        Value::Object(out)
    }
}

/// Render a ready-to-paste GitHub Discussions Markdown card with summary table + collapsible JSON.
pub fn render_discussion_markdown(report: &Value) -> String {
    let ver = report
        .get("zwaan_version")
        .and_then(Value::as_str)
        .unwrap_or(zwaan_core::VERSION);
    let date = report
        .get("date_utc")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let run_mode = report
        .get("run_mode")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let os = report
        .pointer("/hardware/os")
        .and_then(Value::as_str)
        .unwrap_or("?");
    let arch = report
        .pointer("/hardware/arch")
        .and_then(Value::as_str)
        .unwrap_or("?");
    let cpu = report
        .pointer("/hardware/cpu/model_name")
        .and_then(Value::as_str)
        .unwrap_or("?");
    let isa = report
        .pointer("/hardware/cpu/isa")
        .and_then(Value::as_str)
        .unwrap_or("?");
    let ddr = report
        .pointer("/hardware/cpu/measured_ddr_bw_gbs")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let ram_gib = report
        .pointer("/hardware/memory/ram_total_gib")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let gpu_line = report
        .pointer("/hardware/gpus/0")
        .map(|g| {
            let name = g.get("name").and_then(Value::as_str).unwrap_or("none");
            let vram = g
                .get("total_vram_mib")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let backend = g.get("backend").and_then(Value::as_str).unwrap_or("cpu");
            let pcie = g
                .get("pcie_max_bw_gbs")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            format!("{name} ({vram:.0} MiB, `{backend}`, PCIe ~{pcie:.1} GB/s)")
        })
        .unwrap_or_else(|| "CPU-only".into());

    let mut md = String::new();
    md.push_str(&format!(
        "### Zwaan Inference v{ver} Community Hardware Benchmark (`{date}`)\n\n"
    ));
    md.push_str("| Component | Details |\n|---|---|\n");
    md.push_str(&format!(
        "| **Platform** | `{os}/{arch}` · RAM `{ram_gib:.1} GiB` · DDR `{ddr:.1} GB/s` |\n"
    ));
    md.push_str(&format!("| **CPU** | {cpu} (`{isa}`) |\n"));
    md.push_str(&format!("| **GPU** | {gpu_line} |\n"));

    if let Some(m) = report.get("model").filter(|v| v.is_object()) {
        let mname = m.get("name").and_then(Value::as_str).unwrap_or("unknown");
        let mclass = m
            .get("architecture_class")
            .and_then(Value::as_str)
            .unwrap_or("Unknown");
        let quant = m.get("quantization").and_then(Value::as_str).unwrap_or("?");
        let ctx = report
            .pointer("/plan/allocated_ctx")
            .and_then(Value::as_u64)
            .map(|c| c.to_string())
            .unwrap_or_else(|| "?".into());
        let kv = report
            .pointer("/plan/kv_cache_type")
            .and_then(Value::as_str)
            .unwrap_or("?");
        md.push_str(&format!(
            "| **Model / Plan** | `{mname}` (`{mclass}`, `{quant}`, ctx `{ctx}`, KV `{kv}`, `{run_mode}`) |\n"
        ));
    } else {
        md.push_str(&format!(
            "| **Run Mode** | `{run_mode}` (hardware-only probe) |\n"
        ));
    }
    if let Some(n) = report.get("native").filter(|v| v.is_object()) {
        let imp = n
            .get("implementation_name")
            .and_then(Value::as_str)
            .unwrap_or("?");
        let bk = n.get("backend_name").and_then(Value::as_str).unwrap_or("?");
        let kv = n.get("kv_dtype").and_then(Value::as_str).unwrap_or("?");
        let ver = n
            .get("artifact_version")
            .and_then(Value::as_str)
            .unwrap_or(ver);
        md.push_str(&format!(
            "| **Native Engine** | `{imp}` (`{bk}`, KV `{kv}`, v`{ver}`) |\n"
        ));
    }

    if let Some(profiles) = report
        .pointer("/benchmark/profiles")
        .and_then(Value::as_object)
    {
        if !profiles.is_empty() {
            md.push_str("\n| Profile | Decode (med / p95) | Prefill (med) | TTFT (med) | Prompt tok | Peak VRAM | HEA / S1 |\n");
            md.push_str("|---|---:|---:|---:|---:|---:|---|\n");
            let peak_vram = report
                .pointer("/benchmark/peak_vram_mib")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            for (k, entry) in profiles {
                if entry.get("mode").and_then(Value::as_str) == Some("embeddings") {
                    let rps = entry
                        .pointer("/req_per_sec/median")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let wms = entry
                        .pointer("/wall_ms/median")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let ptok = entry
                        .get("prompt_tokens_last")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    md.push_str(&format!(
                        "| `{k}` | {rps:.1} req/s | — | {wms:.1} ms | {ptok} | {peak_vram:.0} MiB | embeddings |\n"
                    ));
                } else {
                    let d_med = entry
                        .pointer("/decode_tok_s/median")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let d_p95 = entry
                        .pointer("/decode_tok_s/p95")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let p_med = entry
                        .pointer("/prompt_tok_s/median")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let ttft = entry
                        .pointer("/ttft_ms/median")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let ptok = entry
                        .get("measured_prompt_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let hea_mode = entry
                        .pointer("/zwaan_runtime/hea_mode")
                        .and_then(Value::as_str)
                        .unwrap_or("—");
                    let s1_split = entry
                        .pointer("/zwaan_runtime/s1_split_calls")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    md.push_str(&format!(
                        "| `{k}` | **{d_med:.2}** / {d_p95:.2} tok/s | {p_med:.1} tok/s | {ttft:.1} ms | {ptok} | {peak_vram:.0} MiB | `{hea_mode}` (split={s1_split}) |\n"
                    ));
                }
            }
        }
    }

    if let Some(exp) = report.get("explainability").filter(|v| v.is_object()) {
        let basis = exp
            .get("performance_basis")
            .and_then(Value::as_str)
            .unwrap_or("analytical_estimate_not_measured");
        let fg = exp
            .get("full_gpu_feasible")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let fg_pol = exp
            .get("full_gpu_feasible_under_policy")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let qm = exp
            .get("quality_mode")
            .and_then(Value::as_str)
            .unwrap_or("exact");
        let est_dec = exp
            .get("estimated_decode_tok_s")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let alts = exp
            .get("rejected_candidates")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        md.push_str(&format!(
            "\n> Planner analytical estimate (`{basis}`, NOT measured `benchmark.profiles.native.*`): `quality_mode={qm}`, `full_gpu_feasible={fg}` (`policy={fg_pol}`), est. decode `{est_dec:.2} tok/s`, alternatives `{alts}`.\n"
        ));
    }

    let pretty = serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into());
    md.push_str("\n<details>\n<summary>Anonymous JSON Report (<code>zwaan.hardware_report.v1</code>)</summary>\n\n```json\n");
    md.push_str(&pretty);
    md.push_str("\n```\n\n</details>\n");
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::summarize_stats;
    use zwaan_core::hw_discovery::{
        CpuCacheHierarchy, CpuIsaCapabilities, CpuTopology, GpuBackendKind, GpuProfile,
        SystemHealth,
    };

    fn sample_hw() -> HardwareProfile {
        HardwareProfile {
            os: "linux".into(),
            cpu: CpuTopology {
                model_name: "Test CPU 8-Core".into(),
                arch: "x86_64".into(),
                logical_cores: 8,
                physical_cores: 4,
                smt_enabled: true,
                is_hybrid_pe: false,
                p_core_logical_ids: vec![0, 1, 2, 3, 4, 5, 6, 7],
                e_core_logical_ids: vec![],
                numa_nodes: 1,
                caches: CpuCacheHierarchy {
                    l1d_kib: 192,
                    l1i_kib: 128,
                    l2_kib: 5120,
                    l3_kib: 8192,
                },
                isa: CpuIsaCapabilities {
                    avx2: true,
                    avx512f: true,
                    avx512vnni: true,
                    ..Default::default()
                },
                recommended_decode_threads: 4,
                recommended_batch_threads: 4,
                p_core_cpu_mask: Some("0-7".into()),
            },
            gpus: vec![
                GpuProfile {
                    index: 0,
                    bus_id: "0000:01:00.0".into(),
                    uuid: None,
                    vendor_id: "0x10de".into(),
                    device_id: "0x25a0".into(),
                    vendor_name: "NVIDIA".into(),
                    name: "Test GPU 4GB".into(),
                    backend: GpuBackendKind::Cuda,
                    usable: true,
                    cuda_usable: true,
                    supported_backends: vec![GpuBackendKind::Cuda, GpuBackendKind::Vulkan],
                    is_unified_memory: false,
                    runtime_status: "active".into(),
                    total_vram_mib: 4096.0,
                    free_vram_mib: 3500.0,
                    used_vram_mib: 596.0,
                    driver_version: Some("570.124.06".into()),
                    temperature_c: Some(55),
                    power_draw_w: Some(15.0),
                    power_limit_w: Some(60.0),
                    pcie_max_speed_gts: 8.0,
                    pcie_max_width: 4,
                    pcie_current_speed_gts: 8.0,
                    pcie_current_width: 4,
                    pcie_max_bw_gbs: 3.2,
                },
                GpuProfile {
                    index: 1,
                    bus_id: "0000:00:02.0".into(),
                    uuid: None,
                    vendor_id: "0x8086".into(),
                    device_id: "0x9a49".into(),
                    vendor_name: "Intel".into(),
                    name: "Intel iGPU (0000:00:02.0 0x9a49) [no vulkan-intel ICD]".into(),
                    backend: GpuBackendKind::Vulkan,
                    usable: false,
                    cuda_usable: false,
                    supported_backends: vec![],
                    is_unified_memory: true,
                    runtime_status: "active".into(),
                    total_vram_mib: 16000.0,
                    free_vram_mib: 12000.0,
                    used_vram_mib: 4000.0,
                    driver_version: None,
                    temperature_c: None,
                    power_draw_w: None,
                    power_limit_w: None,
                    pcie_max_speed_gts: 0.0,
                    pcie_max_width: 0,
                    pcie_current_speed_gts: 0.0,
                    pcie_current_width: 0,
                    pcie_max_bw_gbs: 0.0,
                },
            ],
            primary_backend: GpuBackendKind::Cuda,
            cuda_gpu_count: 1,
            usable_gpu_count: 1,
            system: SystemHealth {
                ram_total_mib: 32_768.0,
                ram_available_mib: 24_000.0,
                ram_used_mib: 8_768.0,
                swap_total_mib: 4_096.0,
                swap_free_mib: 4_096.0,
                swap_used_mib: 0.0,
                psi_some_avg10: None,
                psi_full_avg10: None,
                desktop_session: true,
                recommended_vram_reserve_mib: 1024.0,
                recommended_ram_reserve_mib: 2048.0,
                ram_available_is_estimated: None,
                memory_pressure_level: None,
            },
            fingerprint: "secret-machine-fingerprint-xyz".into(),
        }
    }

    #[test]
    fn utc_date_from_unix_handles_epoch_leap_and_2026() {
        assert_eq!(utc_date_from_unix(0), "1970-01-01");
        assert_eq!(utc_date_from_unix(1_709_164_800), "2024-02-29");
        assert_eq!(utc_date_from_unix(1_796_515_200), "2026-12-06");
    }

    #[test]
    fn sanitize_gpu_name_strips_embedded_pci_bus_id() {
        assert_eq!(
            sanitize_gpu_name("Intel iGPU (0000:00:02.0 0x9a49) [no vulkan-intel ICD]"),
            "Intel iGPU (0x9a49) [no vulkan-intel ICD]"
        );
        assert_eq!(
            sanitize_gpu_name("NVIDIA GeForce RTX 3050 Ti Laptop GPU"),
            "NVIDIA GeForce RTX 3050 Ti Laptop GPU"
        );
    }

    #[test]
    fn sanitize_model_name_strips_posix_and_windows_paths() {
        assert_eq!(
            sanitize_model_name(Some(Path::new("/home/alice/models/gemma-4-26B.gguf"))).as_deref(),
            Some("gemma-4-26B.gguf")
        );
        assert_eq!(
            sanitize_model_name(Some(Path::new(r"C:\Users\bob\Downloads\qwen4.gguf"))).as_deref(),
            Some("qwen4.gguf")
        );
        assert_eq!(sanitize_model_name(None), None);
    }

    #[test]
    fn anonymous_report_strips_pii_and_preserves_hea_telemetry() {
        let hw = sample_hw();
        let hw_json = sanitize_hardware(&hw, 31.42);
        let model_json = sanitize_model(
            None,
            Some(Path::new("/home/alice/secret/qwen4-35b.gguf")),
            "HybridMoE",
            true,
            false,
        );
        let raw_zwaan = json!({
            "enabled": true,
            "backend": "cuda",
            "model_path": "/home/alice/secret/qwen4-35b.gguf",
            "api_token": "super-secret-token",
            "s1_split_calls": 55,
            "s1_parallel_calls": 55,
            "hea_mode": "parallel_hea",
            "kv_mirror_cells": 45312,
            "kv_total_cells": 131072,
            "profile": {
                "level": 1,
                "decode_tokens": 64,
                "d2h_sync_ms": 6.683,
                "hea_gpu_pre_hw_ms": 8.996,
                "hea_overlap_upper_bound_ms": 8.996,
                "hea_merge_hw_ms": 0.141,
                "h2d_kib_per_tok": 337.5,
                "d2h_kib_per_tok": 491.9
            }
        });
        let zwaan_sanitized = sanitize_zwaan_runtime(&raw_zwaan);
        let report = json!({
            "schema": REPORT_SCHEMA,
            "zwaan_version": "2.6.0",
            "build_profile": "release",
            "date_utc": "2026-12-06",
            "anonymized": true,
            "discussions_url": DISCUSSIONS_URL,
            "run_mode": "standalone_ephemeral",
            "effective_workload": "chat",
            "hardware": hw_json,
            "model": model_json,
            "plan": sanitize_plan(None, Some(32768), Some("q4_0")),
            "benchmark": {
                "peak_vram_mib": 3450.0,
                "profiles": {
                    "K8": {
                        "decode_tok_s": summarize_stats(&[22.5, 23.0, 22.8]),
                        "prompt_tok_s": summarize_stats(&[450.0, 460.0, 455.0]),
                        "ttft_ms": summarize_stats(&[720.0, 730.0, 725.0]),
                        "measured_prompt_tokens": 512,
                        "zwaan_runtime": zwaan_sanitized,
                    }
                }
            }
        });

        let dumped = serde_json::to_string_pretty(&report).unwrap();
        for forbidden in [
            "alice",
            "/home/",
            "0000:01:00.0",
            "0000:00:02.0",
            "0x10de",
            "0x25a0",
            "secret-machine-fingerprint",
            "super-secret-token",
            "127.0.0.1",
        ] {
            assert!(
                !dumped.contains(forbidden),
                "leaked forbidden token `{forbidden}` in anonymous report:\n{dumped}"
            );
        }
        assert_eq!(
            report.pointer("/model/name").and_then(Value::as_str),
            Some("qwen4-35b.gguf")
        );
        assert_eq!(
            report
                .pointer("/benchmark/profiles/K8/zwaan_runtime/hea_mode")
                .and_then(Value::as_str),
            Some("parallel_hea")
        );
        assert_eq!(
            report
                .pointer("/benchmark/profiles/K8/zwaan_runtime/decode_profile/hea_merge_hw_ms")
                .and_then(Value::as_f64),
            Some(0.14)
        );
        assert_eq!(
            report
                .pointer("/hardware/cpu/measured_ddr_bw_gbs")
                .and_then(Value::as_f64),
            Some(31.42)
        );

        let md = render_discussion_markdown(&report);
        assert!(md.contains("Zwaan Inference v2.6.0 Community Hardware Benchmark"));
        assert!(md.contains("qwen4-35b.gguf"));
        assert!(md.contains("parallel_hea"));
        assert!(md.contains("<details>"));
        assert!(md.contains("zwaan.hardware_report.v1"));
    }

    #[test]
    fn sanitize_native_plan_and_explainability_strip_pii_and_separate_analytical_basis() {
        let cfg = zwaan_core::config::ZwaanConfig {
            device_mode: "cpu".into(),
            num_ctx: 4096,
            kv_cache_type: "f16".into(),
            kv_cache_type_explicit: true,
            ..Default::default()
        };
        let gpu = zwaan_core::telemetry::GpuTelemetry::cpu_only();
        let mut np = zwaan_core::planner::plan_native_placement(
            &cfg,
            &gpu,
            Some(16_384.0),
            Path::new("/home/alice/secret/model.gguf"),
        )
        .unwrap();
        np.selected_gpu_bus_id = Some("0000:01:00.0".into());
        np.explainability = Some(PlanExplainability {
            requested_ctx: "32768".into(),
            selected_ctx: 32_768,
            requested_kv_policy: "f16".into(),
            selected_kv_type: "f16".into(),
            quality_mode: "exact".into(),
            quality_policy_constraints: vec!["explicit num_ctx=32768 preserved".into()],
            evaluated_candidate_count: 2,
            selected_placement: "partial_gpu".into(),
            full_gpu_feasible: true,
            full_gpu_feasible_under_policy: false,
            estimated_vram_required_bytes: 3_000_000_000,
            estimated_ram_required_bytes: 1_000_000_000,
            expected_vram_headroom_bytes: 100_000_000,
            expected_ram_headroom_bytes: 8_000_000_000,
            estimated_transfer_ms_per_tok: 0.05,
            estimated_decode_tok_s: 25.0,
            estimated_prefill_tok_s: 400.0,
            performance_basis: zwaan_core::planner::candidates::PERFORMANCE_BASIS_ANALYTICAL.into(),
            rejected_candidates: vec![],
        });
        let plan_json = sanitize_native_plan(&np);
        let exp_json = sanitize_explainability(np.explainability.as_ref());
        let report = json!({
            "schema": REPORT_SCHEMA,
            "zwaan_version": zwaan_core::VERSION,
            "date_utc": "2026-12-25",
            "run_mode": "native_inprocess",
            "hardware": sanitize_hardware(&sample_hw(), 32.0),
            "plan": plan_json,
            "explainability": exp_json,
        });
        let dumped = serde_json::to_string_pretty(&report).unwrap();
        assert!(!dumped.contains("0000:01:00.0"));
        assert!(!dumped.contains("alice"));
        assert_eq!(
            report
                .pointer("/explainability/performance_basis")
                .and_then(Value::as_str),
            Some("analytical_estimate_not_measured")
        );
        let md = render_discussion_markdown(&report);
        assert!(md.contains("analytical_estimate_not_measured"));
        assert!(md.contains("full_gpu_feasible=true"));
    }
}
