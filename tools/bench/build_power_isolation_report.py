#!/usr/bin/env python3
"""Generate 3-stage docs/measurements/z10b-baseline/power-profile-isolation.{md,json}:
  Stage 1: Historical low-power (UNKNOWN unrecorded sysfs settings)
  Stage 2: Transitional performance no_turbo=1 @ 3.1 GHz (INVALIDATED_ENV_TRANSITION)
  Stage 3: Canonical performance no_turbo=0 @ 4.4 GHz + max external cooling
"""

from __future__ import annotations

import datetime as dt
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("ZWAAN_ROOT", str(Path(__file__).resolve().parents[4])))
WT = Path(__file__).resolve().parents[2]
B0_DIR = ROOT / "scratch/z10b-results/b0"
STAGE2_SUMMARY = B0_DIR / "perf_mode_b9894d9c_summary.json"
STAGE3_SUMMARY = B0_DIR / "perf_turbo_on_b9894d9c_summary.json"
HIST_Z77 = ROOT / "scratch/z77-results/final_integrated_z5_bench.jsonl"
HIST_Z9 = ROOT / "scratch/z9-results/baseline_single_gpu.json"
HIST_Z7 = WT / "docs/measurements/z7-final-report/provenance/z6_vs_z7_raw_before_fix.jsonl"
OUT_DIR = WT / "docs/measurements/z10b-baseline"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _med(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 4) if vals else None


def _pct_delta(old: float | None, new: float | None) -> float | None:
    if old is None or new is None or old == 0:
        return None
    return round(100.0 * (new - old) / old, 2)


def _fmt(v: float | int | None, suffix: str = "") -> str:
    if v is None:
        return "N/A"
    return f"{v:.3f}{suffix}" if isinstance(v, float) else f"{v}{suffix}"


def _fmt_d(v: float | None) -> str:
    return "N/A" if v is None else f"{v:+.2f}%"


def _scrub_env(env: dict[str, Any]) -> dict[str, Any]:
    cpu = env.get("cpu", {})
    gpu = env.get("gpu", {})
    return {
        "platform_profile": env.get("platform_profile"),
        "user_reported_fan_mode": env.get("user_reported_fan_mode"),
        "fan_rpm_sysfs": env.get("fan_rpm_sysfs"),
        "ac_online": env.get("ac_online"),
        "scaling_governor": cpu.get("scaling_governor"),
        "energy_performance_preference": cpu.get("energy_performance_preference"),
        "intel_pstate_no_turbo": cpu.get("intel_pstate_no_turbo"),
        "scaling_max_freq_khz": cpu.get("scaling_max_freq_khz"),
        "rapl_package_0": cpu.get("rapl_package_0"),
        "gpu_driver_version": gpu.get("driver_version"),
        "gpu_enforced_power_limit_w": gpu.get("enforced_power_limit_w"),
        "gpu_max_power_limit_w": gpu.get("max_power_limit_w"),
    }


def main() -> int:
    s2 = json.loads(STAGE2_SUMMARY.read_text(encoding="utf-8"))
    s3 = json.loads(STAGE3_SUMMARY.read_text(encoding="utf-8"))
    z77_rows = _load_jsonl(HIST_Z77)
    z9 = json.loads(HIST_Z9.read_text(encoding="utf-8"))
    z7_rows = _load_jsonl(HIST_Z7)

    def _z7(prefix: str) -> dict[str, Any]:
        sub = [r for r in z7_rows if r["tag"].startswith(prefix)]
        return {
            "decode_tok_s": _med([float(r["decode_tok_s"]) for r in sub]),
            "prefill_tok_s": _med([float(r["prefill_tok_s"]) for r in sub]),
            "vram_delta_mib": _med([float(r["vram_delta_mib"]) for r in sub]),
        }

    hist: dict[str, dict[str, Any]] = {
        "qwen25_05b_gpu_z77_z9": {
            "source": "z77 final_integrated_z5_bench.jsonl (b9894d9c)",
            "decode_tok_s": _med([float(r["decode_tok_s"]) for r in z77_rows]),
            "prefill_tok_s": _med([float(r["prefill_tok_s"]) for r in z77_rows]),
            "vram_delta_mib": _med([float(r["vram_delta_mib"]) for r in z77_rows]),
            "z9_decode_tok_s": z9["z5_native_bench_gpu"]["median_decode_tok_s"],
        },
        "qwen25_05b_gpu_z7": {"source": "z7 z6_vs_z7 (715c950)", **_z7("qwen25_05b_gpu_Z7_")},
        "qwen25_05b_cpu_z7": {"source": "z7 z6_vs_z7 (715c950)", **_z7("qwen25_05b_cpu_Z7_")},
        "qwen35_08b_gpu_z7": {"source": "z7 z6_vs_z7 (715c950)", **_z7("qwen35_08b_gpu_Z7_")},
        "olmoe_gpu_z7": {"source": "z7 z6_vs_z7 (715c950)", **_z7("olmoe_gpu_Z7_")},
        "olmoe_moe_cpu_z7": {"source": "z7 z6_vs_z7 (715c950)", **_z7("olmoe_moe_cpu_Z7_")},
        "gemma4_e4b_partial_ngl21_z7": {"source": "z7 z6_vs_z7 (715c950)", **_z7("gemma4_e4b_partial_Z7_")},
        "gemma4_26b_moe_cpu_z7": {"source": "z7 z6_vs_z7 (715c950)", **_z7("gemma4_26b_moe_cpu_Z7_")},
    }

    s2_by_id = {c["id"]: c for c in s2["cells"]}
    unknown_str = "UNKNOWN (pre-2026-12-26 low-power profile)"
    rows = []
    for c3 in s3["cells"]:
        cid = c3["id"]
        h = hist[cid]
        c2 = s2_by_id.get(cid, {})
        m2, m3 = c2.get("medians", {}), c3.get("medians", {})
        t3 = c3.get("load_telemetry", {})
        td = t3.get("cpu_thermal_throttle_deltas", {})
        rows.append({
            "cell_id": cid,
            "model_file": c3["model_file"],
            "config": c3["config"],
            "historical_source": h["source"],
            "stage1_low_power_decode": h["decode_tok_s"],
            "stage1_low_power_pp": h["prefill_tok_s"],
            "stage2_no_turbo1_status": c2.get("status"),
            "stage2_no_turbo1_decode": m2.get("decode_tok_s"),
            "stage2_no_turbo1_pp": m2.get("prefill_tok_s"),
            "stage3_turbo0_status": c3["status"],
            "stage3_turbo0_label": c3["label"],
            "stage3_turbo0_decode": m3.get("decode_tok_s"),
            "stage3_turbo0_pp": m3.get("prefill_tok_s"),
            "stage3_turbo0_vram_mib": m3.get("vram_delta_mib"),
            "stage3_turbo0_rss_mib": m3.get("rss_mib"),
            "stage3_turbo0_swap_delta_mib": m3.get("swap_delta_mib"),
            "delta_s3_vs_s1_decode_pct": _pct_delta(h["decode_tok_s"], m3.get("decode_tok_s")),
            "delta_s3_vs_s1_pp_pct": _pct_delta(h["prefill_tok_s"], m3.get("prefill_tok_s")),
            "delta_s3_vs_s2_decode_pct": _pct_delta(m2.get("decode_tok_s"), m3.get("decode_tok_s")),
            "delta_s3_vs_s2_pp_pct": _pct_delta(m2.get("prefill_tok_s"), m3.get("prefill_tok_s")),
            "cpu_clock_all_cores_mhz": t3.get("cpu_clock_mhz_stats_all_cores"),
            "cpu_clock_core_max_mhz": t3.get("cpu_clock_mhz_stats_core_max"),
            "cpu_throttle_core_count_delta": td.get("core_throttle_count_delta_sum"),
            "cpu_throttle_pkg_count_delta": td.get("package_throttle_count_delta"),
            "cpu_throttle_pkg_time_ms_delta": td.get("package_throttle_total_time_ms_delta"),
            "cpu_temp_peak_c": t3.get("cpu_temp_peak_c"),
            "gpu_temp_peak_c": t3.get("gpu_temp_peak_c"),
            "gpu_power_peak_w": t3.get("gpu_power_peak_w"),
            "gpu_sm_clock_peak_mhz": t3.get("gpu_sm_clock_peak_mhz"),
            "nvml_power_glitch_samples": t3.get("nvml_power_glitch_samples", 0),
            "nvml_power_glitch_raw_values_w": t3.get("nvml_power_glitch_raw_values_w", []),
            "tainted": t3.get("tainted"),
            "taint_reasons": t3.get("taint_reasons"),
            "abort_reason": t3.get("abort_reason"),
            "drift_pre": c3.get("pre_env_drift", {}).get("status"),
            "drift_post": c3.get("post_env_drift", {}).get("status"),
        })

    payload = {
        "schema_version": "zwaan.z10b.power_profile_isolation.v2",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_commit": s3["baseline_commit"],
        "binary": s3["binary"],
        "ggml_substrate": s3["ggml_substrate"],
        "attribution_rule": (
            "ISOLATED 3-STAGE HARDWARE ENVIRONMENT DELTA ONLY. "
            "Stage 2 (no_turbo=1, 3.1 GHz) is INVALIDATED_AS_FINAL_BASELINE (archived). "
            "Stage 3 (no_turbo=0, 4.4 GHz + max external cooling) is the CANONICAL Z10-B BASELINE. "
            "NEVER attribute environment deltas to Z10-B software changes."
        ),
        "stage1_historical_low_power": {"status": "HISTORICAL_UNRECORDED", "platform_profile": unknown_str, "no_turbo": unknown_str, "rapl": unknown_str, "fan_mode": unknown_str},
        "stage2_perf_no_turbo1": {"status": "INVALIDATED_ENV_TRANSITION", "archived_commit": "a47c38f548872a4b9fee2785d74a49c06f90b759", "env": _scrub_env(s2["start_env"])},
        "stage3_perf_turbo_on_canonical": {"status": "CANONICAL_Z10B_BASELINE", "env": _scrub_env(s3["start_env"]), "overall_drift_vs_ref": s3["overall_drift_vs_ref"]},
        "comparisons": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text_json = json.dumps(payload, indent=2) + "\n"
    (OUT_DIR / "power-profile-isolation.json").write_text(text_json, encoding="utf-8")
    (B0_DIR / "power-profile-isolation.json").write_text(text_json, encoding="utf-8")

    e2, e3 = payload["stage2_perf_no_turbo1"]["env"], payload["stage3_perf_turbo_on_canonical"]["env"]
    r3 = e3.get("rapl_package_0") or {}
    lines = [
        "# Z10-B.0 3-Stage Power-Profile & Turbo Isolation Baseline",
        "",
        "> **Canonical Baseline Status:** Stage 3 (`performance`, `intel_pstate.no_turbo=0`, `scaling_max_freq=4400000` kHz / `4.4 GHz`, max external cooling) on **unmodified `b9894d9c`** (`scratch/z7-builds/integrated/cmake/z5_native_bench`, unpatched GGML `scratch/z66-results/backend-base`) is the **CANONICAL Z10-B BASELINE**. Stage 2 (`no_turbo=1`, `3.1 GHz`, commit `a47c38f5`) is preserved archived as **`INVALIDATED_ENV_TRANSITION`**. **NEVER attribute environment deltas to Z10-B software.**",
        "",
        "## 1. 3-Stage Environment Matrix",
        "",
        "| Setting | Stage 1: Low-Power (Historical) | Stage 2: `perf` `no_turbo=1` (`INVALIDATED_ENV_TRANSITION`) | Stage 3: `perf` `no_turbo=0` (**CANONICAL**) |",
        "|---|---|---|---|",
        f"| `platform_profile` | `{unknown_str}` | `{e2['platform_profile']}` | `{e3['platform_profile']}` |",
        f"| Cooling / Fan mode | `{unknown_str}` | `{e2['user_reported_fan_mode']}` (RPM: `{e2['fan_rpm_sysfs']}`) | `{e3['user_reported_fan_mode']}` (RPM: `{e3['fan_rpm_sysfs']}`) |",
        f"| `ac_online` | `{unknown_str}` | `{e2['ac_online']}` | `{e3['ac_online']}` |",
        f"| `scaling_governor` / EPP | `{unknown_str}` | `{e2['scaling_governor']}` / `{e2['energy_performance_preference']}` | `{e3['scaling_governor']}` / `{e3['energy_performance_preference']}` |",
        f"| `intel_pstate.no_turbo` / max kHz | `{unknown_str}` | `{e2['intel_pstate_no_turbo']}` / `{e2['scaling_max_freq_khz']}` | `{e3['intel_pstate_no_turbo']}` / `{e3['scaling_max_freq_khz']}` |",
        f"| RAPL `package-0` PL1 / PL2 | `{unknown_str}` | `60.0 W` / `64.0 W` | `{r3.get('pl1_long_term_w')} W` / `{r3.get('pl2_short_term_w')} W` |",
        f"| GPU driver / enforced / max | `620.85.02` / `{unknown_str}` | `{e2['gpu_driver_version']}` / `{e2['gpu_enforced_power_limit_w']} W` / `{e2['gpu_max_power_limit_w']} W` | `{e3['gpu_driver_version']}` / `{e3['gpu_enforced_power_limit_w']} W` / `{e3['gpu_max_power_limit_w']} W` |",
        f"| Drift vs canonical ref | N/A | N/A | `{payload['stage3_perf_turbo_on_canonical']['overall_drift_vs_ref']['status']}` |",
        "",
        "## 2. 3-Stage Throughput Comparison (Unmodified `b9894d9c` vs Historical)",
        "",
        "| Cell | S1 Low-Pwr Dec / PP | S2 `no_turbo=1` Dec / PP | S3 `no_turbo=0` Dec / PP | Δ S3 vs S1 (Dec / PP) | Δ S3 vs S2 (Dec / PP) | S3 Status / Label |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['cell_id']}` | {_fmt(r['stage1_low_power_decode'])} / {_fmt(r['stage1_low_power_pp'])} | "
            f"{_fmt(r['stage2_no_turbo1_decode'])} / {_fmt(r['stage2_no_turbo1_pp'])} | "
            f"{_fmt(r['stage3_turbo0_decode'])} / {_fmt(r['stage3_turbo0_pp'])} | "
            f"{_fmt_d(r['delta_s3_vs_s1_decode_pct'])} / {_fmt_d(r['delta_s3_vs_s1_pp_pct'])} | "
            f"{_fmt_d(r['delta_s3_vs_s2_decode_pct'])} / {_fmt_d(r['delta_s3_vs_s2_pp_pct'])} | "
            f"`{r['stage3_turbo0_status']}` / `{r['stage3_turbo0_label']}` |"
        )
    lines.extend([
        "",
        "## 3. Stage 3 Sustained Clocks, Thermal Throttle Deltas & NVML Glitch Audit",
        "",
        "| Cell | CPU Clock `p50/mean/max` (all cores, MHz) | Core/Pkg Throttle Δ (cnt / ms) | CPU/GPU Peak (°C) | GPU Pwr / SM (W / MHz) | NVML Glitch | Swap Δ (MiB) | Tainted? |",
        "|---|---|---|---|---|---:|---:|---|",
    ])
    for r in rows:
        cs = r["cpu_clock_all_cores_mhz"] or {}
        lines.append(
            f"| `{r['cell_id']}` | `{_fmt(cs.get('p50'))}` / `{_fmt(cs.get('mean'))}` / `{_fmt(cs.get('max'))}` | "
            f"`{r['cpu_throttle_core_count_delta']}` / `{r['cpu_throttle_pkg_count_delta']}` (`{r['cpu_throttle_pkg_time_ms_delta']} ms`) | "
            f"{_fmt(r['cpu_temp_peak_c'])} / {_fmt(r['gpu_temp_peak_c'])} | "
            f"{_fmt(r['gpu_power_peak_w'])} / {_fmt(r['gpu_sm_clock_peak_mhz'])} | "
            f"`{r['nvml_power_glitch_samples']}` | {_fmt(r['stage3_turbo0_swap_delta_mib'])} | `{r['tainted']}` |"
        )
    lines.extend([
        "",
        "## 4. Disclosures & Confounders",
        "",
        "- **Historical unrecorded settings:** Stage 1 (`low-power`) lacked structured sysfs RAPL/EPP/`no_turbo` snapshots; unrecorded fields are explicitly marked `UNKNOWN (pre-2026-12-26 low-power profile)`.",
        "- **`gemma4_e4b_partial_ngl21_z7` confounder:** `715c950..b9894d9c` includes `bc24f90` (`feat(gemma4): prune non-output rows before shared KV layers (#52)`); Stage 3 vs Stage 2 isolates the pure `no_turbo=1 -> no_turbo=0` delta on identical `b9894d9c` bytes.",
        "- **Safety gates intact:** Pre-run `GPU < 75°C / CPU < 80°C`, abort `GPU >= 90°C / CPU >= 95°C`, taint `GPU >= 92°C` or NVML HW/SW thermal slowdown. Any aborted cell is preserved honestly in `scratch/z10b-results/b0/perf_turbo_on_b9894d9c_summary.json`.",
        "- **NVML glitch filtering:** Power readings `> 2.0 * power.max_limit` (`> 180.0 W` on 90 W max RTX 3050 Ti) are flagged in `nvml_power_glitch_samples` and excluded from peak/mean power while raw glitch values are preserved.",
        "- **Discrete polling caveat:** `250 ms` polling outside decode hot path may miss sub-interval spikes.",
        "- **Machine-readable summary:** [`power-profile-isolation.json`](power-profile-isolation.json).",
    ])
    md_text = "\n".join(lines) + "\n"
    (OUT_DIR / "power-profile-isolation.md").write_text(md_text, encoding="utf-8")
    (B0_DIR / "power-profile-isolation.md").write_text(md_text, encoding="utf-8")
    print(f"Wrote 3-stage {OUT_DIR / 'power-profile-isolation.md'} and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
