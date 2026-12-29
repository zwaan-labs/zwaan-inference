#!/usr/bin/env python3
"""Generate 4-stage docs/measurements/z10b-baseline/power-profile-isolation.{md,json}:
  Stage 1: Historical low-power (UNKNOWN unrecorded sysfs settings)
  Stage 2: Transitional performance no_turbo=1 @ 3.1 GHz (INVALIDATED_ENV_TRANSITION)
  Stage 3: Transitional performance no_turbo=0 pre/mid-DB (INVALIDATED_ENV_TRANSITION)
  Stage 4: Canonical nvidia-powerd Dynamic Boost 60W/80-90W/90W + no_turbo=0 @ 4.4 GHz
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
STAGE4_SUMMARY = B0_DIR / "stage4_db_b9894d9c_summary.json"
HIST_Z77 = ROOT / "scratch/z77-results/final_integrated_z5_bench.jsonl"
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


def _fmt(v: float | int | None) -> str:
    if v is None:
        return "N/A"
    return f"{v:.3f}" if isinstance(v, float) else f"{v}"


def _fmt_d(v: float | None) -> str:
    return "N/A" if v is None else f"{v:+.2f}%"


def _scrub_env(env: dict[str, Any]) -> dict[str, Any]:
    cpu, gpu = env.get("cpu", {}), env.get("gpu", {})
    return {
        "platform_profile": env.get("platform_profile"),
        "user_reported_fan_mode": env.get("user_reported_fan_mode"),
        "fan_rpm_sysfs": env.get("fan_rpm_sysfs"),
        "nvidia_powerd": env.get("nvidia_powerd", "UNKNOWN (not captured)"),
        "ac_online": env.get("ac_online"),
        "scaling_governor": cpu.get("scaling_governor"),
        "energy_performance_preference": cpu.get("energy_performance_preference"),
        "intel_pstate_no_turbo": cpu.get("intel_pstate_no_turbo"),
        "scaling_max_freq_khz": cpu.get("scaling_max_freq_khz"),
        "rapl_package_0": cpu.get("rapl_package_0"),
        "gpu_driver_version": gpu.get("driver_version"),
        "gpu_default_power_limit_w": gpu.get("default_power_limit_w"),
        "gpu_enforced_power_limit_w": gpu.get("enforced_power_limit_w"),
        "gpu_max_power_limit_w": gpu.get("max_power_limit_w"),
    }


def main() -> int:
    s2 = json.loads(STAGE2_SUMMARY.read_text(encoding="utf-8"))
    s3 = json.loads(STAGE3_SUMMARY.read_text(encoding="utf-8"))
    s4 = json.loads(STAGE4_SUMMARY.read_text(encoding="utf-8"))
    z77_rows = _load_jsonl(HIST_Z77)
    z7_rows = _load_jsonl(HIST_Z7)

    def _z7(prefix: str) -> dict[str, Any]:
        sub = [r for r in z7_rows if r["tag"].startswith(prefix)]
        return {"decode_tok_s": _med([float(r["decode_tok_s"]) for r in sub]), "prefill_tok_s": _med([float(r["prefill_tok_s"]) for r in sub])}

    hist = {
        "qwen25_05b_gpu_z77_z9": {"decode_tok_s": _med([float(r["decode_tok_s"]) for r in z77_rows]), "prefill_tok_s": _med([float(r["prefill_tok_s"]) for r in z77_rows])},
        "qwen25_05b_gpu_z7": _z7("qwen25_05b_gpu_Z7_"),
        "qwen25_05b_cpu_z7": _z7("qwen25_05b_cpu_Z7_"),
        "qwen35_08b_gpu_z7": _z7("qwen35_08b_gpu_Z7_"),
        "olmoe_gpu_z7": _z7("olmoe_gpu_Z7_"),
        "olmoe_moe_cpu_z7": _z7("olmoe_moe_cpu_Z7_"),
        "gemma4_e4b_partial_ngl21_z7": _z7("gemma4_e4b_partial_Z7_"),
        "gemma4_26b_moe_cpu_z7": _z7("gemma4_26b_moe_cpu_Z7_"),
    }
    s2m = {c["id"]: c for c in s2["cells"]}
    s3m = {c["id"]: c for c in s3["cells"]}
    unknown = "UNKNOWN (pre-2026-12-26 low-power profile)"

    rows = []
    for c4 in s4["cells"]:
        cid = c4["id"]
        h, c2, c3 = hist[cid], s2m.get(cid, {}), s3m.get(cid, {})
        m2, m3, m4 = c2.get("medians", {}), c3.get("medians", {}), c4.get("medians", {})
        t4 = c4.get("load_telemetry", {})
        td = t4.get("cpu_thermal_throttle_deltas", {})
        rows.append({
            "cell_id": cid,
            "model_file": c4["model_file"],
            "stage1_low_power_decode": h["decode_tok_s"],
            "stage1_low_power_pp": h["prefill_tok_s"],
            "stage2_no_turbo1_decode": m2.get("decode_tok_s"),
            "stage2_no_turbo1_pp": m2.get("prefill_tok_s"),
            "stage3_turbo0_mid_db_status": c3.get("status"),
            "stage3_turbo0_mid_db_decode": m3.get("decode_tok_s"),
            "stage3_turbo0_mid_db_pp": m3.get("prefill_tok_s"),
            "stage4_db_status": c4["status"],
            "stage4_db_label": c4["label"],
            "stage4_db_decode": m4.get("decode_tok_s"),
            "stage4_db_pp": m4.get("prefill_tok_s"),
            "stage4_db_vram_mib": m4.get("vram_delta_mib"),
            "stage4_db_rss_mib": m4.get("rss_mib"),
            "stage4_db_swap_delta_mib": m4.get("swap_delta_mib"),
            "delta_s4_vs_s1_decode_pct": _pct_delta(h["decode_tok_s"], m4.get("decode_tok_s")),
            "delta_s4_vs_s1_pp_pct": _pct_delta(h["prefill_tok_s"], m4.get("prefill_tok_s")),
            "delta_s4_vs_s2_decode_pct": _pct_delta(m2.get("decode_tok_s"), m4.get("decode_tok_s")),
            "delta_s4_vs_s2_pp_pct": _pct_delta(m2.get("prefill_tok_s"), m4.get("prefill_tok_s")),
            "gpu_power_draw_w_stats": t4.get("gpu_power_draw_w_stats"),
            "gpu_enforced_power_limit_w_stats": t4.get("gpu_enforced_power_limit_w_stats"),
            "sustained_gpu_above_60w": t4.get("sustained_gpu_above_60w"),
            "gpu_graphics_clock_mhz_stats": t4.get("gpu_graphics_clock_mhz_stats"),
            "gpu_mem_clock_mhz_stats": t4.get("gpu_mem_clock_mhz_stats"),
            "cpu_clock_mhz_stats_all_cores": t4.get("cpu_clock_mhz_stats_all_cores"),
            "cpu_throttle_core_count_delta": td.get("core_throttle_count_delta_sum"),
            "cpu_throttle_pkg_count_delta": td.get("package_throttle_count_delta"),
            "cpu_throttle_pkg_time_ms_delta": td.get("package_throttle_total_time_ms_delta"),
            "cpu_rapl_energy_power": t4.get("cpu_rapl_energy_power"),
            "cpu_temp_peak_c": t4.get("cpu_temp_peak_c"),
            "gpu_temp_peak_c": t4.get("gpu_temp_peak_c"),
            "nvml_power_glitch_samples": t4.get("nvml_power_glitch_samples", 0),
            "tainted": t4.get("tainted"),
            "abort_reason": t4.get("abort_reason"),
            "drift_pre": c4.get("pre_env_drift", {}).get("status"),
            "drift_post": c4.get("post_env_drift", {}).get("status"),
        })

    payload = {
        "schema_version": "zwaan.z10b.power_profile_isolation.v3",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_commit": s4["baseline_commit"],
        "binary": s4["binary"],
        "ggml_substrate": s4["ggml_substrate"],
        "attribution_rule": (
            "ISOLATED 4-STAGE HARDWARE CONFIG LEDGER ONLY. "
            "Stages 2 (no_turbo=1, a47c38f5) & 3 (no_turbo=0 pre/mid-Dynamic-Boost, 2e9275de & 594511ff) "
            "are INVALIDATED_ENV_TRANSITION (archived). Stage 4 (nvidia-powerd active/enabled Dynamic Boost "
            "60W default / 80-90W dynamic / 90W max + no_turbo=0 @ 4.4 GHz + max external cooling) is the "
            "SOLE CANONICAL Z10-B BASELINE. NEVER attribute environment deltas to Z10-B software."
        ),
        "stage1_low_power": {"status": "HISTORICAL_UNRECORDED", "summary": unknown},
        "stage2_no_turbo1": {"status": "INVALIDATED_ENV_TRANSITION", "commit": "a47c38f548872a4b9fee2785d74a49c06f90b759", "env": _scrub_env(s2["start_env"])},
        "stage3_no_turbo0_mid_db": {"status": "INVALIDATED_ENV_TRANSITION", "commits": ["2e9275deb798d9442a9f1ac60caa3b9943f30df3", "594511ff37b9387e9551c2573341d7acd786dde9"], "env": _scrub_env(s3["start_env"])},
        "stage4_final_dynamic_boost": {"status": "CANONICAL_Z10B_BASELINE", "env": _scrub_env(s4["start_env"]), "overall_drift_vs_ref": s4["overall_drift_vs_ref"]},
        "comparisons": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text_json = json.dumps(payload, indent=2) + "\n"
    (OUT_DIR / "power-profile-isolation.json").write_text(text_json, encoding="utf-8")
    (B0_DIR / "power-profile-isolation.json").write_text(text_json, encoding="utf-8")

    e4 = payload["stage4_final_dynamic_boost"]["env"]
    r4 = e4.get("rapl_package_0") or {}
    npd4 = e4.get("nvidia_powerd") or {}
    lines = [
        "# Z10-B.0 4-Stage Hardware-Config Isolation Ledger (Stage 4 Dynamic Boost Canonical)",
        "",
        "> **SOLE CANONICAL BASELINE:** **Stage 4** (`performance`, `ACAD=1`, `no_turbo=0` @ `4.4 GHz`, `nvidia-powerd` `active/enabled` Dynamic Boost `60 W default / 80–90 W dynamic / 90 W max`, max external cooling) on unmodified `b9894d9c`. Stages 2 (`a47c38f5`) and 3 (`2e9275de` / `594511ff`) are archived as **`INVALIDATED_ENV_TRANSITION`**. **NEVER attribute environment deltas to Z10-B software.**",
        "",
        "## 1. 4-Stage Environment Ledger",
        "",
        "| Field | S1 Low-Power | S2 `no_turbo=1` (`INVALIDATED`) | S3 `no_turbo=0` mid-DB (`INVALIDATED`) | S4 Dynamic Boost (**CANONICAL**) |",
        "|---|---|---|---|---|",
        f"| `platform_profile` | `{unknown}` | `performance` | `performance` | `{e4['platform_profile']}` |",
        f"| `nvidia-powerd` | `{unknown}` | `not captured` | `not captured (shifted 60->80->90W)` | `{npd4.get('active')}` / `{npd4.get('enabled')}` |",
        f"| `no_turbo` / max kHz | `{unknown}` | `1` / `3100000` | `0` / `4400000` | `{e4['intel_pstate_no_turbo']}` / `{e4['scaling_max_freq_khz']}` |",
        f"| RAPL PL1 / PL2 (`energy_uj`) | `{unknown}` | `60W / 64W` | `60W / 64W` | `{r4.get('pl1_long_term_w')}W / {r4.get('pl2_short_term_w')}W` (readable: `{r4.get('energy_uj_readable')}`) |",
        f"| GPU def / enf / max (W) | `{unknown}` | `N/A / 60 / 90` | `N/A / 60->90 / 90` | `{e4['gpu_default_power_limit_w']} / {e4['gpu_enforced_power_limit_w']} / {e4['gpu_max_power_limit_w']}` |",
        f"| Fan / cooling | `{unknown}` | `maximum_fan_speed` (RPM `UNAVAILABLE`) | `maximum_external_cooling` (RPM `UNAVAILABLE`) | `{e4['user_reported_fan_mode']}` (RPM `{e4['fan_rpm_sysfs']}`) |",
        f"| Overall drift vs ref | N/A | N/A | `60->80->90W` caught | `{payload['stage4_final_dynamic_boost']['overall_drift_vs_ref']['status']}` |",
        "",
        "## 2. 4-Stage Throughput (`b9894d9c` Stage 4 vs Archived Stages)",
        "",
        "| Cell | S1 Low-Pwr Dec/PP | S2 `nt=1` Dec/PP | S3 `nt=0` Dec/PP | S4 DB Dec/PP | Δ S4 vs S1 (Dec/PP) | S4 Status / Label |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['cell_id']}` | {_fmt(r['stage1_low_power_decode'])}/{_fmt(r['stage1_low_power_pp'])} | "
            f"{_fmt(r['stage2_no_turbo1_decode'])}/{_fmt(r['stage2_no_turbo1_pp'])} | "
            f"{_fmt(r['stage3_turbo0_mid_db_decode'])}/{_fmt(r['stage3_turbo0_mid_db_pp'])} | "
            f"{_fmt(r['stage4_db_decode'])}/{_fmt(r['stage4_db_pp'])} | "
            f"{_fmt_d(r['delta_s4_vs_s1_decode_pct'])}/{_fmt_d(r['delta_s4_vs_s1_pp_pct'])} | "
            f"`{r['stage4_db_status']}` / `{r['stage4_db_label']}` |"
        )
    lines.extend([
        "",
        "## 3. Stage 4 Dynamic Boost Power, Clocks, Throttles & Safety Gates",
        "",
        "| Cell | GPU Pwr `p50/max` (W) | Enforced Lim `min/max` (W) | `>60W` sustained? | GFX/MEM Clk `max` (MHz) | CPU Clk `p50/max` (MHz) | Core/Pkg Throttle Δ | CPU/GPU Peak (°C) | Glitches | Tainted? |",
        "|---|---|---|---|---|---|---|---|---:|---|",
    ])
    for r in rows:
        gp = r["gpu_power_draw_w_stats"] or {}
        el = r["gpu_enforced_power_limit_w_stats"] or {}
        s60 = r["sustained_gpu_above_60w"] or {}
        gfx = r["gpu_graphics_clock_mhz_stats"] or {}
        mem = r["gpu_mem_clock_mhz_stats"] or {}
        cc = r["cpu_clock_mhz_stats_all_cores"] or {}
        lines.append(
            f"| `{r['cell_id']}` | `{_fmt(gp.get('p50'))}/{_fmt(gp.get('max'))}` | "
            f"`{_fmt(el.get('min'))}/{_fmt(el.get('max'))}` | "
            f"`{s60.get('status')}` ({_fmt(s60.get('seconds_above_60w'))}s, pk `{_fmt(s60.get('peak_actual_power_w'))}W`) | "
            f"`{_fmt(gfx.get('max'))}/{_fmt(mem.get('max'))}` | "
            f"`{_fmt(cc.get('p50'))}/{_fmt(cc.get('max'))}` | "
            f"`{r['cpu_throttle_core_count_delta']}/{r['cpu_throttle_pkg_count_delta']}` (`{r['cpu_throttle_pkg_time_ms_delta']}ms`) | "
            f"`{_fmt(r['cpu_temp_peak_c'])}/{_fmt(r['gpu_temp_peak_c'])}` | "
            f"`{r['nvml_power_glitch_samples']}` | `{r['tainted']}` |"
        )
    lines.extend([
        "",
        "## 4. Disclosures",
        "",
        "- **Safety gates intact:** Pre-run `GPU < 75°C / CPU <= 65°C` target (`< 80°C` ceiling), abort `GPU >= 90°C / CPU >= 95°C`, taint `GPU >= 92°C` or HW/SW thermal slowdown; zero OS mutations.",
        "- **CPU RAPL redistribution (`energy_uj`):** Unreadable without root on this host -> reported `UNAVAILABLE` (never guessed or coerced to `0`).",
        "- **`gemma4_e4b_partial_ngl21_z7` confounder:** `715c950..b9894d9c` includes `bc24f90` (`#52` shared-KV row pruning); never attribute that prefill jump to Dynamic Boost or power profile alone.",
        "- **Historical Stage 1:** Unrecorded sysfs fields remain `UNKNOWN (pre-2026-12-26 low-power profile)`. Stages 2 & 3 remain archived as `INVALIDATED_ENV_TRANSITION`.",
    ])
    md_text = "\n".join(lines) + "\n"
    (OUT_DIR / "power-profile-isolation.md").write_text(md_text, encoding="utf-8")
    (B0_DIR / "power-profile-isolation.md").write_text(md_text, encoding="utf-8")
    print(f"Wrote 4-stage {OUT_DIR / 'power-profile-isolation.md'} and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
