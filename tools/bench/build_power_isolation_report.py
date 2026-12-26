#!/usr/bin/env python3
"""Generate docs/measurements/z10b-baseline/power-profile-isolation.{md,json}
comparing fresh performance-mode b9894d9c baselines against preserved historical
low-power measurements (zero power-profile attribution to Z10-B software).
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
B0_SUMMARY = ROOT / "scratch/z10b-results/b0/perf_mode_b9894d9c_summary.json"
HIST_Z77 = ROOT / "scratch/z77-results/final_integrated_z5_bench.jsonl"
HIST_Z9 = ROOT / "scratch/z9-results/baseline_single_gpu.json"
HIST_Z7 = WT / "docs/measurements/z7-final-report/provenance/z6_vs_z7_raw_before_fix.jsonl"
OUT_DIR = WT / "docs/measurements/z10b-baseline"
OUT_B0_COPY = ROOT / "scratch/z10b-results/b0"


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
    if isinstance(v, float):
        return f"{v:.3f}{suffix}"
    return f"{v}{suffix}"


def _fmt_delta(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"{v:+.2f}%"


def _scrub_host_info(env: dict[str, Any]) -> dict[str, Any]:
    return {
        "platform_profile": env.get("platform_profile"),
        "user_reported_fan_mode": env.get("user_reported_fan_mode"),
        "fan_rpm_sysfs": env.get("fan_rpm_sysfs"),
        "ac_online": env.get("ac_online"),
        "scaling_governor": env.get("cpu", {}).get("scaling_governor"),
        "energy_performance_preference": env.get("cpu", {}).get("energy_performance_preference"),
        "intel_pstate_no_turbo": env.get("cpu", {}).get("intel_pstate_no_turbo"),
        "scaling_max_freq_khz": env.get("cpu", {}).get("scaling_max_freq_khz"),
        "rapl_package_0": env.get("cpu", {}).get("rapl_package_0"),
        "gpu_driver_version": env.get("gpu", {}).get("driver_version"),
        "gpu_enforced_power_limit_w": env.get("gpu", {}).get("enforced_power_limit_w"),
        "gpu_max_power_limit_w": env.get("gpu", {}).get("max_power_limit_w"),
    }


def main() -> int:
    b0 = json.loads(B0_SUMMARY.read_text(encoding="utf-8"))
    z77_rows = _load_jsonl(HIST_Z77)
    z9 = json.loads(HIST_Z9.read_text(encoding="utf-8"))
    z7_rows = _load_jsonl(HIST_Z7)

    # Index historical Z7 (pre-fix 715c950 Z7 arm + Z6 d0ec16d6 arm).
    def _z7_group(prefix: str) -> dict[str, Any]:
        sub = [r for r in z7_rows if r["tag"].startswith(prefix)]
        return {
            "count": len(sub),
            "decode_tok_s": _med([float(r["decode_tok_s"]) for r in sub]),
            "prefill_tok_s": _med([float(r["prefill_tok_s"]) for r in sub]),
            "ttft_ms": _med([float(r["ttft_ms"]) for r in sub]),
            "vram_delta_mib": _med([float(r["vram_delta_mib"]) for r in sub]),
            "rss_mib": _med([float(r["rss_mib"]) for r in sub]),
        }

    hist_map: dict[str, dict[str, Any]] = {
        "qwen25_05b_gpu_z77_z9": {
            "source": "z77 final_integrated_z5_bench.jsonl (b9894d9c) / z9 baseline_single_gpu.json (6c909ff7)",
            "decode_tok_s": _med([float(r["decode_tok_s"]) for r in z77_rows]),
            "prefill_tok_s": _med([float(r["prefill_tok_s"]) for r in z77_rows]),
            "ttft_ms": _med([float(r["ttft_ms"]) for r in z77_rows]),
            "vram_delta_mib": _med([float(r["vram_delta_mib"]) for r in z77_rows]),
            "rss_mib": _med([float(r["rss_mib"]) for r in z77_rows]),
            "z9_decode_tok_s": z9["z5_native_bench_gpu"]["median_decode_tok_s"],
            "z9_prefill_tok_s": z9["z5_native_bench_gpu"]["median_prefill_tok_s"],
        },
        "qwen25_05b_gpu_z7": {"source": "z7-final-report z6_vs_z7 (Z7 arm, 715c950)", **_z7_group("qwen25_05b_gpu_Z7_")},
        "qwen25_05b_cpu_z7": {"source": "z7-final-report z6_vs_z7 (Z7 arm, 715c950)", **_z7_group("qwen25_05b_cpu_Z7_")},
        "qwen35_08b_gpu_z7": {"source": "z7-final-report z6_vs_z7 (Z7 arm, 715c950)", **_z7_group("qwen35_08b_gpu_Z7_")},
        "olmoe_gpu_z7": {"source": "z7-final-report z6_vs_z7 (Z7 arm, 715c950)", **_z7_group("olmoe_gpu_Z7_")},
        "olmoe_moe_cpu_z7": {"source": "z7-final-report z6_vs_z7 (Z7 arm, 715c950)", **_z7_group("olmoe_moe_cpu_Z7_")},
        "gemma4_e4b_partial_ngl21_z7": {"source": "z7-final-report z6_vs_z7 (Z7 arm, 715c950)", **_z7_group("gemma4_e4b_partial_Z7_")},
        "gemma4_26b_moe_cpu_z7": {"source": "z7-final-report z6_vs_z7 (Z7 arm, 715c950)", **_z7_group("gemma4_26b_moe_cpu_Z7_")},
    }

    # Historical Z6/Z7/Z8 low-power settings were not recorded in sysfs JSON snapshots.
    unknown_str = "UNKNOWN (pre-2026-12-26 low-power profile)"
    comparisons = []
    for cell in b0["cells"]:
        cid = cell["id"]
        h = hist_map[cid]
        m = cell.get("medians", {})
        tel = cell.get("load_telemetry", {})
        comparisons.append({
            "cell_id": cid,
            "model_file": cell["model_file"],
            "config": cell["config"],
            "status": cell["status"],
            "label": cell["label"],
            "historical_source": h["source"],
            "historical_env": unknown_str,
            "perf_env": "platform_profile=performance, fan=maximum_fan_speed (RPM sysfs UNAVAILABLE)",
            "hist_decode_tok_s": h["decode_tok_s"],
            "perf_decode_tok_s": m.get("decode_tok_s"),
            "delta_decode_pct": _pct_delta(h["decode_tok_s"], m.get("decode_tok_s")),
            "hist_prefill_tok_s": h["prefill_tok_s"],
            "perf_prefill_tok_s": m.get("prefill_tok_s"),
            "delta_prefill_pct": _pct_delta(h["prefill_tok_s"], m.get("prefill_tok_s")),
            "hist_ttft_ms": h["ttft_ms"],
            "perf_ttft_ms": m.get("ttft_ms"),
            "delta_ttft_pct": _pct_delta(h["ttft_ms"], m.get("ttft_ms")),
            "hist_vram_delta_mib": h["vram_delta_mib"],
            "perf_vram_delta_mib": m.get("vram_delta_mib"),
            "perf_rss_mib": m.get("rss_mib"),
            "perf_swap_delta_mib": m.get("swap_delta_mib"),
            "cpu_temp_peak_c": tel.get("cpu_temp_peak_c"),
            "gpu_temp_peak_c": tel.get("gpu_temp_peak_c"),
            "gpu_power_peak_w": tel.get("gpu_power_peak_w"),
            "gpu_sm_clock_peak_mhz": tel.get("gpu_sm_clock_peak_mhz"),
            "tainted": tel.get("tainted"),
            "taint_reasons": tel.get("taint_reasons"),
            "drift_pre": cell.get("pre_env_drift", {}).get("status"),
            "drift_post": cell.get("post_env_drift", {}).get("status"),
            "abort_reason": tel.get("abort_reason"),
        })

    payload = {
        "schema_version": "zwaan.z10b.power_profile_isolation.v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_commit": b0["baseline_commit"],
        "binary": b0["binary"],
        "ggml_substrate": b0["ggml_substrate"],
        "attribution_rule": (
            "ISOLATED ENVIRONMENT DELTA ONLY (low-power -> performance + max-fan). "
            "NEVER attribute these deltas to Z10-B software changes."
        ),
        "historical_environment": {
            "platform_profile": unknown_str,
            "scaling_governor": unknown_str,
            "energy_performance_preference": unknown_str,
            "intel_pstate_no_turbo": unknown_str,
            "rapl_pl1_pl2": unknown_str,
            "fan_mode": unknown_str,
            "note": "No pre-2026-12-26 sysfs snapshot exists; user reported prior runs used low-power mode.",
        },
        "performance_environment": _scrub_host_info(b0["start_env"]),
        "overall_drift_vs_ref": b0["overall_drift_vs_ref"],
        "comparisons": comparisons,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_B0_COPY.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(payload, indent=2) + "\n"
    (OUT_DIR / "power-profile-isolation.json").write_text(json_text, encoding="utf-8")
    (OUT_B0_COPY / "power-profile-isolation.json").write_text(json_text, encoding="utf-8")

    env = payload["performance_environment"]
    rapl = env.get("rapl_package_0") or {}
    lines = [
        "# Z10-B.0 Power-Profile Isolation Baseline (`low-power` -> `performance` + max fan)",
        "",
        "> **Critical Attribution Rule:** This document isolates the **host power-profile transition** on the **unmodified `b9894d9c` canonical binary** (`scratch/z7-builds/integrated/cmake/z5_native_bench`, unpatched GGML substrate `scratch/z66-results/backend-base`). **NEVER attribute any delta below to Z10-B software changes.**",
        "",
        "## 1. Environment Transition Matrix",
        "",
        "| Setting | Historical (Z6 / Z7 / Z8 / Z9 / Z7.7) | Z10-B Fresh Baseline (`2026-12-26`) |",
        "|---|---|---|",
        f"| `platform_profile` | `{unknown_str}` | `{env['platform_profile']}` |",
        f"| Fan mode | `{unknown_str}` | `{env['user_reported_fan_mode']}` (sysfs RPM: `{env['fan_rpm_sysfs']}`) |",
        f"| `ac_online` | `{unknown_str}` | `{env['ac_online']}` |",
        f"| `scaling_governor` | `{unknown_str}` | `{env['scaling_governor']}` |",
        f"| `energy_performance_preference` | `{unknown_str}` | `{env['energy_performance_preference']}` |",
        f"| `intel_pstate.no_turbo` | `{unknown_str}` | `{env['intel_pstate_no_turbo']}` (max `{env['scaling_max_freq_khz']}` kHz) |",
        f"| RAPL `package-0` PL1 / PL2 | `{unknown_str}` | `{rapl.get('pl1_long_term_w')} W` / `{rapl.get('pl2_short_term_w')} W` |",
        f"| GPU driver | `620.85.02` (per Z7/Z8 reports) | `{env['gpu_driver_version']}` |",
        f"| GPU enforced / max power limit | `{unknown_str}` | `{env['gpu_enforced_power_limit_w']} W` / `{env['gpu_max_power_limit_w']} W` |",
        f"| Drift vs initial snapshot | N/A | `{payload['overall_drift_vs_ref']['status']}` |",
        "",
        "## 2. Matched `b9894d9c` Performance-Mode vs Historical Low-Power Comparison",
        "",
        "Note: `qwen25_05b_gpu_z77_z9` compares identical `b9894d9c` bytes directly (pure power-profile delta); Z7 cells compare `b9894d9c` against pre-fix Z7 `715c950` (`z6_vs_z7_raw_before_fix.jsonl`), which predates Z7.2 `4081a82` (no-RSS hashing) and **`bc24f90` (`gemma4` non-output row pruning before shared KV layers, `#52`)** — so the `gemma4_e4b_partial_ngl21_z7` `+80.42%` prefill jump reflects software commit `bc24f90` + environment, NOT power profile alone.",
        "",
        "| Cell | Status / Label | Hist Decode (tok/s) | Perf Decode (tok/s) | Δ Decode | Hist PP (tok/s) | Perf PP (tok/s) | Δ PP | CPU/GPU Peak (°C) | GPU Pwr / SM (W / MHz) | Swap Δ (MiB) | Tainted? |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for c in comparisons:
        lines.append(
            f"| `{c['cell_id']}` | `{c['status']}` / `{c['label']}` | "
            f"{_fmt(c['hist_decode_tok_s'])} | {_fmt(c['perf_decode_tok_s'])} | {_fmt_delta(c['delta_decode_pct'])} | "
            f"{_fmt(c['hist_prefill_tok_s'])} | {_fmt(c['perf_prefill_tok_s'])} | {_fmt_delta(c['delta_prefill_pct'])} | "
            f"{_fmt(c['cpu_temp_peak_c'])} / {_fmt(c['gpu_temp_peak_c'])} | "
            f"{_fmt(c['gpu_power_peak_w'])} / {_fmt(c['gpu_sm_clock_peak_mhz'])} | "
            f"{_fmt(c['perf_swap_delta_mib'])} | `{c['tainted']}` |"
        )
    lines.extend([
        "",
        "## 3. Caveats & Provenance",
        "",
        "- Historical Z6/Z7/Z8/Z9/Z7.7 baselines lacked structured sysfs power/RAPL/EPP snapshots; every unrecorded setting is explicitly marked `UNKNOWN (pre-2026-12-26 low-power profile)`.",
        "- **`gemma4_e4b_partial_ngl21_z7` confounder:** `715c950..b9894d9c` includes `bc24f90` (`feat(gemma4): prune non-output rows before shared KV layers (#52)`); isolate against `b9894d9c` low-power if a pure E4B power delta is ever required.",
        "- **`gemma4_26b_moe_cpu_z7` thermal abort:** Aborted cleanly by `LoadSampler` at `cpu=96.0°C >= 95.0°C` (GPU stayed `54.47°C`, `swap_delta=0.0 MiB`). The `95°C` CPU abort gate was NOT weakened; historical Z6/Z7 runs also peaked `93–97°C` CPU on sustained 4-core AVX-512 MoE load.",
        "- **Observed pure GPU delta (`b9894d9c` identical binary, `qwen25_05b_gpu_z77_z9`):** Decode `+0.40%`, Prefill `+3.32%` (`GPU 51.78°C / 29.5W`); sustained GPU cells hit `59.7–60.0W` (at the `60.0W` enforced limit) and `1897–1980 MHz` SM clock (`+0.10%` to `+1.73%` decode).",
        "- Fan RPM sysfs nodes (`/sys/class/hwmon/hwmon*/fan*_input`) are absent on this laptop (`UNAVAILABLE`); `maximum_fan_speed` is user-reported.",
        "- Discrete polling (`250 ms` outside decode hot path via `tools/bench/env_telemetry.py`) may miss sub-interval temperature/power spikes.",
        "- Raw per-trial JSONL: `scratch/z10b-results/b0/perf_mode_b9894d9c_raw.jsonl` (not committed).",
        "- Machine-readable summary: [`power-profile-isolation.json`](power-profile-isolation.json).",
    ])
    md_text = "\n".join(lines) + "\n"
    (OUT_DIR / "power-profile-isolation.md").write_text(md_text, encoding="utf-8")
    (OUT_B0_COPY / "power-profile-isolation.md").write_text(md_text, encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'power-profile-isolation.md'} and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
