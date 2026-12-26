#!/usr/bin/env python3
"""Read-only benchmark environment snapshot, load sampler, thermal gate, and drift guard.

Stdlib-only helper for Z10-B benchmarks. Never mutates OS power profiles,
governors, EPP, turbo, RAPL limits, swap, sysctl, page caches, or foreign PIDs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

# NVIDIA NVML clocks_event_reasons bitmask constants (formerly clocks_throttle_reasons).
NVML_REASON_GPU_IDLE = 0x00000001
NVML_REASON_APP_CLOCKS_SETTING = 0x00000002
NVML_REASON_SW_POWER_CAP = 0x00000004
NVML_REASON_HW_SLOWDOWN = 0x00000008
NVML_REASON_SYNC_BOOST = 0x00000010
NVML_REASON_SW_THERMAL_SLOWDOWN = 0x00000020
NVML_REASON_HW_THERMAL_SLOWDOWN = 0x00000040
NVML_REASON_HW_POWER_BRAKE = 0x00000080
NVML_REASON_DISPLAY_CLOCK = 0x00000100

THERMAL_SLOWDOWN_MASK = NVML_REASON_SW_THERMAL_SLOWDOWN | NVML_REASON_HW_THERMAL_SLOWDOWN
NVML_REASON_NAMES = (
    (NVML_REASON_GPU_IDLE, "gpu_idle"),
    (NVML_REASON_APP_CLOCKS_SETTING, "applications_clocks_setting"),
    (NVML_REASON_SW_POWER_CAP, "sw_power_cap"),
    (NVML_REASON_HW_SLOWDOWN, "hw_slowdown"),
    (NVML_REASON_SYNC_BOOST, "sync_boost"),
    (NVML_REASON_SW_THERMAL_SLOWDOWN, "sw_thermal_slowdown"),
    (NVML_REASON_HW_THERMAL_SLOWDOWN, "hw_thermal_slowdown"),
    (NVML_REASON_HW_POWER_BRAKE, "hw_power_brake_slowdown"),
    (NVML_REASON_DISPLAY_CLOCK, "display_clock_setting"),
)

DEFAULT_PRE_GPU_MAX_C = 75.0
DEFAULT_PRE_CPU_MAX_C = 80.0
DEFAULT_ABORT_GPU_C = 90.0
DEFAULT_ABORT_CPU_C = 95.0
DEFAULT_TAINT_GPU_C = 92.0

_CPU_TEMP_CHIPS = {"coretemp", "k10temp", "zenpower", "cpu_thermal"}
_NVIDIA_QUERY_FIELDS = (
    "name",
    "driver_version",
    "pstate",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "enforced.power.limit",
    "power.max_limit",
    "clocks.current.sm",
    "clocks.max.sm",
    "clocks.current.memory",
    "clocks.max.memory",
    "clocks_event_reasons.active",
    "memory.used",
    "memory.free",
    "memory.total",
)


def _read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _run_readonly(cmd: list[str], timeout_s: float = 3.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() in {"N/A", "[N/A]", "UNAVAILABLE", "UNKNOWN"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() in {"N/A", "[N/A]", "UNAVAILABLE", "UNKNOWN"}:
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def decode_clocks_event_reasons(raw: str | int | None) -> dict[str, Any]:
    """Decode NVML clocks_event_reasons.active hex/int bitmask."""
    mask = raw if isinstance(raw, int) else _parse_int(raw)
    if mask is None:
        return {
            "raw": raw,
            "mask": None,
            "names": [],
            "sw_thermal_slowdown": False,
            "hw_thermal_slowdown": False,
            "sw_power_cap": False,
            "hw_power_brake": False,
        }
    names = [name for bit, name in NVML_REASON_NAMES if mask & bit]
    return {
        "raw": f"0x{mask:016x}",
        "mask": mask,
        "names": names,
        "sw_thermal_slowdown": bool(mask & NVML_REASON_SW_THERMAL_SLOWDOWN),
        "hw_thermal_slowdown": bool(mask & NVML_REASON_HW_THERMAL_SLOWDOWN),
        "sw_power_cap": bool(mask & NVML_REASON_SW_POWER_CAP),
        "hw_power_brake": bool(mask & NVML_REASON_HW_POWER_BRAKE),
    }


def _read_cpu_model() -> str:
    raw = _read_text("/proc/cpuinfo") or ""
    for line in raw.splitlines():
        if line.startswith("model name") and ":" in line:
            return line.split(":", 1)[1].strip()
    return "UNAVAILABLE"


def _read_cpu_freqs_mhz() -> dict[str, float]:
    freqs: dict[str, float] = {}
    entries = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")

    def _cpu_key(p: str) -> int:
        m = re.search(r"/cpu(\d+)/", p)
        return int(m.group(1)) if m else 0

    for path in sorted(entries, key=_cpu_key):
        val = _parse_float(_read_text(path))
        if val is not None:
            m = re.search(r"/cpu(\d+)/", path)
            name = f"cpu{m.group(1)}" if m else Path(path).parent.parent.name
            freqs[name] = round(val / 1000.0, 1)
    return freqs


def _read_cpu_thermal_throttle() -> dict[str, Any]:
    """Read Linux sysfs CPU thermal throttle counters across cpu0..cpuN (read-only)."""
    per_core: dict[str, dict[str, int | None]] = {}
    entries = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/thermal_throttle")

    def _cpu_key(p: str) -> int:
        m = re.search(r"/cpu(\d+)/", p)
        return int(m.group(1)) if m else 0

    core_cnt_sum = 0
    core_ms_sum = 0
    any_core = False
    pkg_cnt: int | None = None
    pkg_ms: int | None = None

    for tdir in sorted(entries, key=_cpu_key):
        m = re.search(r"/cpu(\d+)/", tdir)
        name = f"cpu{m.group(1)}" if m else Path(tdir).parent.name
        c_cnt = _parse_int(_read_text(f"{tdir}/core_throttle_count"))
        c_ms = _parse_int(_read_text(f"{tdir}/core_throttle_total_time_ms"))
        p_cnt = _parse_int(_read_text(f"{tdir}/package_throttle_count"))
        p_ms = _parse_int(_read_text(f"{tdir}/package_throttle_total_time_ms"))
        per_core[name] = {
            "core_throttle_count": c_cnt,
            "core_throttle_total_time_ms": c_ms,
            "package_throttle_count": p_cnt,
            "package_throttle_total_time_ms": p_ms,
        }
        if c_cnt is not None:
            core_cnt_sum += c_cnt
            any_core = True
        if c_ms is not None:
            core_ms_sum += c_ms
            any_core = True
        if pkg_cnt is None and p_cnt is not None:
            pkg_cnt = p_cnt
        if pkg_ms is None and p_ms is not None:
            pkg_ms = p_ms

    return {
        "available": bool(per_core),
        "per_core": per_core,
        "core_throttle_count_sum": core_cnt_sum if any_core else None,
        "core_throttle_total_time_ms_sum": core_ms_sum if any_core else None,
        "package_throttle_count": pkg_cnt,
        "package_throttle_total_time_ms": pkg_ms,
    }


def compute_throttle_deltas(start: dict[str, Any] | None, end: dict[str, Any] | None) -> dict[str, Any]:
    """Compute per-core and package thermal throttle counter deltas between two readings."""
    if not start or not end or not start.get("available") or not end.get("available"):
        return {"available": False}
    sp, ep = start.get("per_core") or {}, end.get("per_core") or {}
    core_deltas: dict[str, dict[str, int | None]] = {}
    core_cnt_d = 0
    core_ms_d = 0
    any_core = False
    for cpu, ev in ep.items():
        sv = sp.get(cpu) or {}
        dc = (ev["core_throttle_count"] - sv["core_throttle_count"]) if (ev.get("core_throttle_count") is not None and sv.get("core_throttle_count") is not None) else None
        dm = (ev["core_throttle_total_time_ms"] - sv["core_throttle_total_time_ms"]) if (ev.get("core_throttle_total_time_ms") is not None and sv.get("core_throttle_total_time_ms") is not None) else None
        core_deltas[cpu] = {"core_throttle_count_delta": dc, "core_throttle_total_time_ms_delta": dm}
        if dc is not None:
            core_cnt_d += max(0, dc)
            any_core = True
        if dm is not None:
            core_ms_d += max(0, dm)
            any_core = True
    sc, ec = start.get("package_throttle_count"), end.get("package_throttle_count")
    sm, em = start.get("package_throttle_total_time_ms"), end.get("package_throttle_total_time_ms")
    return {
        "available": True,
        "core_throttle_count_delta_sum": core_cnt_d if any_core else None,
        "core_throttle_total_time_ms_delta_sum": core_ms_d if any_core else None,
        "package_throttle_count_delta": max(0, ec - sc) if (ec is not None and sc is not None) else None,
        "package_throttle_total_time_ms_delta": max(0, em - sm) if (em is not None and sm is not None) else None,
        "per_core": core_deltas,
    }


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 1)


def _stats_mhz(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"min": None, "p50": None, "mean": None, "p95": None, "max": None}
    return {
        "min": round(min(vals), 1),
        "p50": _pct(vals, 50.0),
        "mean": round(sum(vals) / len(vals), 1),
        "p95": _pct(vals, 95.0),
        "max": round(max(vals), 1),
    }


def filter_nvml_power_glitch(power_w: float | None, max_power_limit_w: float | None) -> tuple[float | None, bool, float]:
    """Flag implausible NVML power spikes (> 2.0 * power.max_limit, fallback 180.0 W)."""
    threshold = round(2.0 * max_power_limit_w, 2) if (max_power_limit_w and max_power_limit_w > 0) else 180.0
    if power_w is None:
        return None, False, threshold
    if power_w > threshold:
        return None, True, threshold
    return power_w, False, threshold


def _read_rapl_package_0() -> dict[str, Any]:
    base = "/sys/class/powercap/intel-rapl:0"
    if not Path(base).is_dir():
        return {"available": False}
    pl1_uw = _parse_int(_read_text(f"{base}/constraint_0_power_limit_uw"))
    pl1_us = _parse_int(_read_text(f"{base}/constraint_0_time_window_us"))
    pl2_uw = _parse_int(_read_text(f"{base}/constraint_1_power_limit_uw"))
    pl2_us = _parse_int(_read_text(f"{base}/constraint_1_time_window_us"))
    return {
        "available": True,
        "pl1_long_term_uw": pl1_uw,
        "pl1_long_term_w": round(pl1_uw / 1e6, 3) if pl1_uw is not None else None,
        "pl1_time_window_us": pl1_us,
        "pl2_short_term_uw": pl2_uw,
        "pl2_short_term_w": round(pl2_uw / 1e6, 3) if pl2_uw is not None else None,
        "pl2_time_window_us": pl2_us,
    }


def read_hwmon() -> tuple[dict[str, dict[str, float]], float | None, dict[str, int] | str]:
    """Read hwmon temperatures (C), max CPU temp (C), and fan RPM (or UNAVAILABLE)."""
    temps: dict[str, dict[str, float]] = {}
    cpu_temps: list[float] = []
    fans: dict[str, int] = {}

    for hdir in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        hname = Path(hdir).name
        chip = _read_text(f"{hdir}/name") or "unknown"
        chip_temps: dict[str, float] = {}
        for tpath in sorted(glob.glob(f"{hdir}/temp*_input")):
            stem = Path(tpath).name.removesuffix("_input")
            label = _read_text(f"{hdir}/{stem}_label") or stem
            raw_mc = _parse_float(_read_text(tpath))
            if raw_mc is not None:
                tc = round(raw_mc / 1000.0, 2)
                chip_temps[f"{stem}:{label}"] = tc
                if chip.lower() in _CPU_TEMP_CHIPS:
                    cpu_temps.append(tc)
        if chip_temps:
            temps[f"{hname}:{chip}"] = chip_temps

        for fpath in sorted(glob.glob(f"{hdir}/fan*_input")):
            stem = Path(fpath).name.removesuffix("_input")
            rpm = _parse_int(_read_text(fpath))
            if rpm is not None:
                fans[f"{hname}:{chip}:{stem}"] = rpm

    cpu_max_c = max(cpu_temps) if cpu_temps else None
    fan_out: dict[str, int] | str = fans if fans else "UNAVAILABLE"
    return temps, cpu_max_c, fan_out


def read_gpu_telemetry() -> dict[str, Any]:
    """Query single GPU via nvidia-smi (read-only)."""
    query = ",".join(_NVIDIA_QUERY_FIELDS)
    out = _run_readonly(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    if not out:
        return {"available": False, "error": "nvidia-smi unavailable"}
    line = out.splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < len(_NVIDIA_QUERY_FIELDS):
        return {"available": False, "error": f"unexpected nvidia-smi csv: {line}"}
    vals = dict(zip(_NVIDIA_QUERY_FIELDS, parts))
    reasons = decode_clocks_event_reasons(vals["clocks_event_reasons.active"])
    raw_pwr = _parse_float(vals["power.draw"])
    max_lim = _parse_float(vals["power.max_limit"])
    filt_pwr, pwr_glitch, pwr_thresh = filter_nvml_power_glitch(raw_pwr, max_lim)
    return {
        "available": True,
        "name": vals["name"],
        "driver_version": vals["driver_version"],
        "pstate": vals["pstate"],
        "temperature_c": _parse_float(vals["temperature.gpu"]),
        "power_draw_w": filt_pwr,
        "power_draw_raw_w": raw_pwr,
        "nvml_power_glitch": pwr_glitch,
        "nvml_power_glitch_threshold_w": pwr_thresh,
        "power_limit_w": _parse_float(vals["power.limit"]),
        "enforced_power_limit_w": _parse_float(vals["enforced.power.limit"]),
        "max_power_limit_w": max_lim,
        "sm_clock_mhz": _parse_float(vals["clocks.current.sm"]),
        "sm_max_clock_mhz": _parse_float(vals["clocks.max.sm"]),
        "mem_clock_mhz": _parse_float(vals["clocks.current.memory"]),
        "mem_max_clock_mhz": _parse_float(vals["clocks.max.memory"]),
        "clocks_event_reasons": reasons,
        "memory_used_mib": _parse_float(vals["memory.used"]),
        "memory_free_mib": _parse_float(vals["memory.free"]),
        "memory_total_mib": _parse_float(vals["memory.total"]),
    }


def read_meminfo_mib() -> dict[str, float]:
    """Read host RAM and swap counters in MiB from /proc/meminfo."""
    raw = _read_text("/proc/meminfo") or ""
    wanted = ("MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached", "SwapTotal", "SwapFree")
    data: dict[str, float] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        if k in wanted:
            parts = rest.strip().split()
            if parts:
                kb = _parse_float(parts[0])
                if kb is not None:
                    data[f"{k}_mib"] = round(kb / 1024.0, 2)
    if "SwapTotal_mib" in data and "SwapFree_mib" in data:
        data["SwapUsed_mib"] = round(max(0.0, data["SwapTotal_mib"] - data["SwapFree_mib"]), 2)
    return data


def read_ac_online() -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(glob.glob("/sys/class/power_supply/*/online")):
        name = Path(path).parent.name
        val = _read_text(path)
        if val is not None:
            result[name] = val
    return result


def capture_env_snapshot(note: str = "", user_reported_fan_mode: str = "UNAVAILABLE") -> dict[str, Any]:
    """Capture a full read-only host environment telemetry snapshot."""
    temps, cpu_max_c, fan_rpm = read_hwmon()
    choices_raw = _read_text("/sys/firmware/acpi/platform_profile_choices")
    freqs = _read_cpu_freqs_mhz()
    loadavg = _read_text("/proc/loadavg")
    return {
        "schema_version": "zwaan.env_telemetry.v1",
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "note": note,
        "user_reported_fan_mode": user_reported_fan_mode,
        "fan_rpm_sysfs": fan_rpm,
        "platform_profile": _read_text("/sys/firmware/acpi/platform_profile") or "UNAVAILABLE",
        "platform_profile_choices": choices_raw.split() if choices_raw else [],
        "powerprofilesctl": _run_readonly(["powerprofilesctl", "get"]) or "UNAVAILABLE",
        "ac_online": read_ac_online(),
        "loadavg": loadavg.split()[:3] if loadavg else [],
        "cpu": {
            "model": _read_cpu_model(),
            "scaling_driver": _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver") or "UNAVAILABLE",
            "scaling_governor": _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") or "UNAVAILABLE",
            "energy_performance_preference": _read_text("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference") or "UNAVAILABLE",
            "intel_pstate_no_turbo": _read_text("/sys/devices/system/cpu/intel_pstate/no_turbo") or "UNAVAILABLE",
            "scaling_min_freq_khz": _parse_int(_read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq")),
            "scaling_max_freq_khz": _parse_int(_read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")),
            "cur_mhz": freqs,
            "cur_mhz_max": max(freqs.values()) if freqs else None,
            "cur_mhz_mean": round(sum(freqs.values()) / len(freqs), 1) if freqs else None,
            "thermal_throttle": _read_cpu_thermal_throttle(),
            "rapl_package_0": _read_rapl_package_0(),
        },
        "gpu": read_gpu_telemetry(),
        "hwmon_temps_c": temps,
        "cpu_max_temp_c": cpu_max_c,
        "memory_mib": read_meminfo_mib(),
    }


def detect_environment_drift(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compare critical power/clock-policy fields; report ENVIRONMENT_DRIFT if altered."""
    def _dig(d: dict[str, Any], *keys: str) -> Any:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur

    # Support both v1 snapshot schema and initial raw schema_version=1 snapshot.
    def _rapl_val(snap: dict[str, Any], key_v1: str, key_v0: str) -> Any:
        v = _dig(snap, "cpu", "rapl_package_0", key_v1)
        if v is not None:
            return str(int(v)) if isinstance(v, (int, float)) else str(v)
        v0 = _dig(snap, "cpu", "rapl_package_0", key_v0)
        return str(v0) if v0 is not None else None

    def _gpu_field(snap: dict[str, Any], v1_key: str, csv_idx: int) -> Any:
        v = _dig(snap, "gpu", v1_key)
        if v is not None:
            return str(v)
        csv_raw = snap.get("gpu_nvidia_smi_csv")
        if isinstance(csv_raw, str):
            parts = [p.strip() for p in csv_raw.split(",")]
            if len(parts) > csv_idx:
                val = parts[csv_idx].removesuffix(" W").strip()
                return val
        return None

    checks: list[tuple[str, Any, Any]] = [
        ("platform_profile", baseline.get("platform_profile"), current.get("platform_profile")),
        ("ac_online", baseline.get("ac_online"), current.get("ac_online")),
        ("cpu.scaling_governor", _dig(baseline, "cpu", "scaling_governor"), _dig(current, "cpu", "scaling_governor")),
        ("cpu.energy_performance_preference", _dig(baseline, "cpu", "energy_performance_preference"), _dig(current, "cpu", "energy_performance_preference")),
        ("cpu.intel_pstate_no_turbo", _dig(baseline, "cpu", "intel_pstate_no_turbo"), _dig(current, "cpu", "intel_pstate_no_turbo")),
        ("cpu.scaling_max_freq_khz", _dig(baseline, "cpu", "scaling_max_freq_khz"), _dig(current, "cpu", "scaling_max_freq_khz")),
        ("cpu.rapl.pl1_uw", _rapl_val(baseline, "pl1_long_term_uw", "pl1_long_term_uw"), _rapl_val(current, "pl1_long_term_uw", "pl1_long_term_uw")),
        ("cpu.rapl.pl2_uw", _rapl_val(baseline, "pl2_short_term_uw", "pl2_short_term_uw"), _rapl_val(current, "pl2_short_term_uw", "pl2_short_term_uw")),
        ("gpu.driver_version", _gpu_field(baseline, "driver_version", 1), _gpu_field(current, "driver_version", 1)),
        ("gpu.enforced_power_limit_w", _gpu_field(baseline, "enforced_power_limit_w", 7), _gpu_field(current, "enforced_power_limit_w", 7)),
        ("gpu.max_power_limit_w", _gpu_field(baseline, "max_power_limit_w", 8), _gpu_field(current, "max_power_limit_w", 8)),
    ]

    drifts = []
    for name, bval, cval in checks:
        # Normalize numeric strings like "60.00" vs "60.0".
        bf, cf = _parse_float(str(bval)) if bval is not None else None, _parse_float(str(cval)) if cval is not None else None
        same = (bf == cf) if (bf is not None and cf is not None) else (bval == cval)
        if not same:
            drifts.append({"field": name, "baseline": bval, "current": cval})
    return {
        "status": "ENVIRONMENT_DRIFT" if drifts else "OK",
        "drift_detected": bool(drifts),
        "drifts": drifts,
    }


def check_thermal_gate(
    gpu_max_c: float = DEFAULT_PRE_GPU_MAX_C,
    cpu_max_c: float = DEFAULT_PRE_CPU_MAX_C,
) -> dict[str, Any]:
    _, cpu_c, fan = read_hwmon()
    gpu = read_gpu_telemetry()
    gpu_c = gpu.get("temperature_c") if gpu.get("available") else None
    reasons = []
    if gpu_c is not None and gpu_c >= gpu_max_c:
        reasons.append(f"gpu_temp={gpu_c:.1f}C >= {gpu_max_c:.1f}C")
    if cpu_c is not None and cpu_c >= cpu_max_c:
        reasons.append(f"cpu_temp={cpu_c:.1f}C >= {cpu_max_c:.1f}C")
    return {
        "ok": not reasons,
        "gpu_temp_c": gpu_c,
        "cpu_temp_c": cpu_c,
        "fan_rpm_sysfs": fan,
        "reasons": reasons,
    }


def wait_for_cooldown(
    gpu_target_c: float = DEFAULT_PRE_GPU_MAX_C,
    cpu_target_c: float = DEFAULT_PRE_CPU_MAX_C,
    timeout_s: float = 180.0,
    poll_s: float = 2.0,
) -> dict[str, Any]:
    """Wait passively until GPU < gpu_target_c and CPU < cpu_target_c (no OS changes)."""
    t0 = time.monotonic()
    while True:
        gate = check_thermal_gate(gpu_max_c=gpu_target_c, cpu_max_c=cpu_target_c)
        elapsed = round(time.monotonic() - t0, 2)
        if gate["ok"]:
            return {**gate, "waited_s": elapsed, "timed_out": False}
        if elapsed >= timeout_s:
            return {**gate, "waited_s": elapsed, "timed_out": True}
        time.sleep(poll_s)


def evaluate_taint(
    samples: list[dict[str, Any]],
    taint_gpu_c: float = DEFAULT_TAINT_GPU_C,
    throttle_deltas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate thermal/slowdown taint, sustained CPU clocks, and NVML glitch stats."""
    gpu_temps = [s["gpu_temp_c"] for s in samples if s.get("gpu_temp_c") is not None]
    cpu_temps = [s["cpu_temp_c"] for s in samples if s.get("cpu_temp_c") is not None]
    gpu_pwrs = [s["gpu_power_w"] for s in samples if s.get("gpu_power_w") is not None]
    glitch_raw = [s["gpu_power_raw_w"] for s in samples if s.get("nvml_power_glitch")]
    sm_clks = [s["gpu_sm_mhz"] for s in samples if s.get("gpu_sm_mhz") is not None]
    mem_clks = [s["gpu_mem_mhz"] for s in samples if s.get("gpu_mem_mhz") is not None]
    cpu_mhzs = [s["cpu_mhz_max"] for s in samples if s.get("cpu_mhz_max") is not None]
    cpu_mean_mhzs = [s["cpu_mhz_mean"] for s in samples if s.get("cpu_mhz_mean") is not None]
    all_core_mhzs: list[float] = []
    for s in samples:
        cm = s.get("cpu_cur_mhz")
        if isinstance(cm, dict):
            all_core_mhzs.extend(float(v) for v in cm.values() if v is not None)
    mem_avails = [s["mem_avail_mib"] for s in samples if s.get("mem_avail_mib") is not None]
    swaps = [s["swap_used_mib"] for s in samples if s.get("swap_used_mib") is not None]
    vrams = [s["gpu_mem_used_mib"] for s in samples if s.get("gpu_mem_used_mib") is not None]

    sw_thermal = any(s.get("gpu_sw_thermal_slowdown") for s in samples)
    hw_thermal = any(s.get("gpu_hw_thermal_slowdown") for s in samples)
    sw_power_cap = any(s.get("gpu_sw_power_cap") for s in samples)
    hw_power_brake = any(s.get("gpu_hw_power_brake") for s in samples)

    reasons = []
    gpu_peak = max(gpu_temps) if gpu_temps else None
    if gpu_peak is not None and gpu_peak >= taint_gpu_c:
        reasons.append(f"gpu_peak_c={gpu_peak:.1f} >= {taint_gpu_c:.1f}")
    if hw_thermal:
        reasons.append("gpu_hw_thermal_slowdown")
    if sw_thermal:
        reasons.append("gpu_sw_thermal_slowdown")

    return {
        "samples": len(samples),
        "tainted": bool(reasons),
        "taint_reasons": reasons,
        "gpu_temp_peak_c": gpu_peak,
        "cpu_temp_peak_c": max(cpu_temps) if cpu_temps else None,
        "gpu_power_peak_w": max(gpu_pwrs) if gpu_pwrs else None,
        "gpu_power_mean_w": round(sum(gpu_pwrs) / len(gpu_pwrs), 2) if gpu_pwrs else None,
        "nvml_power_glitch_samples": len(glitch_raw),
        "nvml_power_glitch_raw_values_w": glitch_raw,
        "gpu_sm_clock_peak_mhz": max(sm_clks) if sm_clks else None,
        "gpu_sm_clock_mean_mhz": round(sum(sm_clks) / len(sm_clks), 1) if sm_clks else None,
        "gpu_mem_clock_peak_mhz": max(mem_clks) if mem_clks else None,
        "cpu_max_core_clock_peak_mhz": max(cpu_mhzs) if cpu_mhzs else None,
        "cpu_mean_clock_mean_mhz": round(sum(cpu_mean_mhzs) / len(cpu_mean_mhzs), 1) if cpu_mean_mhzs else None,
        "cpu_clock_mhz_stats_all_cores": _stats_mhz(all_core_mhzs),
        "cpu_clock_mhz_stats_core_max": _stats_mhz(cpu_mhzs),
        "cpu_thermal_throttle_deltas": throttle_deltas or {"available": False},
        "gpu_mem_used_peak_mib": max(vrams) if vrams else None,
        "mem_avail_min_mib": min(mem_avails) if mem_avails else None,
        "swap_used_start_mib": swaps[0] if swaps else None,
        "swap_used_peak_mib": max(swaps) if swaps else None,
        "swap_delta_peak_mib": round(max(swaps) - swaps[0], 2) if swaps else None,
        "gpu_sw_power_cap_seen": sw_power_cap,
        "gpu_hw_power_brake_seen": hw_power_brake,
        "gpu_sw_thermal_slowdown_seen": sw_thermal,
        "gpu_hw_thermal_slowdown_seen": hw_thermal,
    }


class LoadSampler:
    """Background polling telemetry sampler with optional thermal/swap abort callback."""

    def __init__(
        self,
        interval_s: float = 0.25,
        abort_gpu_c: float = DEFAULT_ABORT_GPU_C,
        abort_cpu_c: float = DEFAULT_ABORT_CPU_C,
        abort_swap_delta_mib: float | None = None,
        on_abort: Callable[[str], None] | None = None,
    ) -> None:
        self.interval_s = max(0.05, interval_s)
        self.abort_gpu_c = abort_gpu_c
        self.abort_cpu_c = abort_cpu_c
        self.abort_swap_delta_mib = abort_swap_delta_mib
        self.on_abort = on_abort
        self.samples: list[dict[str, Any]] = []
        self.abort_reason: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._swap0: float | None = None
        self._throttle_start: dict[str, Any] | None = None
        self._throttle_end: dict[str, Any] | None = None

    def _sample_once(self) -> dict[str, Any]:
        _, cpu_c, _ = read_hwmon()
        freqs = _read_cpu_freqs_mhz()
        gpu = read_gpu_telemetry()
        mem = read_meminfo_mib()
        reasons = gpu.get("clocks_event_reasons", {}) if gpu.get("available") else {}
        swap_used = mem.get("SwapUsed_mib")
        if self._swap0 is None and swap_used is not None:
            self._swap0 = swap_used
        return {
            "t_mono": round(time.monotonic(), 4),
            "cpu_temp_c": cpu_c,
            "cpu_cur_mhz": freqs,
            "cpu_mhz_max": max(freqs.values()) if freqs else None,
            "cpu_mhz_mean": round(sum(freqs.values()) / len(freqs), 1) if freqs else None,
            "gpu_temp_c": gpu.get("temperature_c") if gpu.get("available") else None,
            "gpu_power_w": gpu.get("power_draw_w") if gpu.get("available") else None,
            "gpu_power_raw_w": gpu.get("power_draw_raw_w") if gpu.get("available") else None,
            "nvml_power_glitch": bool(gpu.get("nvml_power_glitch")) if gpu.get("available") else False,
            "gpu_sm_mhz": gpu.get("sm_clock_mhz") if gpu.get("available") else None,
            "gpu_mem_mhz": gpu.get("mem_clock_mhz") if gpu.get("available") else None,
            "gpu_mem_used_mib": gpu.get("memory_used_mib") if gpu.get("available") else None,
            "gpu_event_reasons_raw": reasons.get("raw"),
            "gpu_sw_power_cap": bool(reasons.get("sw_power_cap")),
            "gpu_hw_power_brake": bool(reasons.get("hw_power_brake")),
            "gpu_sw_thermal_slowdown": bool(reasons.get("sw_thermal_slowdown")),
            "gpu_hw_thermal_slowdown": bool(reasons.get("hw_thermal_slowdown")),
            "mem_avail_mib": mem.get("MemAvailable_mib"),
            "swap_used_mib": swap_used,
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._sample_once()
            self.samples.append(s)
            reason = None
            if s["gpu_temp_c"] is not None and s["gpu_temp_c"] >= self.abort_gpu_c:
                reason = f"thermal_abort:gpu={s['gpu_temp_c']:.1f}C>={self.abort_gpu_c:.1f}C"
            elif s["cpu_temp_c"] is not None and s["cpu_temp_c"] >= self.abort_cpu_c:
                reason = f"thermal_abort:cpu={s['cpu_temp_c']:.1f}C>={self.abort_cpu_c:.1f}C"
            elif (
                self.abort_swap_delta_mib is not None
                and self._swap0 is not None
                and s["swap_used_mib"] is not None
                and (s["swap_used_mib"] - self._swap0) >= self.abort_swap_delta_mib
            ):
                delta = s["swap_used_mib"] - self._swap0
                reason = f"swap_abort:delta={delta:.1f}MiB>={self.abort_swap_delta_mib:.1f}MiB"
            if reason and self.abort_reason is None:
                self.abort_reason = reason
                if self.on_abort is not None:
                    self.on_abort(reason)
                return
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "LoadSampler":
        self._throttle_start = _read_cpu_thermal_throttle()
        self.samples.append(self._sample_once())
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if not self.abort_reason:
            self.samples.append(self._sample_once())
        self._throttle_end = _read_cpu_thermal_throttle()

    def summary(self) -> dict[str, Any]:
        deltas = compute_throttle_deltas(self._throttle_start, self._throttle_end)
        out = evaluate_taint(self.samples, throttle_deltas=deltas)
        out["abort_reason"] = self.abort_reason
        out["sampling_interval_s"] = self.interval_s
        out["sampling_caveat"] = (
            "Discrete polling outside decode hot path; sub-interval peaks/slowdowns may go unobserved."
        )
        return out


def _self_test() -> int:
    # 1. Bitmask decoding
    r = decode_clocks_event_reasons("0x0000000000000064")
    assert r["sw_power_cap"] and r["sw_thermal_slowdown"] and r["hw_thermal_slowdown"]
    assert not r["hw_power_brake"]

    # 2. Drift detection across v0 (raw csv) and v1 schemas
    base_v0 = {
        "platform_profile": "performance",
        "ac_online": {"ACAD": "1"},
        "cpu": {
            "scaling_governor": "powersave",
            "energy_performance_preference": "performance",
            "intel_pstate_no_turbo": "1",
            "rapl_package_0": {"pl1_long_term_uw": "60000000", "pl2_short_term_uw": "64000000"},
        },
        "gpu_nvidia_smi_csv": "RTX 3050 Ti, 620.85.02, P0, 40.5, 12.0 W, [N/A], 60.00 W, 60.00 W, 90.00 W",
    }
    cur_ok = {
        "platform_profile": "performance",
        "ac_online": {"ACAD": "1"},
        "cpu": {
            "scaling_governor": "powersave",
            "energy_performance_preference": "performance",
            "intel_pstate_no_turbo": "1",
            "rapl_package_0": {"pl1_long_term_uw": 60000000, "pl2_short_term_uw": 64000000},
        },
        "gpu": {"driver_version": "620.85.02", "enforced_power_limit_w": 60.0, "max_power_limit_w": 90.0},
    }
    assert detect_environment_drift(base_v0, cur_ok)["status"] == "OK"

    cur_bad = json.loads(json.dumps(cur_ok))
    cur_bad["platform_profile"] = "low-power"
    cur_bad["cpu"]["intel_pstate_no_turbo"] = "0"
    drift = detect_environment_drift(base_v0, cur_bad)
    assert drift["status"] == "ENVIRONMENT_DRIFT"
    assert len(drift["drifts"]) == 2

    # 2b. scaling_max_freq_khz drift (3.1 GHz -> 4.4 GHz)
    base_f = json.loads(json.dumps(cur_ok))
    base_f["cpu"]["scaling_max_freq_khz"] = 3100000
    cur_f = json.loads(json.dumps(cur_ok))
    cur_f["cpu"]["scaling_max_freq_khz"] = 4400000
    assert detect_environment_drift(base_f, cur_f)["status"] == "ENVIRONMENT_DRIFT"

    # 2c. NVML power glitch filter (752.67 W > 2 * 90 W = 180 W)
    val, gl, th = filter_nvml_power_glitch(752.67, 90.0)
    assert val is None and gl is True and th == 180.0
    val2, gl2, _ = filter_nvml_power_glitch(59.9, 90.0)
    assert val2 == 59.9 and gl2 is False

    # 2d. Throttle deltas & sustained clock stats
    td = compute_throttle_deltas(
        {"available": True, "package_throttle_count": 10, "package_throttle_total_time_ms": 100, "per_core": {"cpu0": {"core_throttle_count": 5, "core_throttle_total_time_ms": 50}}},
        {"available": True, "package_throttle_count": 13, "package_throttle_total_time_ms": 145, "per_core": {"cpu0": {"core_throttle_count": 7, "core_throttle_total_time_ms": 80}}},
    )
    assert td["package_throttle_count_delta"] == 3 and td["core_throttle_count_delta_sum"] == 2
    ev = evaluate_taint([
        {"gpu_temp_c": 60.0, "gpu_power_w": None, "gpu_power_raw_w": 752.67, "nvml_power_glitch": True, "cpu_cur_mhz": {"cpu0": 4400.0, "cpu1": 4200.0}, "cpu_mhz_max": 4400.0},
        {"gpu_temp_c": 62.0, "gpu_power_w": 58.5, "gpu_power_raw_w": 58.5, "nvml_power_glitch": False, "cpu_cur_mhz": {"cpu0": 4000.0, "cpu1": 4100.0}, "cpu_mhz_max": 4100.0},
    ], throttle_deltas=td)
    assert ev["gpu_power_peak_w"] == 58.5 and ev["nvml_power_glitch_samples"] == 1
    assert ev["cpu_clock_mhz_stats_all_cores"]["max"] == 4400.0 and ev["cpu_clock_mhz_stats_all_cores"]["min"] == 4000.0

    # 3. Taint evaluation
    clean = evaluate_taint([{"gpu_temp_c": 65.0, "cpu_temp_c": 78.0, "swap_used_mib": 100.0}])
    assert not clean["tainted"]
    hot = evaluate_taint([{"gpu_temp_c": 92.0, "cpu_temp_c": 80.0, "swap_used_mib": 100.0}])
    assert hot["tainted"] and "gpu_peak_c=92.0 >= 92.0" in hot["taint_reasons"]
    throttled = evaluate_taint([{"gpu_temp_c": 70.0, "gpu_sw_thermal_slowdown": True}])
    assert throttled["tainted"] and "gpu_sw_thermal_slowdown" in throttled["taint_reasons"]

    # 4. Live read-only snapshot sanity
    snap = capture_env_snapshot(note="self_test")
    assert snap["schema_version"] == "zwaan.env_telemetry.v1"
    assert "cpu" in snap and "gpu" in snap and "memory_mib" in snap
    print("env_telemetry self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true", help="Print JSON environment snapshot.")
    parser.add_argument("--out", type=Path, help="Optional file path to write JSON output.")
    parser.add_argument("--note", default="", help="Optional annotation stored in snapshot.")
    parser.add_argument("--fan-mode", default="UNAVAILABLE", help="User-reported fan mode label.")
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "CUR_JSON"), help="Detect drift between two snapshots.")
    parser.add_argument("--wait-cooldown", action="store_true", help="Wait until thermal gate passes.")
    parser.add_argument("--gpu-max-c", type=float, default=DEFAULT_PRE_GPU_MAX_C)
    parser.add_argument("--cpu-max-c", type=float, default=DEFAULT_PRE_CPU_MAX_C)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--self-test", action="store_true", help="Run unit self-tests.")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    if args.compare:
        base = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        cur = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        payload = detect_environment_drift(base, cur)
        text = json.dumps(payload, indent=2)
        if args.out:
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 1 if payload["drift_detected"] else 0

    if args.wait_cooldown:
        payload = wait_for_cooldown(args.gpu_max_c, args.cpu_max_c, args.timeout_s)
        text = json.dumps(payload, indent=2)
        if args.out:
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if payload["ok"] else 1

    snap = capture_env_snapshot(note=args.note, user_reported_fan_mode=args.fan_mode)
    text = json.dumps(snap, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
