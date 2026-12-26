#!/usr/bin/env python3
"""Read-only benchmark environment snapshot, load sampler, thermal gate, and drift guard.

Stdlib-only helper for Z10-B benchmarks. Never mutates OS power profiles, governors,
EPP, turbo, RAPL limits, swap, sysctl, nvidia-powerd, page caches, or foreign PIDs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_telemetry_metrics import (  # noqa: E402
    DEFAULT_TAINT_GPU_C,
    compute_throttle_deltas,
    decode_clocks_event_reasons,
    detect_environment_drift,
    evaluate_sustained_gpu_above_60w,
    evaluate_taint,
    filter_nvml_power_glitch,
    parse_float,
    parse_int,
)

DEFAULT_PRE_GPU_MAX_C = 75.0
DEFAULT_PRE_CPU_MAX_C = 80.0
DEFAULT_ABORT_GPU_C = 90.0
DEFAULT_ABORT_CPU_C = 95.0

_CPU_TEMP_CHIPS = {"coretemp", "k10temp", "zenpower", "cpu_thermal"}
_NVIDIA_QUERY_FIELDS = (
    "name",
    "driver_version",
    "pstate",
    "temperature.gpu",
    "power.draw",
    "power.default_limit",
    "power.limit",
    "enforced.power.limit",
    "power.max_limit",
    "clocks.current.sm",
    "clocks.max.sm",
    "clocks.current.graphics",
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    out = (proc.stdout or "").strip()
    return out if out else None


def _read_nvidia_powerd_status() -> dict[str, str]:
    active = _run_readonly(["systemctl", "is-active", "nvidia-powerd.service"]) or "UNAVAILABLE"
    enabled = _run_readonly(["systemctl", "is-enabled", "nvidia-powerd.service"]) or "UNAVAILABLE"
    return {"active": active, "enabled": enabled}


def _read_cpu_model() -> str:
    for line in (_read_text("/proc/cpuinfo") or "").splitlines():
        if line.startswith("model name") and ":" in line:
            return line.split(":", 1)[1].strip()
    return "UNAVAILABLE"


def _read_cpu_freqs_mhz() -> dict[str, float]:
    freqs: dict[str, float] = {}
    entries = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")
    for path in sorted(entries, key=lambda p: int(m.group(1)) if (m := re.search(r"/cpu(\d+)/", p)) else 0):
        val = parse_float(_read_text(path))
        if val is not None:
            m = re.search(r"/cpu(\d+)/", path)
            freqs[f"cpu{m.group(1)}" if m else Path(path).parent.parent.name] = round(val / 1000.0, 1)
    return freqs


def _parse_first_sibling_id(raw: str | None) -> int | None:
    if not raw:
        return None
    nums = [int(n) for n in re.findall(r"\d+", raw)]
    return min(nums) if nums else None


def _read_cpu_thermal_throttle(sys_cpu_root: str | Path = "/sys/devices/system/cpu") -> dict[str, Any]:
    root = Path(sys_cpu_root)
    entries = glob.glob(str(root / "cpu[0-9]*" / "thermal_throttle"))
    entries.sort(key=lambda p: int(m.group(1)) if (m := re.search(r"/cpu(\d+)/", p)) else 0)
    per_logical: dict[str, dict[str, Any]] = {}
    core_groups: dict[tuple[int, int, str], list[tuple[int, str, dict[str, Any]]]] = {}
    pkg_groups: dict[int, list[tuple[int, str, dict[str, Any]]]] = {}
    used_core_id = 0
    used_sib = 0
    used_logical = 0

    for tdir in entries:
        m = re.search(r"/cpu(\d+)/", tdir)
        cpu_id = int(m.group(1)) if m else 0
        name = f"cpu{cpu_id}" if m else Path(tdir).parent.name
        topo_dir = Path(tdir).parent / "topology"
        pkg_raw = parse_int(_read_text(topo_dir / "physical_package_id"))
        core_raw = parse_int(_read_text(topo_dir / "core_id"))
        sib_raw = _read_text(topo_dir / "thread_siblings_list")
        sib_first = _parse_first_sibling_id(sib_raw)
        pkg_id = pkg_raw if pkg_raw is not None else 0

        c_cnt = parse_int(_read_text(f"{tdir}/core_throttle_count"))
        c_ms = parse_int(_read_text(f"{tdir}/core_throttle_total_time_ms"))
        p_cnt = parse_int(_read_text(f"{tdir}/package_throttle_count"))
        p_ms = parse_int(_read_text(f"{tdir}/package_throttle_total_time_ms"))

        rec = {
            "physical_package_id": pkg_raw,
            "core_id": core_raw,
            "thread_siblings_list": sib_raw,
            "core_throttle_count": c_cnt,
            "core_throttle_total_time_ms": c_ms,
            "package_throttle_count": p_cnt,
            "package_throttle_total_time_ms": p_ms,
        }
        per_logical[name] = rec
        if core_raw is not None:
            gkey = (pkg_id, core_raw, f"pkg{pkg_id}:core{core_raw}")
            used_core_id += 1
        elif sib_first is not None:
            gkey = (pkg_id, sib_first, f"pkg{pkg_id}:sib{sib_first}")
            used_sib += 1
        else:
            gkey = (pkg_id, cpu_id, name)
            used_logical += 1
        core_groups.setdefault(gkey, []).append((cpu_id, name, rec))
        pkg_groups.setdefault(pkg_id, []).append((cpu_id, name, rec))

    if not per_logical:
        dedup_mode = "unavailable"
    elif used_logical == 0 and used_sib == 0:
        dedup_mode = "physical_topology"
    elif used_logical == 0:
        dedup_mode = "thread_siblings"
    else:
        dedup_mode = "logical_fallback"

    per_physical_core: dict[str, dict[str, Any]] = {}
    core_cnt_sum = core_ms_sum = 0
    any_core = False
    for (_pkg_id, _id_val, key), members in sorted(core_groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        members.sort(key=lambda item: item[0])
        _rep_id, rep_name, rep = members[0]
        c_cnt = rep["core_throttle_count"]
        c_ms = rep["core_throttle_total_time_ms"]
        per_physical_core[key] = {
            "physical_package_id": rep["physical_package_id"] if rep["physical_package_id"] is not None else _pkg_id,
            "core_id": rep["core_id"],
            "representative_cpu": rep_name,
            "logical_cpus": [name for _, name, _ in members],
            "core_throttle_count": c_cnt,
            "core_throttle_total_time_ms": c_ms,
        }
        if c_cnt is not None:
            core_cnt_sum += c_cnt
            any_core = True
        if c_ms is not None:
            core_ms_sum += c_ms
            any_core = True

    per_package: dict[str, dict[str, Any]] = {}
    pkg_cnt_sum = pkg_ms_sum = 0
    any_pkg_cnt = any_pkg_ms = False
    for pkg_id, members in sorted(pkg_groups.items()):
        members.sort(key=lambda item: item[0])
        _rep_id, rep_name, rep = members[0]
        p_cnt = rep["package_throttle_count"]
        p_ms = rep["package_throttle_total_time_ms"]
        per_package[f"pkg{pkg_id}"] = {
            "physical_package_id": pkg_id,
            "representative_cpu": rep_name,
            "logical_cpus": [name for _, name, _ in members],
            "package_throttle_count": p_cnt,
            "package_throttle_total_time_ms": p_ms,
        }
        if p_cnt is not None:
            pkg_cnt_sum += p_cnt
            any_pkg_cnt = True
        if p_ms is not None:
            pkg_ms_sum += p_ms
            any_pkg_ms = True

    return {
        "available": bool(per_logical),
        "deduplication": dedup_mode,
        "physical_package_count": len(per_package),
        "physical_core_count": len(per_physical_core),
        "logical_cpu_count": len(per_logical),
        "per_physical_core": per_physical_core,
        "per_package": per_package,
        "per_core": per_physical_core,
        "per_logical_cpu": per_logical,
        "core_throttle_count_sum": core_cnt_sum if any_core else None,
        "core_throttle_total_time_ms_sum": core_ms_sum if any_core else None,
        "package_throttle_count": pkg_cnt_sum if any_pkg_cnt else None,
        "package_throttle_total_time_ms": pkg_ms_sum if any_pkg_ms else None,
    }


def _read_rapl_energy_uj() -> int | None:
    return parse_int(_read_text("/sys/class/powercap/intel-rapl:0/energy_uj"))


def _read_rapl_package_0() -> dict[str, Any]:
    base = "/sys/class/powercap/intel-rapl:0"
    if not Path(base).is_dir():
        return {"available": False, "energy_uj_readable": False}
    pl1_uw = parse_int(_read_text(f"{base}/constraint_0_power_limit_uw"))
    pl1_us = parse_int(_read_text(f"{base}/constraint_0_time_window_us"))
    pl2_uw = parse_int(_read_text(f"{base}/constraint_1_power_limit_uw"))
    pl2_us = parse_int(_read_text(f"{base}/constraint_1_time_window_us"))
    e_uj = _read_rapl_energy_uj()
    return {
        "available": True,
        "pl1_long_term_uw": pl1_uw,
        "pl1_long_term_w": round(pl1_uw / 1e6, 3) if pl1_uw is not None else None,
        "pl1_time_window_us": pl1_us,
        "pl2_short_term_uw": pl2_uw,
        "pl2_short_term_w": round(pl2_uw / 1e6, 3) if pl2_uw is not None else None,
        "pl2_time_window_us": pl2_us,
        "energy_uj_readable": e_uj is not None,
    }


def read_hwmon(
    hwmon_root: str | Path = "/sys/class/hwmon",
) -> tuple[dict[str, dict[str, float]], float | None, dict[str, int] | str]:
    temps: dict[str, dict[str, float]] = {}
    cpu_temps: list[float] = []
    fans: dict[str, int] = {}
    root = Path(hwmon_root)
    for hdir in sorted(glob.glob(str(root / "hwmon*"))):
        hname = Path(hdir).name
        chip = _read_text(f"{hdir}/name") or "unknown"
        chip_temps: dict[str, float] = {}
        for tpath in sorted(glob.glob(f"{hdir}/temp*_input")):
            stem = Path(tpath).name.removesuffix("_input")
            label = _read_text(f"{hdir}/{stem}_label") or stem
            raw_mc = parse_float(_read_text(tpath))
            if raw_mc is not None:
                tc = round(raw_mc / 1000.0, 2)
                chip_temps[f"{stem}:{label}"] = tc
                if chip.lower() in _CPU_TEMP_CHIPS:
                    cpu_temps.append(tc)
        if chip_temps:
            temps[f"{hname}:{chip}"] = chip_temps
        for fpath in sorted(glob.glob(f"{hdir}/fan*_input")):
            stem = Path(fpath).name.removesuffix("_input")
            rpm = parse_int(_read_text(fpath))
            if rpm is not None:
                fans[f"{hname}:{chip}:{stem}"] = rpm
    return temps, (max(cpu_temps) if cpu_temps else None), (fans if fans else "UNAVAILABLE")


def extract_cpu_sensor_details(temps: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Extract sorted per-sensor CPU readings, hot sensor identity, and package temperature."""
    per_sensor: dict[str, float] = {}
    for hkey in sorted(temps):
        chip = hkey.split(":", 1)[1].lower() if ":" in hkey else hkey.lower()
        if chip not in _CPU_TEMP_CHIPS:
            continue
        for tkey in sorted(temps[hkey]):
            per_sensor[f"{hkey}:{tkey}"] = temps[hkey][tkey]
    hot_sensor: str | None = None
    cpu_max_c: float | None = None
    pkg_temp_c: float | None = None
    for skey, tc in sorted(per_sensor.items()):
        if cpu_max_c is None or tc > cpu_max_c:
            cpu_max_c = tc
            hot_sensor = skey
        label = skey.rsplit(":", 1)[-1].lower()
        if pkg_temp_c is None and any(tok in label for tok in ("package", "tctl", "tdie")):
            pkg_temp_c = tc
    return {
        "cpu_per_sensor_temps_c": per_sensor,
        "cpu_max_c": cpu_max_c,
        "cpu_hot_sensor": hot_sensor,
        "cpu_package_temp_c": pkg_temp_c,
    }


def read_thermal_zones(thermal_root: str | Path = "/sys/class/thermal") -> dict[str, Any]:
    """Read Linux thermal_zone* temperatures and expose uncached x86_pkg_temp / TCPU readings."""
    root = Path(thermal_root)
    zdirs = glob.glob(str(root / "thermal_zone*"))
    zdirs.sort(key=lambda p: int(m.group(1)) if (m := re.search(r"thermal_zone(\d+)$", p)) else 0)
    zones: dict[str, float] = {}
    paths: dict[str, str] = {}
    x86_pkg_c: float | None = None
    tcpu_c: float | None = None
    for zdir in zdirs:
        zname = Path(zdir).name
        ztype = _read_text(f"{zdir}/type") or "unknown"
        tpath = f"{zdir}/temp"
        raw_mc = parse_float(_read_text(tpath))
        if raw_mc is not None:
            tc = round(raw_mc / 1000.0, 2)
            zones[f"{zname}:{ztype}"] = tc
            if ztype == "x86_pkg_temp" and x86_pkg_c is None:
                x86_pkg_c = tc
                paths["x86_pkg_temp"] = tpath
            elif ztype == "TCPU" and tcpu_c is None:
                tcpu_c = tc
                paths["TCPU"] = tpath
    return {"zones": zones, "x86_pkg_temp_c": x86_pkg_c, "tcpu_temp_c": tcpu_c, "paths": paths}


def read_gpu_telemetry() -> dict[str, Any]:
    out = _run_readonly(["nvidia-smi", f"--query-gpu={','.join(_NVIDIA_QUERY_FIELDS)}", "--format=csv,noheader,nounits"])
    if not out:
        return {"available": False, "error": "nvidia-smi unavailable"}
    line = out.splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < len(_NVIDIA_QUERY_FIELDS):
        return {"available": False, "error": f"unexpected nvidia-smi csv: {line}"}
    vals = dict(zip(_NVIDIA_QUERY_FIELDS, parts))
    raw_pwr = parse_float(vals["power.draw"])
    max_lim = parse_float(vals["power.max_limit"])
    filt_pwr, pwr_glitch, pwr_thresh = filter_nvml_power_glitch(raw_pwr, max_lim)
    return {
        "available": True,
        "name": vals["name"],
        "driver_version": vals["driver_version"],
        "pstate": vals["pstate"],
        "temperature_c": parse_float(vals["temperature.gpu"]),
        "power_draw_w": filt_pwr,
        "power_draw_raw_w": raw_pwr,
        "nvml_power_glitch": pwr_glitch,
        "nvml_power_glitch_threshold_w": pwr_thresh,
        "default_power_limit_w": parse_float(vals["power.default_limit"]),
        "power_limit_w": parse_float(vals["power.limit"]),
        "enforced_power_limit_w": parse_float(vals["enforced.power.limit"]),
        "max_power_limit_w": max_lim,
        "sm_clock_mhz": parse_float(vals["clocks.current.sm"]),
        "sm_max_clock_mhz": parse_float(vals["clocks.max.sm"]),
        "graphics_clock_mhz": parse_float(vals["clocks.current.graphics"]),
        "mem_clock_mhz": parse_float(vals["clocks.current.memory"]),
        "mem_max_clock_mhz": parse_float(vals["clocks.max.memory"]),
        "clocks_event_reasons": decode_clocks_event_reasons(vals["clocks_event_reasons.active"]),
        "memory_used_mib": parse_float(vals["memory.used"]),
        "memory_free_mib": parse_float(vals["memory.free"]),
        "memory_total_mib": parse_float(vals["memory.total"]),
    }


def read_meminfo_mib() -> dict[str, float]:
    wanted = ("MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached", "SwapTotal", "SwapFree")
    data: dict[str, float] = {}
    for line in (_read_text("/proc/meminfo") or "").splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        if k in wanted:
            parts = rest.strip().split()
            if parts and (kb := parse_float(parts[0])) is not None:
                data[f"{k}_mib"] = round(kb / 1024.0, 2)
    if "SwapTotal_mib" in data and "SwapFree_mib" in data:
        data["SwapUsed_mib"] = round(max(0.0, data["SwapTotal_mib"] - data["SwapFree_mib"]), 2)
    return data


def read_ac_online() -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(glob.glob("/sys/class/power_supply/*/online")):
        if (val := _read_text(path)) is not None:
            result[Path(path).parent.name] = val
    return result


def capture_env_snapshot(note: str = "", user_reported_fan_mode: str = "UNAVAILABLE") -> dict[str, Any]:
    temps, cpu_max_c, fan_rpm = read_hwmon()
    cpu_details = extract_cpu_sensor_details(temps)
    tz_info = read_thermal_zones()
    choices_raw = _read_text("/sys/firmware/acpi/platform_profile_choices")
    freqs = _read_cpu_freqs_mhz()
    loadavg = _read_text("/proc/loadavg")
    return {
        "schema_version": "zwaan.env_telemetry.v2",
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "note": note,
        "user_reported_fan_mode": user_reported_fan_mode,
        "fan_rpm_sysfs": fan_rpm,
        "nvidia_powerd": _read_nvidia_powerd_status(),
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
            "scaling_min_freq_khz": parse_int(_read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq")),
            "scaling_max_freq_khz": parse_int(_read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")),
            "cur_mhz": freqs,
            "cur_mhz_max": max(freqs.values()) if freqs else None,
            "cur_mhz_mean": round(sum(freqs.values()) / len(freqs), 1) if freqs else None,
            "thermal_throttle": _read_cpu_thermal_throttle(),
            "rapl_package_0": _read_rapl_package_0(),
        },
        "gpu": read_gpu_telemetry(),
        "hwmon_temps_c": temps,
        "cpu_max_temp_c": cpu_max_c,
        "cpu_hot_sensor": cpu_details["cpu_hot_sensor"],
        "cpu_package_temp_c": cpu_details["cpu_package_temp_c"],
        "cpu_per_sensor_temps_c": cpu_details["cpu_per_sensor_temps_c"],
        "thermal_zones_c": tz_info["zones"],
        "x86_pkg_temp_c": tz_info["x86_pkg_temp_c"],
        "tcpu_temp_c": tz_info["tcpu_temp_c"],
        "memory_mib": read_meminfo_mib(),
    }


def check_thermal_gate(gpu_max_c: float = DEFAULT_PRE_GPU_MAX_C, cpu_max_c: float = DEFAULT_PRE_CPU_MAX_C) -> dict[str, Any]:
    _, cpu_c, fan = read_hwmon()
    gpu = read_gpu_telemetry()
    gpu_c = gpu.get("temperature_c") if gpu.get("available") else None
    reasons = []
    if gpu_c is not None and gpu_c >= gpu_max_c:
        reasons.append(f"gpu_temp={gpu_c:.1f}C >= {gpu_max_c:.1f}C")
    if cpu_c is not None and cpu_c >= cpu_max_c:
        reasons.append(f"cpu_temp={cpu_c:.1f}C >= {cpu_max_c:.1f}C")
    return {"ok": not reasons, "gpu_temp_c": gpu_c, "cpu_temp_c": cpu_c, "fan_rpm_sysfs": fan, "reasons": reasons}


def wait_for_cooldown(
    gpu_target_c: float = DEFAULT_PRE_GPU_MAX_C,
    cpu_target_c: float = DEFAULT_PRE_CPU_MAX_C,
    timeout_s: float = 180.0,
    poll_s: float = 2.0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    while True:
        gate = check_thermal_gate(gpu_max_c=gpu_target_c, cpu_max_c=cpu_target_c)
        elapsed = round(time.monotonic() - t0, 2)
        if gate["ok"]:
            return {**gate, "waited_s": elapsed, "timed_out": False}
        if elapsed >= timeout_s:
            return {**gate, "waited_s": elapsed, "timed_out": True}
        time.sleep(poll_s)


class LoadSampler:
    """Background polling telemetry sampler with intact thermal/swap abort callback."""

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
        self.abort_sensor: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._swap0: float | None = None
        self._throttle_start: dict[str, Any] | None = None
        self._throttle_end: dict[str, Any] | None = None
        self._rapl_start_uj: int | None = None
        self._rapl_end_uj: int | None = None
        self._tz_paths: dict[str, str] = {}
        self._next_sample_t: float | None = None
        self._t0: float | None = None
        self._t1: float | None = None

    def _read_tz_cached(self, key: str) -> float | None:
        path = self._tz_paths.get(key)
        if not path:
            return None
        raw_mc = parse_float(_read_text(path))
        return round(raw_mc / 1000.0, 2) if raw_mc is not None else None

    def _sample_once(self) -> dict[str, Any]:
        temps, cpu_c, _ = read_hwmon()
        cpu_details = extract_cpu_sensor_details(temps)
        x86_pkg_c = self._read_tz_cached("x86_pkg_temp")
        tcpu_c = self._read_tz_cached("TCPU")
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
            "cpu_hot_sensor": cpu_details["cpu_hot_sensor"],
            "cpu_package_temp_c": cpu_details["cpu_package_temp_c"],
            "cpu_per_sensor_temps_c": cpu_details["cpu_per_sensor_temps_c"],
            "x86_pkg_temp_c": x86_pkg_c,
            "tcpu_temp_c": tcpu_c,
            "cpu_cur_mhz": freqs,
            "cpu_mhz_max": max(freqs.values()) if freqs else None,
            "cpu_mhz_mean": round(sum(freqs.values()) / len(freqs), 1) if freqs else None,
            "gpu_temp_c": gpu.get("temperature_c") if gpu.get("available") else None,
            "gpu_power_w": gpu.get("power_draw_w") if gpu.get("available") else None,
            "gpu_power_raw_w": gpu.get("power_draw_raw_w") if gpu.get("available") else None,
            "gpu_enforced_limit_w": gpu.get("enforced_power_limit_w") if gpu.get("available") else None,
            "nvml_power_glitch": bool(gpu.get("nvml_power_glitch")) if gpu.get("available") else False,
            "gpu_sm_mhz": gpu.get("sm_clock_mhz") if gpu.get("available") else None,
            "gpu_gfx_mhz": gpu.get("graphics_clock_mhz") if gpu.get("available") else None,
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
        next_t = self._next_sample_t if self._next_sample_t is not None else (time.monotonic() + self.interval_s)
        while not self._stop.is_set():
            wait_s = next_t - time.monotonic()
            if wait_s > 0.0:
                if self._stop.wait(wait_s):
                    return
            elif self._stop.is_set():
                return
            s = self._sample_once()
            self.samples.append(s)
            reason = None
            abort_sensor = None
            if s["gpu_temp_c"] is not None and s["gpu_temp_c"] >= self.abort_gpu_c:
                reason = f"thermal_abort:gpu={s['gpu_temp_c']:.1f}C>={self.abort_gpu_c:.1f}C"
                abort_sensor = "gpu:temperature.gpu"
            elif s["cpu_temp_c"] is not None and s["cpu_temp_c"] >= self.abort_cpu_c:
                reason = f"thermal_abort:cpu={s['cpu_temp_c']:.1f}C>={self.abort_cpu_c:.1f}C"
                abort_sensor = s.get("cpu_hot_sensor")
            elif (
                self.abort_swap_delta_mib is not None
                and self._swap0 is not None
                and s["swap_used_mib"] is not None
                and (s["swap_used_mib"] - self._swap0) >= self.abort_swap_delta_mib
            ):
                reason = f"swap_abort:delta={s['swap_used_mib'] - self._swap0:.1f}MiB>={self.abort_swap_delta_mib:.1f}MiB"
                abort_sensor = "memory:SwapUsed_mib"
            if reason and self.abort_reason is None:
                self.abort_reason = reason
                self.abort_sensor = abort_sensor
                if self.on_abort is not None:
                    self.on_abort(reason)
                return
            next_t += self.interval_s
            now = time.monotonic()
            if next_t < now:
                # Re-anchor after sample overrun to prevent catch-up burst storms.
                next_t = now

    def __enter__(self) -> "LoadSampler":
        self._tz_paths = read_thermal_zones()["paths"]
        self._t0 = time.monotonic()
        self._throttle_start = _read_cpu_thermal_throttle()
        self._rapl_start_uj = _read_rapl_energy_uj()
        self.samples.append(self._sample_once())
        self._next_sample_t = self._t0 + self.interval_s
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
        self._rapl_end_uj = _read_rapl_energy_uj()
        self._t1 = time.monotonic()

    def _rapl_power_summary(self) -> dict[str, Any]:
        if self._rapl_start_uj is None or self._rapl_end_uj is None or self._t0 is None or self._t1 is None:
            return {"status": "UNAVAILABLE", "reason": "intel-rapl:0/energy_uj unreadable without root"}
        dt_s = max(1e-6, self._t1 - self._t0)
        max_e = parse_int(_read_text("/sys/class/powercap/intel-rapl:0/max_energy_range_uj")) or 0
        delta_uj = self._rapl_end_uj - self._rapl_start_uj
        if delta_uj < 0 and max_e > 0:
            delta_uj += max_e
        return {"status": "MEASURED", "energy_uj_delta": delta_uj, "avg_power_w": round(delta_uj / (dt_s * 1e6), 2), "duration_s": round(dt_s, 3)}

    def summary(self) -> dict[str, Any]:
        out = evaluate_taint(
            self.samples,
            taint_gpu_c=DEFAULT_TAINT_GPU_C,
            throttle_deltas=compute_throttle_deltas(self._throttle_start, self._throttle_end),
            rapl_power=self._rapl_power_summary(),
        )
        out["abort_reason"] = self.abort_reason
        out["abort_sensor"] = self.abort_sensor
        out["sampling_interval_s"] = self.interval_s
        out["sampling_caveat"] = "Discrete polling outside decode hot path; sub-interval peaks/slowdowns may go unobserved."
        return out


def _self_test() -> int:
    assert decode_clocks_event_reasons("0x64")["hw_thermal_slowdown"] is True
    val, gl, th = filter_nvml_power_glitch(752.67, 90.0)
    assert val is None and gl is True and th == 180.0
    base = {
        "platform_profile": "performance",
        "nvidia_powerd": {"active": "active", "enabled": "enabled"},
        "ac_online": {"ACAD": "1"},
        "cpu": {"scaling_governor": "powersave", "energy_performance_preference": "performance", "intel_pstate_no_turbo": "0", "scaling_max_freq_khz": 4400000, "rapl_package_0": {"pl1_long_term_uw": 60000000, "pl2_short_term_uw": 64000000}},
        "gpu": {"driver_version": "620.85.02", "default_power_limit_w": 60.0, "enforced_power_limit_w": 90.0, "max_power_limit_w": 90.0},
    }
    cur_db = json.loads(json.dumps(base))
    cur_db["gpu"]["enforced_power_limit_w"] = 80.0
    assert detect_environment_drift(base, cur_db)["status"] == "OK"
    cur_bad_npd = json.loads(json.dumps(base))
    cur_bad_npd["nvidia_powerd"]["active"] = "inactive"
    assert detect_environment_drift(base, cur_bad_npd)["status"] == "ENVIRONMENT_DRIFT"
    cur_oob = json.loads(json.dumps(base))
    cur_oob["gpu"]["enforced_power_limit_w"] = 95.0
    assert detect_environment_drift(base, cur_oob)["status"] == "ENVIRONMENT_DRIFT"

    s60 = evaluate_sustained_gpu_above_60w([
        {"t_mono": 1.0, "gpu_power_w": 65.0},
        {"t_mono": 1.25, "gpu_power_w": 72.5},
        {"t_mono": 1.5, "gpu_power_w": 55.0},
    ])
    assert s60["observed"] is True and s60["peak_actual_power_w"] == 72.5
    s_low = evaluate_sustained_gpu_above_60w([{"t_mono": 1.0, "gpu_power_w": 59.9}])
    assert s_low["observed"] is False and s_low["status"] == "NOT_OBSERVED"

    snap = capture_env_snapshot(note="self_test")
    assert snap["schema_version"] == "zwaan.env_telemetry.v2" and "nvidia_powerd" in snap
    assert "cpu_hot_sensor" in snap and "cpu_per_sensor_temps_c" in snap
    assert "thermal_zones_c" in snap and "deduplication" in snap["cpu"]["thermal_throttle"]
    assert DEFAULT_ABORT_CPU_C == 95.0 and DEFAULT_ABORT_GPU_C == 90.0
    print("env_telemetry self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--note", default="")
    parser.add_argument("--fan-mode", default="UNAVAILABLE")
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "CUR_JSON"))
    parser.add_argument("--wait-cooldown", action="store_true")
    parser.add_argument("--gpu-max-c", type=float, default=DEFAULT_PRE_GPU_MAX_C)
    parser.add_argument("--cpu-max-c", type=float, default=DEFAULT_PRE_CPU_MAX_C)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()
    if args.compare:
        payload = detect_environment_drift(
            json.loads(Path(args.compare[0]).read_text(encoding="utf-8")),
            json.loads(Path(args.compare[1]).read_text(encoding="utf-8")),
        )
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
