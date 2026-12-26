"""Pure-stdlib metric aggregation, Dynamic Boost evaluation, and drift helpers for env_telemetry."""

from __future__ import annotations

from typing import Any

DEFAULT_TAINT_GPU_C = 92.0
NVML_REASON_GPU_IDLE = 0x00000001
NVML_REASON_APP_CLOCKS_SETTING = 0x00000002
NVML_REASON_SW_POWER_CAP = 0x00000004
NVML_REASON_HW_SLOWDOWN = 0x00000008
NVML_REASON_SYNC_BOOST = 0x00000010
NVML_REASON_SW_THERMAL_SLOWDOWN = 0x00000020
NVML_REASON_HW_THERMAL_SLOWDOWN = 0x00000040
NVML_REASON_HW_POWER_BRAKE = 0x00000080
NVML_REASON_DISPLAY_CLOCK = 0x00000100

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


def parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() in {"N/A", "[N/A]", "UNAVAILABLE", "UNKNOWN"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_int(raw: str | None) -> int | None:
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
    mask = raw if isinstance(raw, int) else parse_int(raw)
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
    return {
        "raw": f"0x{mask:016x}",
        "mask": mask,
        "names": [name for bit, name in NVML_REASON_NAMES if mask & bit],
        "sw_thermal_slowdown": bool(mask & NVML_REASON_SW_THERMAL_SLOWDOWN),
        "hw_thermal_slowdown": bool(mask & NVML_REASON_HW_THERMAL_SLOWDOWN),
        "sw_power_cap": bool(mask & NVML_REASON_SW_POWER_CAP),
        "hw_power_brake": bool(mask & NVML_REASON_HW_POWER_BRAKE),
    }


def filter_nvml_power_glitch(
    power_w: float | None, max_power_limit_w: float | None
) -> tuple[float | None, bool, float]:
    """Flag implausible NVML power spikes (> 2.0 * power.max_limit, fallback 180.0 W)."""
    threshold = round(2.0 * max_power_limit_w, 2) if (max_power_limit_w and max_power_limit_w > 0) else 180.0
    if power_w is None:
        return None, False, threshold
    if power_w > threshold:
        return None, True, threshold
    return power_w, False, threshold


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo), 2)


def stats_summary(vals: list[float], *, decimals: int = 2) -> dict[str, float | None]:
    if not vals:
        return {"min": None, "p50": None, "mean": None, "p95": None, "max": None}
    return {
        "min": round(min(vals), decimals),
        "p50": round(pct(vals, 50.0) or 0.0, decimals),
        "mean": round(sum(vals) / len(vals), decimals),
        "p95": round(pct(vals, 95.0) or 0.0, decimals),
        "max": round(max(vals), decimals),
    }


def _dedup_legacy_core_map(entries: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], str]:
    """Deduplicate legacy per_core dicts by (physical_package_id, core_id) when metadata exists."""
    has_topo = any(
        isinstance(v, dict) and v.get("core_id") is not None for v in entries.values()
    )
    if not has_topo:
        return entries, "legacy_untagged"
    grouped: dict[tuple[int, int], list[tuple[str, dict[str, Any]]]] = {}
    for cpu_name, rec in sorted(entries.items()):
        if not isinstance(rec, dict):
            continue
        pkg = int(rec.get("physical_package_id") or 0)
        core = rec.get("core_id")
        if core is None:
            return entries, "legacy_untagged"
        grouped.setdefault((pkg, int(core)), []).append((cpu_name, rec))
    dedup: dict[str, dict[str, Any]] = {}
    for (pkg, core), members in sorted(grouped.items()):
        members.sort(key=lambda item: item[0])
        dedup[f"pkg{pkg}:core{core}"] = members[0][1]
    return dedup, "legacy_physical_topology"


def compute_throttle_deltas(start: dict[str, Any] | None, end: dict[str, Any] | None) -> dict[str, Any]:
    """Compute topology-deduplicated physical-core and package thermal throttle deltas."""
    if not start or not end or not start.get("available") or not end.get("available"):
        return {"available": False}
    if isinstance(start.get("per_physical_core"), dict) and isinstance(end.get("per_physical_core"), dict):
        sp = start["per_physical_core"]
        ep = end["per_physical_core"]
        dedup_mode = str(end.get("deduplication") or start.get("deduplication") or "physical_topology")
    else:
        sp_raw, mode_s = _dedup_legacy_core_map(start.get("per_core") or {})
        ep_raw, mode_e = _dedup_legacy_core_map(end.get("per_core") or {})
        sp, ep = sp_raw, ep_raw
        dedup_mode = mode_e if mode_s == mode_e else "legacy_untagged"

    core_deltas: dict[str, dict[str, int | None]] = {}
    core_cnt_d = 0
    core_ms_d = 0
    any_core = False
    for core_key, ev in sorted(ep.items()):
        sv = sp.get(core_key) or {}
        dc = (
            max(0, ev["core_throttle_count"] - sv["core_throttle_count"])
            if ev.get("core_throttle_count") is not None and sv.get("core_throttle_count") is not None
            else None
        )
        dm = (
            max(0, ev["core_throttle_total_time_ms"] - sv["core_throttle_total_time_ms"])
            if ev.get("core_throttle_total_time_ms") is not None and sv.get("core_throttle_total_time_ms") is not None
            else None
        )
        core_deltas[core_key] = {"core_throttle_count_delta": dc, "core_throttle_total_time_ms_delta": dm}
        if dc is not None:
            core_cnt_d += dc
            any_core = True
        if dm is not None:
            core_ms_d += dm
            any_core = True

    pkg_deltas: dict[str, dict[str, int | None]] = {}
    if isinstance(start.get("per_package"), dict) and isinstance(end.get("per_package"), dict):
        spkg, epkg = start["per_package"], end["per_package"]
        pkg_cnt_d = 0
        pkg_ms_d = 0
        any_pkg_cnt = any_pkg_ms = False
        for pkey, ev in sorted(epkg.items()):
            sv = spkg.get(pkey) or {}
            pc = (
                max(0, ev["package_throttle_count"] - sv["package_throttle_count"])
                if ev.get("package_throttle_count") is not None and sv.get("package_throttle_count") is not None
                else None
            )
            pm = (
                max(0, ev["package_throttle_total_time_ms"] - sv["package_throttle_total_time_ms"])
                if ev.get("package_throttle_total_time_ms") is not None and sv.get("package_throttle_total_time_ms") is not None
                else None
            )
            pkg_deltas[pkey] = {
                "package_throttle_count_delta": pc,
                "package_throttle_total_time_ms_delta": pm,
            }
            if pc is not None:
                pkg_cnt_d += pc
                any_pkg_cnt = True
            if pm is not None:
                pkg_ms_d += pm
                any_pkg_ms = True
        pkg_cnt_out: int | None = pkg_cnt_d if any_pkg_cnt else None
        pkg_ms_out: int | None = pkg_ms_d if any_pkg_ms else None
    else:
        sc, ec = start.get("package_throttle_count"), end.get("package_throttle_count")
        sm, em = start.get("package_throttle_total_time_ms"), end.get("package_throttle_total_time_ms")
        pkg_cnt_out = max(0, ec - sc) if (ec is not None and sc is not None) else None
        pkg_ms_out = max(0, em - sm) if (em is not None and sm is not None) else None

    return {
        "available": True,
        "deduplication": dedup_mode,
        "core_throttle_count_delta_sum": core_cnt_d if any_core else None,
        "core_throttle_total_time_ms_delta_sum": core_ms_d if any_core else None,
        "package_throttle_count_delta": pkg_cnt_out,
        "package_throttle_total_time_ms_delta": pkg_ms_out,
        "per_physical_core": core_deltas,
        "per_package": pkg_deltas,
        "per_core": core_deltas,
    }


def evaluate_sustained_gpu_above_60w(
    samples: list[dict[str, Any]], threshold_w: float = 60.5
) -> dict[str, Any]:
    """Detect sustained filtered GPU power draw above threshold (>=2 consecutive samples or >=1.0s)."""
    max_consec = 0
    cur_consec = 0
    total_above = 0
    dur_above_s = 0.0
    run_start_t: float | None = None
    filtered_pwrs: list[float] = []

    for s in samples:
        p = s.get("gpu_power_w")
        t = s.get("t_mono")
        if p is not None:
            filtered_pwrs.append(float(p))
        if p is not None and float(p) > threshold_w:
            total_above += 1
            cur_consec += 1
            max_consec = max(max_consec, cur_consec)
            if run_start_t is None and t is not None:
                run_start_t = float(t)
        else:
            if run_start_t is not None and t is not None:
                dur_above_s += max(0.0, float(t) - run_start_t)
            cur_consec = 0
            run_start_t = None
    if run_start_t is not None and samples and samples[-1].get("t_mono") is not None:
        dur_above_s += max(0.0, float(samples[-1]["t_mono"]) - run_start_t)

    observed = (max_consec >= 2) or (dur_above_s >= 1.0)
    return {
        "observed": observed,
        "status": "OBSERVED" if observed else "NOT_OBSERVED",
        "threshold_w": threshold_w,
        "max_consecutive_samples": max_consec,
        "total_samples_above": total_above,
        "seconds_above_60w": round(dur_above_s, 3),
        "peak_actual_power_w": round(max(filtered_pwrs), 2) if filtered_pwrs else None,
    }


def evaluate_taint(
    samples: list[dict[str, Any]],
    taint_gpu_c: float = DEFAULT_TAINT_GPU_C,
    throttle_deltas: dict[str, Any] | None = None,
    rapl_power: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate thermal/slowdown taint, Dynamic Boost power, sustained clocks, and NVML glitches."""
    gpu_temps = [s["gpu_temp_c"] for s in samples if s.get("gpu_temp_c") is not None]
    cpu_temps = [s["cpu_temp_c"] for s in samples if s.get("cpu_temp_c") is not None]
    cpu_pkg_temps = [float(s["cpu_package_temp_c"]) for s in samples if s.get("cpu_package_temp_c") is not None]
    x86_pkg_temps = [float(s["x86_pkg_temp_c"]) for s in samples if s.get("x86_pkg_temp_c") is not None]
    cpu_per_sensor_peak: dict[str, float] = {}
    cpu_peak: float | None = None
    cpu_peak_sensor: str | None = None
    for s in samples:
        ct = s.get("cpu_temp_c")
        if ct is not None and (cpu_peak is None or ct > cpu_peak):
            cpu_peak = ct
            cpu_peak_sensor = s.get("cpu_hot_sensor")
        per_s = s.get("cpu_per_sensor_temps_c")
        if isinstance(per_s, dict):
            for skey, sval in per_s.items():
                if sval is None:
                    continue
                fv = float(sval)
                if skey not in cpu_per_sensor_peak or fv > cpu_per_sensor_peak[skey]:
                    cpu_per_sensor_peak[skey] = fv
    t_monos = [float(s["t_mono"]) for s in samples if s.get("t_mono") is not None]
    sampling_dts = [round(t_monos[i] - t_monos[i - 1], 4) for i in range(1, len(t_monos)) if t_monos[i] >= t_monos[i - 1]]
    gpu_pwrs = [float(s["gpu_power_w"]) for s in samples if s.get("gpu_power_w") is not None]
    enforced_lims = [float(s["gpu_enforced_limit_w"]) for s in samples if s.get("gpu_enforced_limit_w") is not None]
    glitch_raw = [s["gpu_power_raw_w"] for s in samples if s.get("nvml_power_glitch")]
    sm_clks = [float(s["gpu_sm_mhz"]) for s in samples if s.get("gpu_sm_mhz") is not None]
    gfx_clks = [float(s["gpu_gfx_mhz"]) for s in samples if s.get("gpu_gfx_mhz") is not None]
    mem_clks = [float(s["gpu_mem_mhz"]) for s in samples if s.get("gpu_mem_mhz") is not None]
    cpu_mhzs = [float(s["cpu_mhz_max"]) for s in samples if s.get("cpu_mhz_max") is not None]
    cpu_mean_mhzs = [float(s["cpu_mhz_mean"]) for s in samples if s.get("cpu_mhz_mean") is not None]
    all_core_mhzs: list[float] = []
    for s in samples:
        cm = s.get("cpu_cur_mhz")
        if isinstance(cm, dict):
            all_core_mhzs.extend(float(v) for v in cm.values() if v is not None)
    mem_avails = [float(s["mem_avail_mib"]) for s in samples if s.get("mem_avail_mib") is not None]
    swaps = [float(s["swap_used_mib"]) for s in samples if s.get("swap_used_mib") is not None]
    vrams = [float(s["gpu_mem_used_mib"]) for s in samples if s.get("gpu_mem_used_mib") is not None]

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
        "cpu_temp_peak_sensor": cpu_peak_sensor,
        "cpu_package_temp_peak_c": max(cpu_pkg_temps) if cpu_pkg_temps else None,
        "cpu_per_sensor_peak_c": dict(sorted(cpu_per_sensor_peak.items())),
        "x86_pkg_temp_peak_c": max(x86_pkg_temps) if x86_pkg_temps else None,
        "sampling_dt_s_stats": stats_summary(sampling_dts, decimals=4),
        "gpu_power_peak_w": round(max(gpu_pwrs), 2) if gpu_pwrs else None,
        "gpu_power_mean_w": round(sum(gpu_pwrs) / len(gpu_pwrs), 2) if gpu_pwrs else None,
        "gpu_power_draw_w_stats": stats_summary(gpu_pwrs, decimals=2),
        "gpu_enforced_power_limit_w_stats": stats_summary(enforced_lims, decimals=2),
        "sustained_gpu_above_60w": evaluate_sustained_gpu_above_60w(samples),
        "nvml_power_glitch_samples": len(glitch_raw),
        "nvml_power_glitch_raw_values_w": glitch_raw,
        "gpu_sm_clock_peak_mhz": round(max(sm_clks), 1) if sm_clks else None,
        "gpu_sm_clock_mean_mhz": round(sum(sm_clks) / len(sm_clks), 1) if sm_clks else None,
        "gpu_graphics_clock_mhz_stats": stats_summary(gfx_clks, decimals=1),
        "gpu_mem_clock_peak_mhz": round(max(mem_clks), 1) if mem_clks else None,
        "gpu_mem_clock_mhz_stats": stats_summary(mem_clks, decimals=1),
        "cpu_max_core_clock_peak_mhz": round(max(cpu_mhzs), 1) if cpu_mhzs else None,
        "cpu_mean_clock_mean_mhz": round(sum(cpu_mean_mhzs) / len(cpu_mean_mhzs), 1) if cpu_mean_mhzs else None,
        "cpu_clock_mhz_stats_all_cores": stats_summary(all_core_mhzs, decimals=1),
        "cpu_clock_mhz_stats_core_max": stats_summary(cpu_mhzs, decimals=1),
        "cpu_thermal_throttle_deltas": throttle_deltas or {"available": False},
        "cpu_rapl_energy_power": rapl_power or {"status": "UNAVAILABLE"},
        "gpu_mem_used_peak_mib": round(max(vrams), 2) if vrams else None,
        "mem_avail_min_mib": round(min(mem_avails), 2) if mem_avails else None,
        "swap_used_start_mib": round(swaps[0], 2) if swaps else None,
        "swap_used_peak_mib": round(max(swaps), 2) if swaps else None,
        "swap_delta_peak_mib": round(max(swaps) - swaps[0], 2) if swaps else None,
        "gpu_sw_power_cap_seen": sw_power_cap,
        "gpu_hw_power_brake_seen": hw_power_brake,
        "gpu_sw_thermal_slowdown_seen": sw_thermal,
        "gpu_hw_thermal_slowdown_seen": hw_thermal,
    }


def detect_environment_drift(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compare critical power/clock-policy fields; permit Dynamic Boost [default,max] when active."""
    def _dig(d: dict[str, Any], *keys: str) -> Any:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur

    def _rapl_val(snap: dict[str, Any], key: str) -> Any:
        v = _dig(snap, "cpu", "rapl_package_0", key)
        return str(int(v)) if isinstance(v, (int, float)) else (str(v) if v is not None else None)

    def _gpu_field(snap: dict[str, Any], key: str, csv_idx: int) -> Any:
        v = _dig(snap, "gpu", key)
        if v is not None:
            return str(v)
        csv_raw = snap.get("gpu_nvidia_smi_csv")
        if isinstance(csv_raw, str):
            parts = [p.strip() for p in csv_raw.split(",")]
            if len(parts) > csv_idx:
                return parts[csv_idx].removesuffix(" W").strip()
        return None

    checks: list[tuple[str, Any, Any]] = [
        ("platform_profile", baseline.get("platform_profile"), current.get("platform_profile")),
        ("ac_online", baseline.get("ac_online"), current.get("ac_online")),
        ("cpu.scaling_governor", _dig(baseline, "cpu", "scaling_governor"), _dig(current, "cpu", "scaling_governor")),
        ("cpu.energy_performance_preference", _dig(baseline, "cpu", "energy_performance_preference"), _dig(current, "cpu", "energy_performance_preference")),
        ("cpu.intel_pstate_no_turbo", _dig(baseline, "cpu", "intel_pstate_no_turbo"), _dig(current, "cpu", "intel_pstate_no_turbo")),
        ("cpu.scaling_max_freq_khz", _dig(baseline, "cpu", "scaling_max_freq_khz"), _dig(current, "cpu", "scaling_max_freq_khz")),
        ("cpu.rapl.pl1_uw", _rapl_val(baseline, "pl1_long_term_uw"), _rapl_val(current, "pl1_long_term_uw")),
        ("cpu.rapl.pl2_uw", _rapl_val(baseline, "pl2_short_term_uw"), _rapl_val(current, "pl2_short_term_uw")),
        ("gpu.driver_version", _gpu_field(baseline, "driver_version", 1), _gpu_field(current, "driver_version", 1)),
        ("gpu.max_power_limit_w", _gpu_field(baseline, "max_power_limit_w", 8), _gpu_field(current, "max_power_limit_w", 8)),
    ]

    b_npd = _dig(baseline, "nvidia_powerd", "active")
    c_npd = _dig(current, "nvidia_powerd", "active")
    if b_npd is not None or c_npd is not None:
        checks.append(("nvidia_powerd.active", b_npd, c_npd))

    b_def = _dig(baseline, "gpu", "default_power_limit_w")
    c_def = _dig(current, "gpu", "default_power_limit_w")
    if b_def is not None and c_def is not None:
        checks.append(("gpu.default_power_limit_w", str(b_def), str(c_def)))

    drifts = []
    for name, bval, cval in checks:
        bf = parse_float(str(bval)) if bval is not None else None
        cf = parse_float(str(cval)) if cval is not None else None
        same = (bf == cf) if (bf is not None and cf is not None) else (bval == cval)
        if not same:
            drifts.append({"field": name, "baseline": bval, "current": cval})

    # Dynamic Boost tolerance: allow enforced_power_limit_w within [default, max] when nvidia-powerd active.
    b_enf = parse_float(_gpu_field(baseline, "enforced_power_limit_w", 7))
    c_enf = parse_float(_gpu_field(current, "enforced_power_limit_w", 7))
    def_lim = parse_float(str(c_def)) if c_def is not None else 60.0
    max_lim = parse_float(_gpu_field(current, "max_power_limit_w", 8)) or 90.0
    db_active = (b_npd == "active" and c_npd == "active")
    if db_active:
        if c_enf is None or not (def_lim - 0.5 <= c_enf <= max_lim + 0.5):
            drifts.append({"field": "gpu.enforced_power_limit_w", "baseline": f"[{def_lim},{max_lim}] (dynamic_boost)", "current": c_enf})
    elif b_enf != c_enf:
        drifts.append({"field": "gpu.enforced_power_limit_w", "baseline": b_enf, "current": c_enf})

    return {
        "status": "ENVIRONMENT_DRIFT" if drifts else "OK",
        "drift_detected": bool(drifts),
        "dynamic_boost_active": db_active,
        "drifts": drifts,
    }
