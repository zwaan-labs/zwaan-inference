"""Regression tests for bench thermal watchdog, topology throttle dedup, and cadence."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "tools" / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import ab_gatekeeper  # noqa: E402
import env_telemetry  # noqa: E402
import env_telemetry_metrics  # noqa: E402


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _cool_gpu() -> dict[str, Any]:
    return {
        "available": True,
        "temperature_c": 45.0,
        "power_draw_w": 12.0,
        "power_draw_raw_w": 12.0,
        "enforced_power_limit_w": 90.0,
        "nvml_power_glitch": False,
        "sm_clock_mhz": 1100.0,
        "graphics_clock_mhz": 1100.0,
        "mem_clock_mhz": 6001.0,
        "memory_used_mib": 10.0,
        "clocks_event_reasons": {
            "raw": "0x0000000000000001",
            "sw_power_cap": False,
            "hw_power_brake": False,
            "sw_thermal_slowdown": False,
            "hw_thermal_slowdown": False,
        },
    }


def _mock_mem() -> dict[str, float]:
    return {"MemAvailable_mib": 24000.0, "SwapUsed_mib": 1500.0}


def _make_fake_cpu(
    root: Path,
    cpu_id: int,
    *,
    pkg_id: int | None,
    core_id: int | None,
    siblings: str | None,
    c_cnt: int,
    c_ms: int,
    p_cnt: int,
    p_ms: int,
) -> None:
    cdir = root / f"cpu{cpu_id}"
    if pkg_id is not None:
        _write(cdir / "topology" / "physical_package_id", f"{pkg_id}\n")
    if core_id is not None:
        _write(cdir / "topology" / "core_id", f"{core_id}\n")
    if siblings is not None:
        _write(cdir / "topology" / "thread_siblings_list", f"{siblings}\n")
    _write(cdir / "thermal_throttle" / "core_throttle_count", f"{c_cnt}\n")
    _write(cdir / "thermal_throttle" / "core_throttle_total_time_ms", f"{c_ms}\n")
    _write(cdir / "thermal_throttle" / "package_throttle_count", f"{p_cnt}\n")
    _write(cdir / "thermal_throttle" / "package_throttle_total_time_ms", f"{p_ms}\n")


def test_thermal_thresholds_preserved() -> None:
    assert env_telemetry.DEFAULT_ABORT_CPU_C == 95.0
    assert env_telemetry.DEFAULT_ABORT_GPU_C == 90.0
    assert env_telemetry.DEFAULT_PRE_GPU_MAX_C == 75.0
    assert env_telemetry.DEFAULT_PRE_CPU_MAX_C == 80.0


def test_ab_gatekeeper_cpu_thermal_abort_terminates_child(monkeypatch: pytest.MonkeyPatch) -> None:
    temps_hot = {"hwmon4:coretemp": {"temp1:Package id 0": 93.0, "temp2:Core 0": 96.0, "temp3:Core 1": 54.0}}
    temps_cool = {"hwmon4:coretemp": {"temp1:Package id 0": 50.0, "temp2:Core 0": 50.0}}
    calls = {"n": 0}

    def fake_hwmon() -> tuple[dict[str, dict[str, float]], float | None, str]:
        calls["n"] += 1
        if calls["n"] == 1:
            return temps_cool, 50.0, "UNAVAILABLE"
        return temps_hot, 96.0, "UNAVAILABLE"

    monkeypatch.setattr(env_telemetry, "read_hwmon", fake_hwmon)
    monkeypatch.setattr(env_telemetry, "read_gpu_telemetry", _cool_gpu)
    monkeypatch.setattr(env_telemetry, "read_meminfo_mib", _mock_mem)
    monkeypatch.setattr(env_telemetry, "read_thermal_zones", lambda: {"zones": {}, "x86_pkg_temp_c": None, "tcpu_temp_c": None, "paths": {}})
    monkeypatch.setattr(env_telemetry, "_read_cpu_freqs_mhz", lambda: {"cpu0": 3900.0})
    monkeypatch.setattr(env_telemetry, "_read_cpu_thermal_throttle", lambda: {"available": False})
    monkeypatch.setattr(env_telemetry, "_read_rapl_energy_uj", lambda: None)

    t0 = time.monotonic()
    rc, tel = ab_gatekeeper._run_guarded_command(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        os.environ.copy(),
        timeout_s=15.0,
        interval_s=0.05,
        sigkill_grace_s=0.3,
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 2.0
    assert rc != 0
    assert tel["abort_reason"] == "thermal_abort:cpu=96.0C>=95.0C"
    assert tel["abort_sensor"] == "hwmon4:coretemp:temp2:Core 0"
    assert tel["cpu_temp_peak_sensor"] == "hwmon4:coretemp:temp2:Core 0"
    base_a = [{"decode_tok_s": 100.0, "prefill_tok_s": 500.0, "rss_mib": 400.0, "vram_delta_mib": 300.0, "gen_tokens": [1], "tainted": False, "swap_delta_peak_mib": 0.0, "drift_detected": False}]
    cand_b = [{"decode_tok_s": 100.0, "prefill_tok_s": 500.0, "rss_mib": 400.0, "vram_delta_mib": 300.0, "gen_tokens": [1], "tainted": tel["tainted"], "abort_reason": tel["abort_reason"], "swap_delta_peak_mib": 0.0, "drift_detected": False}]
    assert ab_gatekeeper.evaluate_ab_gate(base_a, cand_b)["verdict"] == "REJECT"


def test_ab_gatekeeper_escalates_to_sigkill_when_sigterm_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    temps_cool = {"hwmon4:coretemp": {"temp1:Package id 0": 50.0}}
    temps_hot = {"hwmon4:coretemp": {"temp1:Package id 0": 95.0}}
    calls = {"n": 0}

    def fake_hwmon() -> tuple[dict[str, dict[str, float]], float | None, str]:
        calls["n"] += 1
        return (temps_cool, 50.0, "UNAVAILABLE") if calls["n"] == 1 else (temps_hot, 95.0, "UNAVAILABLE")

    monkeypatch.setattr(env_telemetry, "read_hwmon", fake_hwmon)
    monkeypatch.setattr(env_telemetry, "read_gpu_telemetry", _cool_gpu)
    monkeypatch.setattr(env_telemetry, "read_meminfo_mib", _mock_mem)
    monkeypatch.setattr(env_telemetry, "read_thermal_zones", lambda: {"zones": {}, "x86_pkg_temp_c": None, "tcpu_temp_c": None, "paths": {}})
    monkeypatch.setattr(env_telemetry, "_read_cpu_freqs_mhz", lambda: {"cpu0": 3500.0})
    monkeypatch.setattr(env_telemetry, "_read_cpu_thermal_throttle", lambda: {"available": False})
    monkeypatch.setattr(env_telemetry, "_read_rapl_energy_uj", lambda: None)

    t0 = time.monotonic()
    rc, tel = ab_gatekeeper._run_guarded_command(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)"],
        os.environ.copy(),
        timeout_s=15.0,
        interval_s=0.05,
        sigkill_grace_s=0.25,
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 2.0
    assert rc == -9
    assert tel["abort_reason"] == "thermal_abort:cpu=95.0C>=95.0C"


def test_ab_gatekeeper_gpu_thermal_abort_terminates_child(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_gpu() -> dict[str, Any]:
        calls["n"] += 1
        g = _cool_gpu()
        if calls["n"] >= 2:
            g["temperature_c"] = 91.0
        return g

    monkeypatch.setattr(env_telemetry, "read_hwmon", lambda: ({"hwmon4:coretemp": {"temp1:Package id 0": 55.0}}, 55.0, "UNAVAILABLE"))
    monkeypatch.setattr(env_telemetry, "read_gpu_telemetry", fake_gpu)
    monkeypatch.setattr(env_telemetry, "read_meminfo_mib", _mock_mem)
    monkeypatch.setattr(env_telemetry, "read_thermal_zones", lambda: {"zones": {}, "x86_pkg_temp_c": None, "tcpu_temp_c": None, "paths": {}})
    monkeypatch.setattr(env_telemetry, "_read_cpu_freqs_mhz", lambda: {"cpu0": 3500.0})
    monkeypatch.setattr(env_telemetry, "_read_cpu_thermal_throttle", lambda: {"available": False})
    monkeypatch.setattr(env_telemetry, "_read_rapl_energy_uj", lambda: None)

    t0 = time.monotonic()
    rc, tel = ab_gatekeeper._run_guarded_command(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        os.environ.copy(),
        timeout_s=15.0,
        interval_s=0.05,
        sigkill_grace_s=0.3,
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 2.0
    assert rc != 0
    assert tel["abort_reason"] == "thermal_abort:gpu=91.0C>=90.0C"
    assert tel["abort_sensor"] == "gpu:temperature.gpu"


def test_throttle_dedup_single_socket_ht_siblings(tmp_path: Path) -> None:
    sys_start = tmp_path / "start"
    sys_end = tmp_path / "end"
    pairs = [(0, 0, "0,4"), (4, 0, "0,4"), (1, 1, "1,5"), (5, 1, "1,5"), (2, 2, "2,6"), (6, 2, "2,6"), (3, 3, "3,7"), (7, 3, "3,7")]
    end_vals = {0: (542, 2216), 1: (0, 0), 2: (163, 519), 3: (0, 0)}

    for cid, core_id, sib in pairs:
        _make_fake_cpu(sys_start, cid, pkg_id=0, core_id=core_id, siblings=sib, c_cnt=100, c_ms=200, p_cnt=1000, p_ms=5000)
        dc, dm = end_vals[core_id]
        _make_fake_cpu(sys_end, cid, pkg_id=0, core_id=core_id, siblings=sib, c_cnt=100 + dc, c_ms=200 + dm, p_cnt=1000 + 559, p_ms=5000 + 2202)

    s_snap = env_telemetry._read_cpu_thermal_throttle(sys_start)
    e_snap = env_telemetry._read_cpu_thermal_throttle(sys_end)
    assert e_snap["deduplication"] == "physical_topology"
    assert e_snap["physical_package_count"] == 1
    assert e_snap["physical_core_count"] == 4
    assert e_snap["logical_cpu_count"] == 8
    assert e_snap["per_physical_core"]["pkg0:core0"]["logical_cpus"] == ["cpu0", "cpu4"]

    delta = env_telemetry_metrics.compute_throttle_deltas(s_snap, e_snap)
    assert delta["deduplication"] == "physical_topology"
    assert delta["core_throttle_count_delta_sum"] == 705
    assert delta["core_throttle_total_time_ms_delta_sum"] == 2735
    assert delta["package_throttle_count_delta"] == 559
    assert delta["package_throttle_total_time_ms_delta"] == 2202


def test_throttle_dedup_multi_socket_ht_siblings(tmp_path: Path) -> None:
    sys_start = tmp_path / "start"
    sys_end = tmp_path / "end"
    layout = [
        (0, 0, 0, "0,4", 10, 50, 20, 100),
        (4, 0, 0, "0,4", 10, 50, 20, 100),
        (1, 0, 1, "1,5", 5, 25, 20, 100),
        (5, 0, 1, "1,5", 5, 25, 20, 100),
        (2, 1, 0, "2,6", 30, 150, 40, 200),
        (6, 1, 0, "2,6", 30, 150, 40, 200),
        (3, 1, 1, "3,7", 7, 35, 40, 200),
        (7, 1, 1, "3,7", 7, 35, 40, 200),
    ]
    for cid, pkg, core, sib, dc, dm, pc, pm in layout:
        _make_fake_cpu(sys_start, cid, pkg_id=pkg, core_id=core, siblings=sib, c_cnt=100, c_ms=1000, p_cnt=500, p_ms=5000)
        _make_fake_cpu(sys_end, cid, pkg_id=pkg, core_id=core, siblings=sib, c_cnt=100 + dc, c_ms=1000 + dm, p_cnt=500 + pc, p_ms=5000 + pm)

    s_snap = env_telemetry._read_cpu_thermal_throttle(sys_start)
    e_snap = env_telemetry._read_cpu_thermal_throttle(sys_end)
    assert e_snap["physical_package_count"] == 2
    assert e_snap["physical_core_count"] == 4
    assert sorted(e_snap["per_physical_core"]) == ["pkg0:core0", "pkg0:core1", "pkg1:core0", "pkg1:core1"]

    delta = env_telemetry_metrics.compute_throttle_deltas(s_snap, e_snap)
    assert delta["core_throttle_count_delta_sum"] == 52
    assert delta["core_throttle_total_time_ms_delta_sum"] == 260
    assert delta["package_throttle_count_delta"] == 60
    assert delta["package_throttle_total_time_ms_delta"] == 300


def test_throttle_fallbacks_and_legacy_snapshot(tmp_path: Path) -> None:
    sib_root = tmp_path / "sib"
    _make_fake_cpu(sib_root, 0, pkg_id=0, core_id=None, siblings="0,2", c_cnt=10, c_ms=40, p_cnt=10, p_ms=40)
    _make_fake_cpu(sib_root, 2, pkg_id=0, core_id=None, siblings="0,2", c_cnt=10, c_ms=40, p_cnt=10, p_ms=40)
    sib_snap = env_telemetry._read_cpu_thermal_throttle(sib_root)
    assert sib_snap["deduplication"] == "thread_siblings"
    assert sib_snap["physical_core_count"] == 1
    assert sib_snap["core_throttle_count_sum"] == 10

    log_root = tmp_path / "log"
    _make_fake_cpu(log_root, 0, pkg_id=None, core_id=None, siblings=None, c_cnt=3, c_ms=9, p_cnt=3, p_ms=9)
    _make_fake_cpu(log_root, 1, pkg_id=None, core_id=None, siblings=None, c_cnt=4, c_ms=12, p_cnt=3, p_ms=9)
    log_snap = env_telemetry._read_cpu_thermal_throttle(log_root)
    assert log_snap["deduplication"] == "logical_fallback"
    assert log_snap["core_throttle_count_sum"] == 7

    leg_s = {
        "available": True,
        "package_throttle_count": 100,
        "package_throttle_total_time_ms": 500,
        "per_core": {
            "cpu0": {"core_throttle_count": 10, "core_throttle_total_time_ms": 20},
            "cpu1": {"core_throttle_count": 5, "core_throttle_total_time_ms": 10},
        },
    }
    leg_e = {
        "available": True,
        "package_throttle_count": 112,
        "package_throttle_total_time_ms": 560,
        "per_core": {
            "cpu0": {"core_throttle_count": 17, "core_throttle_total_time_ms": 45},
            "cpu1": {"core_throttle_count": 8, "core_throttle_total_time_ms": 22},
        },
    }
    leg_d = env_telemetry_metrics.compute_throttle_deltas(leg_s, leg_e)
    assert leg_d["deduplication"] == "legacy_untagged"
    assert leg_d["core_throttle_count_delta_sum"] == 10
    assert leg_d["package_throttle_count_delta"] == 12


def test_per_core_sensor_identification_and_thermal_zones(tmp_path: Path) -> None:
    hm = tmp_path / "hwmon" / "hwmon4"
    _write(hm / "name", "coretemp\n")
    sensors = [
        ("temp1", "Package id 0", 92000),
        ("temp2", "Core 0", 96000),
        ("temp3", "Core 1", 55000),
        ("temp4", "Core 2", 91000),
        ("temp5", "Core 3", 52000),
    ]
    for stem, label, mc in sensors:
        _write(hm / f"{stem}_label", f"{label}\n")
        _write(hm / f"{stem}_input", f"{mc}\n")

    tz_root = tmp_path / "thermal"
    _write(tz_root / "thermal_zone8" / "type", "x86_pkg_temp\n")
    _write(tz_root / "thermal_zone8" / "temp", "97000\n")
    _write(tz_root / "thermal_zone7" / "type", "TCPU\n")
    _write(tz_root / "thermal_zone7" / "temp", "97050\n")

    temps, cpu_max_c, fans = env_telemetry.read_hwmon(tmp_path / "hwmon")
    assert cpu_max_c == 96.0
    assert fans == "UNAVAILABLE"

    details = env_telemetry.extract_cpu_sensor_details(temps)
    assert details["cpu_hot_sensor"] == "hwmon4:coretemp:temp2:Core 0"
    assert details["cpu_package_temp_c"] == 92.0
    assert details["cpu_per_sensor_temps_c"]["hwmon4:coretemp:temp4:Core 2"] == 91.0

    tz = env_telemetry.read_thermal_zones(tz_root)
    assert tz["x86_pkg_temp_c"] == 97.0
    assert tz["tcpu_temp_c"] == 97.05

    ev = env_telemetry_metrics.evaluate_taint([
        {
            "t_mono": 10.0,
            "cpu_temp_c": 88.0,
            "cpu_hot_sensor": "hwmon4:coretemp:temp4:Core 2",
            "cpu_package_temp_c": 85.0,
            "cpu_per_sensor_temps_c": {"hwmon4:coretemp:temp2:Core 0": 86.0, "hwmon4:coretemp:temp4:Core 2": 88.0},
            "x86_pkg_temp_c": 89.0,
            "gpu_temp_c": 45.0,
        },
        {
            "t_mono": 10.25,
            "cpu_temp_c": 96.0,
            "cpu_hot_sensor": "hwmon4:coretemp:temp2:Core 0",
            "cpu_package_temp_c": 92.0,
            "cpu_per_sensor_temps_c": {"hwmon4:coretemp:temp2:Core 0": 96.0, "hwmon4:coretemp:temp4:Core 2": 91.0},
            "x86_pkg_temp_c": 97.0,
            "gpu_temp_c": 46.0,
        },
    ])
    assert ev["cpu_temp_peak_c"] == 96.0
    assert ev["cpu_temp_peak_sensor"] == "hwmon4:coretemp:temp2:Core 0"
    assert ev["cpu_package_temp_peak_c"] == 92.0
    assert ev["x86_pkg_temp_peak_c"] == 97.0
    assert ev["cpu_per_sensor_peak_c"]["hwmon4:coretemp:temp4:Core 2"] == 91.0
    assert ev["sampling_dt_s_stats"]["p50"] == 0.25


def test_deadline_cadence_and_overrun_reanchor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env_telemetry, "read_thermal_zones", lambda: {"zones": {}, "x86_pkg_temp_c": None, "tcpu_temp_c": None, "paths": {}})
    monkeypatch.setattr(env_telemetry, "_read_cpu_thermal_throttle", lambda: {"available": False})
    monkeypatch.setattr(env_telemetry, "_read_rapl_energy_uj", lambda: None)

    def make_slow_sample(sleep_s: float):
        def _fake_sample(self: env_telemetry.LoadSampler) -> dict[str, Any]:
            time.sleep(sleep_s)
            return {"t_mono": round(time.monotonic(), 4), "cpu_temp_c": 50.0, "gpu_temp_c": 45.0}
        return _fake_sample

    monkeypatch.setattr(env_telemetry.LoadSampler, "_sample_once", make_slow_sample(0.03))
    with env_telemetry.LoadSampler(interval_s=0.08) as sampler:
        time.sleep(0.42)
    dts = [
        round(sampler.samples[i]["t_mono"] - sampler.samples[i - 1]["t_mono"], 4)
        for i in range(1, len(sampler.samples))
    ]
    assert len(dts) >= 4
    # First post-enter interval must not be a back-to-back duplicate tick.
    assert dts[0] >= 0.04
    steady = sorted(dts[:-1])
    p50 = steady[len(steady) // 2]
    assert 0.065 <= p50 <= 0.105

    monkeypatch.setattr(env_telemetry.LoadSampler, "_sample_once", make_slow_sample(0.10))
    with env_telemetry.LoadSampler(interval_s=0.05) as overrun_sampler:
        time.sleep(0.28)
    assert len(overrun_sampler.samples) >= 3
    assert overrun_sampler.abort_reason is None
