#!/usr/bin/env python3
"""Matched performance-mode A/B/A gatekeeper for Z10-B candidate branches.

Runs paired A (baseline b9894d9c) -> B (candidate) -> A (baseline) evaluations under
env_telemetry drift & thermal guards, verifies token parity + safety floors (swap_delta==0,
no thermal taint, no environment drift), and outputs a PASS / REJECT verdict JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from env_telemetry import (  # noqa: E402
    DEFAULT_ABORT_CPU_C,
    DEFAULT_ABORT_GPU_C,
    DEFAULT_PRE_CPU_MAX_C,
    DEFAULT_PRE_GPU_MAX_C,
    LoadSampler,
    capture_env_snapshot,
    detect_environment_drift,
    wait_for_cooldown,
)


def evaluate_ab_gate(
    a_runs: list[dict[str, Any]],
    b_runs: list[dict[str, Any]],
    *,
    max_decode_regress_pct: float = 2.0,
    max_prefill_regress_pct: float = 3.0,
    max_rss_growth_mib: float = 128.0,
    max_vram_growth_mib: float = 64.0,
    require_exact_tokens: bool = True,
    max_swap_delta_mib: float = 0.0,
) -> dict[str, Any]:
    """Return PASS/REJECT verdict with explicit failure reasons."""
    reasons: list[str] = []
    if not a_runs or not b_runs:
        return {"verdict": "REJECT", "reasons": ["missing A or B trial records"]}

    def _med(rows: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return float(statistics.median(vals)) if vals else None

    a_dec, b_dec = _med(a_runs, "decode_tok_s"), _med(b_runs, "decode_tok_s")
    a_pp, b_pp = _med(a_runs, "prefill_tok_s"), _med(b_runs, "prefill_tok_s")
    a_rss, b_rss = _med(a_runs, "rss_mib"), _med(b_runs, "rss_mib")
    a_vram, b_vram = _med(a_runs, "vram_delta_mib"), _med(b_runs, "vram_delta_mib")

    dec_delta_pct = round(100.0 * (b_dec - a_dec) / a_dec, 3) if (a_dec and b_dec is not None) else None
    pp_delta_pct = round(100.0 * (b_pp - a_pp) / a_pp, 3) if (a_pp and b_pp is not None) else None
    rss_delta_mib = round(b_rss - a_rss, 2) if (a_rss is not None and b_rss is not None) else None
    vram_delta_mib = round(b_vram - a_vram, 2) if (a_vram is not None and b_vram is not None) else None

    if dec_delta_pct is not None and dec_delta_pct < -max_decode_regress_pct:
        reasons.append(f"decode_tok_s regressed {dec_delta_pct:.2f}% (< -{max_decode_regress_pct:.2f}%)")
    if pp_delta_pct is not None and pp_delta_pct < -max_prefill_regress_pct:
        reasons.append(f"prefill_tok_s regressed {pp_delta_pct:.2f}% (< -{max_prefill_regress_pct:.2f}%)")
    if rss_delta_mib is not None and rss_delta_mib > max_rss_growth_mib:
        reasons.append(f"rss_mib grew +{rss_delta_mib:.1f} MiB (> {max_rss_growth_mib:.1f} MiB)")
    if vram_delta_mib is not None and vram_delta_mib > max_vram_growth_mib:
        reasons.append(f"vram_delta_mib grew +{vram_delta_mib:.1f} MiB (> {max_vram_growth_mib:.1f} MiB)")

    for label, rows in (("A", a_runs), ("B", b_runs)):
        for r in rows:
            if r.get("tainted"):
                reasons.append(f"{label} run tainted: {r.get('taint_reasons')}")
            if r.get("abort_reason"):
                reasons.append(f"{label} aborted: {r.get('abort_reason')}")
            if r.get("drift_detected"):
                reasons.append(f"{label} ENVIRONMENT_DRIFT detected")
            sd = r.get("swap_delta_peak_mib")
            if sd is not None and float(sd) > max_swap_delta_mib:
                reasons.append(f"{label} swap_delta={sd:.1f} MiB > {max_swap_delta_mib:.1f} MiB")

    a_tok = [r.get("gen_tokens") for r in a_runs if r.get("gen_tokens") is not None]
    b_tok = [r.get("gen_tokens") for r in b_runs if r.get("gen_tokens") is not None]
    tok_match = bool(a_tok and b_tok and a_tok[0] == b_tok[0])
    if require_exact_tokens and a_tok and b_tok and not tok_match:
        reasons.append("greedy gen_tokens mismatch between A and B")

    return {
        "verdict": "PASS" if not reasons else "REJECT",
        "reasons": reasons,
        "deltas": {
            "decode_tok_s_delta_pct": dec_delta_pct,
            "prefill_tok_s_delta_pct": pp_delta_pct,
            "rss_delta_mib": rss_delta_mib,
            "vram_delta_mib": vram_delta_mib,
            "token_parity_exact": tok_match if (a_tok and b_tok) else None,
        },
        "a_medians": {"decode_tok_s": a_dec, "prefill_tok_s": a_pp, "rss_mib": a_rss, "vram_delta_mib": a_vram},
        "b_medians": {"decode_tok_s": b_dec, "prefill_tok_s": b_pp, "rss_mib": b_rss, "vram_delta_mib": b_vram},
    }


def _terminate_pg(pid: int, sig: int) -> None:
    try:
        os.killpg(os.getpgid(pid), sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _run_guarded_command(
    cmd: list[str],
    env: dict[str, str],
    *,
    timeout_s: float = 300.0,
    interval_s: float = 0.25,
    abort_gpu_c: float = DEFAULT_ABORT_GPU_C,
    abort_cpu_c: float = DEFAULT_ABORT_CPU_C,
    abort_swap_delta_mib: float | None = None,
    sigkill_grace_s: float = 3.0,
) -> tuple[int, dict[str, Any]]:
    """Run cmd in its own process group under LoadSampler with SIGTERM->SIGKILL abort callback."""
    proc_holder: dict[str, subprocess.Popen[str] | None] = {"p": None}
    aborted: dict[str, str | None] = {"reason": None}
    lock = threading.Lock()
    timers: list[threading.Timer] = []

    def _escalate_kill(pid: int, proc: subprocess.Popen[str]) -> None:
        if proc.poll() is None:
            _terminate_pg(pid, signal.SIGKILL)

    def _on_abort(reason: str) -> None:
        with lock:
            if aborted["reason"] is None:
                aborted["reason"] = reason
            p = proc_holder["p"]
            if p is None or p.poll() is not None:
                return
            _terminate_pg(p.pid, signal.SIGTERM)
            timer = threading.Timer(sigkill_grace_s, _escalate_kill, args=(p.pid, p))
            timer.daemon = True
            timers.append(timer)
            timer.start()

    rc: int | None = None
    with LoadSampler(
        interval_s=interval_s,
        abort_gpu_c=abort_gpu_c,
        abort_cpu_c=abort_cpu_c,
        abort_swap_delta_mib=abort_swap_delta_mib,
        on_abort=_on_abort,
    ) as sampler:
        p = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        with lock:
            proc_holder["p"] = p
            early_reason = aborted["reason"]
        if early_reason is not None:
            _on_abort(early_reason)
        try:
            try:
                p.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _terminate_pg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=min(2.0, sigkill_grace_s))
                except subprocess.TimeoutExpired:
                    _terminate_pg(p.pid, signal.SIGKILL)
                p.communicate()
                if sampler.abort_reason is None:
                    sampler.abort_reason = f"timeout:{int(timeout_s)}s"
        finally:
            for timer in timers:
                timer.cancel()
            if p.poll() is None:
                _terminate_pg(p.pid, signal.SIGKILL)
                try:
                    p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
            rc = p.returncode
    return (rc if rc is not None else -1), sampler.summary()


def _run_arm(
    arm: str,
    binary: Path,
    lib_dir: Path,
    ggml_dir: Path,
    model: Path,
    mode: str,
    ngl: int,
    ctx: int,
    pp: int,
    gen: int,
    ref_env: dict[str, Any] | None,
) -> dict[str, Any]:
    wait_for_cooldown(DEFAULT_PRE_GPU_MAX_C, 65.0, timeout_s=180.0)
    pre = capture_env_snapshot(note=f"ab:{arm}")
    with tempfile.NamedTemporaryFile(prefix=f"ab_{arm}_", suffix=".jsonl", delete=False) as tf:
        tmp = Path(tf.name)
    cmd = [
        str(binary), "--model", str(model), "--mode", mode, "--tag", f"ab-{arm}",
        "--ngl", str(ngl), "--ctx", str(ctx), "--pp", str(pp), "--gen", str(gen),
        "--kv", "f16", "--trials", "1", "--json-out", str(tmp),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{ggml_dir}"
    env["ZWAAN_BACKEND_DIR"] = str(ggml_dir)
    rc, tel = _run_guarded_command(cmd, env, timeout_s=300.0)
    raw = json.loads(tmp.read_text(encoding="utf-8").splitlines()[-1]) if tmp.is_file() and tmp.read_text(encoding="utf-8").strip() else {}
    tmp.unlink(missing_ok=True)
    drift = detect_environment_drift(ref_env, pre)["drift_detected"] if ref_env else False
    return {
        "arm": arm,
        "exit_code": rc,
        "decode_tok_s": raw.get("decode_tok_s"),
        "prefill_tok_s": raw.get("prefill_tok_s"),
        "rss_mib": raw.get("rss_mib"),
        "vram_delta_mib": raw.get("vram_delta_mib"),
        "gen_tokens": raw.get("gen_tokens"),
        "tainted": tel["tainted"],
        "taint_reasons": tel["taint_reasons"],
        "abort_reason": tel["abort_reason"],
        "abort_sensor": tel.get("abort_sensor"),
        "cpu_temp_peak_c": tel.get("cpu_temp_peak_c"),
        "cpu_temp_peak_sensor": tel.get("cpu_temp_peak_sensor"),
        "x86_pkg_temp_peak_c": tel.get("x86_pkg_temp_peak_c"),
        "sampling_dt_s_stats": tel.get("sampling_dt_s_stats"),
        "gpu_power_peak_w": tel["gpu_power_peak_w"],
        "nvml_power_glitch_samples": tel["nvml_power_glitch_samples"],
        "cpu_clock_mhz_stats_all_cores": tel["cpu_clock_mhz_stats_all_cores"],
        "cpu_thermal_throttle_deltas": tel["cpu_thermal_throttle_deltas"],
        "swap_delta_peak_mib": tel["swap_delta_peak_mib"],
        "drift_detected": drift,
    }


def _self_test() -> int:
    a = [{"decode_tok_s": 100.0, "prefill_tok_s": 500.0, "rss_mib": 400.0, "vram_delta_mib": 300.0, "gen_tokens": [1, 2], "tainted": False, "swap_delta_peak_mib": 0.0, "drift_detected": False}]
    b_ok = [{"decode_tok_s": 105.0, "prefill_tok_s": 510.0, "rss_mib": 410.0, "vram_delta_mib": 300.0, "gen_tokens": [1, 2], "tainted": False, "swap_delta_peak_mib": 0.0, "drift_detected": False}]
    assert evaluate_ab_gate(a, b_ok)["verdict"] == "PASS"

    b_bad = [{"decode_tok_s": 90.0, "prefill_tok_s": 500.0, "rss_mib": 400.0, "vram_delta_mib": 300.0, "gen_tokens": [1, 9], "tainted": True, "taint_reasons": ["gpu_sw_thermal_slowdown"], "swap_delta_peak_mib": 12.0, "drift_detected": True}]
    res = evaluate_ab_gate(a, b_bad)
    assert res["verdict"] == "REJECT" and len(res["reasons"]) >= 4

    b_abort = [{"decode_tok_s": 105.0, "prefill_tok_s": 510.0, "rss_mib": 400.0, "vram_delta_mib": 300.0, "gen_tokens": [1, 2], "tainted": False, "abort_reason": "thermal_abort:cpu=96.0C>=95.0C", "swap_delta_peak_mib": 0.0, "drift_detected": False}]
    assert evaluate_ab_gate(a, b_abort)["verdict"] == "REJECT"
    assert DEFAULT_ABORT_CPU_C == 95.0 and DEFAULT_ABORT_GPU_C == 90.0
    print("ab_gatekeeper self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--base-bin", type=Path)
    parser.add_argument("--base-lib", type=Path)
    parser.add_argument("--cand-bin", type=Path)
    parser.add_argument("--cand-lib", type=Path)
    parser.add_argument("--ggml-dir", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mode", default="gpu")
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--ctx", type=int, default=1024)
    parser.add_argument("--pp", type=int, default=256)
    parser.add_argument("--gen", type=int, default=64)
    parser.add_argument("--ref-env", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    ref_env = json.loads(args.ref_env.read_text(encoding="utf-8")) if args.ref_env and args.ref_env.is_file() else None
    t0 = time.monotonic()
    a1 = _run_arm("A1", args.base_bin, args.base_lib, args.ggml_dir, args.model, args.mode, args.ngl, args.ctx, args.pp, args.gen, ref_env)
    b1 = _run_arm("B1", args.cand_bin, args.cand_lib, args.ggml_dir, args.model, args.mode, args.ngl, args.ctx, args.pp, args.gen, ref_env)
    a2 = _run_arm("A2", args.base_bin, args.base_lib, args.ggml_dir, args.model, args.mode, args.ngl, args.ctx, args.pp, args.gen, ref_env)
    verdict = evaluate_ab_gate([a1, a2], [b1])
    payload = {"wall_s": round(time.monotonic() - t0, 2), "trials": [a1, b1, a2], "gate": verdict}
    text = json.dumps(payload, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
