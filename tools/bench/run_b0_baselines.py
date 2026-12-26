#!/usr/bin/env python3
"""Z10-B.0 matched performance-mode baseline runner for unmodified b9894d9c.

Runs all 5 required models under hw_lock.sh --gpu-idle-gate with passive
environment snapshots, LoadSampler thermal/swap abort guards, and drift checks.
Never modifies OS power settings, caches, swap, sysctl, or foreign processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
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

ROOT = Path(os.environ.get("ZWAAN_ROOT", str(Path(__file__).resolve().parents[4])))
WT = Path(__file__).resolve().parents[2]
PREBUILT = ROOT / "scratch/z7-builds/integrated/cmake"
BIN = PREBUILT / "z5_native_bench"
GGML_LIB = ROOT / "scratch/z66-results/backend-base"
HW_LOCK = ROOT / "scratch/global-coordination/hw_lock.sh"
MODELS_DIR = ROOT / "scratch/models"
OUT_DIR = ROOT / "scratch/z10b-results/b0"
REF_ENV_SNAP = OUT_DIR / "env_telemetry_performance_mode.json"

CELLS: list[dict[str, Any]] = [
    {
        "id": "qwen25_05b_gpu_z77_z9",
        "model": MODELS_DIR / "qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf",
        "mode": "gpu",
        "ngl": 99,
        "ctx": 512,
        "pp": 64,
        "gen": 32,
        "kv": "f16",
        "trials": 3,
        "threads": 4,
        "threads_batch": 8,
        "min_ram_avail_mib": 2048.0,
        "abort_swap_delta_mib": 512.0,
        "historical_ref": "final_integrated_z5_bench.jsonl + z9 baseline_single_gpu.json",
    },
    {
        "id": "qwen25_05b_gpu_z7",
        "model": MODELS_DIR / "qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf",
        "mode": "gpu",
        "ngl": 99,
        "ctx": 2048,
        "pp": 256,
        "gen": 128,
        "kv": "f16",
        "trials": 3,
        "threads": 4,
        "threads_batch": 8,
        "min_ram_avail_mib": 2048.0,
        "abort_swap_delta_mib": 512.0,
        "historical_ref": "z7 z6_vs_z7_raw_before_fix.jsonl qwen25_05b_gpu",
    },
    {
        "id": "qwen25_05b_cpu_z7",
        "model": MODELS_DIR / "qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf",
        "mode": "cpu",
        "ngl": 0,
        "ctx": 1024,
        "pp": 128,
        "gen": 64,
        "kv": "f16",
        "trials": 3,
        "threads": 4,
        "threads_batch": 8,
        "min_ram_avail_mib": 2048.0,
        "abort_swap_delta_mib": 512.0,
        "historical_ref": "z7 z6_vs_z7_raw_before_fix.jsonl qwen25_05b_cpu",
    },
    {
        "id": "qwen35_08b_gpu_z7",
        "model": MODELS_DIR / "z4-validation/Qwen3.5-0.8B-Q4_0.gguf",
        "mode": "gpu",
        "ngl": 99,
        "ctx": 1024,
        "pp": 256,
        "gen": 64,
        "kv": "f16",
        "trials": 3,
        "threads": 4,
        "threads_batch": 8,
        "min_ram_avail_mib": 3072.0,
        "abort_swap_delta_mib": 512.0,
        "historical_ref": "z7 z6_vs_z7_raw_before_fix.jsonl qwen35_08b_gpu",
    },
    {
        "id": "olmoe_gpu_z7",
        "model": MODELS_DIR / "z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf",
        "mode": "gpu",
        "ngl": 99,
        "ctx": 1024,
        "pp": 128,
        "gen": 64,
        "kv": "f16",
        "trials": 3,
        "threads": 4,
        "threads_batch": 8,
        "min_ram_avail_mib": 4096.0,
        "abort_swap_delta_mib": 512.0,
        "historical_ref": "z7 z6_vs_z7_raw_before_fix.jsonl olmoe_gpu",
    },
    {
        "id": "olmoe_moe_cpu_z7",
        "model": MODELS_DIR / "z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf",
        "mode": "moe-cpu",
        "ngl": 99,
        "ctx": 1024,
        "pp": 128,
        "gen": 64,
        "kv": "f16",
        "trials": 3,
        "threads": 4,
        "threads_batch": 8,
        "min_ram_avail_mib": 4096.0,
        "abort_swap_delta_mib": 512.0,
        "historical_ref": "z7 z6_vs_z7_raw_before_fix.jsonl olmoe_moe_cpu",
    },
    {
        "id": "gemma4_e4b_partial_ngl21_z7",
        "model": MODELS_DIR / "gemma-4-E4B-it-Q4_K_M.gguf",
        "mode": "gpu",
        "ngl": 21,
        "ctx": 1024,
        "pp": 256,
        "gen": 64,
        "kv": "f16",
        "trials": 3,
        "threads": 4,
        "threads_batch": 8,
        "min_ram_avail_mib": 6144.0,
        "abort_swap_delta_mib": 512.0,
        "historical_ref": "z7 z6_vs_z7_raw_before_fix.jsonl gemma4_e4b_partial",
    },
    {
        "id": "gemma4_26b_moe_cpu_z7",
        "model": MODELS_DIR / "gemma-4-26B_q4_0-it.gguf",
        "mode": "moe-cpu",
        "ngl": 99,
        "ctx": 1024,
        "pp": 128,
        "gen": 64,
        "kv": "f16",
        "trials": 2,
        "threads": 4,
        "threads_batch": 8,
        "min_ram_avail_mib": 15360.0,
        "abort_swap_delta_mib": 1024.0,
        "historical_ref": "z7 z6_vs_z7_raw_before_fix.jsonl gemma4_26b_moe_cpu",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _median_or_none(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 4) if vals else None


def _run_cell(cell: dict[str, Any], ref_env: dict[str, Any], out_jsonl: Path) -> dict[str, Any]:
    cell_id = cell["id"]
    model_path: Path = cell["model"]
    if not model_path.is_file():
        return {"id": cell_id, "status": "HARDWARE_BLOCKED", "reason": f"missing model: {model_path.name}"}

    pre_env = capture_env_snapshot(note=f"pre:{cell_id}", user_reported_fan_mode="maximum_external_cooling")
    avail_mib = pre_env["memory_mib"].get("MemAvailable_mib", 0.0)
    if avail_mib < cell["min_ram_avail_mib"]:
        return {
            "id": cell_id,
            "status": "HARDWARE_BLOCKED",
            "reason": f"MemAvailable={avail_mib:.1f} MiB < safe floor {cell['min_ram_avail_mib']:.1f} MiB",
            "pre_env_drift": detect_environment_drift(ref_env, pre_env),
        }

    cool = wait_for_cooldown(DEFAULT_PRE_GPU_MAX_C, DEFAULT_PRE_CPU_MAX_C, timeout_s=180.0, poll_s=2.0)
    if not cool["ok"]:
        return {
            "id": cell_id,
            "status": "ABORTED_THERMAL_GATE",
            "reason": f"cooldown timeout: {cool['reasons']}",
            "cooldown": cool,
        }

    pre_drift = detect_environment_drift(ref_env, pre_env)
    with tempfile.NamedTemporaryFile(prefix=f"z10b_{cell_id}_", suffix=".jsonl", delete=False) as tf:
        tmp_json = Path(tf.name)

    cmd = [
        str(BIN),
        "--model", str(model_path),
        "--mode", cell["mode"],
        "--tag", f"z10b-b0-perf-{cell_id}",
        "--ngl", str(cell["ngl"]),
        "--ctx", str(cell["ctx"]),
        "--pp", str(cell["pp"]),
        "--gen", str(cell["gen"]),
        "--kv", cell["kv"],
        "--threads", str(cell["threads"]),
        "--threads-batch", str(cell["threads_batch"]),
        "--trials", str(cell["trials"]),
        "--json-out", str(tmp_json),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{PREBUILT / 'out'}:{GGML_LIB}"
    env["ZWAAN_BACKEND_DIR"] = str(GGML_LIB)

    proc_holder: dict[str, subprocess.Popen[str] | None] = {"proc": None}

    def _abort_proc(reason: str) -> None:
        p = proc_holder["proc"]
        if p is not None and p.poll() is None:
            print(f"[b0] ABORT {cell_id}: {reason}", file=sys.stderr, flush=True)
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    t0 = time.monotonic()
    with LoadSampler(
        interval_s=0.25,
        abort_gpu_c=DEFAULT_ABORT_GPU_C,
        abort_cpu_c=DEFAULT_ABORT_CPU_C,
        abort_swap_delta_mib=cell["abort_swap_delta_mib"],
        on_abort=_abort_proc,
    ) as sampler:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        proc_holder["proc"] = proc
        try:
            stdout, stderr = proc.communicate(timeout=420)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            sampler.abort_reason = "timeout_420s"
    wall_s = round(time.monotonic() - t0, 3)

    load_summary = sampler.summary()
    post_env = capture_env_snapshot(note=f"post:{cell_id}", user_reported_fan_mode="maximum_external_cooling")
    post_drift = detect_environment_drift(ref_env, post_env)

    raw_trials: list[dict[str, Any]] = []
    if tmp_json.is_file():
        for line in tmp_json.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rec = json.loads(line)
                rec["cell_id"] = cell_id
                rec["power_profile"] = pre_env["platform_profile"]
                rec["user_reported_fan_mode"] = "maximum_external_cooling"
                rec["tainted"] = load_summary["tainted"]
                rec["taint_reasons"] = load_summary["taint_reasons"]
                raw_trials.append(rec)
        tmp_json.unlink(missing_ok=True)

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for rec in raw_trials:
            fout.write(json.dumps(rec) + "\n")

    rc = proc.returncode if proc_holder["proc"] is not None else -1
    ok = (rc == 0 and bool(raw_trials) and not load_summary["abort_reason"])
    gen_hashes = [
        hashlib.sha256(json.dumps(r.get("gen_tokens", [])).encode("utf-8")).hexdigest()[:16]
        for r in raw_trials
    ]

    summary = {
        "id": cell_id,
        "label": "VERIFIED_REAL_MODEL" if ok else "NOT_TESTED",
        "status": "OK" if ok else ("ABORTED" if load_summary["abort_reason"] else "FAILED"),
        "exit_code": rc,
        "wall_s": wall_s,
        "model_file": model_path.name,
        "model_size_bytes": model_path.stat().st_size,
        "config": {
            "mode": cell["mode"],
            "ngl": cell["ngl"],
            "ctx": cell["ctx"],
            "pp": cell["pp"],
            "gen": cell["gen"],
            "kv": cell["kv"],
            "trials": cell["trials"],
            "threads": cell["threads"],
            "threads_batch": cell["threads_batch"],
        },
        "historical_ref": cell["historical_ref"],
        "cooldown": cool,
        "pre_env_drift": pre_drift,
        "post_env_drift": post_drift,
        "load_telemetry": load_summary,
        "medians": {
            "load_ms": _median_or_none([float(r["load_ms"]) for r in raw_trials]),
            "ttft_ms": _median_or_none([float(r["ttft_ms"]) for r in raw_trials]),
            "prefill_tok_s": _median_or_none([float(r["prefill_tok_s"]) for r in raw_trials]),
            "decode_tok_s": _median_or_none([float(r["decode_tok_s"]) for r in raw_trials]),
            "agg_tok_s": _median_or_none([float(r["agg_tok_s"]) for r in raw_trials]),
            "itl_p50_ms": _median_or_none([float(r["itl_p50_ms"]) for r in raw_trials]),
            "itl_p95_ms": _median_or_none([float(r["itl_p95_ms"]) for r in raw_trials]),
            "itl_p99_ms": _median_or_none([float(r["itl_p99_ms"]) for r in raw_trials]),
            "vram_delta_mib": _median_or_none([float(r["vram_delta_mib"]) for r in raw_trials]),
            "rss_mib": _median_or_none([float(r["rss_mib"]) for r in raw_trials]),
            "rss_anon_mib": _median_or_none([float(r["rss_anon_mib"]) for r in raw_trials]),
            "rss_file_mib": _median_or_none([float(r["rss_file_mib"]) for r in raw_trials]),
            "swap_delta_mib": _median_or_none([float(r["swap_delta_mib"]) for r in raw_trials]),
        },
        "gen_tokens_sha256_16": gen_hashes,
        "gen_tokens_identical": len(set(gen_hashes)) <= 1 if gen_hashes else False,
        "raw_trials": len(raw_trials),
        "stderr_tail": (stderr or "").strip()[-400:],
    }
    return summary


def _run_inner(cells_filter: set[str] | None, skip_sha: bool, ref_env_path: Path, out_prefix: str) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_env = json.loads(ref_env_path.read_text(encoding="utf-8"))
    out_jsonl = OUT_DIR / f"{out_prefix}_raw.jsonl"
    out_summary = OUT_DIR / f"{out_prefix}_summary.json"
    out_jsonl.write_text("", encoding="utf-8")

    # Model SHA-256 inventory (read-only).
    seen_models: dict[str, str] = {}
    if not skip_sha:
        for cell in CELLS:
            mp = cell["model"]
            if mp.is_file() and mp.name not in seen_models:
                print(f"[b0] hashing {mp.name}...", file=sys.stderr, flush=True)
                seen_models[mp.name] = _sha256_file(mp)

    start_snap = capture_env_snapshot(note="b0_run_start", user_reported_fan_mode="maximum_external_cooling")
    results: list[dict[str, Any]] = []
    for cell in CELLS:
        if cells_filter and cell["id"] not in cells_filter:
            continue
        print(f"[b0] running {cell['id']} ({cell['model'].name}, {cell['mode']})...", file=sys.stderr, flush=True)
        res = _run_cell(cell, ref_env, out_jsonl)
        results.append(res)
        print(
            f"[b0]   -> {res['status']} dec={res.get('medians', {}).get('decode_tok_s')} "
            f"pp={res.get('medians', {}).get('prefill_tok_s')} "
            f"cpu_pk={res.get('load_telemetry', {}).get('cpu_temp_peak_c')}C "
            f"gpu_pk={res.get('load_telemetry', {}).get('gpu_temp_peak_c')}C "
            f"taint={res.get('load_telemetry', {}).get('tainted')} "
            f"swap_d={res.get('load_telemetry', {}).get('swap_delta_peak_mib')}MiB",
            file=sys.stderr,
            flush=True,
        )

    end_snap = capture_env_snapshot(note="b0_run_end", user_reported_fan_mode="maximum_external_cooling")
    payload = {
        "schema_version": "zwaan.z10b.b0_perf_baseline.v1",
        "baseline_commit": "b9894d9c72d5bb536492a3b91015d87205f4bf1c",
        "binary": str(BIN.relative_to(ROOT)),
        "ggml_substrate": str(GGML_LIB.relative_to(ROOT)),
        "reference_env_snapshot": str(ref_env_path.relative_to(ROOT)),
        "start_env": start_snap,
        "end_env": end_snap,
        "overall_drift_vs_ref": detect_environment_drift(ref_env, end_snap),
        "model_sha256": seen_models,
        "thermal_policy": {
            "pre_gpu_max_c": DEFAULT_PRE_GPU_MAX_C,
            "pre_cpu_max_c": DEFAULT_PRE_CPU_MAX_C,
            "abort_gpu_c": DEFAULT_ABORT_GPU_C,
            "abort_cpu_c": DEFAULT_ABORT_CPU_C,
            "taint_gpu_c": 92.0,
        },
        "cells": results,
    }
    out_summary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[b0] wrote {out_summary}", file=sys.stderr, flush=True)
    failures = [r["id"] for r in results if r["status"] != "OK"]
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside-lock", action="store_true", help="Internal flag when already under hw_lock.sh.")
    parser.add_argument("--cells", nargs="*", help="Optional subset of cell IDs to run.")
    parser.add_argument("--skip-sha", action="store_true", help="Skip SHA-256 recomputation for quick retries.")
    parser.add_argument("--ref-env", type=Path, default=OUT_DIR / "env_telemetry_perf_turbo_on.json", help="Canonical reference env snapshot JSON.")
    parser.add_argument("--out-prefix", default="perf_turbo_on_b9894d9c", help="Output filename prefix under scratch/z10b-results/b0/.")
    args = parser.parse_args()

    if args.inside_lock:
        return _run_inner(set(args.cells) if args.cells else None, args.skip_sha, args.ref_env, args.out_prefix)

    cmd = [
        str(HW_LOCK),
        "--swarm", "z10b",
        "bench-validator", "bench", "6",
        str(WT),
        "--gpu-idle-gate",
        "--",
        sys.executable, str(Path(__file__).resolve()), "--inside-lock",
        "--ref-env", str(args.ref_env),
        "--out-prefix", args.out_prefix,
    ]
    if args.skip_sha:
        cmd.append("--skip-sha")
    if args.cells:
        cmd.extend(["--cells", *args.cells])
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
