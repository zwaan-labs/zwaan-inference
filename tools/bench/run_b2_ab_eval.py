#!/usr/bin/env python3
"""Matched Stage 4 Dynamic Boost A/B/A evaluation for cpp-engine B.2 (65849de0 vs b9894d9c)."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from ab_gatekeeper import evaluate_ab_gate  # noqa: E402
from env_telemetry import (  # noqa: E402
    DEFAULT_ABORT_CPU_C,
    DEFAULT_ABORT_GPU_C,
    DEFAULT_PRE_GPU_MAX_C,
    LoadSampler,
    capture_env_snapshot,
    detect_environment_drift,
    wait_for_cooldown,
)

ROOT = Path(os.environ.get("ZWAAN_ROOT", str(Path(__file__).resolve().parents[4])))
BASE_BUILD = ROOT / "scratch/z7-builds/integrated/cmake"
CAND_BUILD = ROOT / "scratch/z10b-builds/cpp-algo/cmake"
GGML_DIR = ROOT / "scratch/z66-results/backend-base"
MODELS = ROOT / "scratch/models"
REF_ENV_PATH = ROOT / "scratch/z10b-results/b0/env_telemetry_final_dynamic_boost.json"
OUT_JSON = ROOT / "scratch/z10b-results/b6/cpp_b2_65849de_stage4_ab.json"


def _run_z5(
    label: str,
    build: Path,
    model: Path,
    mode: str,
    ngl: int,
    ctx: int,
    pp: int,
    gen: int,
    extra_args: list[str] | None,
    extra_env: dict[str, str] | None,
    ref_env: dict[str, Any],
) -> dict[str, Any]:
    cool = wait_for_cooldown(DEFAULT_PRE_GPU_MAX_C, 65.0, timeout_s=180.0, poll_s=2.0)
    pre = capture_env_snapshot(note=f"b2ab:{label}", user_reported_fan_mode="maximum_external_cooling")
    with tempfile.NamedTemporaryFile(prefix=f"b2ab_{label}_", suffix=".jsonl", delete=False) as tf:
        tmp = Path(tf.name)
    cmd = [
        str(build / "z5_native_bench"), "--model", str(model), "--mode", mode,
        "--tag", label, "--ngl", str(ngl), "--ctx", str(ctx), "--pp", str(pp), "--gen", str(gen),
        "--kv", "f16", "--threads", "4", "--threads-batch", "8", "--trials", "1",
        "--json-out", str(tmp), *(extra_args or []),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{build / 'out'}:{GGML_DIR}"
    env["ZWAAN_BACKEND_DIR"] = str(GGML_DIR)
    if extra_env:
        env.update(extra_env)

    holder: dict[str, subprocess.Popen[str] | None] = {"p": None}
    def _abort(_r: str) -> None:
        p = holder["p"]
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    t0 = time.monotonic()
    with LoadSampler(interval_s=0.25, abort_gpu_c=DEFAULT_ABORT_GPU_C, abort_cpu_c=DEFAULT_ABORT_CPU_C, abort_swap_delta_mib=512.0, on_abort=_abort) as sampler:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        holder["p"] = p
        _, err = p.communicate(timeout=300)
    wall_s = round(time.monotonic() - t0, 3)
    tel = sampler.summary()
    raw = {}
    if tmp.is_file():
        lines = [ln.strip() for ln in tmp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            raw = json.loads(lines[-1])
        tmp.unlink(missing_ok=True)
    drift = detect_environment_drift(ref_env, pre)
    gen_toks = raw.get("gen_tokens")
    tok_sha = hashlib.sha256(json.dumps(gen_toks).encode("utf-8")).hexdigest()[:16] if gen_toks is not None else None
    return {
        "label": label,
        "exit_code": p.returncode,
        "wall_s": wall_s,
        "cooldown": cool,
        "drift_status": drift["status"],
        "drift_detected": drift["drift_detected"],
        "decode_tok_s": raw.get("decode_tok_s"),
        "prefill_tok_s": raw.get("prefill_tok_s"),
        "ttft_ms": raw.get("ttft_ms"),
        "load_ms": raw.get("load_ms"),
        "rss_mib": raw.get("rss_mib"),
        "vram_delta_mib": raw.get("vram_delta_mib"),
        "ec_hit_rate": raw.get("stage_hits"),
        "gen_tokens": gen_toks,
        "gen_tokens_sha256_16": tok_sha,
        "tainted": tel["tainted"],
        "taint_reasons": tel["taint_reasons"],
        "abort_reason": tel["abort_reason"],
        "swap_delta_peak_mib": tel["swap_delta_peak_mib"],
        "cpu_temp_peak_c": tel["cpu_temp_peak_c"],
        "gpu_temp_peak_c": tel["gpu_temp_peak_c"],
        "gpu_power_draw_w_stats": tel["gpu_power_draw_w_stats"],
        "sustained_gpu_above_60w": tel["sustained_gpu_above_60w"],
        "cpu_clock_mhz_stats_all_cores": tel["cpu_clock_mhz_stats_all_cores"],
        "cpu_thermal_throttle_deltas": tel["cpu_thermal_throttle_deltas"],
        "nvml_power_glitch_samples": tel["nvml_power_glitch_samples"],
        "stderr_tail": (err or "").strip()[-240:],
    }


def _strip_tokens(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k != "gen_tokens"}


def _run_paged_attach_check(build: Path, tag: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{build / 'out'}:{GGML_DIR}"
    env["ZWAAN_BACKEND_DIR"] = str(GGML_DIR)
    p = subprocess.run([str(build / "test_zwaan_z72_paged_kv")], env=env, capture_output=True, text=True, timeout=120, check=False)
    lines = [ln for ln in (p.stdout or "").splitlines() if ("attach" in ln.lower() or "pass" in ln.lower() or "summary" in ln.lower())]
    return {"tag": tag, "exit_code": p.returncode, "highlights": lines[-8:]}


def main() -> int:
    ref_env = json.loads(REF_ENV_PATH.read_text(encoding="utf-8"))
    cells = [
        ("qwen25_05b_gpu_z7", MODELS / "qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf", "gpu", 99, 2048, 256, 128, None, None),
        ("qwen35_08b_gpu_z7", MODELS / "z4-validation/Qwen3.5-0.8B-Q4_0.gguf", "gpu", 99, 1024, 256, 64, None, None),
        ("olmoe_gpu_z7", MODELS / "z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf", "gpu", 99, 1024, 128, 64, None, None),
        ("olmoe_moe_cpu_z7", MODELS / "z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf", "moe-cpu", 99, 1024, 128, 64, None, None),
        ("olmoe_moecpu_lfu_512", MODELS / "z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf", "moe-cpu", 99, 512, 64, 64, ["--expert-cache", "lfu", "--expert-cache-slots", "512", "--expert-cache-cold"], None),
    ]
    report_cells = []
    for cid, model, mode, ngl, ctx, pp, gen, eargs, eenv in cells:
        print(f"[b2-ab] {cid}: A1 -> B1 -> A2...", file=sys.stderr, flush=True)
        a1 = _run_z5(f"{cid}_A1", BASE_BUILD, model, mode, ngl, ctx, pp, gen, eargs, eenv, ref_env)
        b1 = _run_z5(f"{cid}_B1", CAND_BUILD, model, mode, ngl, ctx, pp, gen, eargs, eenv, ref_env)
        a2 = _run_z5(f"{cid}_A2", BASE_BUILD, model, mode, ngl, ctx, pp, gen, eargs, eenv, ref_env)
        gate = evaluate_ab_gate([a1, a2], [b1])
        report_cells.append({
            "cell_id": cid,
            "gate": gate,
            "trials": [_strip_tokens(a1), _strip_tokens(b1), _strip_tokens(a2)],
        })
        print(f"[b2-ab]   {cid} -> {gate['verdict']} d_dec={gate['deltas']['decode_tok_s_delta_pct']}% d_pp={gate['deltas']['prefill_tok_s_delta_pct']}% tok_eq={gate['deltas']['token_parity_exact']} reasons={gate['reasons']}", file=sys.stderr, flush=True)

    # Z10B-22 PLE consumer-aware auto vs off check (intact 95C abort gate).
    print("[b2-ab] gemma4_e4b_ple_auto_vs_0...", file=sys.stderr, flush=True)
    e4b_off = _run_z5("e4b_ple_0", CAND_BUILD, MODELS / "gemma-4-E4B-it-Q4_K_M.gguf", "gpu", 21, 1024, 256, 64, None, {"ZWAAN_PLE_CONT": "0"}, ref_env)
    e4b_auto = _run_z5("e4b_ple_auto", CAND_BUILD, MODELS / "gemma-4-E4B-it-Q4_K_M.gguf", "gpu", 21, 1024, 256, 64, None, {"ZWAAN_PLE_CONT": "auto"}, ref_env)
    e4b_gate = evaluate_ab_gate([e4b_off], [e4b_auto])

    # Z10B-02 P4 prefix attach check.
    p4_base = _run_paged_attach_check(BASE_BUILD, "base_b9894d9c")
    p4_cand = _run_paged_attach_check(CAND_BUILD, "cand_65849de0")

    payload = {
        "schema_version": "zwaan.z10b.b2_stage4_ab.v1",
        "baseline_commit": "b9894d9c72d5bb536492a3b91015d87205f4bf1c",
        "candidate_commit": "65849de03248fb4bf02e215863e4da7686620466",
        "env_ref": "env_telemetry_final_dynamic_boost.json",
        "cells": report_cells,
        "z10b_22_ple_auto_vs_0": {
            "gate": e4b_gate,
            "trials": [_strip_tokens(e4b_off), _strip_tokens(e4b_auto)],
        },
        "z10b_02_p4_prefix_attach": {"base": p4_base, "cand": p4_cand},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[b2-ab] wrote {OUT_JSON}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
