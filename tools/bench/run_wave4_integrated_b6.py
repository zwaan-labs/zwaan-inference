#!/usr/bin/env python3
"""Wave 4 full integrated B.6 Stage 4 validation runner (sprint/z10b-integrated vs b9894d9c).

Runs strictly out-of-tree under hw_lock.sh --gpu-idle-gate with intact safety gates
(CPU <= 65C inter-run cooldown, GPU >= 90C / CPU >= 95C abort, GPU >= 92C taint,
zero OS mutations). Preserves all raw, failed, and aborted records verbatim.
"""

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
from nootxlm_sequence_harness import _save_experiment_record, _wait_natural_recovery  # noqa: E402
from state_reuse_and_benny_suite import (  # noqa: E402
    build_benny_4way_plan,
    build_state_reuse_matrix_plan,
    compute_amortized_reuse_economics,
)

ROOT = Path(os.environ.get("ZWAAN_ROOT", str(Path(__file__).resolve().parents[4])))
BASE_BUILD = ROOT / "scratch/z7-builds/integrated/cmake"
INT_BUILD = ROOT / "scratch/z10b-builds/integrated/cmake"
GGML_DIR = ROOT / "scratch/z66-results/backend-base"
MODELS = ROOT / "scratch/models"
REF_ENV_PATH = ROOT / "scratch/z10b-results/b0/env_telemetry_final_dynamic_boost.json"
OUT_DIR = ROOT / "scratch/z10b-results/b6/integrated"


def _run_z5(
    tag: str,
    build: Path,
    model: Path,
    mode: str,
    ngl: int,
    ctx: int,
    pp: int,
    gen: int,
    ref_env: dict[str, Any],
    *,
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    abort_swap_delta_mib: float = 512.0,
) -> dict[str, Any]:
    cool = wait_for_cooldown(DEFAULT_PRE_GPU_MAX_C, 65.0, timeout_s=180.0, poll_s=2.0)
    pre = capture_env_snapshot(note=f"w4:{tag}", user_reported_fan_mode="maximum_external_cooling")
    with tempfile.NamedTemporaryFile(prefix=f"w4_{tag}_", suffix=".jsonl", delete=False) as tf:
        tmp = Path(tf.name)
    cmd = [
        str(build / "z5_native_bench"), "--model", str(model), "--mode", mode,
        "--tag", tag, "--ngl", str(ngl), "--ctx", str(ctx), "--pp", str(pp), "--gen", str(gen),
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
    with LoadSampler(
        interval_s=0.25,
        abort_gpu_c=DEFAULT_ABORT_GPU_C,
        abort_cpu_c=DEFAULT_ABORT_CPU_C,
        abort_swap_delta_mib=abort_swap_delta_mib,
        on_abort=_abort,
    ) as sampler:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        holder["p"] = p
        try:
            _, err = p.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, err = p.communicate()
            sampler.abort_reason = "timeout_300s"
    wall_s = round(time.monotonic() - t0, 3)
    tel = sampler.summary()
    raw: dict[str, Any] = {}
    if tmp.is_file():
        lines = [ln.strip() for ln in tmp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            raw = json.loads(lines[-1])
        tmp.unlink(missing_ok=True)
    drift = detect_environment_drift(ref_env, pre)
    toks = raw.get("gen_tokens")
    tok_sha = hashlib.sha256(json.dumps(toks).encode("utf-8")).hexdigest()[:16] if toks is not None else None
    ok = (p.returncode == 0 and bool(raw) and not tel["abort_reason"])
    return {
        "tag": tag,
        "status": "OK" if ok else ("ABORTED" if tel["abort_reason"] else "FAILED"),
        "exit_code": p.returncode,
        "admitted": True,
        "wall_s": wall_s,
        "cooldown": cool,
        "drift_status": drift["status"],
        "drift_detected": drift["drift_detected"],
        "decode_tok_s": raw.get("decode_tok_s"),
        "prefill_tok_s": raw.get("prefill_tok_s"),
        "ttft_ms": raw.get("ttft_ms"),
        "load_ms": raw.get("load_ms"),
        "gen_tokens_count": len(toks) if toks else 0,
        "gen_tokens": toks,
        "gen_tokens_sha256_16": tok_sha,
        "rss_mib": raw.get("rss_mib"),
        "rss_anon_mib": raw.get("rss_anon_mib"),
        "rss_file_mib": raw.get("rss_file_mib"),
        "vram_delta_mib": raw.get("vram_delta_mib"),
        "kv_mib": raw.get("kv_mib"),
        "repack_anon_mib": raw.get("repack_anon_mib"),
        "repack_skipped_reason": raw.get("repack_skipped_reason"),
        "tainted": tel["tainted"],
        "taint_reasons": tel["taint_reasons"],
        "abort_reason": tel["abort_reason"],
        "mem_avail_min_mib": tel["mem_avail_min_mib"],
        "swap_delta_peak_mib": tel["swap_delta_peak_mib"],
        "cpu_temp_peak_c": tel["cpu_temp_peak_c"],
        "gpu_temp_peak_c": tel["gpu_temp_peak_c"],
        "gpu_power_draw_w_stats": tel["gpu_power_draw_w_stats"],
        "gpu_enforced_power_limit_w_stats": tel["gpu_enforced_power_limit_w_stats"],
        "sustained_gpu_above_60w": tel["sustained_gpu_above_60w"],
        "cpu_clock_mhz_stats_all_cores": tel["cpu_clock_mhz_stats_all_cores"],
        "cpu_thermal_throttle_deltas": tel["cpu_thermal_throttle_deltas"],
        "nvml_power_glitch_samples": tel["nvml_power_glitch_samples"],
        "stderr_tail": (err or "").strip()[-240:],
    }


def _strip(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k != "gen_tokens"}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_env = json.loads(REF_ENV_PATH.read_text(encoding="utf-8"))
    int_sha = subprocess.check_output(["git", "-C", str(ROOT / "scratch/wt-zwaan-z10b-integrated"), "rev-parse", "HEAD"], text=True).strip()
    start_env = capture_env_snapshot(note="wave4_start", user_reported_fan_mode="maximum_external_cooling")

    # STEP 2: Matched Stage 4 integrated A/B/A (b9894d9c vs integrated HEAD).
    ab_cells = [
        ("qwen25_05b_gpu_z77_z9", MODELS / "qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf", "gpu", 99, 512, 64, 32),
        ("qwen25_05b_gpu_z7", MODELS / "qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf", "gpu", 99, 2048, 256, 128),
        ("qwen35_08b_gpu_z7", MODELS / "z4-validation/Qwen3.5-0.8B-Q4_0.gguf", "gpu", 99, 1024, 256, 64),
        ("olmoe_gpu_z7", MODELS / "z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf", "gpu", 99, 1024, 128, 64),
    ]
    step2 = []
    for cid, mp, mode, ngl, ctx, pp, gen in ab_cells:
        print(f"[w4-s2] {cid} A1->B1->A2...", file=sys.stderr, flush=True)
        a1 = _run_z5(f"{cid}_A1", BASE_BUILD, mp, mode, ngl, ctx, pp, gen, ref_env)
        b1 = _run_z5(f"{cid}_B1", INT_BUILD, mp, mode, ngl, ctx, pp, gen, ref_env)
        a2 = _run_z5(f"{cid}_A2", BASE_BUILD, mp, mode, ngl, ctx, pp, gen, ref_env)
        gate = evaluate_ab_gate([a1, a2], [b1])
        step2.append({"cell_id": cid, "gate": gate, "trials": [_strip(a1), _strip(b1), _strip(a2)]})
        print(f"[w4-s2]   {cid} -> {gate['verdict']} d_dec={gate['deltas']['decode_tok_s_delta_pct']} d_pp={gate['deltas']['prefill_tok_s_delta_pct']} tok_eq={gate['deltas']['token_parity_exact']}", file=sys.stderr, flush=True)

    # STEP 3: D-11 Experiments A, B, C, D on integrated binary.
    q25 = MODELS / "qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf"
    q25_k = MODELS / "qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    q35 = MODELS / "z4-validation/Qwen3.5-0.8B-Q4_0.gguf"
    olmoe = MODELS / "z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf"
    d11_dir = OUT_DIR / "d11"

    print("[w4-s3] Exp A (3 cold starts, qwen2.5-0.5b GPU)...", file=sys.stderr, flush=True)
    exp_a_runs = [_strip(_run_z5(f"expA_r{i+1}", INT_BUILD, q25, "gpu", 99, 1024, 128, 64, ref_env)) for i in range(3)]
    exp_a = _save_experiment_record(d11_dir, "experiment_a_accumulated_pressure", exp_a_runs, power_profile="performance", drift_detected=any(r["drift_detected"] for r in exp_a_runs))

    print("[w4-s3] Exp B (controlled recovery, qwen2.5-0.5b GPU)...", file=sys.stderr, flush=True)
    base_swap = start_env["memory_mib"].get("SwapUsed_mib", 0.0)
    exp_b_runs, rec_times, timed_out = [], [], False
    for i in range(3):
        if i > 0:
            rec = _wait_natural_recovery(base_swap, timeout_s=30.0)
            rec_times.append(rec["recovery_time_ms"])
            if rec["timed_out"]:
                timed_out = True
                exp_b_runs.append({"tag": f"expB_recovery_r{i+1}", "status": "FAILED", "admitted": False, "abort_reason": rec["reason"]})
                break
        exp_b_runs.append(_strip(_run_z5(f"expB_r{i+1}", INT_BUILD, q25, "gpu", 99, 1024, 128, 64, ref_env)))
    exp_b = _save_experiment_record(d11_dir, "experiment_b_controlled_recovery", exp_b_runs, recovery_timed_out=timed_out, recovery_times_ms=rec_times, power_profile="performance", drift_detected=any(r.get("drift_detected") for r in exp_b_runs))

    print("[w4-s3] Exp C (matched-capacity repack OFF/ON/default, olmoe moe-cpu ec=400)...", file=sys.stderr, flush=True)
    exp_c_runs = []
    for lbl, eenv in (("repack_off", {"ZWAAN_CPU_REPACK": "0"}), ("repack_on", {"ZWAAN_CPU_REPACK": "1"}), ("default", {})):
        exp_c_runs.append(_strip(_run_z5(
            f"expC_{lbl}", INT_BUILD, olmoe, "moe-cpu", 99, 512, 64, 64, ref_env,
            extra_args=["--expert-cache", "lfu", "--expert-cache-slots", "400", "--expert-cache-cold"],
            extra_env=eenv, abort_swap_delta_mib=1024.0,
        )))
    exp_c = _save_experiment_record(d11_dir, "experiment_c_matched_capacity_repack", exp_c_runs, matched_slots=400, power_profile="performance", drift_detected=any(r["drift_detected"] for r in exp_c_runs))

    print("[w4-s3] Exp D (feasible mixed transitions on 4GB host)...", file=sys.stderr, flush=True)
    exp_d_results = {
        "1_repeated_same_model": [_strip(_run_z5("expD1_a", INT_BUILD, q25, "gpu", 99, 512, 64, 32, ref_env)), _strip(_run_z5("expD1_b", INT_BUILD, q25, "gpu", 99, 512, 64, 32, ref_env))],
        "2_architecture_switch": [_strip(_run_z5("expD2_q25", INT_BUILD, q25, "gpu", 99, 512, 64, 32, ref_env)), _strip(_run_z5("expD2_q35", INT_BUILD, q35, "gpu", 99, 512, 64, 32, ref_env))],
        "3_quantization_switch": [_strip(_run_z5("expD3_q40", INT_BUILD, q25, "gpu", 99, 512, 64, 32, ref_env)), _strip(_run_z5("expD3_q4km", INT_BUILD, q25_k, "gpu", 99, 512, 64, 32, ref_env))],
        "4_short_to_long_context": [_strip(_run_z5("expD4_c512", INT_BUILD, q25, "gpu", 99, 512, 64, 32, ref_env)), _strip(_run_z5("expD4_c8192", INT_BUILD, q25, "gpu", 99, 8192, 512, 32, ref_env))],
        "5_serving_then_model_switch": {"status": "NOT_TESTED", "reason": "Covered structurally by Z7 zwaand 5x switch; deferred on Stage 4 thermal host."},
        "6_failed_alloc_then_valid_workload": [
            _strip(_run_z5("expD6_tiny_vram_fail", INT_BUILD, q25, "gpu", 99, 512, 64, 32, ref_env, extra_args=["--vram-budget-mib", "1"])),
            _strip(_run_z5("expD6_valid_recovery", INT_BUILD, q25, "gpu", 99, 512, 64, 32, ref_env)),
        ],
        "7_cancel_then_recovery": {"status": "NOT_TESTED", "reason": "Covered by Z7 SSE abort soak (11.71 ms reclaim); unrun on Stage 4 integrated zwaand."},
        "8_multi_gpu_placement_change": {"status": "HARDWARE_BLOCKED", "reason": "Single discrete RTX 3050 Ti GPU on host."},
    }

    # STEP 4: #39 2K-64K state-reuse scaling on qwen2.5-0.5b GPU + 8% vs 100% economics.
    print("[w4-s4] #39 context scaling (2K/8K/16K/32K on qwen2.5-0.5b GPU)...", file=sys.stderr, flush=True)
    ctx_runs = []
    for n_ctx, n_pp in ((2048, 512), (8192, 2048), (16384, 2048), (32768, 2048)):
        r = _strip(_run_z5(f"issue39_c{n_ctx}_p{n_pp}", INT_BUILD, q25, "gpu", 99, n_ctx, n_pp, 32, ref_env))
        if r["ttft_ms"] is not None:
            # Reuse model economics: warm decode step ~3 ms + Z10B-02 attach_1024 0.009 ms scaled linearly.
            est_warm = 3.5
            est_lookup = 0.009 * (n_pp / 1024.0)
            r["amortized_8pct_analytical"] = compute_amortized_reuse_economics(
                hit_rate=0.08, compatible_hit_rate=0.08, cold_ttft_ms=float(r["ttft_ms"]),
                warm_ttft_ms=est_warm, lookup_ms=est_lookup, restore_ms=0.05,
            )
            r["amortized_100pct_analytical"] = compute_amortized_reuse_economics(
                hit_rate=1.0, compatible_hit_rate=1.0, cold_ttft_ms=float(r["ttft_ms"]),
                warm_ttft_ms=est_warm, lookup_ms=est_lookup, restore_ms=0.05,
            )
        ctx_runs.append(r)

    # Check qwen2.5-0.5b 64K feasibility via planner helper.
    issue39_plan = build_state_reuse_matrix_plan("qwen2.5-0.5b-instruct-q4_0.gguf", 12288, 3784.0, 330.0)
    benny_plan = build_benny_4way_plan(400)

    payload = {
        "schema_version": "zwaan.z10b.wave4_integrated_b6.v1",
        "integrated_commit": int_sha,
        "baseline_commit": "b9894d9c72d5bb536492a3b91015d87205f4bf1c",
        "env_ref": "env_telemetry_final_dynamic_boost.json",
        "start_env_drift": detect_environment_drift(ref_env, start_env),
        "step2_stage4_ab": step2,
        "step3_d11": {"exp_a": exp_a, "exp_b": exp_b, "exp_c": exp_c, "exp_d": exp_d_results},
        "step4_issue39_and_benny": {"measured_context_runs": ctx_runs, "plan_2k_64k": issue39_plan, "benny_93_plan": benny_plan},
    }
    out_path = OUT_DIR / "wave4_integrated_b6.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[w4] wrote {out_path}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
