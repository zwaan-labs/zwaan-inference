#!/usr/bin/env python3
"""Fixed-history teacher-forced numerical parity harness (John6666 methodology).

Source report:
  https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2

Stdlib-only. Never relaxes parity tolerances and never claims cache-only isolation
when execution paths (`hybrid_split_active`, `op_offload`, `last_sched_splits`) differ.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

JOHN6666_SOURCE_URL = (
    "https://discuss.huggingface.co/t/"
    "running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2"
)

# Exact recipe from John6666 section 2 (matches tools/validation/colab_z10f_qwen4_probes.py).
JOHN6666_SYNTHETIC_64: Tuple[int, ...] = tuple(100 + ((97 * i + 17) % 49900) for i in range(64))

# Intentional trailing spaces at the end of every sentence line (section 2).
JOHN6666_PASSAGE = (
    "On the first evening of our trip the train passed a small lake and stopped near the forest. "
    "We had planned to reach the coast before sunset, but the bridge was closed for repairs. "
    "At the next station a local guide gave us a map and showed us another route through the hills. "
    "The morning bus leaves at six. We packed the tent, checked the forecast, and set our alarm. "
)

# Verbatim 64-token English reference continuation from John6666 section 4 (Off baseline).
JOHN6666_REFERENCE_64: Tuple[int, ...] = (
    1165, 1220, 5106, 279, 9220, 506, 4097, 13,
    198, 4205, 8, 561, 5257, 10184, 1521, 279,
    21484, 4674, 310, 1436, 279, 21128, 13, 318,
    33, 8, 561, 5257, 557, 22000, 1521, 314,
    264, 7629, 13759, 13, 318, 34, 8, 561,
    5257, 11136, 383, 854, 13, 318, 35, 8,
    561, 5257, 1467, 524, 2842, 506, 279, 7803,
    13, 271, 33, 248044, 3710, 369, 279, 1822,
)

JOHN6666_OBSERVE_STEPS: Tuple[int, ...] = (0, 1, 4, 6, 7, 9, 13, 17, 30, 50, 52, 54, 63)


def id_hash(ids: Sequence[int]) -> str:
    """Short SHA-256 matching John6666's exact default Python JSON representation."""
    return hashlib.sha256(json.dumps(list(ids)).encode("utf-8")).hexdigest()[:12]


def argmax_finite(logits: Sequence[float]) -> int:
    best_id = 0
    best_val = -math.inf
    for idx, raw in enumerate(logits):
        v = float(raw)
        if not math.isnan(v) and v > best_val:
            best_val = v
            best_id = idx
    return best_id


def rank_of_token(logits: Sequence[float], token_id: int) -> int:
    """1-based rank of `token_id` by descending logit (ties broken by lower token ID)."""
    target = float(logits[token_id])
    better = 0
    for idx, raw in enumerate(logits):
        if idx == token_id:
            continue
        v = float(raw)
        if math.isnan(v):
            continue
        if v > target or (v == target and idx < token_id):
            better += 1
    return better + 1


def summarize_logits(logits: Sequence[float], top_k: int = 5) -> Dict[str, Any]:
    non_finite = sum(1 for x in logits if not math.isfinite(float(x)))
    k = max(1, min(int(top_k), len(logits)))
    # Deterministic tie-break: descending logit, ascending token ID.
    top_ids = heapq.nsmallest(
        k,
        range(len(logits)),
        key=lambda i: (math.isnan(float(logits[i])), -float(logits[i]), i),
    )
    top5 = [(int(i), float(logits[i])) for i in top_ids]
    greedy_id = argmax_finite(logits)
    margin = float(top5[0][1] - top5[1][1]) if len(top5) >= 2 else None
    return {
        "greedy_id": int(greedy_id),
        "top5": top5,
        "top1_top2_margin": margin,
        "non_finite_count": int(non_finite),
    }


def compare_step_logits(
    base_logits: Sequence[float],
    cand_logits: Sequence[float],
    *,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compare two logit vectors with mutual chosen-token scores and ranks."""
    b_sum = summarize_logits(base_logits, top_k=top_k)
    c_sum = summarize_logits(cand_logits, top_k=top_k)
    b_tok = int(b_sum["greedy_id"])
    c_tok = int(c_sum["greedy_id"])
    b_of_b = float(base_logits[b_tok])
    b_of_c = float(base_logits[c_tok])
    c_of_b = float(cand_logits[b_tok])
    c_of_c = float(cand_logits[c_tok])
    return {
        "base_greedy": b_tok,
        "cand_greedy": c_tok,
        "greedy_match": b_tok == c_tok,
        "base_top5": b_sum["top5"],
        "cand_top5": c_sum["top5"],
        "base_margin": b_sum["top1_top2_margin"],
        "cand_margin": c_sum["top1_top2_margin"],
        "base_score_of_base_choice": b_of_b,
        "base_score_of_cand_choice": b_of_c,
        "base_rank_of_cand_choice": rank_of_token(base_logits, c_tok),
        "base_logit_gap_vs_cand_choice": b_of_b - b_of_c,
        "cand_score_of_cand_choice": c_of_c,
        "cand_score_of_base_choice": c_of_b,
        "cand_rank_of_base_choice": rank_of_token(cand_logits, b_tok),
        "cand_logit_gap_vs_base_choice": c_of_c - c_of_b,
        "base_non_finite_count": b_sum["non_finite_count"],
        "cand_non_finite_count": c_sum["non_finite_count"],
    }


def detect_degenerate_repetition(tokens: Sequence[int], run_threshold: int = 16) -> Dict[str, Any]:
    """Flag degenerate single-token runs so repetition is never misread as a speedup."""
    if not tokens:
        return {
            "max_run_length": 0,
            "max_run_token": None,
            "unique_tokens": 0,
            "degenerate_repetition": False,
        }
    best_len = 1
    best_tok = int(tokens[0])
    cur_len = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_tok = int(tokens[i])
        else:
            cur_len = 1
    return {
        "max_run_length": int(best_len),
        "max_run_token": best_tok,
        "unique_tokens": len(set(int(t) for t in tokens)),
        "degenerate_repetition": best_len >= run_threshold,
    }


def parse_expert_cache_runtime_lines(stderr_text: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for line in stderr_text.splitlines():
        s = line.strip()
        if not s.startswith("{") or '"expert_cache_runtime"' not in s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "expert_cache_runtime":
            records.append(obj)
    return records


def assess_execution_path_isolation(base_meta: Dict[str, Any], cand_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Explicitly report when two runs do NOT isolate cache effects alone."""
    confounders: List[str] = []
    keys = (
        ("hybrid_split_active", "hybrid_split_active"),
        ("ec_active", "expert_cache_active"),
        ("prefill_sched_splits", "prefill_last_sched_splits"),
        ("decode_sched_splits", "decode_last_sched_splits"),
        ("compute_workspace_gpu_after_prefill", "compute_workspace_gpu_after_prefill"),
        ("compute_workspace_gpu_after_decode", "compute_workspace_gpu_after_decode"),
        ("op_offload_mode", "op_offload_mode"),
    )
    for key, label in keys:
        bv = base_meta.get(key)
        cv = cand_meta.get(key)
        if bv is not None and cv is not None and bv != cv:
            confounders.append(f"{label}:{bv}!={cv}")
    return {
        "execution_path_isolated": len(confounders) == 0,
        "confounding_factors": confounders,
    }


def _safe_exec_stats(ctx: Any) -> Dict[str, Any]:
    fn = getattr(ctx, "exec_stats", None)
    if callable(fn):
        try:
            return dict(fn())
        except Exception:
            return {}
    return {}


def run_teacher_forced_trial(
    ctx: Any,
    prompt_ids: Sequence[int],
    forced_continuation: Sequence[int],
    *,
    observe_steps: Iterable[int] = JOHN6666_OBSERVE_STEPS,
    capture_all_logits: bool = False,
) -> Dict[str, Any]:
    """Run one teacher-forced replay trial on `ctx` starting with `ctx.reset()`."""
    obs = set(int(x) for x in observe_steps)
    ctx.reset()
    ctx.prefill(list(prompt_ids))
    stats_after_prefill = _safe_exec_stats(ctx)

    choices: List[int] = []
    logits_choices: List[int] = []
    readback_mismatches: List[Dict[str, Any]] = []
    samples: Dict[str, Any] = {}
    captured_logits: Dict[int, List[float]] = {}
    stats_after_first_decode: Dict[str, Any] = {}

    for j, forced in enumerate(forced_continuation):
        choice = int(ctx.sample_greedy())
        choices.append(choice)
        need_logits = capture_all_logits or (j in obs)
        if need_logits:
            scores, generation = ctx.logits_view()
            l_choice = argmax_finite(scores)
            logits_choices.append(l_choice)
            if l_choice != choice:
                readback_mismatches.append(
                    {
                        "step": j,
                        "sample_greedy": choice,
                        "logits_view_argmax": l_choice,
                        "sample_greedy_logit": float(scores[choice]),
                        "logits_view_argmax_logit": float(scores[l_choice]),
                        "generation": int(generation),
                    }
                )
            if j in obs:
                summ = summarize_logits(scores, top_k=5)
                samples[str(j)] = {
                    "generation": int(generation),
                    "top5": summ["top5"],
                    "top1_top2_margin": summ["top1_top2_margin"],
                    "non_finite_count": summ["non_finite_count"],
                    "chosen": [choice, float(scores[choice])],
                    "forced": [int(forced), float(scores[int(forced)])] if int(forced) < len(scores) else None,
                    "logits_argmax": [l_choice, float(scores[l_choice])],
                }
            if capture_all_logits:
                captured_logits[j] = [float(x) for x in scores]
        else:
            logits_choices.append(choice)

        if j + 1 < len(forced_continuation):
            ctx.decode(int(forced), pos=len(prompt_ids) + j)
            if j == 0:
                stats_after_first_decode = _safe_exec_stats(ctx)

    stats_after_decode = _safe_exec_stats(ctx)
    mismatches = [j for j, t in enumerate(choices) if t != int(forced_continuation[j])]
    return {
        "input_hash": id_hash(prompt_ids),
        "forced_hash": id_hash(forced_continuation),
        "output_hash": id_hash(choices),
        "choices": choices,
        "mismatch_steps": mismatches,
        "first_diff_step": mismatches[0] if mismatches else None,
        "parity_pass": (len(mismatches) == 0 and len(readback_mismatches) == 0),
        "argmax_readback_mismatch_count": len(readback_mismatches),
        "argmax_readback_mismatches": readback_mismatches,
        "repetition": detect_degenerate_repetition(choices),
        "samples": samples,
        "exec_stats_after_prefill": stats_after_prefill,
        "exec_stats_after_first_decode": stats_after_first_decode,
        "exec_stats_after_decode": stats_after_decode,
        "_captured_logits": captured_logits,
    }


def evaluate_trial_pair(
    base_trial: Dict[str, Any],
    cand_trial: Dict[str, Any],
    *,
    base_meta: Optional[Dict[str, Any]] = None,
    cand_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare a candidate trial against a baseline trial without relaxing tolerances."""
    b_choices = base_trial["choices"]
    c_choices = cand_trial["choices"]
    n = min(len(b_choices), len(c_choices))
    mismatches = [i for i in range(n) if b_choices[i] != c_choices[i]]
    b_logits = base_trial.get("_captured_logits") or {}
    c_logits = cand_trial.get("_captured_logits") or {}
    step_comparisons: Dict[str, Any] = {}
    for step in sorted(set(b_logits.keys()) & set(c_logits.keys())):
        step_comparisons[str(step)] = compare_step_logits(b_logits[step], c_logits[step], top_k=5)

    b_pre = base_trial.get("exec_stats_after_prefill") or {}
    b_dec = base_trial.get("exec_stats_after_decode") or {}
    c_pre = cand_trial.get("exec_stats_after_prefill") or {}
    c_dec = cand_trial.get("exec_stats_after_decode") or {}
    eff_base_meta = dict(base_meta or {})
    eff_base_meta.setdefault("prefill_sched_splits", b_pre.get("last_sched_splits"))
    eff_base_meta.setdefault("decode_sched_splits", b_dec.get("last_sched_splits"))
    eff_base_meta.setdefault("compute_workspace_gpu_after_prefill", b_pre.get("compute_workspace_gpu"))
    eff_base_meta.setdefault("compute_workspace_gpu_after_decode", b_dec.get("compute_workspace_gpu"))
    eff_cand_meta = dict(cand_meta or {})
    eff_cand_meta.setdefault("prefill_sched_splits", c_pre.get("last_sched_splits"))
    eff_cand_meta.setdefault("decode_sched_splits", c_dec.get("last_sched_splits"))
    eff_cand_meta.setdefault("compute_workspace_gpu_after_prefill", c_pre.get("compute_workspace_gpu"))
    eff_cand_meta.setdefault("compute_workspace_gpu_after_decode", c_dec.get("compute_workspace_gpu"))
    iso = assess_execution_path_isolation(eff_base_meta, eff_cand_meta)
    readback_errs = int(base_trial.get("argmax_readback_mismatch_count", 0)) + int(
        cand_trial.get("argmax_readback_mismatch_count", 0)
    )
    return {
        "first_diff_step": mismatches[0] if mismatches else None,
        "mismatch_steps": mismatches,
        "parity_pass": (len(mismatches) == 0 and readback_errs == 0 and len(b_choices) == len(c_choices)),
        "argmax_readback_mismatch_count": readback_errs,
        "execution_path_isolated": iso["execution_path_isolated"],
        "confounding_factors": iso["confounding_factors"],
        "step_logit_comparisons": step_comparisons,
    }


def _strip_internal_logits(trial: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in trial.items() if not k.startswith("_")}


def run_lifecycle_matrix(
    model: Any,
    prompt_ids: Sequence[int],
    forced_continuation: Sequence[int],
    *,
    n_ctx: int = 2048,
    n_ubatch: int = 512,
    n_threads: int = 4,
    kv_type: str = "f16",
    kv_offload: bool = True,
    flash_attn: bool = True,
    reuses: int = 3,
    observe_steps: Iterable[int] = JOHN6666_OBSERVE_STEPS,
    capture_all_logits: bool = False,
) -> Dict[str, Any]:
    """Execute A_fresh, A_reuse_1..R, B_fresh, C_fresh lifecycle matrix on one loaded model."""
    rows: List[Tuple[str, Dict[str, Any]]] = []
    ctx_kwargs = {
        "n_ctx": int(n_ctx),
        "n_ubatch": int(min(n_ubatch, n_ctx)),
        "n_threads": int(n_threads),
        "kv_type": kv_type,
        "kv_offload": bool(kv_offload),
        "flash_attn": bool(flash_attn),
    }
    with model.create_context(**ctx_kwargs) as ctx_a:
        rows.append((
            "A_fresh",
            run_teacher_forced_trial(
                ctx_a, prompt_ids, forced_continuation,
                observe_steps=observe_steps, capture_all_logits=capture_all_logits,
            ),
        ))
        for r_idx in range(1, reuses + 1):
            rows.append((
                f"A_reuse_{r_idx}",
                run_teacher_forced_trial(
                    ctx_a, prompt_ids, forced_continuation,
                    observe_steps=observe_steps, capture_all_logits=capture_all_logits,
                ),
            ))
    for label in ("B_fresh", "C_fresh"):
        with model.create_context(**ctx_kwargs) as ctx_x:
            rows.append((
                label,
                run_teacher_forced_trial(
                    ctx_x, prompt_ids, forced_continuation,
                    observe_steps=observe_steps, capture_all_logits=capture_all_logits,
                ),
            ))

    base_label, base_trial = rows[0]
    trials_out = []
    for label, tr in rows:
        cmp_a = evaluate_trial_pair(base_trial, tr)
        trials_out.append(
            {
                "label": label,
                "vs_A_fresh_first_diff": cmp_a["first_diff_step"],
                "vs_A_fresh_mismatch_steps": cmp_a["mismatch_steps"],
                "vs_A_fresh_parity_pass": cmp_a["parity_pass"],
                **_strip_internal_logits(tr),
            }
        )
    return {
        "source_url": JOHN6666_SOURCE_URL,
        "baseline_label": base_label,
        "n_ctx": int(n_ctx),
        "input_hash": id_hash(prompt_ids),
        "forced_hash": id_hash(forced_continuation),
        "trials": trials_out,
    }


def _resolve_prompt_and_forced(
    model: Any, preset: str, n_prompt: int, n_gen: int
) -> Tuple[List[int], List[int]]:
    vocab = int(model.info().vocab_size)
    if preset == "english-ref":
        ids = model.tokenize(JOHN6666_PASSAGE * 2, add_special=False)[:n_prompt]
        if len(ids) < n_prompt:
            raise ValueError(f"Expected {n_prompt} English prompt tokens, got {len(ids)}")
        if all(t < vocab for t in JOHN6666_REFERENCE_64) and n_gen <= len(JOHN6666_REFERENCE_64):
            return list(ids), list(JOHN6666_REFERENCE_64[:n_gen])
        # Fallback for smaller test models whose vocab cannot hold Qwen4 token IDs.
        forced = [int(t) for t in ids[:n_gen]]
        while len(forced) < n_gen:
            forced.extend(ids[: n_gen - len(forced)])
        return list(ids), forced[:n_gen]
    # synthetic-64
    vlim = max(128, min(vocab, 50000))
    prompt = [100 + ((97 * i + 17) % (vlim - 100)) for i in range(n_prompt)]
    with model.create_context(n_ctx=max(512, n_prompt + n_gen + 16), n_threads=2, kv_offload=False) as ctx:
        ctx.reset()
        ctx.prefill(prompt)
        forced: List[int] = []
        tok = int(ctx.sample_greedy())
        forced.append(tok)
        for j in range(1, n_gen):
            ctx.decode(tok, pos=len(prompt) + j - 1)
            tok = int(ctx.sample_greedy())
            forced.append(tok)
    return prompt, forced


def _run_worker(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from zwaan import NativeEngine

    with NativeEngine(quiet_logs=False, enable_timing=True) as eng:
        with eng.load_model(args.model, n_gpu_layers=args.n_gpu_layers, n_cpu_moe=args.n_cpu_moe) as model:
            prompt, forced = _resolve_prompt_and_forced(model, args.preset, args.n_prompt, args.n_gen)
            obs = [s for s in JOHN6666_OBSERVE_STEPS if s < len(forced)]
            report = run_lifecycle_matrix(
                model,
                prompt,
                forced,
                n_ctx=args.n_ctx,
                n_ubatch=args.n_ubatch,
                n_threads=args.n_threads,
                kv_type=args.kv_type,
                kv_offload=not args.no_kv_offload,
                flash_attn=not args.no_flash_attn,
                reuses=args.reuses,
                observe_steps=obs,
                capture_all_logits=args.capture_all_logits,
            )
            report["env"] = {
                "ZWAAN_EXPERT_CACHE_MODE": os.environ.get("ZWAAN_EXPERT_CACHE_MODE"),
                "ZWAAN_EXPERT_CACHE_SLOTS": os.environ.get("ZWAAN_EXPERT_CACHE_SLOTS"),
                "ZWAAN_CPU_REPACK": os.environ.get("ZWAAN_CPU_REPACK"),
                "ZWAAN_SCHED_OP_OFFLOAD": os.environ.get("ZWAAN_SCHED_OP_OFFLOAD"),
            }
            print(json.dumps(report, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="John6666 fixed-history teacher-forced replay harness")
    ap.add_argument("--model", required=True, help="Path to GGUF model (first shard if split)")
    ap.add_argument("--preset", choices=("english-ref", "synthetic-64"), default="english-ref")
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--n-ubatch", type=int, default=512)
    ap.add_argument("--n-prompt", type=int, default=64)
    ap.add_argument("--n-gen", type=int, default=64)
    ap.add_argument("--n-threads", type=int, default=4)
    ap.add_argument("--n-gpu-layers", type=int, default=0)
    ap.add_argument("--n-cpu-moe", type=int, default=-1)
    ap.add_argument("--kv-type", default="f16")
    ap.add_argument("--no-kv-offload", action="store_true")
    ap.add_argument("--no-flash-attn", action="store_true")
    ap.add_argument("--reuses", type=int, default=3)
    ap.add_argument("--capture-all-logits", action="store_true")
    ap.add_argument("--compare-modes", action="store_true", help="Spawn isolated subprocesses for off vs lfu")
    ap.add_argument("--lfu-slots", type=int, default=2048)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args._worker or not args.compare_modes:
        return _run_worker(args)

    mode_specs = [
        ("off", {"ZWAAN_EXPERT_CACHE_MODE": "off", "ZWAAN_EXPERT_CACHE_SLOTS": "0", "ZWAAN_SPLIT_TIMERS": "1"}),
        ("lfu", {"ZWAAN_EXPERT_CACHE_MODE": "lfu", "ZWAAN_EXPERT_CACHE_SLOTS": str(args.lfu_slots), "ZWAAN_SPLIT_TIMERS": "1"}),
    ]
    results: Dict[str, Any] = {}
    for mode_name, extra_env in mode_specs:
        env = os.environ.copy()
        env.update(extra_env)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--_worker",
            "--model", args.model,
            "--preset", args.preset,
            "--n-ctx", str(args.n_ctx),
            "--n-ubatch", str(args.n_ubatch),
            "--n-prompt", str(args.n_prompt),
            "--n-gen", str(args.n_gen),
            "--n-threads", str(args.n_threads),
            "--n-gpu-layers", str(args.n_gpu_layers),
            "--n-cpu-moe", str(args.n_cpu_moe),
            "--kv-type", args.kv_type,
            "--reuses", str(args.reuses),
        ]
        if args.no_kv_offload:
            cmd.append("--no-kv-offload")
        if args.no_flash_attn:
            cmd.append("--no-flash-attn")
        if args.capture_all_logits:
            cmd.append("--capture-all-logits")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout)
        payload["expert_cache_runtime"] = parse_expert_cache_runtime_lines(proc.stderr)
        results[mode_name] = payload

    off_rt = (results["off"]["expert_cache_runtime"] or [{}])[-1]
    lfu_rt = (results["lfu"]["expert_cache_runtime"] or [{}])[-1]
    iso = assess_execution_path_isolation(
        {"hybrid_split_active": off_rt.get("hybrid_split_active"), "ec_active": off_rt.get("active")},
        {"hybrid_split_active": lfu_rt.get("hybrid_split_active"), "ec_active": lfu_rt.get("active")},
    )
    summary = {
        "source_url": JOHN6666_SOURCE_URL,
        "isolation": iso,
        "modes": results,
    }
    text = json.dumps(summary, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
