#!/usr/bin/env python3
"""Phase S1 Colab SM75 validation driver (prep harness; DO NOT launch without S0 verification).

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`,
`zero_competitor_claims: true`). `100 tok/s` is a research target only.
Supports selectable modes: ablation_parity, ud35_matched, companions_real, adaptive_matrix, muse_glimmer.
Enforces <=20.00 CU closure ceiling, per-session CU/time caps, incremental JSONL streaming,
and guaranteed finally teardown + cu_accounting.json emission.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab_z10f_phase_d_spec import _link_ext_bin  # noqa: E402
from colab_z10f_qwen4_probes import compare_greedy_tokens  # noqa: E402
from colab_z10f_qwen4_t4 import COLAB_HIGH_RAM_FLAG, _run_llama_ref_row, _run_z5_metrics, check_preflight_capacity  # noqa: E402
from colab_z10f_real_models import _sha256_file, _strip_tokens, _write_atomic  # noqa: E402
from colab_z10f_s1_manifests import (  # noqa: E402
    ABLATION_S1_GROUPS, COLAB_ENV_META, DEFAULT_MAX_CU_SESSION, DEFAULT_MAX_WAIT_S,
    DEFAULT_PRIOR_CU_SPENT, DEFAULT_UD35_KEYS, DETERMINISTIC_EVAL_PROMPTS, MUSE_GLIMMER_PIN,
    QWEN4_UD35_VARIANTS, S1_COMPANION_PAIRS, S1_MODES, S1_WORKLOADS, TOTAL_CLOSURE_CU_CEILING,
    check_deterministic_eval, validate_budget, validate_result_record,
)
from colab_z10f_s1_probes import (  # noqa: E402
    S1_PROBE_CPP, _emit_hb, build_llama_ref_once, collect_build_fingerprint,
    download_pinned_file, extract_batch_metrics, parse_expert_cache_runtime_stderr,
    parse_layer_trace_diff, parse_repack_runtime_stderr, parse_s1_rows,
    parse_split_timers_stderr, parse_z4k_kernel_runtime_stderr,
    run_cmd_with_output_hb, run_subproc_with_file_hb, summarize_matched_context,
    verify_cpu_repack_oracle_proof, verify_hybrid_split_proof,
)
from colab_z10f_s2_modes import (  # noqa: E402
    ASAN_TARGETS, RELEASE_GPU_TARGETS, TSAN_TARGETS,
    run_mode_gemma4_26b, run_mode_release_gpu_tests, run_mode_s2_diag, run_mode_sanitizer_gate,
)
from colab_z10f_s1_manifests import GEMMA4_26B_PIN  # noqa: E402

RESULT_FILENAME = "s1_result.json"
ROWS_FILENAME = "s1_rows.jsonl"
LOG_FILENAME = "s1_run.log"
SUBPROC_TIMEOUT_S = 600
HOST_HB_STALL_S = 660
TRACE_LABELS: tuple[tuple[str, str, str, str, str], ...] = (
    ("mono_fa1", "off", "0", "0", "1"),
    ("mono_fa0", "off", "0", "0", "0"),
    ("ec_split1_fa1", "lfu", "2048", "1", "1"),
    ("ec_split1_fa0", "lfu", "2048", "1", "0"),
)
UPLOAD_MODULES: tuple[str, ...] = (
    "colab_z10b_worker.py", "colab_z10f_real_models.py", "colab_z10f_ref_parity.py",
    "colab_z10f_wave3.py", "colab_z10f_qwen4_probes.py", "colab_z10f_qwen4_t4.py",
    "colab_z10f_phase_d_bench.py", "colab_z10f_phase_d_spec.py",
    "colab_z10f_s1_manifests.py", "colab_z10f_s1_probe_src.py",
    "colab_z10f_s1_probes.py", "colab_z10f_s2_modes.py", "colab_z10f_s1_spec_ud35.py",
)


def check_active_sessions_for_conflict(
    sessions_output: str, target_session: str, *, allow_existing_target: bool = False,
) -> list[str]:
    text = (sessions_output or "").strip()
    if not text or "no active sessions" in text.lower():
        return [f"{target_session}(missing_for_reuse)"] if allow_existing_target else []
    conflicts: list[str] = []
    saw_target = False
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith(("---", "===", "Session", "NAME", "ID")):
            continue
        if ln.lower().startswith("no active"):
            continue
        tok = ln.split()[0].strip("[]")
        if tok != target_session:
            conflicts.append(tok)
        else:
            saw_target = True
            if not allow_existing_target:
                conflicts.append(f"{tok}(already_active)")
    if allow_existing_target and not saw_target and not conflicts:
        conflicts.append(f"{target_session}(missing_for_reuse)")
    return conflicts


def classify_ablation_status(
    ablation_rc: dict[str, Any],
    hybrid_split_proof: dict[str, Any] | None = None,
    layer_trace_rc: dict[str, Any] | None = None,
    repack_proof: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    passed = [k for k, v in ablation_rc.items() if v == 0]
    failed = [k for k, v in ablation_rc.items() if v != 0]
    unproved = [k for k, v in (hybrid_split_proof or {}).items() if not (v or {}).get("proved")]
    unproved_rp = [k for k, v in (repack_proof or {}).items() if not (v or {}).get("proved")]
    failed_traces = [k for k, v in (layer_trace_rc or {}).items() if v != 0]
    if not ablation_rc or not passed:
        overall = "FAIL"
    elif not failed and not unproved and not unproved_rp and not failed_traces:
        overall = "PASS"
    else:
        overall = "PARTIAL"
    return overall, {
        "passed_groups": passed, "failed_groups": failed,
        "unproved_hybrid_splits": unproved, "unproved_repack_oracles": unproved_rp,
        "failed_traces": failed_traces,
    }


def classify_companions_status(pairs_meta: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    passed_pairs: list[str] = []
    partial_pairs: list[str] = []
    failed_pairs: list[str] = []
    for pk, pdata in pairs_meta.items():
        rcs = pdata.get("rcs") or {}
        load_fails = int(pdata.get("load_fails", 0) or 0)
        fatals = int(pdata.get("fatals", 0) or 0)
        unexp_fails = int(pdata.get("unexpected_run_failures", 0) or 0)
        parity_mm = int(pdata.get("parity_mismatches", 0) or 0)
        if pdata.get("status") == "DOWNLOAD_FAILED" or not rcs or all(v != 0 for v in rcs.values()) or (load_fails > 0 and not any(v == 0 for v in rcs.values())):
            failed_pairs.append(pk)
        elif all(v == 0 for v in rcs.values()) and load_fails == 0 and fatals == 0 and unexp_fails == 0 and parity_mm == 0:
            passed_pairs.append(pk)
        else:
            partial_pairs.append(pk)
    if not pairs_meta or len(failed_pairs) == len(pairs_meta):
        overall = "FAIL"
    elif len(passed_pairs) == len(pairs_meta):
        overall = "PASS"
    else:
        overall = "PARTIAL"
    return overall, {"passed_pairs": passed_pairs, "partial_pairs": partial_pairs, "failed_pairs": failed_pairs}


def classify_ud35_status(variants: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    passed_v: list[str] = []
    partial_v: list[str] = []
    failed_v: list[str] = []
    for vk, vrec in variants.items():
        ctxs = vrec.get("contexts") or []
        if vrec.get("status") == "DOWNLOAD_FAILED" or not ctxs:
            failed_v.append(vk)
            continue
        ok_runs = 0
        all_ok = True
        for c in ctxs:
            zw_c = ((c.get("zwaan") or {}).get("cold") or {}).get("status") == "OK"
            zw_w = ((c.get("zwaan") or {}).get("warm") or {}).get("status") == "OK"
            ll_0 = ((c.get("llama_ref") or {}).get("op_offload_0") or {}).get("status") == "OK"
            ll_1 = ((c.get("llama_ref") or {}).get("op_offload_1") or {}).get("status") == "OK"
            ok_runs += sum(1 for fl in (zw_c, zw_w, ll_0, ll_1) if fl)
            if not (zw_c and zw_w and ll_0 and ll_1):
                all_ok = False
        evals = vrec.get("task_evals") or []
        evals_ok = bool(evals) and all(e.get("rc") == 0 for e in evals)
        if ok_runs == 0:
            failed_v.append(vk)
        elif all_ok and evals_ok:
            passed_v.append(vk)
        else:
            partial_v.append(vk)
    if not variants or len(failed_v) == len(variants):
        overall = "FAIL"
    elif len(passed_v) == len(variants):
        overall = "PASS"
    else:
        overall = "PARTIAL"
    return overall, {"passed_variants": passed_v, "partial_variants": partial_v, "failed_variants": failed_v}


def _link_cached_shard(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        os.symlink(src, dst)


def _download_variant(
    variant_key: str, target_dir: Path, *,
    hb_path: Path | None = None, hb_prefix: str = "", shared_cache_dir: Path | None = None,
) -> tuple[Path | None, list[dict[str, Any]]]:
    v = QWEN4_UD35_VARIANTS[variant_key]
    meta: list[dict[str, Any]] = []
    first: Path | None = None
    for idx, sh in enumerate(v["shards"]):
        exp_sha = sh.get("expected_sha256")
        cache_p = (shared_cache_dir / f"{exp_sha}.gguf") if (shared_cache_dir is not None and exp_sha) else None
        dst = target_dir / sh["filename"]
        if cache_p is not None and cache_p.is_file() and cache_p.stat().st_size == sh["size_bytes"]:
            _link_cached_shard(cache_p, dst)
            info = {
                "status": "OK", "path": str(dst), "repo": v["repo"], "rev": v["rev"],
                "size_bytes": sh["size_bytes"], "expected_size_bytes": sh["size_bytes"], "size_match": True,
                "sha256": exp_sha, "expected_sha256": exp_sha, "sha256_match": True, "cache_hit": True,
            }
            if hb_prefix:
                _emit_hb(hb_path, f"{hb_prefix}_s{idx + 1}:cache_hit", bytes=sh["size_bytes"])
        else:
            spec = {"repo": v["repo"], "rev": v["rev"], **sh}
            phase = f"{hb_prefix}_s{idx + 1}" if hb_prefix else ""
            info = download_pinned_file(spec, target_dir, timeout=900, hb_path=hb_path, hb_phase=phase)
            if cache_p is not None and info.get("status") == "OK" and info.get("sha256_match") is True:
                try:
                    _link_cached_shard(dst, cache_p)
                except OSError:
                    pass
        meta.append(info)
        if info["status"] != "OK":
            return None, meta
        if idx == 0:
            first = Path(info["path"])
    return first, meta


def _run_mode_ablation(work: Path, pbin: Path, zenv: dict[str, str], thr: int, rows_p: Path, out_p: Path, res: dict[str, Any], *, keep_models: bool = False) -> None:
    hb_p = work / "closure_hb.json"
    shared_dir = (work / "models/_shared_shards") if keep_models else None
    model_p, dl_meta = _download_variant("ud_q4_k_m_3260a77d", work / "models/ud_q4_k_m", hb_path=hb_p, hb_prefix="ablation_dl", shared_cache_dir=shared_dir)
    res["downloads"]["ud_q4_k_m_3260a77d"] = dl_meta
    if model_p is None:
        res["status"] = "DOWNLOAD_FAILED"; _write_atomic(out_p, res); return
    ref_l1 = Path("/tmp/s1_gpu_l1.bin")
    tok_p = Path("/tmp/s1_abl_tokens.txt")
    ref_l1.unlink(missing_ok=True)
    tok_p.unlink(missing_ok=True)
    res["ablation_rc"], res["hybrid_split_timers"], res["effective_ec"] = {}, {}, {}
    res["layer_trace_diffs"], res["layer_trace_rc"], res["layer_trace_timers"] = {}, {}, {}
    res["layer_trace_effective_ec"], res["hybrid_split_proof"], res["repack_proof"] = {}, {}, {}
    try:
        for idx, g in enumerate(ABLATION_S1_GROUPS):
            env = {**zenv, "ZWAAN_HYBRID_SPLIT": g["hybrid_split"], "ZWAAN_CPU_REPACK": g["repack"],
                   "ZWAAN_SCHED_OP_OFFLOAD": g["oo"], "ZWAAN_RECR_D2D_BACKUP": g["d2d"],
                   "ZWAAN_EXPERT_CACHE_MODE": g["ec_mode"], "ZWAAN_EXPERT_CACHE_SLOTS": g["ec_slots"],
                   "ZWAAN_SPLIT_TIMERS": "1", "ZWAAN_REPACK_TRACE": "1"}
            cmd = [str(pbin), "--mode", "ablation_group", "--model", str(model_p), "--grp", g["grp"],
                   "--wl-nl", S1_WORKLOADS["natural_language"], "--ngl", str(g["ngl"]), "--threads", str(thr),
                   "--jsonl-out", str(rows_p), "--save-l1", str(ref_l1)]
            if idx == 0:
                cmd.extend(["--save-tokens", str(tok_p)])
                grp_timeout = 420
            else:
                cmd.extend(["--load-tokens", str(tok_p), "--ref-l1", str(ref_l1)])
                grp_timeout = 300
            for s in g["subs"]: cmd.extend(["--sub", s])
            se_p = work / f"s1_abl_{g['grp']}_stderr.log"
            rc = run_subproc_with_file_hb(
                cmd, hb_path=hb_p, phase=f"ablation_{g['grp']}", env=env,
                stderr_path=se_p, watch_paths=(rows_p, se_p), timeout_s=grp_timeout,
            )
            res["ablation_rc"][g["grp"]] = rc
            se_txt = se_p.read_text(encoding="utf-8", errors="replace") if se_p.is_file() else ""
            res["hybrid_split_timers"][g["grp"]] = parse_split_timers_stderr(se_txt)
            res["effective_ec"][g["grp"]] = parse_expert_cache_runtime_stderr(se_txt)
            if g["grp"] == "cpu_oracle_rp1" or (g["ngl"] == 0 and g["repack"] == "native"):
                res["repack_proof"][g["grp"]] = verify_cpu_repack_oracle_proof(
                    g["repack"], parse_repack_runtime_stderr(se_txt), parse_z4k_kernel_runtime_stderr(se_txt),
                )
            if g["ec_mode"] != "off" and g["hybrid_split"] == "1":
                res["hybrid_split_proof"][g["grp"]] = verify_hybrid_split_proof(
                    res["hybrid_split_timers"][g["grp"]], res["effective_ec"][g["grp"]],
                )
            res["parsed"] = parse_s1_rows(rows_p); _write_atomic(out_p, res)
            if idx == 0 and (rc != 0 or not tok_p.is_file() or not ref_l1.is_file() or ref_l1.stat().st_size == 0):
                res["status"] = "FAIL"
                res["error"] = "canonical_cpu_oracle_missing"
                res["ablation_status_breakdown"] = {"passed_groups": [], "failed_groups": [g["grp"]], "unproved_hybrid_splits": [], "failed_traces": []}
                _write_atomic(out_p, res)
                return
        for label, ec_mode, ec_slots, hs, fa in TRACE_LABELS:
            tr_p, tr_j = work / f"s1_trace_{label}.log", work / f"s1_trace_{label}.jsonl"
            tr_j.unlink(missing_ok=True)
            tcmd = [str(pbin), "--mode", "ablation_group", "--model", str(model_p), "--grp", f"trace_{label}",
                    "--wl-nl", S1_WORKLOADS["natural_language"], "--ngl", "99", "--threads", str(thr),
                    "--jsonl-out", str(tr_j), "--load-tokens", str(tok_p), "--ref-l1", str(ref_l1),
                    "--sub", f"trace_{label}:{fa}:8:1,5:0"]
            tenv = {**zenv, "ZWAAN_HYBRID_SPLIT": hs, "ZWAAN_CPU_REPACK": "native", "ZWAAN_SCHED_OP_OFFLOAD": "auto",
                    "ZWAAN_RECR_D2D_BACKUP": "1", "ZWAAN_EXPERT_CACHE_MODE": ec_mode,
                    "ZWAAN_EXPERT_CACHE_SLOTS": ec_slots, "ZWAAN_SPLIT_TIMERS": "1", "ZWAAN_PARITY_TRACE_LAYERS": "1"}
            res["layer_trace_rc"][label] = run_subproc_with_file_hb(
                tcmd, hb_path=hb_p, phase=f"ablation_trace_{label}", env=tenv,
                stderr_path=tr_p, watch_paths=(tr_j, tr_p), timeout_s=240,
            )
            tr_txt = tr_p.read_text(encoding="utf-8", errors="replace") if tr_p.is_file() else ""
            res["layer_trace_diffs"][label] = parse_layer_trace_diff(tr_txt, target_nt=5)
            res["layer_trace_timers"][label] = parse_split_timers_stderr(tr_txt)
            res["layer_trace_effective_ec"][label] = parse_expert_cache_runtime_stderr(tr_txt)
            if ec_mode != "off" and hs == "1":
                res["hybrid_split_proof"][f"trace_{label}"] = verify_hybrid_split_proof(
                    res["layer_trace_timers"][label], res["layer_trace_effective_ec"][label],
                    res["layer_trace_diffs"][label], target_nt=5,
                )
            _write_atomic(out_p, res)
    finally:
        ref_l1.unlink(missing_ok=True)
        tok_p.unlink(missing_ok=True)
        if not keep_models:
            shutil.rmtree(work / "models/ud_q4_k_m", ignore_errors=True)
    res["status"], res["ablation_status_breakdown"] = classify_ablation_status(
        res["ablation_rc"], res["hybrid_split_proof"], res["layer_trace_rc"], res["repack_proof"],
    )


def _run_mode_ud35(work: Path, bdir: Path, ggml_dir: Path, pbin: Path, zenv: dict[str, str], hw: dict[str, Any],
                   thr: int, variant_keys: list[str], out_p: Path, res: dict[str, Any], *, ud35_gen: int = 64, keep_models: bool = False) -> None:
    if ud35_gen < 1:
        raise ValueError(f"ud35_gen must be >= 1 (got {ud35_gen})")
    hb_p = work / "closure_hb.json"
    shared_dir = work / "models/_shared_shards"
    lbin, ldir = build_llama_ref_once(work, ggml_dir, hw, hb_path=hb_p)
    lenv = {**zenv, "LD_LIBRARY_PATH": f"{ldir}:{zenv.get('LD_LIBRARY_PATH', '')}"}
    binary = bdir / "z5_native_bench"
    res["native_metrics"] = {"variants": {}}
    try:
        for vk in variant_keys:
            v = QWEN4_UD35_VARIANTS[vk]
            mdir = work / "models" / vk
            model_p, dl_meta = _download_variant(vk, mdir, hb_path=hb_p, hb_prefix=f"ud35_dl_{vk}", shared_cache_dir=shared_dir)
            res["downloads"][vk] = dl_meta
            if model_p is None:
                res["native_metrics"]["variants"][vk] = {"status": "DOWNLOAD_FAILED"}; _write_atomic(out_p, res); continue
            vrec: dict[str, Any] = {"quant_label": v["quant_label"], "rev": v["rev"], "is_immutable_baseline": v["is_immutable_baseline"], "contexts": [], "task_evals": []}
            for ctx_len, pp_len in ((512, 64), (2048, 256), (8192, 512)):
                cold_toks, warm_toks, warm_psha = None, None, None
                c_rec: dict[str, Any] = {"allocated_n_ctx": ctx_len, "real_filled_ctx_tokens": pp_len, "matched_gen_len": ud35_gen, "zwaan": {}, "llama_ref": {}}
                for kind, cold, trials in (("cold", True, 1), ("warm", False, 3)):
                    _emit_hb(hb_p, f"ud35_{vk}_{ctx_len}_{kind}")
                    zr = _run_z5_metrics(
                        binary, zenv, model_p, f"s1_{vk}_{ctx_len}_{kind}", ctx_len, pp_len, ud35_gen,
                        ngl=99, ec_slots=2048, cold=cold, threads=thr, trials=trials,
                        hb_path=hb_p, hb_phase=f"ud35_{vk}_{ctx_len}_{kind}", timeout_s=SUBPROC_TIMEOUT_S,
                    )
                    if zr.get("status") == "OK":
                        if cold:
                            cold_toks = zr.get("gen_tokens")
                        else:
                            warm_toks, warm_psha = zr.get("gen_tokens"), zr.get("prompt_ids_sha256")
                    last_t = zr["trials"][-1] if zr.get("trials") else {}
                    c_rec["zwaan"][kind] = {"measurement_mode": kind, "batch_metrics": extract_batch_metrics(last_t), "majflt": last_t.get("majflt"), "swap_delta_mib": last_t.get("swap_delta_mib"), **_strip_tokens(zr)}
                c_rec["cold_vs_warm_parity"] = compare_greedy_tokens(cold_toks, warm_toks)
                for oo in (0, 1):
                    _emit_hb(hb_p, f"ud35_{vk}_{ctx_len}_llama_oo{oo}")
                    c_rec["llama_ref"][f"op_offload_{oo}"] = _run_llama_ref_row(
                        lbin, lenv, model_p, ctx_len, pp_len, thr, oo, warm_toks, warm_psha,
                        gen_len=ud35_gen, warmup=True, trials=3, cold_tokens=cold_toks,
                        hb_path=hb_p, hb_phase=f"ud35_{vk}_{ctx_len}_llama_oo{oo}", timeout_s=SUBPROC_TIMEOUT_S,
                    )
                c_rec.update(summarize_matched_context(c_rec))
                vrec["contexts"].append(c_rec)
                res["native_metrics"]["variants"][vk] = vrec; _write_atomic(out_p, res)
            eval_j = work / f"s1_eval_{vk}.jsonl"; eval_j.unlink(missing_ok=True)
            ecmd = [str(pbin), "--mode", "eval_tasks", "--model", str(model_p), "--ngl", "99", "--cpu-moe", "1",
                    "--ctx", "512", "--threads", str(thr), "--max-new", "32", "--jsonl-out", str(eval_j)]
            for ek, ep in DETERMINISTIC_EVAL_PROMPTS.items(): ecmd.extend(["--wl", ek, ep])
            run_subproc_with_file_hb(
                ecmd, hb_path=hb_p, phase=f"ud35_{vk}_eval_tasks",
                env={**zenv, "ZWAAN_CPU_REPACK": "native"}, watch_paths=(eval_j,), timeout_s=180,
            )
            evals = [json.loads(ln) for ln in eval_j.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("{")] if eval_j.is_file() else []
            checked = [{**ev, **check_deterministic_eval(ev["kind"], ev.get("text", ""))} for ev in evals if ev.get("type") == "eval_task"]
            vrec["task_evals"] = checked
            vrec["total_generated_tokens"] = sum(int(e.get("n_generated", 0)) for e in checked)
            vrec["time_to_completion_ms"] = round(sum(float(e.get("total_us", 0)) for e in checked) / 1000.0, 3)
            vrec["task_accuracy"] = (sum(1 for e in checked if e.get("passed")) / len(checked)) if checked else None
            res["native_metrics"]["variants"][vk] = vrec; _write_atomic(out_p, res)
            if not (keep_models and vk == "ud_q4_k_m_3260a77d"):
                shutil.rmtree(mdir, ignore_errors=True)
    finally:
        if not keep_models:
            shutil.rmtree(shared_dir, ignore_errors=True)
    res["status"], res["native_metrics"]["status_breakdown"] = classify_ud35_status(res["native_metrics"]["variants"])


def _count_rows(rows_p: Path) -> int:
    if not rows_p.is_file():
        return 0
    return sum(1 for ln in rows_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip().startswith("{"))


def _summarize_row_slice(rows_p: Path, start_idx: int, *, require_companion_checks: bool = False) -> dict[str, int]:
    if not rows_p.is_file():
        return {"load_fails": 0, "fatals": 0, "unexpected_run_failures": 1 if require_companion_checks else 0, "parity_mismatches": 0}
    rows = [json.loads(ln) for ln in rows_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip().startswith("{")][start_idx:]
    runs = [r for r in rows if r.get("type") == "run"]
    nat_ref = {r["workload"]: r.get("tokens") for r in runs if r.get("arm") == "native_off" and r.get("rep") == 0 and r.get("rc") == 0}
    unexp = sum(1 for r in runs if r.get("arm") != "native_mtp_force" and r.get("rc", 0) != 0)
    mm = sum(1 for r in runs if r.get("rc") == 0 and "rep" in r and r.get("workload") in nat_ref and r.get("tokens") != nat_ref[r["workload"]])
    cc = [r for r in rows if r.get("type") == "companion_checks"]
    cc_skip = [r for r in rows if r.get("type") == "companion_checks_skip"]
    cc_fail = sum(1 for r in cc if not (r.get("chunked_prefill_exact") and r.get("stop_multiturn_exact") and r.get("post_rollback_native_exact")))
    unexp += len(cc_skip) + (1 if (require_companion_checks and not cc) else 0)
    return {
        "load_fails": sum(1 for r in rows if r.get("type") == "load_fail"),
        "fatals": sum(1 for r in rows if r.get("type") == "fatal"),
        "unexpected_run_failures": unexp,
        "parity_mismatches": mm + cc_fail,
    }


def _parse_draft_ngls(spec: str) -> list[int]:
    vals = [int(x.strip()) for x in (spec or "").split(",") if x.strip()]
    return vals if vals else [0, 99]


def _run_mode_companions(work: Path, pbin: Path, zenv: dict[str, str], thr: int, pair_keys: list[str],
                         max_new: int, repeats: int, rows_p: Path, out_p: Path, res: dict[str, Any],
                         *, keep_models: bool = False, companion_checks_only: bool = False,
                         draft_ngls: str = "0,99") -> None:
    hb_p = work / "closure_hb.json"
    shared_dir = (work / "models/_shared_shards") if keep_models else None
    cache_dir = (work / "models/_verified_cache") if keep_models else None
    ngl_list = _parse_draft_ngls(draft_ngls)
    res["speculative_metrics"] = {"pairs": {}, "companion_checks_only": companion_checks_only, "draft_ngls": ngl_list}
    for pk in pair_keys:
        pair = S1_COMPANION_PAIRS[pk]
        mdir = work / "models" / pk
        if "target_variant" in pair:
            model_p, t_dl = _download_variant(pair["target_variant"], mdir / "target", hb_path=hb_p, hb_prefix=f"comp_dl_{pk}_t", shared_cache_dir=shared_dir)
            res["downloads"][f"{pk}_target"] = t_dl
        else:
            ti = download_pinned_file(pair["target"], mdir / "target", timeout=600, hb_path=hb_p, hb_phase=f"comp_dl_{pk}_t", cache_dir=cache_dir)
            res["downloads"][f"{pk}_target"] = ti
            model_p = Path(ti["path"]) if ti["status"] == "OK" else None
        di = download_pinned_file(pair["draft"], mdir / "draft", timeout=480, hb_path=hb_p, hb_phase=f"comp_dl_{pk}_d", cache_dir=cache_dir)
        res["downloads"][f"{pk}_draft"] = di
        draft_p = Path(di["path"]) if di["status"] == "OK" else None
        if model_p is None or draft_p is None:
            res["speculative_metrics"]["pairs"][pk] = {"status": "DOWNLOAD_FAILED"}; _write_atomic(out_p, res); continue
        pair_rcs: dict[str, Any] = {}
        pair_timers: dict[str, Any] = {}
        pair_counts = {"load_fails": 0, "fatals": 0, "unexpected_run_failures": 0, "parity_mismatches": 0}
        for draft_ngl in ngl_list:
            se_p = work / f"s1_{pk}_d{draft_ngl}.log"
            row_start = _count_rows(rows_p)
            if companion_checks_only:
                cmd = [str(pbin), "--mode", "companion_checks", "--model", str(model_p), "--draft", str(draft_p),
                       "--companion-method", pair["method"], "--ngl", "99", "--cpu-moe", "1" if "qwen4" in pk else "0",
                       "--ctx", "512", "--threads", str(thr), "--wl-nl", S1_WORKLOADS["natural_language"],
                       "--jsonl-out", str(rows_p)]
                sub_timeout = 180
            else:
                cmd = [str(pbin), "--mode", "spec_matrix", "--model", str(model_p), "--draft", str(draft_p),
                       "--companion-method", pair["method"], "--ngl", "99", "--cpu-moe", "1" if "qwen4" in pk else "0",
                       "--ctx", "512", "--threads", str(thr), "--max-new", str(max_new), "--repeats", str(repeats),
                       "--jsonl-out", str(rows_p)]
                for k, txt in S1_WORKLOADS.items(): cmd.extend(["--wl", k, txt])
                sub_timeout = 900
            env = {**zenv, "ZWAAN_CPU_REPACK": "native", "ZWAAN_DRAFT_NGL": str(draft_ngl), "ZWAAN_SPLIT_TIMERS": "1"}
            pair_rcs[f"draft_ngl_{draft_ngl}"] = run_subproc_with_file_hb(
                cmd, hb_path=hb_p, phase=f"comp_{pk}_d{draft_ngl}", env=env,
                stderr_path=se_p, watch_paths=(rows_p, se_p), timeout_s=sub_timeout,
            )
            sub_c = _summarize_row_slice(rows_p, row_start, require_companion_checks=companion_checks_only)
            for ck in pair_counts:
                pair_counts[ck] += sub_c[ck]
            if se_p.is_file():
                pair_timers[f"draft_ngl_{draft_ngl}"] = parse_split_timers_stderr(se_p.read_text(encoding="utf-8", errors="replace"))
        res["speculative_metrics"]["pairs"][pk] = {"method": pair["method"], "rcs": pair_rcs, "hybrid_split_timers": pair_timers, **pair_counts}
        res["parsed"] = parse_s1_rows(rows_p); _write_atomic(out_p, res)
        if not (keep_models and pk in ("lfm3_dflash2", "qwen4_dflash2")):
            shutil.rmtree(mdir, ignore_errors=True)
    res["status"], res["speculative_metrics"]["status_breakdown"] = classify_companions_status(res["speculative_metrics"]["pairs"])


def _run_mode_adaptive(work: Path, bdir: Path, ggml_dir: Path, pbin: Path, zenv: dict[str, str], hw: dict[str, Any],
                       thr: int, max_new: int, repeats: int, rows_p: Path, out_p: Path, res: dict[str, Any], *, keep_models: bool = False) -> None:
    hb_p = work / "closure_hb.json"
    shared_dir = (work / "models/_shared_shards") if keep_models else None
    cache_dir = (work / "models/_verified_cache") if keep_models else None
    model_p, t_dl = _download_variant("ud_q4_k_m_3260a77d", work / "models/ud_q4_k_m", hb_path=hb_p, hb_prefix="adaptive_dl_t", shared_cache_dir=shared_dir)
    di = download_pinned_file(S1_COMPANION_PAIRS["qwen4_dflash2"]["draft"], work / "models/draft", timeout=480, hb_path=hb_p, hb_phase="adaptive_dl_d", cache_dir=cache_dir)
    res["downloads"]["ud_q4_k_m_3260a77d"], res["downloads"]["qwen4_dflash2_draft"] = t_dl, di
    if model_p is None:
        res["status"] = "DOWNLOAD_FAILED"; _write_atomic(out_p, res); return
    draft_p = Path(di["path"]) if di["status"] == "OK" else None
    lbin, ldir = build_llama_ref_once(work, ggml_dir, hw, hb_path=hb_p)
    lenv = {**zenv, "LD_LIBRARY_PATH": f"{ldir}:{zenv.get('LD_LIBRARY_PATH', '')}"}
    _emit_hb(hb_p, "adaptive_llama_ref_512")
    res["native_metrics"] = {"llama_ref_512": _run_llama_ref_row(lbin, lenv, model_p, 512, 64, thr, 0, None, None)}
    cmd = [str(pbin), "--mode", "spec_matrix", "--model", str(model_p), "--companion-method", "dflash2",
           "--ngl", "99", "--cpu-moe", "1", "--ctx", "512", "--threads", str(thr),
           "--max-new", str(max_new), "--repeats", str(repeats), "--jsonl-out", str(rows_p)]
    if draft_p is not None: cmd.extend(["--draft", str(draft_p)])
    for k, txt in S1_WORKLOADS.items(): cmd.extend(["--wl", k, txt])
    se_p = work / "s1_adaptive.log"
    rc = run_subproc_with_file_hb(
        cmd, hb_path=hb_p, phase="adaptive_spec_matrix",
        env={**zenv, "ZWAAN_CPU_REPACK": "native", "ZWAAN_SPLIT_TIMERS": "1"},
        stderr_path=se_p, watch_paths=(rows_p, se_p), timeout_s=1200,
    )
    timers = parse_split_timers_stderr(se_p.read_text(encoding="utf-8", errors="replace")) if se_p.is_file() else []
    res["speculative_metrics"] = {"adaptive_rc": rc, "max_new": max_new, "repeats": repeats, "hybrid_split_timers": timers}
    res["parsed"] = parse_s1_rows(rows_p); _write_atomic(out_p, res)
    if not keep_models:
        shutil.rmtree(work / "models/ud_q4_k_m", ignore_errors=True); shutil.rmtree(work / "models/draft", ignore_errors=True)
    res["status"] = "PASS" if rc == 0 else "PARTIAL"


def _run_mode_muse(work: Path, bdir: Path, ggml_dir: Path, pbin: Path, zenv: dict[str, str], hw: dict[str, Any],
                   thr: int, rows_p: Path, out_p: Path, res: dict[str, Any]) -> None:
    hb_p = work / "closure_hb.json"
    ti = download_pinned_file(MUSE_GLIMMER_PIN["target"], work / "models/muse", timeout=900, hb_path=hb_p, hb_phase="muse_dl")
    res["downloads"]["muse_glimmer_target"] = ti; _write_atomic(out_p, res)
    if ti["status"] != "OK":
        res["status"] = "DOWNLOAD_FAILED"; _write_atomic(out_p, res); return
    model_p = Path(ti["path"])
    binary = bdir / "z5_native_bench"
    _emit_hb(hb_p, "muse_zwaan_512")
    zr = _run_z5_metrics(binary, zenv, model_p, "s1_muse_512", 512, 64, 32, ngl=99, ec_slots=0, cold=False, threads=thr, trials=1)
    res["native_metrics"] = {"muse_zwaan": _strip_tokens(zr), "muse_llama_ref": None}; _write_atomic(out_p, res)
    lbin, ldir = build_llama_ref_once(work, ggml_dir, hw, hb_path=hb_p)
    lenv = {**zenv, "LD_LIBRARY_PATH": f"{ldir}:{zenv.get('LD_LIBRARY_PATH', '')}"}
    _emit_hb(hb_p, "muse_llama_ref_512")
    lr = _run_llama_ref_row(lbin, lenv, model_p, 512, 64, thr, 0, zr.get("gen_tokens"), zr.get("prompt_ids_sha256"))
    res["native_metrics"]["muse_llama_ref"] = lr; _write_atomic(out_p, res)
    se_p = work / "s1_muse.log"
    cmd = [str(pbin), "--mode", "spec_matrix", "--model", str(model_p), "--ngl", "99", "--cpu-moe", "0",
           "--ctx", "512", "--threads", str(thr), "--max-new", "64", "--repeats", "1", "--jsonl-out", str(rows_p),
           "--wl", "natural_language", S1_WORKLOADS["natural_language"]]
    rc = run_subproc_with_file_hb(
        cmd, hb_path=hb_p, phase="muse_spec_matrix", env=zenv,
        stderr_path=se_p, watch_paths=(rows_p, se_p), timeout_s=300,
    )
    res["parsed"] = parse_s1_rows(rows_p)
    shutil.rmtree(work / "models/muse", ignore_errors=True)
    res["status"] = "PASS" if (rc == 0 and zr.get("status") == "OK") else "ARCH_NOT_SUPPORTED_OR_PARTIAL"


def classify_sched_lifecycle_pair(
    rc: int | str, summary: dict[str, Any] | None, cycles: list[dict[str, Any]], *, max_vram_drift_mib: float = 64.0,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if rc != 0:
        reasons.append(f"rc={rc}")
    if not summary:
        reasons.append("missing_summary")
        return False, reasons
    if not summary.get("abort_cb_preserved"):
        reasons.append("abort_cb_not_preserved")
    if not summary.get("recreation_proved"):
        reasons.append("recreation_not_proved")
    if not summary.get("cuda_graph_reuse_recovered"):
        reasons.append("cuda_graph_reuse_not_recovered")
    drift = summary.get("steady_vram_drift_mib")
    if drift is not None and float(drift) > max_vram_drift_mib:
        reasons.append(f"vram_drift_{drift:.1f}mib>{max_vram_drift_mib}")
    if not cycles:
        reasons.append("no_cycles")
    for c in cycles:
        if not c.get("exact_spec") or not c.get("exact_post"):
            reasons.append(f"cycle_{c.get('cycle')}_parity_fail")
        if int(c.get("fallback_events") or 0) != 0:
            reasons.append(f"cycle_{c.get('cycle')}_unexpected_fallback")
        if int(c.get("draft_proposals") or 0) <= 0:
            reasons.append(f"cycle_{c.get('cycle')}_zero_draft_proposals")
        if int(c.get("graph_reuses_post") or 0) <= 0:
            reasons.append(f"cycle_{c.get('cycle')}_no_post_graph_reuse")
    return not reasons, reasons


def _run_mode_sched_lifecycle(
    work: Path, pbin: Path, zenv: dict[str, str], thr: int, pair_keys: list[str],
    max_new: int, repeats: int, rows_p: Path, out_p: Path, res: dict[str, Any], *, keep_models: bool = False,
) -> None:
    hb_p = work / "closure_hb.json"
    shared_dir = (work / "models/_shared_shards") if keep_models else None
    cache_dir = (work / "models/_verified_cache") if keep_models else None
    pairs_out: dict[str, Any] = {}
    all_ok = bool(pair_keys)
    for pk in pair_keys:
        pair = S1_COMPANION_PAIRS[pk]
        mdir = work / "models" / f"sched_{pk}"
        if "target_variant" in pair:
            model_p, ti = _download_variant(pair["target_variant"], mdir / "target", hb_path=hb_p, hb_prefix=f"sched_dl_{pk}_t", shared_cache_dir=shared_dir)
            res["downloads"][f"{pk}_target"] = ti
        else:
            ti = download_pinned_file(pair["target"], mdir / "target", timeout=600, hb_path=hb_p, hb_phase=f"sched_dl_{pk}_t", cache_dir=cache_dir)
            res["downloads"][f"{pk}_target"] = ti
            model_p = Path(ti["path"]) if ti["status"] == "OK" else None
        di = download_pinned_file(pair["draft"], mdir / "draft", timeout=480, hb_path=hb_p, hb_phase=f"sched_dl_{pk}_d", cache_dir=cache_dir)
        res["downloads"][f"{pk}_draft"] = di
        draft_p = Path(di["path"]) if di["status"] == "OK" else None
        if model_p is None or draft_p is None:
            pairs_out[pk] = {"passed": False, "reasons": ["DOWNLOAD_FAILED"]}; all_ok = False; _write_atomic(out_p, res); continue
        se_p = work / f"s1_sched_{pk}.log"
        row_start = _count_rows(rows_p)
        cmd = [str(pbin), "--mode", "sched_lifecycle", "--model", str(model_p), "--draft", str(draft_p),
               "--companion-method", pair["method"], "--ngl", "99", "--cpu-moe", "1" if "qwen4" in pk else "0",
               "--ctx", "512", "--threads", str(thr), "--max-new", str(min(max_new, 32)),
               "--repeats", str(max(1, repeats)), "--jsonl-out", str(rows_p),
               "--wl-nl", S1_WORKLOADS["natural_language"]]
        rc = run_subproc_with_file_hb(
            cmd, hb_path=hb_p, phase=f"sched_lifecycle_{pk}", env={**zenv, "ZWAAN_DRAFT_NGL": "99"},
            stderr_path=se_p, watch_paths=(rows_p, se_p), timeout_s=SUBPROC_TIMEOUT_S,
        )
        rows = [json.loads(ln) for ln in rows_p.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("{")][row_start:] if rows_p.is_file() else []
        cycles = [r for r in rows if r.get("type") == "sched_lifecycle"]
        sums = [r for r in rows if r.get("type") == "sched_lifecycle_summary"]
        snaps = [r for r in rows if r.get("type") == "memory_snapshot"]
        summary = sums[-1] if sums else None
        passed, reasons = classify_sched_lifecycle_pair(rc, summary, cycles)
        if not passed:
            all_ok = False
        pairs_out[pk] = {"rc": rc, "passed": passed, "reasons": reasons, "summary": summary, "cycles": cycles, "memory_snapshots": snaps}
        if not keep_models:
            shutil.rmtree(mdir, ignore_errors=True)
        res["native_metrics"] = {"pairs": pairs_out}; _write_atomic(out_p, res)
    res["status"] = "PASS" if all_ok else "FAIL"


def _remote_s1(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve(); os.environ["Z10B_REMOTE_DIR"] = str(work); sys.path.insert(0, str(work))
    out_p, rows_p = work / RESULT_FILENAME, work / ROWS_FILENAME
    rows_p.unlink(missing_ok=True)
    res: dict[str, Any] = {
        "schema_version": "zwaan.z10f.s1.v1", **COLAB_ENV_META, "mode": args.mode,
        "cand_sha": args.expected_cand_sha, "engine_tree_sha": None, "build_fingerprint": None,
        "downloads": {}, "native_metrics": None, "speculative_metrics": None, "parsed": None, "status": "IN_PROGRESS",
    }
    try:
        import colab_z10b_worker as zw  # type: ignore
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "preflight", "alive": True})
        hw = zw._discover_hw(); cap_ok, cap_info = check_preflight_capacity(hw)
        res["hw"], res["preflight_capacity"] = hw, cap_info
        if not cap_ok:
            res["status"] = "BLOCKED"; _write_atomic(out_p, res)
            _write_atomic(work / "closure_done.json", {"rc": 2, "status": "BLOCKED", "alive": False}); return 2
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            res["status"] = "FAIL"; _write_atomic(out_p, res); return 1
        res["engine_tree_sha"] = c0.get("engine_tree_sha")
        res["build_fingerprint"] = collect_build_fingerprint(args.expected_cand_sha or "", res["engine_tree_sha"] or "", hw, "Release/ZWAAN_BUILD_TESTS=ON/ggml=1579b02")
        bdir, ggml_dir = work / "build_cand", work / "ggml_backend"
        run_cmd_with_output_hb(
            ["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", "zwaan_native_ext"],
            hb_path=work / "closure_hb.json", phase="build_ext", timeout=600,
        )
        zenv, thr = zw._run_env(bdir, ggml_dir), max(1, (os.cpu_count() or 4) // 2)
        pbin = _link_ext_bin(work, bdir, ggml_dir, S1_PROBE_CPP, "s1_probe")
        try:
            if args.mode == "ablation_parity": _run_mode_ablation(work, pbin, zenv, thr, rows_p, out_p, res, keep_models=args.keep_models)
            elif args.mode == "ud35_matched": _run_mode_ud35(work, bdir, ggml_dir, pbin, zenv, hw, thr, [k.strip() for k in args.ud35_variants.split(",") if k.strip()], out_p, res, ud35_gen=args.ud35_gen, keep_models=args.keep_models)
            elif args.mode == "companions_real": _run_mode_companions(work, pbin, zenv, thr, [k.strip() for k in args.companions.split(",") if k.strip()], args.max_new, args.repeats, rows_p, out_p, res, keep_models=args.keep_models, companion_checks_only=args.companion_checks_only, draft_ngls=args.draft_ngls)
            elif args.mode == "adaptive_matrix": _run_mode_adaptive(work, bdir, ggml_dir, pbin, zenv, hw, thr, args.max_new, args.repeats, rows_p, out_p, res, keep_models=args.keep_models)
            elif args.mode == "muse_glimmer": _run_mode_muse(work, bdir, ggml_dir, pbin, zenv, hw, thr, rows_p, out_p, res)
            elif args.mode == "sched_lifecycle": _run_mode_sched_lifecycle(work, pbin, zenv, thr, [k.strip() for k in args.companions.split(",") if k.strip()], args.max_new, args.repeats, rows_p, out_p, res, keep_models=args.keep_models)
            elif args.mode == "gemma4_26b": run_mode_gemma4_26b(work, bdir, ggml_dir, zenv, hw, thr, out_p, res, keep_models=args.keep_models, subproc_timeout_s=SUBPROC_TIMEOUT_S)
            elif args.mode == "sanitizer_gate": run_mode_sanitizer_gate(work, ggml_dir, zenv, out_p, res, suites=tuple(s.strip() for s in args.san_suites.split(",") if s.strip()))
            elif args.mode == "s2_diag": run_mode_s2_diag(work, bdir, zenv, thr, rows_p, out_p, res, _download_variant, keep_models=args.keep_models)
            elif args.mode == "release_gpu_tests": run_mode_release_gpu_tests(work, bdir, zenv, thr, out_p, res, keep_models=args.keep_models)
        finally:
            Path("/tmp/s1_probe.cpp").unlink(missing_ok=True); pbin.unlink(missing_ok=True)
        _write_atomic(out_p, res); rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "status": res["status"], "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False}); return rc
    except Exception as exc:
        res["status"] = "FAIL"; res["error"] = str(exc); _write_atomic(out_p, res)
        _write_atomic(work / "closure_done.json", {"rc": 1, "error": str(exc), "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False}); raise


def _build_dry_run_plan(args: argparse.Namespace) -> dict[str, Any]:
    budget = validate_budget(args.prior_cu_spent, args.max_cu_session, args.max_wait_s, args.total_cu_ceiling)
    selected: dict[str, Any] = {}
    if args.mode in ("ablation_parity", "adaptive_matrix"):
        selected["target"] = QWEN4_UD35_VARIANTS["ud_q4_k_m_3260a77d"]
    if args.mode == "ablation_parity":
        selected["ablation_groups"] = [g["grp"] for g in ABLATION_S1_GROUPS]
    elif args.mode == "ud35_matched":
        if args.ud35_gen < 1:
            raise ValueError(f"ud35_gen must be >= 1 (got {args.ud35_gen})")
        keys = [k.strip() for k in args.ud35_variants.split(",") if k.strip()]
        selected["variants"] = [QWEN4_UD35_VARIANTS[k] for k in keys]
        selected["ud35_gen"] = args.ud35_gen
    elif args.mode == "companions_real":
        keys = [k.strip() for k in args.companions.split(",") if k.strip()]
        selected["pairs"] = [S1_COMPANION_PAIRS[k] for k in keys]
    elif args.mode == "adaptive_matrix":
        selected["draft"] = S1_COMPANION_PAIRS["qwen4_dflash2"]["draft"]
        selected["workloads"] = list(S1_WORKLOADS.keys())
        selected["max_new"], selected["repeats"] = args.max_new, args.repeats
    elif args.mode == "muse_glimmer":
        selected["muse"] = MUSE_GLIMMER_PIN
    elif args.mode == "sched_lifecycle":
        keys = [k.strip() for k in args.companions.split(",") if k.strip()]
        selected["pairs"] = [S1_COMPANION_PAIRS[k] for k in keys]
        selected["cycles"] = args.repeats
    elif args.mode == "gemma4_26b":
        selected["gemma4_26b"] = GEMMA4_26B_PIN
    elif args.mode == "sanitizer_gate":
        selected["asan_targets"], selected["tsan_targets"] = list(ASAN_TARGETS), list(TSAN_TARGETS)
    elif args.mode == "s2_diag":
        selected["target"] = QWEN4_UD35_VARIANTS["ud_q4_k_m_3260a77d"]
        selected["sub_modes"] = ["z4k-parity", "expert-bytes", "determinism", "spec-div-diag"]
    elif args.mode == "release_gpu_tests":
        selected["targets"] = list(RELEASE_GPU_TARGETS)
    return {**COLAB_ENV_META, "dry_run": True, "network_calls": 0, "mode": args.mode, "session": args.session, "budget": budget, "selected": selected}


def _host_launch(args: argparse.Namespace) -> int:
    budget = validate_budget(args.prior_cu_spent, args.max_cu_session, args.max_wait_s, args.total_cu_ceiling)
    from colab import invoke, invoke_retry  # noqa: E402
    from colab_substrate import parse_compute_units  # noqa: E402
    from colab_z10b_suite import BASE_SHA, _download_opt, _session_alive, _stop_with_retries  # noqa: E402

    out_dir, repo = args.out_dir.resolve(), args.repo.resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    cand_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    engine_tree_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD:engine"], text=True).strip()
    cand_tar, base_tar, src_meta_p = out_dir / "src_cand.tar.gz", out_dir / "src_base.tar.gz", out_dir / "src_meta.json"
    apaths = ("engine", "include", "tests/cpp", "tools")
    subprocess.check_call(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(cand_tar), "HEAD", *apaths])
    subprocess.check_call(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(base_tar), BASE_SHA, *apaths])
    _write_atomic(src_meta_p, {"cand_sha": cand_sha, "base_sha": BASE_SHA, "engine_tree_sha": engine_tree_sha,
                               "cand_tar_sha256": _sha256_file(cand_tar), "base_tar_sha256": _sha256_file(base_tar), "paths": list(apaths)})

    cu_before = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
    if not args.allow_concurrent_sessions:
        sess_out = invoke_retry(20, 2, 1.0, "sessions")
        conflicts = check_active_sessions_for_conflict(sess_out, args.session, allow_existing_target=args.reuse_session)
        if conflicts:
            _write_atomic(out_dir / "cu_accounting.json", {
                **COLAB_ENV_META, "mode": args.mode, "session": args.session, "budget": budget,
                "cand_sha": cand_sha, "engine_tree_sha": engine_tree_sha,
                "outcome": "SESSION_CONFLICT", "error": f"active sessions conflict: {conflicts}",
                "session_terminated": None, "cu_before": cu_before, "cu_after": cu_before, "cu_delta": 0.0,
            })
            print(f"[abort] SESSION_CONFLICT: {conflicts}", flush=True)
            return 1
    started, outcome, err_msg = bool(args.reuse_session), "INFRASTRUCTURE_ERROR", None
    try:
        if not args.reuse_session:
            for attempt in range(2):
                try:
                    invoke(240, "start", "-s", args.session, "--gpu", args.gpu, COLAB_HIGH_RAM_FLAG); started = True; break
                except Exception as exc:
                    print(f"[start] attempt {attempt + 1}/2 failed: {exc}", flush=True)
                    _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                    if attempt == 1: raise
                    time.sleep(5)
        with tempfile.TemporaryDirectory(prefix="z10f_s1_") as td:
            mk = Path(td) / "mk.py"; mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nfor f in ('closure_hb.json','closure_done.json','s1_result.json','s1_rows.jsonl'):\n p='/content/z10b/'+f\n if os.path.exists(p): os.remove(p)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for fn in UPLOAD_MODULES:
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(SCRIPT_DIR / fn), f"/content/z10b/{fn}")
            for lp, rp in ((cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"), (src_meta_p, "/content/z10b/src_meta.json")):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_s1_spec_ud35.py", "--remote-s1", "--mode", args.mode, "--work-dir", "/content/z10b",
                        "--expected-cand-sha", cand_sha, "--ud35-variants", args.ud35_variants, "--companions", args.companions,
                        "--draft-ngls", args.draft_ngls,
                        "--ud35-gen", str(args.ud35_gen), "--max-new", str(args.max_new), "--repeats", str(args.repeats),
                        *(["--keep-models"] if args.keep_models else []),
                        *(["--companion-checks-only"] if args.companion_checks_only else []),
                        "--san-suites", args.san_suites]
            launch = Path(td) / "launch.py"
            launch.write_text(f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], stdin=subprocess.DEVNULL, stdout=open('/content/z10b/{LOG_FILENAME}','w'), stderr=subprocess.STDOUT, start_new_session=True)\nprint('PID=' + str(p.pid))\n", encoding="utf-8")
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch)).strip(), flush=True)
        ka_p = out_dir / ".ka.py"
        ka_p.write_text('print("ka")\n', encoding="utf-8")
        t0, consec_fail, last_marker, last_prog, last_ka = time.monotonic(), 0, None, time.monotonic(), time.monotonic()
        while (time.monotonic() - t0) < args.max_wait_s:
            time.sleep(args.poll_s); elapsed = int(time.monotonic() - t0); hb_p = out_dir / "closure_hb.json"
            if (time.monotonic() - last_ka) >= 300.0:
                last_ka = time.monotonic()
                try:
                    invoke(20, "exec", "--timeout", "10", "-s", args.session, "-f", str(ka_p))
                except Exception:
                    pass
            if _download_opt(args.session, "/content/z10b/closure_hb.json", hb_p, 45, invoke):
                consec_fail = 0; hb = json.loads(hb_p.read_text(encoding="utf-8"))
                marker = (hb.get("ts"), hb.get("phase"), hb.get("progress"), hb.get("bytes"))
                if marker != last_marker: last_marker, last_prog = marker, time.monotonic()
                extra_s = ""
                if hb.get("progress") is not None: extra_s += f" progress={hb['progress']}"
                if hb.get("bytes") is not None: extra_s += f" bytes={hb['bytes']}"
                print(f"[poll {elapsed}s] phase={hb.get('phase')} alive={hb.get('alive')}{extra_s}", flush=True)
                _download_opt(args.session, f"/content/z10b/{RESULT_FILENAME}", out_dir / RESULT_FILENAME, 60, invoke)
                _download_opt(args.session, f"/content/z10b/{ROWS_FILENAME}", out_dir / ROWS_FILENAME, 45, invoke)
                if hb.get("alive") is False: break
                if cu_before is not None and elapsed % 60 < args.poll_s:
                    cu_now = parse_compute_units(invoke_retry(20, 2, 1.0, "usage"))
                    if cu_now is not None and (cu_before - cu_now) >= args.max_cu_session:
                        outcome, err_msg = "CU_CAP_STOP", f"reached max_cu_session={args.max_cu_session}"; break
            else:
                consec_fail += 1
                if consec_fail >= 3 and _session_alive(args.session, invoke) is False: outcome, err_msg = "SESSION_DEAD", "session vanished"; break
                if consec_fail >= 12: outcome, err_msg = "TRANSPORT_FAILURE", "12 consecutive hb failures"; break
            if (time.monotonic() - last_prog) > HOST_HB_STALL_S: outcome, err_msg = "HEARTBEAT_STALL", f"hb stalled >{HOST_HB_STALL_S}s"; break
        else:
            outcome, err_msg = "TIMEOUT", f"exceeded max_wait_s={args.max_wait_s}"
    except Exception as exc:
        outcome, err_msg = "INFRASTRUCTURE_ERROR", str(exc)
    finally:
        (out_dir / ".ka.py").unlink(missing_ok=True)
        if started:
            extra_dl: list[str] = []
            if args.mode == "ablation_parity":
                extra_dl.extend(f"s1_abl_{g['grp']}_stderr.log" for g in ABLATION_S1_GROUPS)
                extra_dl.extend(f"s1_trace_{lbl}.log" for lbl, *_ in TRACE_LABELS)
            elif args.mode == "companions_real":
                ngls = _parse_draft_ngls(args.draft_ngls)
                for pk in [k.strip() for k in args.companions.split(",") if k.strip()]:
                    extra_dl.extend(f"s1_{pk}_d{d}.log" for d in ngls)
            elif args.mode == "adaptive_matrix":
                extra_dl.append("s1_adaptive.log")
            elif args.mode == "sched_lifecycle":
                extra_dl.extend(f"s1_sched_{pk.strip()}.log" for pk in args.companions.split(",") if pk.strip())
            elif args.mode == "sanitizer_gate":
                extra_dl.extend(f"s2_asan_{t}.log" for t in ASAN_TARGETS)
                extra_dl.extend(f"s2_tsan_{t}.log" for t in TSAN_TARGETS)
            elif args.mode == "release_gpu_tests":
                extra_dl.extend(f"s2_rel_{t}.log" for t in RELEASE_GPU_TARGETS)
            elif args.mode == "s2_diag":
                extra_dl.extend([
                    "s2_diag_q4_z4k_parity.log", "s2_diag_q4_expert_bytes.log",
                    "s2_diag_q4_det_ec_off_rp0.log", "s2_diag_q4_det_ec_off_rp1.log",
                    "s2_diag_q4_det_ec_lfu_rp1.log", "s2_diag_q4_det_ec_lfu_rp1_oo1.log",
                    "s2_diag_q4_spec_ngram_force_editing_off.log", "s2_diag_q4_spec_ngram_force_editing_lfu.log",
                    "s2_diag_q4_spec_ngram_force_natural_language_lfu.log", "s2_diag_q4_spec_native_mtp_force_editing_lfu.log",
                    "s2_diag_q4_spec_companion_force_editing_off.log", "s2_diag_q4_spec_companion_force_editing_lfu.log",
                    "s2_diag_lfm3_mt_d2d1.log", "s2_diag_lfm3_mt_d2d0.log", "s2_diag_lfm3_mt_cpu.log",
                    "s2_diag_g4e_ngram_force_natural_language_fa1.log", "s2_diag_g4e_ngram_force_natural_language_fa0.log",
                    "s2_diag_g4e_companion_force_reasoning_fa1.log", "s2_diag_g4e_companion_force_reasoning_fa0.log",
                ])
            for rname in ("closure_done.json", RESULT_FILENAME, ROWS_FILENAME, "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", LOG_FILENAME, *extra_dl):
                _download_opt(args.session, f"/content/z10b/{rname}", out_dir / rname, 60, invoke)
            if (out_dir / RESULT_FILENAME).is_file() and err_msg is None:
                outcome = str(json.loads((out_dir / RESULT_FILENAME).read_text(encoding="utf-8")).get("status", outcome))
            keep_outcomes = ("PASS", "PARTIAL") if args.keep_on_partial else ("PASS",)
            keep_alive_ok = bool(args.keep_session and outcome in keep_outcomes and err_msg is None)
            terminated = False if keep_alive_ok else _stop_with_retries(args.session, invoke, retries=3, timeout=45)
        else:
            keep_alive_ok = False
            terminated = None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        delta = round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None
        _write_atomic(out_dir / "cu_accounting.json", {
            **COLAB_ENV_META, "mode": args.mode, "session": args.session, "budget": budget,
            "cand_sha": cand_sha, "engine_tree_sha": engine_tree_sha, "outcome": outcome, "error": err_msg,
            "session_terminated": terminated, "kept_alive": keep_alive_ok,
            "reused_session": bool(args.reuse_session), "cu_before": cu_before, "cu_after": cu_after, "cu_delta": delta,
        })
        print(f"[cleanup] session={args.session} terminated={terminated} outcome={outcome} cu_delta={delta}", flush=True)
    return 0 if outcome in ("PASS", "BLOCKED") else 1


def _self_test() -> int:
    for mode in S1_MODES:
        ns = argparse.Namespace(mode=mode, session=f"s1-{mode}", prior_cu_spent=DEFAULT_PRIOR_CU_SPENT,
                                max_cu_session=DEFAULT_MAX_CU_SESSION, total_cu_ceiling=TOTAL_CLOSURE_CU_CEILING,
                                max_wait_s=DEFAULT_MAX_WAIT_S, ud35_variants=",".join(DEFAULT_UD35_KEYS),
                                companions=",".join(S1_COMPANION_PAIRS.keys()), ud35_gen=64, max_new=128, repeats=3)
        plan = _build_dry_run_plan(ns)
        assert plan["network_calls"] == 0 and plan["environment"] == "COLAB_INDEPENDENT_HW"
    sample = {**COLAB_ENV_META, "mode": "adaptive_matrix", "cand_sha": "a" * 40, "engine_tree_sha": "b" * 40,
              "build_fingerprint": {"source_sha": "a" * 40, "engine_tree_sha": "b" * 40, "compiler": "g++", "cuda_version": "13.0", "sm_arch": "7.5", "cmake_config": "Release"}}
    assert validate_result_record(sample) == []
    print(f"colab_z10f_s1_spec_ud35 self-test PASS (modes={len(S1_MODES)}, ud35={len(QWEN4_UD35_VARIANTS)}, companions={len(S1_COMPANION_PAIRS)})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=S1_MODES, default="adaptive_matrix")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--remote-s1", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-s1-out"))
    p.add_argument("--session", default="zwaan-z10f-s1-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=15)
    p.add_argument("--max-wait-s", type=int, default=DEFAULT_MAX_WAIT_S)
    p.add_argument("--prior-cu-spent", type=float, default=DEFAULT_PRIOR_CU_SPENT)
    p.add_argument("--max-cu-session", type=float, default=DEFAULT_MAX_CU_SESSION)
    p.add_argument("--total-cu-ceiling", type=float, default=TOTAL_CLOSURE_CU_CEILING)
    p.add_argument("--ud35-variants", default=",".join(DEFAULT_UD35_KEYS))
    p.add_argument("--ud35-gen", type=int, default=64)
    p.add_argument("--companions", default=",".join(S1_COMPANION_PAIRS.keys()))
    p.add_argument("--draft-ngls", default="0,99")
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--allow-concurrent-sessions", action="store_true")
    p.add_argument("--keep-session", action="store_true")
    p.add_argument("--keep-on-partial", action="store_true")
    p.add_argument("--reuse-session", action="store_true")
    p.add_argument("--keep-models", action="store_true")
    p.add_argument("--companion-checks-only", action="store_true")
    p.add_argument("--san-suites", default="asan,tsan")
    args = p.parse_args()
    if args.self_test: return _self_test()
    if args.dry_run: print(json.dumps(_build_dry_run_plan(args), indent=2)); return 0
    if args.remote_s1:
        if args.ud35_gen < 1: p.error("--ud35-gen must be >= 1")
        return _remote_s1(args)
    if args.host_launch:
        if args.ud35_gen < 1: p.error("--ud35-gen must be >= 1")
        return _host_launch(args)
    p.error("specify --self-test, --dry-run, --remote-s1, or --host-launch"); return 2


if __name__ == "__main__":
    raise SystemExit(main())
