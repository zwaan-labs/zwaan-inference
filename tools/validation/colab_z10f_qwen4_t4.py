#!/usr/bin/env python3
"""Wave 3B-R2 Colab SM75 harness: Qwen4-35B-A3B UD-Q4_K_M T4 16 GB validation.

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`).
Zero GGML patches (unmodified `1579b02`). Enforces mandatory pre-flight RAM/disk gate
BEFORE downloading multi-shard weights. `100 tok/s` is a research target only (never
a pass/fail gate; zero competitor-superiority claims vs Basalt).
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

from colab_z10f_qwen4_probes import (  # noqa: E402
    EXPECTED_ACTIVE_EXPERTS_PER_TOK,
    EXPECTED_TRUNK_LAYERS,
    LLAMA_TIMING_PROBE_CPP,
    Q4_NGRAM_PROBE_CPP,
    REQUIRED_NGRAM_SYMBOLS,
    STAGE2_NGRAM_AUDIT,
    STAGE2_WORKLOADS,
    check_trunk_layers,
    compare_greedy_tokens,
    parse_prompt_ids,
    prompt_sha256,
    run_ec_diag_probes,
    run_parity_ablation,
    summarize_expert_load,
)
from colab_z10f_real_models import (  # noqa: E402
    REAL_MODELS_MANIFEST, _download_model, _run_z5_once, _sha256_file, _strip_tokens, _write_atomic,
)

MIN_RAM_GIB = 40.0
MIN_DISK_GIB = 45.0
COLAB_HIGH_RAM_FLAG = "--high-mem"
EC_SLOT_SWEEP: tuple[int, ...] = (0, 512, 1024)
# Narrowed to the 3 remaining Wave 3A gaps (flan_t5_small, mobilellm, and #39 passed in Wave 3B).
WAVE3A_FIX_KEYS: tuple[str, ...] = ("qwen2vl_2b_mm", "bitnet_i2s", "modernbert")
RESULT_FILENAME = "qwen4_t4_r2_result.json"

# Live-API-verified un-gated (gated=false) 2-shard Qwen4-35B-A3B UD-Q4_K_M (32.77 GiB total).
QWEN4_SHARDS: tuple[dict[str, Any], ...] = (
    {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        "path": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "filename": "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "size_bytes": 23664328800,
        "sha256": "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
    },
    {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        "path": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        "filename": "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        "size_bytes": 11520258240,
        "sha256": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    },
)


def check_preflight_capacity(hw: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Fail-closed RAM/disk gate checked strictly BEFORE downloading Qwen4-35B-A3B shards."""
    mem = hw.get("mem_mib") or {}
    mem_total_gib = round(float(mem.get("MemTotal") or 0.0) / 1024.0, 2)
    mem_avail_gib = round(float(mem.get("MemAvailable") or 0.0) / 1024.0, 2)
    disk_free_gib = float(hw.get("disk_free_gib") or 0.0)
    reasons: list[str] = []
    if mem_total_gib < MIN_RAM_GIB:
        reasons.append(f"MemTotal {mem_total_gib} GiB < {MIN_RAM_GIB} GiB")
    if disk_free_gib < MIN_DISK_GIB:
        reasons.append(f"disk_free {disk_free_gib} GiB < {MIN_DISK_GIB} GiB")
    return (not reasons), {
        "mem_total_gib": mem_total_gib, "mem_avail_gib": mem_avail_gib,
        "disk_free_gib": disk_free_gib, "min_ram_gib": MIN_RAM_GIB,
        "min_disk_gib": MIN_DISK_GIB, "passed": not reasons, "reasons": reasons,
    }


def _download_shards(models_dir: Path, hb_path: Path | None = None) -> tuple[Path | None, list[dict[str, Any]]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []
    first: Path | None = None
    for idx, s in enumerate(QWEN4_SHARDS, 1):
        if hb_path is not None:
            _write_atomic(hb_path, {"ts": time.time(), "phase": f"download_qwen4_shard_{idx}", "alive": True})
        dst = models_dir / s["filename"]
        url = f"https://huggingface.co/{s['repo']}/resolve/{s['rev']}/{s['path']}"
        if not dst.is_file() or dst.stat().st_size != s["size_bytes"]:
            p = subprocess.run(["curl", "-fSL", "--retry", "3", "--retry-delay", "3", "-o", str(dst), url],
                               text=True, errors="replace", capture_output=True, timeout=900, check=False)
            if p.returncode != 0 or not dst.is_file() or dst.stat().st_size != s["size_bytes"]:
                dst.unlink(missing_ok=True)
                meta.append({"filename": s["filename"], "error": f"dl_rc_{p.returncode}", "stderr_tail": (p.stderr or "")[-240:]})
                return None, meta
        meta.append({"filename": s["filename"], "size_bytes": dst.stat().st_size, "expected_sha256": s["sha256"], "url": url})
        if first is None:
            first = dst
    return first, meta


def _run_proc_with_progress_hb(
    cmd: list[str], *, env: dict[str, str], timeout_s: int = 600,
    hb_path: Path | None = None, hb_phase: str = "", watch_paths: tuple[Path, ...] = (),
    poll_s: float = 10.0,
) -> tuple[int, str, str]:
    """Run subprocess and emit heartbeat ONLY on real stdout/stderr/file-size growth."""
    import threading

    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace", bufsize=1,
    )
    lock = threading.Lock()
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    counts = {"bytes": 0}

    def _drain(stream: Any, dst: list[str]) -> None:
        while True:
            chunk = stream.readline()
            if not chunk:
                break
            dst.append(chunk)
            with lock:
                counts["bytes"] += len(chunk)

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start(); t_err.start()

    def _sig() -> tuple[int, ...]:
        with lock:
            b = counts["bytes"]
        return (b, *(p.stat().st_size if p.is_file() else 0 for p in watch_paths))

    t0 = time.monotonic()
    last_sig = _sig()
    last_emit = t0
    if hb_path is not None:
        _write_atomic(hb_path, {"ts": time.time(), "phase": hb_phase, "alive": True, "bytes": sum(last_sig), "pid": proc.pid})
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if (now - t0) >= timeout_s:
                proc.kill()
                proc.wait(timeout=10)
                t_out.join(timeout=5); t_err.join(timeout=5)
                raise subprocess.TimeoutExpired(cmd, timeout_s, output="".join(out_chunks), stderr="".join(err_chunks))
            cur_sig = _sig()
            if hb_path is not None and cur_sig != last_sig and (now - last_emit) >= poll_s:
                _write_atomic(hb_path, {"ts": time.time(), "phase": hb_phase, "alive": True, "bytes": sum(cur_sig), "pid": proc.pid})
                last_sig, last_emit = cur_sig, now
            time.sleep(min(poll_s, 0.25))
        t_out.join(timeout=10); t_err.join(timeout=10)
        cur_sig = _sig()
        if hb_path is not None and cur_sig != last_sig:
            _write_atomic(hb_path, {"ts": time.time(), "phase": hb_phase, "alive": True, "bytes": sum(cur_sig), "pid": proc.pid})
        return proc.returncode, "".join(out_chunks), "".join(err_chunks)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        t_out.join(timeout=5); t_err.join(timeout=5)


def _summarize_numeric_trials(vals: list[Any]) -> dict[str, Any]:
    import statistics

    nums = [float(v) for v in vals if isinstance(v, (int, float))]
    if not nums:
        return {"values": [], "median": None, "mean": None, "min": None, "max": None, "first": None, "last": None}
    return {
        "values": [round(x, 3) for x in nums],
        "median": round(float(statistics.median(nums)), 3),
        "mean": round(float(statistics.fmean(nums)), 3),
        "min": round(min(nums), 3),
        "max": round(max(nums), 3),
        "first": round(nums[0], 3),
        "last": round(nums[-1], 3),
    }


def _tokens_fnv1a(toks: list[int] | None) -> str | None:
    if toks is None:
        return None
    h = 14695981039346656037
    for t in toks:
        v = int(t) & 0xFFFFFFFF
        for sh in (0, 8, 16, 24):
            h = ((h ^ ((v >> sh) & 0xFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def _extract_exec_fingerprint(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "repack_active", "repack_skipped_reason", "repack_q4k_tensors", "repack_native_q4k_tensors",
        "ple_storage_backed", "prefill_op_offload_enabled", "prefill_op_offload_reason",
        "op_offload_enabled", "ec_active", "ec_mode", "ec_res", "ec_hits", "ec_misses",
        "ec_evictions", "ec_hit_rate", "hs_active", "hs_tokens", "sd_tokens",
        "z4k_mul_mat_calls", "z4k_mul_mat_id_calls",
    )
    return {k: row.get(k) for k in keys if k in row}


def _compare_trial_tokens_and_routing(
    trial_toks: list[list[int] | None], fps: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    struct_keys = (
        "repack_active", "repack_skipped_reason", "ple_storage_backed",
        "prefill_op_offload_enabled", "op_offload_enabled", "ec_active", "hs_active",
    )
    pairs: list[dict[str, Any]] = []
    all_exact = len(trial_toks) > 0 and all(t is not None for t in trial_toks)
    for i in range(len(trial_toks)):
        for j in range(i + 1, len(trial_toks)):
            cmp = compare_greedy_tokens(trial_toks[i], trial_toks[j])
            ex = cmp.get("full_sequence_exact_vs_llama")
            if ex is not True:
                all_exact = False
            pairs.append({"i": i, "j": j, "exact": ex, "first_mismatch_idx": cmp.get("first_mismatch_idx")})
    config_shift = False
    hr_shift = False
    if len(fps) >= 2:
        ref_s = {k: fps[0].get(k) for k in struct_keys}
        config_shift = any({k: fp.get(k) for k in struct_keys} != ref_s for fp in fps[1:])
        hrs = [fp.get("ec_hit_rate") for fp in fps if isinstance(fp.get("ec_hit_rate"), (int, float))]
        if len(hrs) >= 2 and (max(hrs) - min(hrs)) > 1e-4:
            hr_shift = True
    if all_exact:
        cls = "IDENTICAL_TOKENS_EC_HITRATE_SHIFT_ONLY" if hr_shift else "IDENTICAL_TOKENS_SAME_ROUTING"
    else:
        cls = "TOKEN_DIVERGENCE_CONFIG_SHIFT" if config_shift else "TOKEN_DIVERGENCE_SAME_CONFIG"
    return {"all_trials_exact": all_exact, "pairs": pairs, "config_shift": config_shift, "ec_hit_rate_shift": hr_shift}, cls


def _run_z5_metrics(
    binary: Path, env: dict[str, str], model: Path, tag: str, ctx: int, pp: int, gen: int, *,
    ngl: int, ec_slots: int, cold: bool, threads: int, trials: int = 3,
    ec_mode: str = "lfu", repack: str = "native", attn: str = "auto", paged_kv: bool = True,
    print_ids: bool = True, dump_logits_topk: int = 0,
    hb_path: Path | None = None, hb_phase: str = "", timeout_s: int = 600,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix=f"q4_{tag}_", suffix=".jsonl", delete=False) as tf:
        jout = Path(tf.name)
    run_env = dict(env)
    run_env["ZWAAN_CPU_REPACK"] = repack
    ec_args = ["--expert-cache", "off"] if ec_mode == "off" else ["--expert-cache", ec_mode, "--expert-cache-slots", str(ec_slots)]
    cmd = [
        str(binary), "--model", str(model), "--mode", "moe-cpu", "--tag", tag,
        "--ngl", str(ngl), "--ctx", str(ctx), "--pp", str(pp), "--gen", str(gen),
        "--kv", "f16", "--attn", attn, *(["--paged-kv"] if paged_kv else []),
        "--threads", str(threads), "--threads-batch", str(max(threads, os.cpu_count() or 4)),
        "--trials", str(trials), *ec_args,
        *(["--no-warmup", "--expert-cache-cold"] if (cold and ec_mode != "off") else (["--no-warmup"] if cold else [])),
        *(["--print-ids"] if print_ids else []),
        *(["--dump-logits-topk", str(dump_logits_topk)] if dump_logits_topk > 0 else []),
        "--phase-timers", "--json-out", str(jout),
    ]
    rows: list[dict[str, Any]] = []
    try:
        if hb_path is not None:
            rc, stdout_s, stderr_s = _run_proc_with_progress_hb(
                cmd, env=run_env, timeout_s=timeout_s, hb_path=hb_path,
                hb_phase=hb_phase or f"z5_{tag}", watch_paths=(jout,),
            )
        else:
            p = subprocess.run(cmd, env=run_env, text=True, errors="replace", capture_output=True, timeout=timeout_s, check=False)
            rc, stdout_s, stderr_s = p.returncode, p.stdout, p.stderr
        if jout.is_file():
            for ln in jout.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip().startswith("{"):
                    rows.append(json.loads(ln))
        pids = parse_prompt_ids(stdout_s) if print_ids else None
        trial_toks = [r.get("gen_tokens") for r in rows]
        trial_fps = [_extract_exec_fingerprint(r) for r in rows]
        t_parity, rvt_cls = _compare_trial_tokens_and_routing(trial_toks, trial_fps)
        dec_stats = _summarize_numeric_trials([r.get("decode_tok_s") for r in rows])
        pp_stats = _summarize_numeric_trials([r.get("prefill_tok_s") for r in rows])
        return {
            "tag": tag, "exit_code": rc, "status": "OK" if (rc == 0 and rows) else "FAIL",
            "cmd": " ".join(cmd), "trials": [_strip_tokens(r) for r in rows],
            "trial_gen_tokens": trial_toks,
            "trial_tokens_fnv1a": [_tokens_fnv1a(t) for t in trial_toks],
            "trial_exec_fingerprints": trial_fps,
            "trial_stats": {"decode_tok_s": dec_stats, "prefill_tok_s": pp_stats},
            "within_run_token_parity": t_parity,
            "routing_vs_token_classification": rvt_cls,
            "prompt_ids_sha256": prompt_sha256(pids),
            "gen_tokens_head_8": (rows[-1].get("gen_tokens") or [])[:8] if rows else None,
            "gen_tokens": rows[-1].get("gen_tokens") if rows else None,
            "stderr_tail": (stderr_s or "")[-320:] if rc != 0 else "",
        }
    except Exception as exc:
        return {"tag": tag, "status": "FAIL", "error": str(exc), "cmd": " ".join(cmd), "trials": []}
    finally:
        jout.unlink(missing_ok=True)


def _probe_stage2_ngram_symbols(ext_so: Path) -> list[str]:
    if not ext_so.is_file():
        return []
    p = subprocess.run(["nm", "-D", "--defined-only", str(ext_so)], text=True, errors="replace", capture_output=True, check=False)
    return sorted(ln.split()[-1] for ln in (p.stdout or "").splitlines() if " T zwaan_spec_ngram_" in ln)


def _run_stage2_ngram_spec(work: Path, bdir: Path, ggml_dir: Path, model_p: Path, zenv: dict[str, str], *,
                           threads: int, max_new: int = 32) -> dict[str, Any]:
    """Unconditional Stage 2 harness: keeps native and opt-in speculative strictly separated."""
    ext_so = bdir / "out/libzwaan_native_ext.so"
    syms = _probe_stage2_ngram_symbols(ext_so)
    missing = sorted(set(REQUIRED_NGRAM_SYMBOLS) - set(syms))
    if missing:
        return {"status": "PENDING_WAVE25B_SYMBOL", "ext_so_present": ext_so.is_file(),
                "detected_symbols": syms, "missing_symbols": missing, "workloads_configured": list(STAGE2_WORKLOADS)}
    psrc, pbin = Path("/tmp/q4_ngram_probe.cpp"), Path("/tmp/q4_ngram_probe")
    psrc.write_text(Q4_NGRAM_PROBE_CPP, encoding="utf-8")
    try:
        cp = subprocess.run([
            "g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(psrc),
            f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
            "-lzwaan_native_ext", "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(pbin),
        ], text=True, errors="replace", capture_output=True, timeout=120, check=False)
        if cp.returncode != 0:
            return {"status": "PROBE_BUILD_FAIL", "detected_symbols": syms, "rc": cp.returncode, "stderr_tail": (cp.stderr or "")[-400:]}
        cmd = [str(pbin), "--model", str(model_p), "--ngl", "99", "--cpu-moe", "--ctx", "512", "--threads", str(threads), "--max-new", str(max_new)]
        for k, txt in STAGE2_WORKLOADS.items():
            cmd.extend(["--wl", k, txt])
        run_env = dict(zenv)
        run_env["ZWAAN_CPU_REPACK"] = "native"
        rp = subprocess.run(cmd, env=run_env, text=True, errors="replace", capture_output=True, timeout=600, check=False)
        rows = [json.loads(ln) for ln in (rp.stdout or "").splitlines() if ln.strip().startswith("{")]
        wl_rows = [r for r in rows if "workload" in r]
        all_exact = bool(wl_rows) and len(wl_rows) == len(STAGE2_WORKLOADS) and all(r.get("greedy_token_exact") for r in wl_rows)
        all_ok = bool(wl_rows) and len(wl_rows) == len(STAGE2_WORKLOADS) and all(r.get("status") == "OK" for r in wl_rows)
        return {
            "status": "PASS" if (rp.returncode == 0 and all_ok and all_exact) else ("PARTIAL" if wl_rows else "FAIL"),
            "ext_so_present": True, "detected_symbols": syms, "exit_code": rp.returncode, "n_seq_max": 1,
            "all_greedy_exact": all_exact, "max_new_tokens": max_new,
            "metric_basis": "zwaan_spec_ngram_stats_t.effective_tok_s (end-to-end incl. prefill; separate from Stage 1 decode_tok_s)",
            "workloads": {r["workload"]: r for r in wl_rows}, "raw_rows": rows,
            "stderr_tail": (rp.stderr or "")[-320:] if rp.returncode != 0 else "",
        }
    except Exception as exc:
        return {"status": "FAIL", "detected_symbols": syms, "error": str(exc)}
    finally:
        psrc.unlink(missing_ok=True)
        pbin.unlink(missing_ok=True)


def _run_wave3a_fixes_retest(work: Path, bdir: Path, ggml_dir: Path, zenv: dict[str, str], binary: Path,
                             models_dir: Path, hb_path: Path, on_progress: Any, *,
                             retest_olmoe_ec: bool = False, fix_keys: tuple[str, ...] = WAVE3A_FIX_KEYS) -> dict[str, Any]:
    """Re-verify selected Wave 3A gaps + optional olmoe_q40 uniform EC regression check."""
    from colab_z10f_ref_parity import _run_probe  # noqa: E402
    from colab_z10f_wave3 import EXT_PROBE_CPP, WAVE3_EXTRA_MANIFEST  # noqa: E402

    out: dict[str, Any] = {"status": "IN_PROGRESS", "checkpoints": [], "olmoe_ec_regression": None}
    esrc, ebin = Path("/tmp/w3f_ext.cpp"), Path("/tmp/w3f_ext")
    esrc.write_text(EXT_PROBE_CPP, encoding="utf-8")
    try:
        subprocess.check_call([
            "g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(esrc),
            f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
            "-lzwaan_native_ext", "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(ebin),
        ], timeout=120)
        for key in fix_keys:
            entry = WAVE3_EXTRA_MANIFEST[key]
            _write_atomic(hb_path, {"ts": time.time(), "phase": f"retest_{key}", "alive": True})
            mp, dl = _download_model(entry, models_dir)
            if mp is None:
                out["checkpoints"].append({"key": key, "kind": entry["kind"], "status": "DOWNLOAD_FAILED", "dl": dl})
            elif entry["kind"] in ("encode", "encdec", "mm"):
                cpu_r = _run_probe([str(ebin), "--kind", entry["kind"], "--model", str(mp), "--ngl", "0"], zenv, timeout=240)
                gpu_r = _run_probe([str(ebin), "--kind", entry["kind"], "--model", str(mp), "--ngl", "99"], zenv, timeout=240)
                out["checkpoints"].append({"key": key, "kind": entry["kind"], "repo": entry["repo"], "rev": entry["rev"], "dl": dl, "cpu": cpu_r, "gpu": gpu_r})
            else:
                gpu_r = _strip_tokens(_run_z5_once(binary, zenv, mp, f"w3f_{key}_gpu", "gpu", 99, 512, 64, 16))
                cpu_r = _strip_tokens(_run_z5_once(binary, zenv, mp, f"w3f_{key}_cpu", "cpu", 0, 512, 64, 16, timeout=300))
                out["checkpoints"].append({"key": key, "kind": "gen", "repo": entry["repo"], "rev": entry["rev"], "dl": dl, "gpu": gpu_r, "cpu": cpu_r})
            if mp is not None:
                mp.unlink(missing_ok=True)
            on_progress(out)
        if retest_olmoe_ec:
            ol_entry = next(e for e in REAL_MODELS_MANIFEST if e["key"] == "olmoe_q40")
            _write_atomic(hb_path, {"ts": time.time(), "phase": "retest_olmoe_ec", "alive": True})
            ol_p, ol_dl = _download_model(ol_entry, models_dir)
            if ol_p is not None:
                rec = _run_z5_metrics(binary, zenv, ol_p, "w3f_olmoe_ec256", 512, 64, 32, ngl=99, ec_slots=256, cold=True, threads=4, trials=1)
                out["olmoe_ec_regression"] = {"dl": ol_dl, "status": rec.get("status"), "expert_load": summarize_expert_load(rec["trials"][-1]) if rec.get("trials") else None, **_strip_tokens(rec)}
                ol_p.unlink(missing_ok=True)
            else:
                out["olmoe_ec_regression"] = {"status": "DOWNLOAD_FAILED", "dl": ol_dl}
            on_progress(out)
        out["status"] = "PASS" if all((c.get("cpu") or {}).get("status") == "OK" and (c.get("gpu") or {}).get("status") == "OK" for c in out["checkpoints"]) else "PARTIAL"
        on_progress(out)
        return out
    except Exception as exc:
        out["status"] = "FAIL"
        out["error"] = str(exc)
        on_progress(out)
        return out
    finally:
        for fp in (esrc, ebin):
            fp.unlink(missing_ok=True)


def _pick_r3_slots(probes: list[dict[str, Any]]) -> tuple[int, str]:
    by_lbl = {r["label"]: r for r in probes}
    r0 = by_lbl.get("0") or {}
    pos = [r for lbl, r in by_lbl.items() if lbl in ("1024", "2048") and r.get("status") == "OK"]
    best_pos = max(pos, key=lambda x: float(x.get("decode_tok_s") or 0.0), default=None)
    if r0.get("status") == "OK":
        d0 = float(r0.get("decode_tok_s") or 0.0)
        dp = float(best_pos.get("decode_tok_s") or 0.0) if best_pos else 0.0
        if not best_pos or d0 >= 0.85 * dp:
            return 0, f"auto_ok (d0={d0:.2f} vs best_pos={dp:.2f})"
        return int(best_pos["requested_slots"]), f"fallback_auto_regressed (d0={d0:.2f} < 0.85*{dp:.2f})"
    if best_pos:
        return int(best_pos["requested_slots"]), f"fallback_auto_failed (status={r0.get('status')})"
    return 0, "default_auto"


def _run_llama_ref_row(pbin: Path, lenv: dict[str, str], model_p: Path, ctx_len: int, pp_len: int, thr: int,
                       oo: int | None, warm_tokens: list[int] | None, warm_psha: str | None,
                       *, gen_len: int = 32, warmup: bool = False, trials: int = 1,
                       cold_tokens: list[int] | None = None,
                       hb_path: Path | None = None, hb_phase: str = "", timeout_s: int = 600) -> dict[str, Any]:
    cmd = [str(pbin), "--model", str(model_p), "--ngl", "99", "--cpu-moe",
           *(["--op-offload", str(oo)] if oo is not None else []),
           *(["--warmup"] if warmup else []),
           *(["--trials", str(max(1, trials))] if trials > 1 else []),
           "--ctx", str(ctx_len), "--pp", str(pp_len), "--gen", str(gen_len), "--threads", str(thr)]
    try:
        if hb_path is not None:
            rc, stdout_s, stderr_s = _run_proc_with_progress_hb(
                cmd, env=lenv, timeout_s=timeout_s, hb_path=hb_path,
                hb_phase=hb_phase or f"llama_ref_{ctx_len}_oo{oo}",
            )
        else:
            lp = subprocess.run(cmd, env=lenv, text=True, errors="replace", capture_output=True, timeout=timeout_s, check=False)
            rc, stdout_s, stderr_s = lp.returncode, lp.stdout, lp.stderr
    except Exception as exc:
        return {"status": "FAIL", "error": str(exc), "cmd": " ".join(cmd)}
    lines = [ln for ln in (stdout_s or "").splitlines() if ln.strip().startswith("{")]
    ll_row = json.loads(lines[-1]) if (rc == 0 and lines) else {"status": "FAIL", "rc": rc, "stderr_tail": (stderr_s or "")[-300:]}
    ll_psha = prompt_sha256(ll_row.pop("prompt_ids", None))
    ll_row.pop("logits_topk", None)
    ll_cold_toks = ll_row.pop("cold_gen_tokens", None)
    ll_trial_toks = ll_row.get("trial_gen_tokens") or ([ll_row.get("gen_tokens")] if ll_row.get("gen_tokens") is not None else [])
    ll_dec_stats = _summarize_numeric_trials(ll_row.get("trial_decode_tok_s") or ([ll_row.get("decode_tok_s")] if ll_row.get("decode_tok_s") is not None else []))
    ll_pp_stats = _summarize_numeric_trials(ll_row.get("trial_prefill_tok_s") or ([ll_row.get("prefill_tok_s")] if ll_row.get("prefill_tok_s") is not None else []))
    ll_wparity, _ = _compare_trial_tokens_and_routing(ll_trial_toks, [])
    extra: dict[str, Any] = {
        "prompt_ids_sha256_llama": ll_psha, "prompt_ids_sha256_zwaan": warm_psha,
        "prompts_match": (ll_psha == warm_psha) if (ll_psha and warm_psha) else None,
        "trial_stats": {"decode_tok_s": ll_dec_stats, "prefill_tok_s": ll_pp_stats},
        "decode_tok_s_median": ll_dec_stats["median"],
        "decode_tok_s_mean": ll_dec_stats["mean"],
        "prefill_tok_s_median": ll_pp_stats["median"],
        "prefill_tok_s_mean": ll_pp_stats["mean"],
        "within_run_token_parity": ll_wparity,
        **compare_greedy_tokens(warm_tokens, ll_row.get("gen_tokens")),
    }
    if ll_cold_toks is not None:
        extra["zwaan_cold_vs_llama_cold_parity"] = compare_greedy_tokens(cold_tokens, ll_cold_toks)
        extra["llama_cold_vs_warm_parity"] = compare_greedy_tokens(ll_cold_toks, ll_row.get("gen_tokens"))
    ll_row.update(extra)
    return ll_row


def _remote_qwen4_t4(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve()
    os.environ["Z10B_REMOTE_DIR"] = str(work)
    sys.path.insert(0, str(work))
    res_name = "qwen4_t4_r3_native_result.json" if args.r3_native else ("qwen4_t4_r2_tail_result.json" if args.tail_only else RESULT_FILENAME)
    out_path = work / res_name
    try:
        import colab_z10b_worker as zw  # type: ignore

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "preflight", "alive": True})
        hw = zw._discover_hw()
        cap_ok, cap_info = check_preflight_capacity(hw)
        res: dict[str, Any] = {
            "schema_version": "zwaan.z10f.qwen4_t4.r3_native.v1" if args.r3_native else ("zwaan.z10f.qwen4_t4.r2_tail.v1" if args.tail_only else "zwaan.z10f.qwen4_t4.r2.v1"),
            "mode": "r3_native" if args.r3_native else ("tail_only" if args.tail_only else "full_r2"),
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False, "zero_competitor_claims": True,
            "hw": hw, "preflight_capacity": cap_info, "ec_slot_sweep": list(EC_SLOT_SWEEP),
            "trunk_layers_check": None, "selected_ec_slots": None, "selected_ec_reason": None,
            "stage1_zwaan": [], "stage1_llama_ref": [], "ec_0_diag_probes": [],
            "parity_ablations": {}, "parity_ablation": None,
            "stage2_ngram_audit": STAGE2_NGRAM_AUDIT, "stage2_runs_unconditionally": True,
            "stage2_ngram_eval": None, "best_native_decode_tok_s": None,
            "status": "BLOCKED" if not cap_ok else "IN_PROGRESS",
        }
        _write_atomic(out_path, res)
        if not cap_ok:
            _write_atomic(work / "closure_done.json", {"rc": 2, "status": "BLOCKED", "reasons": cap_info["reasons"], "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 2, "alive": False})
            return 2

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            res["status"] = "FAIL"
            _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "phase": "c0", "error": c0.get("error"), "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        bdir, ggml_dir = work / "build_cand", work / "ggml_backend"
        subprocess.check_call(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", "zwaan_native_ext"], timeout=600)
        zenv, binary = zw._run_env(bdir, ggml_dir), bdir / "z5_native_bench"
        thr = max(1, (os.cpu_count() or 4) // 2)
        if (args.retest_wave3a_fixes or args.r3_native) and not args.tail_only:
            def _save_retest(val: dict[str, Any]) -> None:
                res["wave3a_fixes_retest"] = val
                _write_atomic(out_path, res)
            fkeys = ("modernbert",) if args.r3_native else WAVE3A_FIX_KEYS
            res["wave3a_fixes_retest"] = _run_wave3a_fixes_retest(
                work, bdir, ggml_dir, zenv, binary, work / "models_retest", work / "closure_hb.json",
                _save_retest, retest_olmoe_ec=(args.retest_olmoe_ec or args.r3_native), fix_keys=fkeys,
            )
            _write_atomic(out_path, res)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "build_llama_ref", "alive": True})
        llama_src, lbuild = work / "llama_ggml", work / "build_llama_ref"
        isa = c0["hw"]["cpu_isa"]
        avx512 = "ON" if (isa.get("avx512f") and isa.get("avx512bw") and isa.get("avx512vl")) else "OFF"
        subprocess.check_call([
            "cmake", "-S", str(llama_src), "-B", str(lbuild), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_BACKEND_DL=ON", "-DGGML_CUDA=OFF", "-DGGML_OPENMP=OFF", "-DGGML_NATIVE=OFF",
            f"-DGGML_AVX2={'ON' if isa.get('avx2') else 'OFF'}", f"-DGGML_FMA={'ON' if isa.get('fma') else 'OFF'}",
            f"-DGGML_F16C={'ON' if isa.get('f16c') else 'OFF'}", f"-DGGML_AVX512={avx512}",
            "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_APP=OFF",
        ], timeout=300)
        subprocess.check_call(["cmake", "--build", str(lbuild), f"-j{os.cpu_count() or 2}", "--target", "llama", "ggml-cpu"], timeout=600)
        shutil.copy2(ggml_dir / "libggml-cuda.so", lbuild / "bin/libggml-cuda.so")
        psrc, pbin = Path("/tmp/q4_llama_timing.cpp"), Path("/tmp/q4_llama_timing")
        psrc.write_text(LLAMA_TIMING_PROBE_CPP, encoding="utf-8")
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{llama_src / 'include'}", f"-I{llama_src / 'ggml/include'}",
                               str(psrc), f"-L{lbuild / 'bin'}", f"-Wl,-rpath,{lbuild / 'bin'}", "-lllama", "-lggml", "-lggml-base", "-o", str(pbin)], timeout=120)

        model_p, dl_meta = _download_shards(work / "models/qwen4", work / "closure_hb.json")
        res["shards_meta"] = dl_meta
        if model_p is None:
            res["status"] = "DOWNLOAD_FAILED"
            _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "status": "DOWNLOAD_FAILED", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        lenv = zw._run_env(lbuild, lbuild / "bin")
        lenv["LD_LIBRARY_PATH"] = f"{lbuild / 'bin'}:{lenv['LD_LIBRARY_PATH']}"
        if args.tail_only:
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "ec_0_diag_probes", "alive": True})
            def _save_ecdiag(rows: list[dict[str, Any]]) -> None:
                res["ec_0_diag_probes"] = rows
                _write_atomic(out_path, res)
            res["ec_0_diag_probes"] = run_ec_diag_probes(binary, zenv, model_p, threads=thr, run_z5=_run_z5_metrics, on_step=_save_ecdiag)
            for ctx_len, pp_len in ((2048, 256), (8192, 512)):
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"parity_ablation_{ctx_len}", "alive": True})
                res["parity_ablations"][str(ctx_len)] = run_parity_ablation(
                    binary, pbin, zenv, lenv, model_p, ctx_len=ctx_len, pp_len=pp_len,
                    ec_slots=1024, threads=thr, run_z5=_run_z5_metrics, gen=16,
                )
                _write_atomic(out_path, res)
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "stage2_ngram", "alive": True})
            res["stage2_ngram_eval"] = _run_stage2_ngram_spec(work, bdir, ggml_dir, model_p, zenv, threads=thr)
            _write_atomic(out_path, res)
            shutil.rmtree(work / "models/qwen4", ignore_errors=True)
            psrc.unlink(missing_ok=True); pbin.unlink(missing_ok=True)
            ec_ok = all(r.get("status") == "OK" for r in res["ec_0_diag_probes"])
            ab_ok = all(len(v.get("zwaan_arms") or []) == 5 for v in res["parity_ablations"].values())
            res["status"] = "PASS" if (ec_ok and ab_ok and (res["stage2_ngram_eval"] or {}).get("status") in ("PASS", "PARTIAL")) else "PARTIAL"
            _write_atomic(out_path, res)
            rc = 0 if res["status"] == "PASS" else 1
            _write_atomic(work / "closure_done.json", {"rc": rc, "status": res["status"], "mode": "tail_only",
                                                       "stage2_status": res["stage2_ngram_eval"]["status"], "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False})
            return rc

        if args.r3_native:
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "r3b_ec_sweep", "alive": True})
            def _save_r3ec(rows: list[dict[str, Any]]) -> None:
                res["ec_0_diag_probes"] = rows
                _write_atomic(out_path, res)
            r3_probes = (("off", "off", 0), ("0", "lfu", 0), ("1024", "lfu", 1024), ("2048", "lfu", 2048))
            res["ec_0_diag_probes"] = run_ec_diag_probes(binary, zenv, model_p, threads=thr, run_z5=_run_z5_metrics, probes=r3_probes, on_step=_save_r3ec)
            best_slots, sel_reason = _pick_r3_slots(res["ec_0_diag_probes"])
            res["selected_ec_slots"], res["selected_ec_reason"] = best_slots, sel_reason
            _write_atomic(out_path, res)
        else:
            slot_sweep_rows, best_slots, best_sweep_dec = [], 0, -1.0
            for cand_slots in EC_SLOT_SWEEP:
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"ec_sweep_{cand_slots}", "alive": True})
                sr = _run_z5_metrics(binary, zenv, model_p, f"q4_sweep_{cand_slots}", 512, 64, 16, ngl=99, ec_slots=cand_slots, cold=False, threads=thr, trials=1, print_ids=False)
                sd = float(sr["trials"][-1].get("decode_tok_s") or 0.0) if sr.get("trials") else -1.0
                slot_sweep_rows.append({"requested_slots": cand_slots, "status": sr.get("status"), "decode_tok_s": sd,
                                        "expert_load": summarize_expert_load(sr["trials"][-1]) if sr.get("trials") else None})
                if sr.get("status") == "OK" and sd > best_sweep_dec:
                    best_sweep_dec, best_slots = sd, cand_slots
            res["ec_slot_sweep_results"], res["selected_ec_slots"], res["selected_ec_reason"] = slot_sweep_rows, best_slots, "r2_sweep_max"
            _write_atomic(out_path, res)

        best_dec, first_div = 0.0, None
        for ctx_len, pp_len in ((512, 64), (2048, 256), (8192, 512)):
            warm_tokens, warm_psha = None, None
            for temp_lbl, cold, trials in (("cold", True, 1), ("warm", False, 3)):
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"stage1_{ctx_len}_{temp_lbl}", "alive": True})
                rec = _run_z5_metrics(binary, zenv, model_p, f"q4_{ctx_len}_{temp_lbl}", ctx_len, pp_len, 32, ngl=99, ec_slots=best_slots, cold=cold, threads=thr, trials=trials)
                exp_load = summarize_expert_load(rec["trials"][-1]) if rec.get("trials") else None
                if rec.get("trials") and res["trunk_layers_check"] is None:
                    res["trunk_layers_check"] = check_trunk_layers(rec["trials"][-1])
                if rec.get("status") == "OK" and not cold:
                    warm_tokens, warm_psha = rec.get("gen_tokens"), rec.get("prompt_ids_sha256")
                    decs = [float(t.get("decode_tok_s") or 0.0) for t in rec["trials"]]
                    if decs:
                        best_dec = max(best_dec, sum(decs) / len(decs))
                res["stage1_zwaan"].append({"ctx": ctx_len, "pp": pp_len, "kind": temp_lbl, "ec_slots": best_slots, "expert_load": exp_load, **_strip_tokens(rec)})
                _write_atomic(out_path, res)
            if args.r3_native:
                arms = {f"op_offload_{oo}": _run_llama_ref_row(pbin, lenv, model_p, ctx_len, pp_len, thr, oo, warm_tokens, warm_psha) for oo in (0, 1)}
                res["stage1_llama_ref"].append({"ctx": ctx_len, "pp": pp_len, "arms": arms, **arms["op_offload_0"]})
            else:
                ll_row = _run_llama_ref_row(pbin, lenv, model_p, ctx_len, pp_len, thr, None, warm_tokens, warm_psha)
                if ll_row.get("greedy_exact_vs_llama") is False and first_div is None:
                    first_div = (ctx_len, pp_len)
                res["stage1_llama_ref"].append({"ctx": ctx_len, "pp": pp_len, **ll_row})
            _write_atomic(out_path, res)

        if first_div is not None and not args.r3_native:
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"parity_ablation_{first_div[0]}", "alive": True})
            res["parity_ablation"] = run_parity_ablation(
                binary, pbin, zenv, lenv, model_p, ctx_len=first_div[0], pp_len=first_div[1],
                ec_slots=best_slots, threads=thr, run_z5=_run_z5_metrics, gen=16,
            )
            _write_atomic(out_path, res)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "stage2_ngram", "alive": True})
        res["stage2_ngram_eval"] = _run_stage2_ngram_spec(work, bdir, ggml_dir, model_p, zenv, threads=thr)
        _write_atomic(out_path, res)

        shutil.rmtree(work / "models/qwen4", ignore_errors=True)
        psrc.unlink(missing_ok=True)
        pbin.unlink(missing_ok=True)
        res["best_native_decode_tok_s"] = round(best_dec, 3) if best_dec > 0 else None
        res["status"] = "PASS" if all(r.get("status") == "OK" for r in res["stage1_zwaan"]) else "PARTIAL"
        _write_atomic(out_path, res)
        rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "status": res["status"], "selected_ec_slots": best_slots,
                                                   "trunk_layers_ok": (res["trunk_layers_check"] or {}).get("passed"),
                                                   "stage2_status": res["stage2_ngram_eval"]["status"], "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False})
        return rc
    except Exception as exc:
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "qwen4_t4_r2_exception", "error": str(exc), "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
        raise


def _host_launch(args: argparse.Namespace) -> int:
    from colab import invoke, invoke_retry  # noqa: E402
    from colab_substrate import parse_compute_units  # noqa: E402
    from colab_z10b_suite import BASE_SHA, _download_opt, _session_alive, _stop_with_retries  # noqa: E402

    out_dir, repo = args.out_dir.resolve(), args.repo.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    engine_tree_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD:engine"], text=True).strip()
    cand_tar, base_tar, src_meta_p = out_dir / "src_cand.tar.gz", out_dir / "src_base.tar.gz", out_dir / "src_meta.json"
    apaths = ("engine", "include", "tests/cpp", "tools")
    subprocess.check_call(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(cand_tar), "HEAD", *apaths])
    subprocess.check_call(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(base_tar), BASE_SHA, *apaths])
    _write_atomic(src_meta_p, {"cand_sha": cand_sha, "base_sha": BASE_SHA, "engine_tree_sha": engine_tree_sha,
                               "cand_tar_sha256": _sha256_file(cand_tar), "base_tar_sha256": _sha256_file(base_tar), "paths": list(apaths)})

    cu_before = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
    res_name = "qwen4_t4_r3_native_result.json" if args.r3_native else ("qwen4_t4_r2_tail_result.json" if args.tail_only else RESULT_FILENAME)
    log_name = "qwen4_t4_r3_native.log" if args.r3_native else ("qwen4_t4_r2_tail.log" if args.tail_only else "qwen4_t4_r2.log")
    started, outcome, err_msg = False, "INFRASTRUCTURE_ERROR", None
    try:
        for attempt in range(2):
            try:
                invoke(240, "start", "-s", args.session, "--gpu", args.gpu, COLAB_HIGH_RAM_FLAG)
                started = True
                break
            except Exception as exc:
                print(f"[start] high-mem attempt {attempt + 1}/2 failed: {exc}", flush=True)
                _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                if attempt == 1:
                    raise
                time.sleep(5)
        with tempfile.TemporaryDirectory(prefix="z10f_q4r2_") as td:
            mk = Path(td) / "mk.py"
            mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for fn in ("colab_z10b_worker.py", "colab_z10f_real_models.py", "colab_z10f_ref_parity.py",
                       "colab_z10f_wave3.py", "colab_z10f_qwen4_probes.py", "colab_z10f_qwen4_t4.py"):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(SCRIPT_DIR / fn), f"/content/z10b/{fn}")
            for lp, rp in ((cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"), (src_meta_p, "/content/z10b/src_meta.json")):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_qwen4_t4.py", "--remote-qwen4-t4", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
            if args.tail_only:
                cmd_args.append("--tail-only")
            if args.r3_native:
                cmd_args.append("--r3-native")
            if args.retest_wave3a_fixes:
                cmd_args.append("--retest-wave3a-fixes")
            if args.retest_olmoe_ec:
                cmd_args.append("--retest-olmoe-ec")
            launch = Path(td) / "launch.py"
            launch.write_text(f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], stdin=subprocess.DEVNULL, stdout=open('/content/z10b/{log_name}','w'), stderr=subprocess.STDOUT, start_new_session=True)\nprint('PID=' + str(p.pid))\n", encoding="utf-8")
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch)).strip(), flush=True)
        t0, consec_fail, last_marker, last_prog = time.monotonic(), 0, None, time.monotonic()
        while (time.monotonic() - t0) < args.max_wait_s:
            time.sleep(args.poll_s)
            elapsed = int(time.monotonic() - t0)
            hb_p = out_dir / "closure_hb.json"
            if _download_opt(args.session, "/content/z10b/closure_hb.json", hb_p, 45, invoke):
                consec_fail = 0
                hb = json.loads(hb_p.read_text(encoding="utf-8"))
                marker = (hb.get("ts"), hb.get("phase"))
                if marker != last_marker:
                    last_marker, last_prog = marker, time.monotonic()
                print(f"[poll {elapsed}s] phase={hb.get('phase')} alive={hb.get('alive')}", flush=True)
                _download_opt(args.session, f"/content/z10b/{res_name}", out_dir / res_name, 60, invoke)
                if hb.get("alive") is False:
                    break
            else:
                consec_fail += 1
                if consec_fail >= 3 and _session_alive(args.session, invoke) is False:
                    outcome, err_msg = "SESSION_DEAD", "session vanished"
                    break
                if consec_fail >= 12:
                    outcome, err_msg = "TRANSPORT_FAILURE", "12 consecutive hb failures"
                    break
            if (time.monotonic() - last_prog) > 900:
                outcome, err_msg = "HEARTBEAT_STALL", "hb stalled >900s"
                break
        else:
            outcome, err_msg = "TIMEOUT", f"exceeded max_wait_s={args.max_wait_s}"
    except Exception as exc:
        outcome, err_msg = "INFRASTRUCTURE_ERROR", str(exc)
    finally:
        if started:
            for rname in ("closure_done.json", res_name, "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", log_name):
                _download_opt(args.session, f"/content/z10b/{rname}", out_dir / rname, 60, invoke)
            terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45)
        else:
            terminated = None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        if (out_dir / res_name).is_file() and err_msg is None:
            outcome = str(json.loads((out_dir / res_name).read_text(encoding="utf-8")).get("status", outcome))
        _write_atomic(out_dir / "host_outcome.json", {
            "outcome": outcome, "error": err_msg, "cand_sha": cand_sha, "engine_tree_sha": engine_tree_sha,
            "session": args.session, "session_terminated": terminated,
            "compute_units_before": cu_before, "compute_units_after": cu_after,
            "compute_units_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False,
        })
        print(f"[cleanup] session={args.session} terminated={terminated} outcome={outcome} err={err_msg}", flush=True)
    return 0 if outcome in ("PASS", "BLOCKED") else 1


def _self_test() -> int:
    ok_low_ram, info_ram = check_preflight_capacity({"mem_mib": {"MemTotal": 12288, "MemAvailable": 10240}, "disk_free_gib": 200.0})
    assert not ok_low_ram and "MemTotal" in info_ram["reasons"][0]
    ok_low_disk, info_disk = check_preflight_capacity({"mem_mib": {"MemTotal": 52214, "MemAvailable": 50000}, "disk_free_gib": 30.0})
    assert not ok_low_disk and "disk_free" in info_disk["reasons"][0]
    assert check_preflight_capacity({"mem_mib": {"MemTotal": 52214, "MemAvailable": 50000}, "disk_free_gib": 233.0})[0]
    assert len(QWEN4_SHARDS) == 2 and sum(s["size_bytes"] for s in QWEN4_SHARDS) > 30 * 1024 ** 3
    assert STAGE2_NGRAM_AUDIT["status"] == "OPT_IN_DEFAULT_OFF_UNCONDITIONAL_EVAL"
    assert set(STAGE2_WORKLOADS) == {"code", "repetitive_text", "natural_language", "reasoning"}
    assert EC_SLOT_SWEEP == (0, 512, 1024)
    assert WAVE3A_FIX_KEYS == ("qwen2vl_2b_mm", "bitnet_i2s", "modernbert")
    assert RESULT_FILENAME == "qwen4_t4_r2_result.json"
    assert check_trunk_layers({"n_layers": 40, "offloaded_layers": 40, "n_experts_used": 8})["passed"]
    bad_tl = check_trunk_layers({"n_layers": 41, "offloaded_layers": 41, "n_experts_used": 8})
    assert not bad_tl["passed"] and len(bad_tl["reasons"]) == 3
    assert prompt_sha256([1, 2, 3]) == prompt_sha256([1, 2, 3]) and parse_prompt_ids("x\nprompt_ids=[1, 2,3]\n") == [1, 2, 3]
    cmp_d = compare_greedy_tokens([10, 20, 30], [10, 20, 99])
    assert cmp_d["greedy_exact_vs_llama"] is False and cmp_d["first_mismatch_idx"] == 2
    assert compare_greedy_tokens([1, 2], [1, 2])["greedy_exact_vs_llama"] is True
    el = summarize_expert_load({
        "cpu_mmap_mib": 20000.0, "n_layers": 40, "n_experts": 256, "n_experts_used": 8,
        "ec_hit_rate": 0.75, "sd_cpu_miss_ms": 4.2, "ec_groups": 3, "ec_active_groups": 2,
        "ec_detail_reason": "admitted_partial_fallback", "ec_unused_vram_mib": 12.5,
        "ec_cached_layers": 38, "ec_fallback_cpu_layers": 2, "ec_promo_bytes": 1024,
    })
    assert el["active_cpu_experts_per_token"] == EXPECTED_ACTIVE_EXPERTS_PER_TOK * 0.25
    assert 0 < el["active_cpu_expert_bytes_per_token"] < el["total_host_expert_bytes"]
    assert el["ec_groups"] == 3 and el["ec_detail_reason"] == "admitted_partial_fallback"
    assert el["ec_promo_bytes"] == 1024 and el["critical_path_ms"]["sd_cpu_miss_ms"] == 4.2
    for sym in REQUIRED_NGRAM_SYMBOLS:
        assert sym in Q4_NGRAM_PROBE_CPP, f"missing {sym}"
    assert "zwaan_spec_last_error_message" in Q4_NGRAM_PROBE_CPP and "n_seq_max = 1" in Q4_NGRAM_PROBE_CPP
    assert "--op-offload" in LLAMA_TIMING_PROBE_CPP and "--dump-logits-topk" in LLAMA_TIMING_PROBE_CPP and "--cpu-moe" in LLAMA_TIMING_PROBE_CPP
    assert _pick_r3_slots([{"label": "0", "status": "OK", "decode_tok_s": 16.0, "requested_slots": 0}, {"label": "1024", "status": "OK", "decode_tok_s": 16.5, "requested_slots": 1024}])[0] == 0
    assert _pick_r3_slots([{"label": "0", "status": "OK", "decode_tok_s": 10.0, "requested_slots": 0}, {"label": "1024", "status": "OK", "decode_tok_s": 16.5, "requested_slots": 1024}])[0] == 1024
    print(f"colab_z10f_qwen4_t4 R2/R3 self-test PASS (shards={len(QWEN4_SHARDS)}, total_gib={sum(s['size_bytes'] for s in QWEN4_SHARDS) / (1024**3):.2f}, trunk={EXPECTED_TRUNK_LAYERS}, retest_keys={len(WAVE3A_FIX_KEYS)})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-qwen4-t4", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--retest-wave3a-fixes", action="store_true")
    p.add_argument("--retest-olmoe-ec", action="store_true")
    p.add_argument("--tail-only", action="store_true")
    p.add_argument("--r3-native", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-qwen4-t4-r2-out"))
    p.add_argument("--session", default="zwaan-z10f-qwen4-r2-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=20)
    p.add_argument("--max-wait-s", type=int, default=3600)
    args = p.parse_args()
    if args.self_test:
        return _self_test()
    if args.remote_qwen4_t4:
        return _remote_qwen4_t4(args)
    if args.host_launch:
        return _host_launch(args)
    p.error("specify --self-test, --remote-qwen4-t4, or --host-launch")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
