#!/usr/bin/env python3
"""Wave B Colab SM75 validation: dense Q4_0 unmod vs pr33386, MoE regression, plamo2 GPU, GELU probe.

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`).
Reuses `colab.py`, `colab_substrate.py`, `colab_z10b_suite.py`, `colab_z10b_worker.py`,
and `colab_z10f_real_models.py` helpers. Never duplicates manifest or substrate logic.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab_z10f_real_models import (  # noqa: E402
    REAL_MODELS_MANIFEST,
    _build_pr33386_backend,
    _download_model,
    _run_z5_once,
    _sha256_file,
    _strip_tokens,
    _write_atomic,
)

GELU_PROBE_CPP = r"""#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static std::vector<float> eval_gelu(ggml_backend_t be, const std::vector<float> & xs) {
    const int64_t n = static_cast<int64_t>(xs.size());
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 8u, nullptr, true});
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * y = ggml_gelu(ctx, x);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(x, xs.data(), 0, xs.size() * sizeof(float));
    ggml_context * gctx = ggml_init({ggml_tensor_overhead() * 4u + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, y);
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "graph compute failed\n");
        std::exit(2);
    }
    std::vector<float> out(xs.size());
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main() {
    const char * dir = std::getenv("ZWAAN_BACKEND_DIR");
    if (!dir) { std::fprintf(stderr, "ZWAAN_BACKEND_DIR unset\n"); return 1; }
    ggml_backend_load_all_from_path(dir);
    ggml_backend_dev_t cdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!cdev || !gdev) { std::fprintf(stderr, "missing CPU or GPU dev\n"); return 1; }
    ggml_backend_t cbe = ggml_backend_dev_init(cdev, nullptr);
    ggml_backend_t gbe = ggml_backend_dev_init(gdev, nullptr);
    if (!cbe || !gbe) { std::fprintf(stderr, "backend init failed\n"); return 1; }
    const int n = 1025;
    std::vector<float> xs(n);
    for (int i = 0; i < n; ++i) xs[i] = -8.0f + 16.0f * (static_cast<float>(i) / static_cast<float>(n - 1));
    auto yc = eval_gelu(cbe, xs);
    auto yg = eval_gelu(gbe, xs);
    const double kSqrt2OverPi = std::sqrt(2.0 / 3.14159265358979323846);
    const double kInvSqrt2 = 1.0 / std::sqrt(2.0);
    double max_cg = 0.0, sum_cg = 0.0, max_ct = 0.0, max_gt = 0.0, max_ce = 0.0, max_ge = 0.0;
    int wi = 0;
    for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(xs[i]);
        const double rt = 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x)));
        const double re = 0.5 * x * (1.0 + std::erf(x * kInvSqrt2));
        const double dcg = std::fabs(static_cast<double>(yc[i]) - static_cast<double>(yg[i]));
        if (dcg > max_cg) { max_cg = dcg; wi = i; }
        sum_cg += dcg;
        max_ct = std::max(max_ct, std::fabs(static_cast<double>(yc[i]) - rt));
        max_gt = std::max(max_gt, std::fabs(static_cast<double>(yg[i]) - rt));
        max_ce = std::max(max_ce, std::fabs(static_cast<double>(yc[i]) - re));
        max_ge = std::max(max_ge, std::fabs(static_cast<double>(yg[i]) - re));
    }
    const double wx = static_cast<double>(xs[wi]);
    const double wref = 0.5 * wx * (1.0 + std::tanh(kSqrt2OverPi * (wx + 0.044715 * wx * wx * wx)));
    std::printf(
        "{\"n_points\":%d,\"range\":[-8.0,8.0],\"max_abs_cpu_vs_cuda\":%.9e,\"mean_abs_cpu_vs_cuda\":%.9e,"
        "\"max_abs_cpu_vs_tanh_ref\":%.9e,\"max_abs_cuda_vs_tanh_ref\":%.9e,"
        "\"max_abs_cpu_vs_erf_ref\":%.9e,\"max_abs_cuda_vs_erf_ref\":%.9e,"
        "\"worst_x\":%.6f,\"worst_cpu\":%.9f,\"worst_cuda\":%.9f,\"worst_tanh_ref\":%.9f}\n",
        n, max_cg, sum_cg / n, max_ct, max_gt, max_ce, max_ge, wx, yc[wi], yg[wi], wref);
    ggml_backend_free(cbe);
    ggml_backend_free(gbe);
    return 0;
}
"""


def _run_gelu_probe(work: Path, env: dict[str, str]) -> dict[str, Any]:
    inc = work / "llama_ggml/ggml/include"
    lib = work / "ggml_backend"
    src = Path("/tmp/z10f_gelu_probe.cpp")
    exe = Path("/tmp/z10f_gelu_probe")
    try:
        src.write_text(GELU_PROBE_CPP, encoding="utf-8")
        subprocess.check_call(
            ["g++", "-std=c++17", "-O2", f"-I{inc}", str(src), f"-L{lib}", f"-Wl,-rpath,{lib}", "-lggml", "-lggml-base", "-lm", "-o", str(exe)],
            timeout=120,
        )
        p = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=120, check=False)
        if p.returncode != 0:
            return {"status": "FAIL", "exit_code": p.returncode, "stderr_tail": (p.stderr or "")[-400:]}
        line = [ln.strip() for ln in (p.stdout or "").splitlines() if ln.strip().startswith("{")][-1]
        data = json.loads(line)
        data["status"] = "OK"
        return data
    except Exception as exc:
        return {"status": "FAIL", "error": str(exc)}
    finally:
        src.unlink(missing_ok=True)
        exe.unlink(missing_ok=True)


def _run_dense_bench(bench_bin: Path, env: dict[str, str], out_path: Path, threads: int = 4, iters: int = 15) -> dict[str, Any]:
    try:
        p = subprocess.run([str(bench_bin), "--threads", str(threads), "--iters", str(iters)], env=env, text=True, capture_output=True, timeout=300, check=False)
        lines = [ln.strip() for ln in (p.stdout or "").splitlines() if ln.strip().startswith("{")]
        if p.returncode != 0 or not lines:
            err = {"status": "FAIL", "exit_code": p.returncode, "stderr_tail": (p.stderr or "")[-400:]}
            _write_atomic(out_path, err)
            return err
        data = json.loads(lines[-1])
        data["status"] = "OK"
        _write_atomic(out_path, data)
        return data
    except Exception as exc:
        err = {"status": "FAIL", "error": str(exc)}
        _write_atomic(out_path, err)
        return err


def _remote_wave_b(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve()
    os.environ["Z10B_REMOTE_DIR"] = str(work)
    sys.path.insert(0, str(work))
    out_path = work / "wave_b_result.json"
    models_dir = work / "models"
    entry_by_key = {e["key"]: e for e in REAL_MODELS_MANIFEST}
    try:
        import colab_z10b_worker as zw  # type: ignore

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            _write_atomic(work / "closure_done.json", {"rc": 1, "phase": "c0", "error": c0.get("error", "C0 failed"), "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        bdir = work / "build_cand"
        ggml_dir = work / "ggml_backend"
        subprocess.check_call(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", "zwaan_dense_q40_bench"], timeout=300)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "build_pr33386", "alive": True})
        pr_info = _build_pr33386_backend(work, c0["hw"])
        _write_atomic(work / "pr33386_meta.json", pr_info)
        unmod_clean = subprocess.run(["git", "-C", str(work / "llama_ggml"), "status", "--short"], text=True, capture_output=True, check=False).stdout.strip() == ""

        unmod_env = zw._run_env(bdir, ggml_dir)
        pr_dir = Path(pr_info["pr_dir"]) if pr_info.get("applied") else None
        pr_env = zw._run_env(bdir, pr_dir) if pr_dir else None
        binary = bdir / "z5_native_bench"
        dense_bin = bdir / "zwaan_dense_q40_bench"

        res: dict[str, Any] = {
            "schema_version": "zwaan.z10f.wave_b.v1",
            "environment": "COLAB_INDEPENDENT_HW",
            "is_rtx_3050_ti": False,
            "hw": c0["hw"],
            "ggml_unmodified_clean": unmod_clean,
            "pr33386": pr_info,
            "check4_gelu_probe": None,
            "check1_dense_bench": {},
            "check1_dense_models": [],
            "check2_moe_regression": [],
            "check3_plamo2": None,
            "status": "IN_PROGRESS",
        }
        _write_atomic(out_path, res)

        # Check 4: pure-GGML GGML_OP_UNARY(GELU) CPU vs CUDA probe.
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "check4_gelu", "alive": True})
        gelu = _run_gelu_probe(work, unmod_env)
        _write_atomic(work / "gpt2_gelu_probe.json", gelu)
        res["check4_gelu_probe"] = gelu
        _write_atomic(out_path, res)

        # Check 1a: 2D dense Q4_0 microbench (unmodified GGML vs pr33386).
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "check1_bench", "alive": True})
        res["check1_dense_bench"]["unmod"] = _run_dense_bench(dense_bin, unmod_env, work / "dense_q40_unmod.json")
        if pr_env:
            res["check1_dense_bench"]["pr33386"] = _run_dense_bench(dense_bin, pr_env, work / "dense_q40_pr33386.json")
        _write_atomic(out_path, res)

        # Check 1b: real dense CPU Q4_0 models (unmod off, unmod repack, pr33386 repack).
        for key in ("qwen2_q40", "gemma3_q40", "qwen35_q40"):
            entry = entry_by_key[key]
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "check1_models", "last": key, "alive": True})
            mp, dl = _download_model(entry, models_dir)
            if mp is None:
                res["check1_dense_models"].append({"key": key, "dl": dl, "status": "DOWNLOAD_FAILED"})
                _write_atomic(out_path, res)
                continue
            arms = {
                "unmod_off": _run_z5_once(binary, unmod_env, mp, f"wb1_{key}_uoff", "cpu", 0, 512, 64, 32, extra_env={"ZWAAN_CPU_REPACK": "0"}, timeout=420),
                "unmod_repack": _run_z5_once(binary, unmod_env, mp, f"wb1_{key}_urp", "cpu", 0, 512, 64, 32, extra_env={"ZWAAN_CPU_REPACK": "1"}, timeout=420),
            }
            if pr_env:
                arms["pr33386_repack"] = _run_z5_once(binary, pr_env, mp, f"wb1_{key}_pr", "cpu", 0, 512, 64, 32, extra_env={"ZWAAN_CPU_REPACK": "1"}, timeout=420)
            tu, tp = arms["unmod_repack"].get("gen_tokens") or [], (arms.get("pr33386_repack") or {}).get("gen_tokens") or []
            res["check1_dense_models"].append({
                "key": key, "repo": entry["repo"], "rev": entry["rev"], "dl": dl,
                "exact_unmod_vs_pr33386": bool(tu and tp and tu == tp) if tp else None,
                "status": "OK" if all(a["status"] == "OK" for a in arms.values()) else "FAIL",
                "arms": {k: _strip_tokens(v) for k, v in arms.items()},
            })
            _write_atomic(out_path, res)
            mp.unlink(missing_ok=True)

        # Check 2: clean unmodified GGML MoE regression (olmoe_q40, olmoe_q4km).
        for key in ("olmoe_q40", "olmoe_q4km"):
            entry = entry_by_key[key]
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "check2_moe", "last": key, "alive": True})
            mp, dl = _download_model(entry, models_dir)
            if mp is None:
                res["check2_moe_regression"].append({"key": key, "dl": dl, "status": "DOWNLOAD_FAILED"})
                _write_atomic(out_path, res)
                continue
            for vlbl, vargs in (("no_ec", []), ("ec256", ["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold"])):
                arms = {
                    "off": _run_z5_once(binary, unmod_env, mp, f"wb2_{key}_{vlbl}_off", "moe-cpu", 99, 512, 64, 32, extra_args=vargs, extra_env={"ZWAAN_CPU_REPACK": "0"}, timeout=420),
                    "native": _run_z5_once(binary, unmod_env, mp, f"wb2_{key}_{vlbl}_nat", "moe-cpu", 99, 512, 64, 32, extra_args=vargs, extra_env={"ZWAAN_CPU_REPACK": "native"}, timeout=420),
                }
                to, tn = arms["off"].get("gen_tokens") or [], arms["native"].get("gen_tokens") or []
                res["check2_moe_regression"].append({
                    "key": key, "variant": vlbl, "repo": entry["repo"], "rev": entry["rev"], "dl": dl,
                    "exact_off_vs_native": bool(to and to == tn),
                    "status": "OK" if all(a["status"] == "OK" for a in arms.values()) else "FAIL",
                    "arms": {k: _strip_tokens(v) for k, v in arms.items()},
                })
                _write_atomic(out_path, res)
            mp.unlink(missing_ok=True)

        # Check 3: plamo2 GPU + CPU re-check after GGML_PREC_F32 + defensive ggml_cont fix.
        pe = entry_by_key["plamo2"]
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "check3_plamo2", "last": "plamo2", "alive": True})
        mp, dl = _download_model(pe, models_dir)
        if mp is not None:
            pg = _run_z5_once(binary, unmod_env, mp, "wb3_plamo2_gpu", "gpu", 99, 512, 64, 16)
            pc = _run_z5_once(binary, unmod_env, mp, "wb3_plamo2_cpu", "cpu", 0, 512, 64, 16, timeout=420)
            tg, tc = pg.get("gen_tokens") or [], pc.get("gen_tokens") or []
            res["check3_plamo2"] = {
                "key": "plamo2", "repo": pe["repo"], "rev": pe["rev"], "dl": dl,
                "gpu": pg, "cpu": pc, "gpu_vs_cpu_exact": bool(tg and tg == tc),
                "status": "OK" if (pg["status"] == "OK" and pc["status"] == "OK") else ("CPU_ONLY_OK" if pc["status"] == "OK" else "FAIL"),
            }
            mp.unlink(missing_ok=True)
        else:
            res["check3_plamo2"] = {"key": "plamo2", "dl": dl, "status": "DOWNLOAD_FAILED"}

        c1_ok = res["check1_dense_bench"].get("unmod", {}).get("status") == "OK" and res["check1_dense_bench"].get("pr33386", {}).get("status") == "OK" and all(r["status"] == "OK" for r in res["check1_dense_models"])
        c2_ok = len(res["check2_moe_regression"]) == 4 and all(r["status"] == "OK" for r in res["check2_moe_regression"])
        c3_ok = (res["check3_plamo2"] or {}).get("status") == "OK"
        c4_ok = (res["check4_gelu_probe"] or {}).get("status") == "OK"
        res["status"] = "PASS" if (c1_ok and c2_ok and c3_ok and c4_ok) else "PARTIAL"
        _write_atomic(out_path, res)
        rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "mode": "wave_b", "ggml_unmodified_clean": unmod_clean, "pr33386": pr_info, "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False})
        return rc
    except Exception as exc:
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "wave_b_exception", "error": str(exc), "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
        raise


def _host_launch(args: argparse.Namespace) -> int:
    from colab import invoke, invoke_retry  # noqa: E402
    from colab_substrate import parse_compute_units  # noqa: E402
    from colab_z10b_suite import BASE_SHA, _download_opt, _session_alive, _stop_with_retries  # noqa: E402

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo = args.repo.resolve()
    cand_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    engine_tree_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD:engine"], text=True).strip()
    cand_tar, base_tar, src_meta_p = out_dir / "src_cand.tar.gz", out_dir / "src_base.tar.gz", out_dir / "src_meta.json"
    apaths = ("engine", "include", "tests/cpp", "tools")
    subprocess.check_call(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(cand_tar), "HEAD", *apaths])
    subprocess.check_call(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(base_tar), BASE_SHA, *apaths])
    _write_atomic(src_meta_p, {"cand_sha": cand_sha, "base_sha": BASE_SHA, "engine_tree_sha": engine_tree_sha,
                               "cand_tar_sha256": _sha256_file(cand_tar), "base_tar_sha256": _sha256_file(base_tar), "paths": list(apaths)})

    cu_before = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
    started, outcome, err_msg = False, "INFRASTRUCTURE_ERROR", None
    try:
        for attempt in range(2):
            try:
                invoke(240, "start", "-s", args.session, "--gpu", args.gpu, "--high-mem")
                started = True
                break
            except Exception as exc:
                print(f"[start] high-mem attempt {attempt + 1}/2 failed: {exc}", flush=True)
                _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                if attempt == 1:
                    raise
                time.sleep(5)
        with tempfile.TemporaryDirectory(prefix="z10f_wb_") as td:
            mk = Path(td) / "mk.py"
            mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for lp, rp in (
                (cand_tar, "/content/z10b/src_cand.tar.gz"),
                (base_tar, "/content/z10b/src_base.tar.gz"),
                (src_meta_p, "/content/z10b/src_meta.json"),
                (SCRIPT_DIR / "colab_z10b_worker.py", "/content/z10b/colab_z10b_worker.py"),
                (SCRIPT_DIR / "colab_z10f_real_models.py", "/content/z10b/colab_z10f_real_models.py"),
                (Path(__file__).resolve(), "/content/z10b/colab_z10f_wave_b.py"),
            ):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_wave_b.py", "--remote-wave-b", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
            launch = Path(td) / "launch.py"
            launch.write_text(
                f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], "
                "stdin=subprocess.DEVNULL, stdout=open('/content/z10b/wave_b.log','w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
                "print(f'PID={p.pid}')\n", encoding="utf-8",
            )
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch)).strip(), flush=True)
        t0, consec_fail, last_marker, last_prog, synced = time.monotonic(), 0, None, time.monotonic(), False
        while (time.monotonic() - t0) < args.max_wait_s:
            time.sleep(args.poll_s)
            elapsed = int(time.monotonic() - t0)
            hb_p = out_dir / "closure_hb.json"
            if _download_opt(args.session, "/content/z10b/closure_hb.json", hb_p, 45, invoke):
                consec_fail = 0
                hb = json.loads(hb_p.read_text(encoding="utf-8"))
                marker = (hb.get("ts"), hb.get("phase"), hb.get("last"))
                if marker != last_marker:
                    last_marker, last_prog = marker, time.monotonic()
                print(f"[poll {elapsed}s] phase={hb.get('phase')} last={hb.get('last')} alive={hb.get('alive')}", flush=True)
                if not synced and hb.get("phase") not in ("c0_build", "build_pr33386"):
                    for bname in ("c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "pr33386_meta.json", "worker.log"):
                        _download_opt(args.session, f"/content/z10b/{bname}", out_dir / bname, 60, invoke)
                    synced = True
                _download_opt(args.session, "/content/z10b/wave_b_result.json", out_dir / "wave_b_result.json", 60, invoke)
                if hb.get("alive") is False:
                    break
            else:
                consec_fail += 1
                print(f"[poll {elapsed}s] hb download fail ({consec_fail}/12)", flush=True)
                if consec_fail >= 3 and _session_alive(args.session, invoke) is False:
                    outcome, err_msg = "SESSION_DEAD", "session vanished"
                    break
                if consec_fail >= 12:
                    outcome, err_msg = "TRANSPORT_FAILURE", "12 consecutive hb failures"
                    break
            if (time.monotonic() - last_prog) > 600:
                outcome, err_msg = "HEARTBEAT_STALL", "hb stalled >600s"
                break
        else:
            outcome, err_msg = "TIMEOUT", f"exceeded max_wait_s={args.max_wait_s}"
    except Exception as exc:
        outcome, err_msg = "INFRASTRUCTURE_ERROR", str(exc)
    finally:
        if started:
            for rname in ("closure_done.json", "wave_b_result.json", "dense_q40_unmod.json", "dense_q40_pr33386.json", "gpt2_gelu_probe.json", "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "pr33386_meta.json", "worker.log", "wave_b.log"):
                _download_opt(args.session, f"/content/z10b/{rname}", out_dir / rname, 60, invoke)
            terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45)
        else:
            terminated = None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        wb_p = out_dir / "wave_b_result.json"
        if wb_p.is_file() and err_msg is None:
            st = json.loads(wb_p.read_text(encoding="utf-8")).get("status")
            if st in ("PASS", "PARTIAL", "FAIL"):
                outcome = str(st)
        _write_atomic(out_dir / "host_outcome.json", {
            "outcome": outcome, "error": err_msg, "cand_sha": cand_sha, "engine_tree_sha": engine_tree_sha,
            "session": args.session, "session_terminated": terminated,
            "compute_units_before": cu_before, "compute_units_after": cu_after,
            "compute_units_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False,
        })
        print(f"[cleanup] session={args.session} terminated={terminated} outcome={outcome} err={err_msg}", flush=True)
    return 0 if outcome == "PASS" else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-wave-b", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-wave-b-out"))
    p.add_argument("--session", default="zwaan-z10f-waveb-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=20)
    p.add_argument("--max-wait-s", type=int, default=2400)
    args = p.parse_args()
    if args.self_test:
        keys = {e["key"] for e in REAL_MODELS_MANIFEST}
        assert {"qwen2_q40", "gemma3_q40", "qwen35_q40", "olmoe_q40", "olmoe_q4km", "plamo2"} <= keys
        assert "ggml_gelu" in GELU_PROBE_CPP and "GGML_BACKEND_DEVICE_TYPE_GPU" in GELU_PROBE_CPP
        print("colab_z10f_wave_b self-test PASS")
        return 0
    if args.remote_wave_b:
        return _remote_wave_b(args)
    if args.host_launch:
        return _host_launch(args)
    p.error("specify --self-test, --remote-wave-b, or --host-launch")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
