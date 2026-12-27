#!/usr/bin/env python3
"""Wave 3B Colab SM75 harness: Qwen4-35B-A3B Q4_K_M T4 16 GB scalability (PREP ONLY).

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

from colab_z10f_real_models import _sha256_file, _strip_tokens, _write_atomic  # noqa: E402

MIN_RAM_GIB = 40.0
MIN_DISK_GIB = 45.0
NGRAM_TARGET_TOK_S = 100.0
COLAB_HIGH_RAM_FLAG = "--high-mem"  # Verified via `colab start --help`.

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

STAGE2_NGRAM_AUDIT: dict[str, Any] = {
    "has_native_ngram_spec_drafter": False,
    "audit_note": "ple_ngram is Qwen4's PLE embedding lookup, distinct from prompt-lookup N-gram speculative drafting.",
    "estimated_scope_loc": "150-250 LOC over zwaan_eval_batch + zwaan_kv_rollback + greedy verification",
    "trigger_threshold_tok_s": NGRAM_TARGET_TOK_S,
    "threshold_kind": "research_target_conditional_gate_not_pass_fail",
}

LLAMA_TIMING_PROBE_CPP = r"""#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clk = std::chrono::steady_clock;
static double ms_between(Clk::time_point a, Clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
int main(int argc, char ** argv) {
    const char * mp = nullptr; int ngl = 99, n_ctx = 512, n_pp = 64, n_gen = 32, n_thr = 4;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pp") && i + 1 < argc) n_pp = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--gen") && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) n_thr = std::atoi(argv[++i]);
    }
    if (!mp) return 2;
    if (const char * bd = std::getenv("ZWAAN_BACKEND_DIR")) ggml_backend_load_all_from_path(bd);
    llama_backend_init();
    auto mpar = llama_model_default_params(); mpar.n_gpu_layers = ngl;
    llama_model * mod = llama_model_load_from_file(mp, mpar);
    if (!mod) { std::fprintf(stderr, "llama load failed\n"); return 1; }
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(mod));
    const int32_t vlim = nv > 128 ? nv - 1 : 128;
    std::vector<int32_t> prompt((size_t)n_pp);
    for (int i = 0; i < n_pp; ++i) prompt[(size_t)i] = 100 + ((i * 97 + 17) % (vlim - 100));
    auto cpar = llama_context_default_params();
    cpar.n_ctx = (uint32_t)n_ctx; cpar.n_batch = (uint32_t)std::min(n_ctx, 512);
    cpar.n_ubatch = (uint32_t)std::min(n_ctx, 512); cpar.n_threads = n_thr;
    cpar.n_threads_batch = std::max(n_thr, 8); cpar.offload_kqv = (ngl > 0);
    cpar.type_k = GGML_TYPE_F16; cpar.type_v = GGML_TYPE_F16;
    llama_context * ctx = llama_init_from_model(mod, cpar);
    if (!ctx) { std::fprintf(stderr, "llama ctx failed\n"); llama_model_free(mod); return 1; }
    auto t0 = Clk::now();
    if (llama_decode(ctx, llama_batch_get_one(prompt.data(), n_pp)) != 0) return 1;
    auto t_pp = Clk::now();
    auto argmax = [&](const float * l) -> int32_t {
        int32_t b = 0; float bv = -INFINITY;
        for (int32_t i = 0; i < nv; ++i) if (std::isfinite(l[i]) && l[i] > bv) { bv = l[i]; b = i; }
        return b;
    };
    int32_t tok = argmax(llama_get_logits_ith(ctx, n_pp - 1));
    std::vector<int32_t> gen; gen.push_back(tok);
    auto td0 = Clk::now();
    for (int g = 1; g < n_gen; ++g) {
        if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) break;
        tok = argmax(llama_get_logits_ith(ctx, 0)); gen.push_back(tok);
    }
    auto td1 = Clk::now();
    double ttft_ms = ms_between(t0, t_pp), dec_ms = ms_between(td0, td1);
    double pp_tps = (n_pp * 1000.0) / (ttft_ms > 1e-6 ? ttft_ms : 1e-6);
    double dec_tps = gen.size() > 1 ? ((gen.size() - 1) * 1000.0) / (dec_ms > 1e-6 ? dec_ms : 1e-6) : 0.0;
    std::printf("{\"status\":\"OK\",\"ctx\":%d,\"pp\":%d,\"gen\":%zu,\"ttft_ms\":%.3f,\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,\"gen_tokens\":[",
                n_ctx, n_pp, gen.size(), ttft_ms, pp_tps, dec_tps);
    for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
    std::printf("]}\n");
    llama_free(ctx); llama_model_free(mod); llama_backend_free();
    return 0;
}
"""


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
    info = {
        "mem_total_gib": mem_total_gib, "mem_avail_gib": mem_avail_gib,
        "disk_free_gib": disk_free_gib, "min_ram_gib": MIN_RAM_GIB,
        "min_disk_gib": MIN_DISK_GIB, "passed": not reasons, "reasons": reasons,
    }
    return (not reasons), info


def _download_shards(models_dir: Path) -> tuple[Path | None, list[dict[str, Any]]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []
    first: Path | None = None
    for s in QWEN4_SHARDS:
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


def _run_z5_metrics(binary: Path, env: dict[str, str], model: Path, tag: str, ctx: int, pp: int, gen: int, *,
                    ngl: int, ec_slots: int, cold: bool, threads: int, trials: int = 3) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix=f"q4_{tag}_", suffix=".jsonl", delete=False) as tf:
        jout = Path(tf.name)
    run_env = dict(env)
    run_env["ZWAAN_CPU_REPACK"] = "native"
    cmd = [
        str(binary), "--model", str(model), "--mode", "moe-cpu", "--tag", tag,
        "--ngl", str(ngl), "--ctx", str(ctx), "--pp", str(pp), "--gen", str(gen),
        "--kv", "f16", "--paged-kv", "--threads", str(threads),
        "--threads-batch", str(max(threads, os.cpu_count() or 4)),
        "--trials", str(trials), "--expert-cache", "lfu", "--expert-cache-slots", str(ec_slots),
        *(["--no-warmup", "--expert-cache-cold"] if cold else []),
        "--phase-timers", "--json-out", str(jout),
    ]
    rows: list[dict[str, Any]] = []
    try:
        p = subprocess.run(cmd, env=run_env, text=True, errors="replace", capture_output=True, timeout=600, check=False)
        if jout.is_file():
            for ln in jout.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip().startswith("{"):
                    rows.append(json.loads(ln))
        return {
            "tag": tag, "exit_code": p.returncode, "status": "OK" if (p.returncode == 0 and rows) else "FAIL",
            "cmd": " ".join(cmd), "trials": [_strip_tokens(r) for r in rows],
            "gen_tokens_head_8": (rows[-1].get("gen_tokens") or [])[:8] if rows else None,
            "gen_tokens": rows[-1].get("gen_tokens") if rows else None,
            "stderr_tail": (p.stderr or "")[-320:] if p.returncode != 0 else "",
        }
    except Exception as exc:
        return {"tag": tag, "status": "FAIL", "error": str(exc), "cmd": " ".join(cmd), "trials": []}
    finally:
        jout.unlink(missing_ok=True)


def _remote_qwen4_t4(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve()
    os.environ["Z10B_REMOTE_DIR"] = str(work)
    sys.path.insert(0, str(work))
    out_path = work / "qwen4_t4_result.json"
    try:
        import colab_z10b_worker as zw  # type: ignore

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "preflight", "alive": True})
        hw = zw._discover_hw()
        cap_ok, cap_info = check_preflight_capacity(hw)
        res: dict[str, Any] = {
            "schema_version": "zwaan.z10f.qwen4_t4.v1",
            "environment": "COLAB_INDEPENDENT_HW",
            "is_rtx_3050_ti": False,
            "hw": hw,
            "preflight_capacity": cap_info,
            "stage1_zwaan": [],
            "stage1_llama_ref": [],
            "stage2_ngram_audit": STAGE2_NGRAM_AUDIT,
            "stage2_triggered": False,
            "best_native_decode_tok_s": None,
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

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "build_llama_ref", "alive": True})
        llama_src, lbuild, ggml_dir = work / "llama_ggml", work / "build_llama_ref", work / "ggml_backend"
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

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "download_qwen4", "alive": True})
        model_p, dl_meta = _download_shards(work / "models/qwen4")
        res["shards_meta"] = dl_meta
        if model_p is None:
            res["status"] = "DOWNLOAD_FAILED"
            _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "status": "DOWNLOAD_FAILED", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        zenv = zw._run_env(work / "build_cand", ggml_dir)
        lenv = zw._run_env(lbuild, lbuild / "bin")
        lenv["LD_LIBRARY_PATH"] = f"{lbuild / 'bin'}:{lenv['LD_LIBRARY_PATH']}"
        binary = work / "build_cand/z5_native_bench"
        thr = max(1, (os.cpu_count() or 4) // 2)
        best_dec = 0.0
        for ctx_len, pp_len in ((512, 64), (2048, 256), (8192, 512)):
            for temp_lbl, cold, trials in (("cold", True, 1), ("warm", False, 3)):
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"stage1_{ctx_len}_{temp_lbl}", "alive": True})
                rec = _run_z5_metrics(binary, zenv, model_p, f"q4_{ctx_len}_{temp_lbl}", ctx_len, pp_len, 32, ngl=99, ec_slots=256, cold=cold, threads=thr, trials=trials)
                if rec.get("status") == "OK" and not cold:
                    decs = [float(t.get("decode_tok_s") or 0.0) for t in rec["trials"]]
                    if decs:
                        best_dec = max(best_dec, sum(decs) / len(decs))
                res["stage1_zwaan"].append({"ctx": ctx_len, "pp": pp_len, "kind": temp_lbl, **_strip_tokens(rec)})
                _write_atomic(out_path, res)
            lp = subprocess.run([str(pbin), "--model", str(model_p), "--ngl", "99", "--ctx", str(ctx_len), "--pp", str(pp_len), "--gen", "32", "--threads", str(thr)],
                                env=lenv, text=True, errors="replace", capture_output=True, timeout=600, check=False)
            ll_row = json.loads([ln for ln in (lp.stdout or "").splitlines() if ln.strip().startswith("{")][-1]) if lp.returncode == 0 else {"status": "FAIL", "rc": lp.returncode, "stderr_tail": (lp.stderr or "")[-300:]}
            res["stage1_llama_ref"].append({"ctx": ctx_len, "pp": pp_len, **ll_row})
            _write_atomic(out_path, res)

        shutil.rmtree(work / "models/qwen4", ignore_errors=True)
        psrc.unlink(missing_ok=True)
        pbin.unlink(missing_ok=True)
        res["best_native_decode_tok_s"] = round(best_dec, 3) if best_dec > 0 else None
        res["stage2_triggered"] = best_dec > NGRAM_TARGET_TOK_S
        if res["stage2_triggered"]:
            print(f"[GATE] best_native_decode_tok_s={best_dec:.2f} > {NGRAM_TARGET_TOK_S}: ALERT @coordinator for Stage 2 N-gram drafter", flush=True)
        res["status"] = "PASS" if all(r.get("status") == "OK" for r in res["stage1_zwaan"]) else "PARTIAL"
        _write_atomic(out_path, res)
        rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "status": res["status"], "stage2_triggered": res["stage2_triggered"], "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False})
        return rc
    except Exception as exc:
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "qwen4_t4_exception", "error": str(exc), "alive": False})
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
                invoke(240, "start", "-s", args.session, "--gpu", args.gpu, COLAB_HIGH_RAM_FLAG)
                started = True
                break
            except Exception as exc:
                print(f"[start] high-mem attempt {attempt + 1}/2 failed: {exc}", flush=True)
                _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                if attempt == 1:
                    raise
                time.sleep(5)
        with tempfile.TemporaryDirectory(prefix="z10f_q4_") as td:
            mk = Path(td) / "mk.py"
            mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for fn in ("colab_z10b_worker.py", "colab_z10f_real_models.py", "colab_z10f_qwen4_t4.py"):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(SCRIPT_DIR / fn), f"/content/z10b/{fn}")
            for lp, rp in ((cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"), (src_meta_p, "/content/z10b/src_meta.json")):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_qwen4_t4.py", "--remote-qwen4-t4", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
            launch = Path(td) / "launch.py"
            launch.write_text(f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], stdin=subprocess.DEVNULL, stdout=open('/content/z10b/qwen4_t4.log','w'), stderr=subprocess.STDOUT, start_new_session=True)\nprint(f'PID={p.pid}')\n", encoding="utf-8")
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
                _download_opt(args.session, "/content/z10b/qwen4_t4_result.json", out_dir / "qwen4_t4_result.json", 60, invoke)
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
            for rname in ("closure_done.json", "qwen4_t4_result.json", "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", "qwen4_t4.log"):
                _download_opt(args.session, f"/content/z10b/{rname}", out_dir / rname, 60, invoke)
            terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45)
        else:
            terminated = None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        if (out_dir / "qwen4_t4_result.json").is_file() and err_msg is None:
            outcome = str(json.loads((out_dir / "qwen4_t4_result.json").read_text(encoding="utf-8")).get("status", outcome))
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
    ok_pass, _ = check_preflight_capacity({"mem_mib": {"MemTotal": 52214, "MemAvailable": 50000}, "disk_free_gib": 233.0})
    assert ok_pass
    assert len(QWEN4_SHARDS) == 2 and sum(s["size_bytes"] for s in QWEN4_SHARDS) > 30 * 1024 ** 3
    assert STAGE2_NGRAM_AUDIT["has_native_ngram_spec_drafter"] is False
    print(f"colab_z10f_qwen4_t4 self-test PASS (shards={len(QWEN4_SHARDS)}, total_gib={sum(s['size_bytes'] for s in QWEN4_SHARDS) / (1024**3):.2f})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-qwen4-t4", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-qwen4-t4-out"))
    p.add_argument("--session", default="zwaan-z10f-qwen4-sm75")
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
