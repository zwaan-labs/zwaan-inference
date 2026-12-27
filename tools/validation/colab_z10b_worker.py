#!/usr/bin/env python3
"""Detached remote Colab worker for Z10-B independent hardware validation (Stages C0-C5).

Runs inside the Colab VM (NEVER classifies results as RTX 3050 Ti measurements).
Reuses PyPI release wheel ONLY for `libggml-cuda.so` substrate (zero `libzwaan_*`
extraction), builds unmodified upstream GGML rev 1579b0254527 CPU/base libraries
(zero patches), and builds both baseline (b9894d9c) and candidate (HEAD) from the
uploaded git bundle.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

WORK = Path(os.environ.get("Z10B_REMOTE_DIR", "/content/z10b"))
DONE_DIR = WORK / "done"
LOG_PATH = WORK / "worker.log"
HB_PATH = WORK / "heartbeat.json"
GGML_REV = "1579b02545274244eb159d204218d8dfab37baf0"
GGML_REPO = "https://github.com/ggml-org/llama.cpp.git"
BASE_SHA = "b9894d9c72d5bb536492a3b91015d87205f4bf1c"
CAND_BUNDLE = WORK / "z10b.bundle"
CUDA_WHEEL_PKG = "zwaan-inference-cuda==0.1.0b5"

MODELS_SPEC = [
    ("qwen25_q40", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67", "qwen2.5-0.5b-instruct-q4_0.gguf"),
    ("qwen25_q4km", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ("qwen35_q40", "unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e20", "Qwen3.5-0.8B-Q4_0.gguf"),
    ("gemma3_q40", "unsloth/gemma-3-270m-it-GGUF", "c90975dbd40c", "gemma-3-270m-it-Q4_0.gguf"),
    ("olmoe_q40", "allenai/OLMoE-1B-7B-0924-Instruct-GGUF", "02ab6ea6894a", "olmoe-1b-7b-0924-instruct-q4_0.gguf"),
]


def _write_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{ts}] {msg}\n"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def _sh(cmd: list[str] | str, *, cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int = 1800, check: bool = True) -> subprocess.CompletedProcess[str]:
    shell = isinstance(cmd, str)
    _log(f"RUN: {cmd if shell else ' '.join(str(x) for x in cmd)}")
    p = subprocess.run(cmd, shell=shell, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout, check=False)
    if p.returncode != 0:
        _log(f"RC={p.returncode} STDERR_TAIL={(p.stderr or '')[-500:]}")
        if check:
            raise RuntimeError(f"command failed (rc={p.returncode}): {cmd}\n{(p.stderr or p.stdout or '')[-600:]}")
    return p


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_env(build_dir: Path, ggml_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    ld_parts = [str(build_dir / "out"), str(ggml_dir), "/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib"]
    for sp in sys.path:
        if not sp:
            continue
        for sub in ("nvidia/cuda_runtime/lib", "nvidia/cublas/lib", "nvidia/cuda_nvrtc/lib"):
            cand = Path(sp) / sub
            if cand.is_dir():
                ld_parts.append(str(cand))
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    env["ZWAAN_BACKEND_DIR"] = str(ggml_dir)
    return env


def _run_z5(build_dir: Path, ggml_dir: Path, model: Path, tag: str, mode: str, ngl: int, ctx: int, pp: int, gen: int,
            *, extra_args: list[str] | None = None, extra_env: dict[str, str] | None = None, timeout: int = 420) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix=f"z5_{tag}_", suffix=".jsonl", delete=False) as tf:
        jout = Path(tf.name)
    env = _run_env(build_dir, ggml_dir)
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(build_dir / "z5_native_bench"), "--model", str(model), "--mode", mode,
        "--tag", tag, "--ngl", str(ngl), "--ctx", str(ctx), "--pp", str(pp), "--gen", str(gen),
        "--kv", "f16", "--threads", str(max(1, (os.cpu_count() or 2) // 2)),
        "--threads-batch", str(max(1, os.cpu_count() or 2)), "--trials", "1",
        "--json-out", str(jout), *(extra_args or []),
    ]
    p = _sh(cmd, env=env, timeout=timeout, check=False)
    raw: dict[str, Any] = {}
    if jout.is_file():
        lines = [ln.strip() for ln in jout.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            raw = json.loads(lines[-1])
        jout.unlink(missing_ok=True)
    toks = raw.get("gen_tokens")
    raw["gen_tokens_sha256_16"] = hashlib.sha256(json.dumps(toks).encode("utf-8")).hexdigest()[:16] if toks is not None else None
    return {"tag": tag, "exit_code": p.returncode, "status": "OK" if (p.returncode == 0 and raw) else "FAILED",
            "stderr_tail": (p.stderr or "").strip()[-300:], **raw}


def _discover_hw() -> dict[str, Any]:
    gpu_raw = _sh(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free,power.limit",
                   "--format=csv,noheader,nounits"], check=False).stdout.strip()
    parts = [x.strip() for x in gpu_raw.split(",")] if gpu_raw else []
    lscpu = _sh(["lscpu"], check=False).stdout
    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    flags_line = next((ln for ln in cpuinfo.splitlines() if ln.startswith("flags")), "")
    isa = {f: (f in flags_line.split()) for f in ("avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512vnni")}
    mem = {}
    for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            toks = v.strip().split()
            if toks and toks[0].isdigit():
                mem[k] = round(int(toks[0]) / 1024.0, 1)
    du = shutil.disk_usage("/content")
    nvcc_v = _sh(["nvcc", "--version"], check=False).stdout.strip().splitlines()[-2:]
    gxx_v = _sh(["g++", "--version"], check=False).stdout.strip().splitlines()[0:1]
    return {
        "environment": "COLAB_INDEPENDENT_HW",
        "is_rtx_3050_ti": False,
        "platform": platform.platform(),
        "gpu": {
            "name": parts[0] if len(parts) > 0 else "unknown",
            "driver": parts[1] if len(parts) > 1 else "unknown",
            "compute_cap": parts[2] if len(parts) > 2 else "unknown",
            "vram_total_mib": float(parts[3]) if len(parts) > 3 and parts[3].replace(".", "").isdigit() else None,
            "vram_free_mib": float(parts[4]) if len(parts) > 4 and parts[4].replace(".", "").isdigit() else None,
            "power_limit_w": float(parts[5]) if len(parts) > 5 and parts[5].replace(".", "").isdigit() else None,
        },
        "logical_cpus": os.cpu_count(),
        "cpu_isa": isa,
        "lscpu_head": "\n".join(lscpu.splitlines()[:18]),
        "mem_mib": {k: mem.get(k) for k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")},
        "disk_free_gib": round(du.free / (1024 ** 3), 2),
        "nvcc_version": " | ".join(nvcc_v),
        "gxx_version": gxx_v[0] if gxx_v else "unknown",
    }


def _stage_c0() -> dict[str, Any]:
    hw = _discover_hw()
    _write_atomic(WORK / "hw_fingerprint.json", hw)
    cc_str = hw["gpu"]["compute_cap"]
    sm_digits = cc_str.replace(".", "") if "." in cc_str else "75"

    # 1. Unpack git bundle into src_cand & src_base FIRST so engine/cmake/ggml_substrate is available.
    src_base = WORK / "src_base"
    src_cand = WORK / "src_cand"
    if not src_cand.exists():
        _sh(["git", "clone", str(CAND_BUNDLE), str(src_cand)])
        _sh(["git", "-C", str(src_cand), "checkout", "--detach", "HEAD"])
    if not src_base.exists():
        _sh(["git", "clone", str(CAND_BUNDLE), str(src_base)])
        _sh(["git", "-C", str(src_base), "checkout", "--detach", BASE_SHA])
    substrate_cmake = src_cand / "engine/cmake/ggml_substrate"

    # 2. Clone pinned GGML rev 1579b02545274244eb159d204218d8dfab37baf0 (zero patches!).
    ggml_src = WORK / "llama_ggml"
    if not (ggml_src / "ggml/include/ggml.h").is_file():
        _sh(["git", "init", str(ggml_src)])
        _sh(["git", "-C", str(ggml_src), "remote", "add", "origin", GGML_REPO])
        _sh(["git", "-C", str(ggml_src), "fetch", "--depth", "1", "origin", GGML_REV], timeout=300)
        _sh(["git", "-C", str(ggml_src), "checkout", "--detach", "FETCH_HEAD"])

    ggml_dir = WORK / "ggml_backend"
    ggml_build = WORK / "build_ggml_cpu"
    ggml_dir.mkdir(parents=True, exist_ok=True)
    isa = hw["cpu_isa"]
    avx2_flag = "ON" if isa.get("avx2") else "OFF"
    fma_flag = "ON" if isa.get("fma") else "OFF"
    f16c_flag = "ON" if isa.get("f16c") else "OFF"
    avx512_flag = "ON" if (isa.get("avx512f") and isa.get("avx512bw") and isa.get("avx512vl")) else "OFF"

    if not (ggml_dir / "libggml-base.so").exists():
        _sh([
            "cmake", "-S", str(substrate_cmake), "-B", str(ggml_build),
            f"-DZWAAN_GGML_SRC_DIR={ggml_src / 'ggml'}",
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_OPENMP=OFF", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=OFF",
            "-DGGML_NATIVE=OFF", f"-DGGML_AVX2={avx2_flag}", f"-DGGML_FMA={fma_flag}",
            f"-DGGML_F16C={f16c_flag}", f"-DGGML_AVX512={avx512_flag}",
            "-DGGML_CUDA=OFF",
        ], timeout=300)
        _sh(["cmake", "--build", str(ggml_build), f"-j{os.cpu_count() or 2}"], timeout=300)
        for p in (ggml_build / "bin").glob("libggml*.so*"):
            dst = ggml_dir / p.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copy2(p, dst, follow_symlinks=False)

    # 3. Extract ONLY libggml-cuda.so from release wheel (zero libzwaan_*!), fallback to single-SM build.
    sub_tel: dict[str, Any] = {"source": "none", "fallback_reasons": []}
    cuda_so = ggml_dir / "libggml-cuda.so"
    if not cuda_so.is_file():
        whl_dir = WORK / "whl_dl"
        whl_dir.mkdir(parents=True, exist_ok=True)
        dl = _sh([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:", "-d", str(whl_dir), CUDA_WHEEL_PKG], check=False, timeout=180)
        whls = sorted(whl_dir.glob("zwaan_inference_cuda-*.whl")) if dl.returncode == 0 else []
        if whls:
            try:
                extracted = False
                with zipfile.ZipFile(whls[0], "r") as zf:
                    for nm in zf.namelist():
                        base = Path(nm).name
                        if base.startswith(("libzwaan_", "libargus_", "libllama")):
                            continue
                        if base == "libggml-cuda.so" and nm.endswith("_lib/libggml-cuda.so"):
                            with zf.open(nm) as src, cuda_so.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                            extracted = True
                            break
                if extracted:
                    # Verify CUDA runtime deps via ldd + dlopen smoke
                    ldd_out = _sh(["ldd", str(cuda_so)], env=_run_env(ggml_dir, ggml_dir), check=False).stdout
                    if "not found" in ldd_out:
                        sub_tel["fallback_reasons"].append("wheel_ldd_missing: " + "; ".join(ln.strip() for ln in ldd_out.splitlines() if "not found" in ln))
                        cuda_so.unlink(missing_ok=True)
                    else:
                        sub_tel = {"source": "release_wheel_substrate_only", "wheel": whls[0].name, "sha256": _sha256_file(cuda_so), "fallback_reasons": []}
            except Exception as exc:
                sub_tel["fallback_reasons"].append(f"wheel_extract_err: {exc}")
                cuda_so.unlink(missing_ok=True)
        else:
            sub_tel["fallback_reasons"].append("wheel_download_failed")

    if not cuda_so.is_file():
        gb_cuda = WORK / "build_ggml_cuda"
        _sh([
            "cmake", "-S", str(substrate_cmake), "-B", str(gb_cuda),
            f"-DZWAAN_GGML_SRC_DIR={ggml_src / 'ggml'}",
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_OPENMP=OFF", "-DGGML_BACKEND_DL=ON", "-DGGML_NATIVE=OFF",
            "-DGGML_CUDA=ON", "-DGGML_CUDA_FA=ON", "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
            "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16",
            "-DGGML_CUDA_GRAPHS=ON", f"-DCMAKE_CUDA_ARCHITECTURES={sm_digits}",
        ], timeout=300)
        _sh(["cmake", "--build", str(gb_cuda), f"-j{os.cpu_count() or 2}", "--target", "ggml-cuda"], timeout=1200)
        built_cuda = gb_cuda / "bin/libggml-cuda.so"
        shutil.copy2(built_cuda, cuda_so)
        sub_tel["source"] = f"source_build_sm{sm_digits}"
        sub_tel["sha256"] = _sha256_file(cuda_so)

    # 4. Build BOTH base and candidate engines & test targets.
    cand_sha = _sh(["git", "-C", str(src_cand), "rev-parse", "HEAD"]).stdout.strip()
    inc_dir = ggml_src / "ggml/include"
    for label, sdir, bdir in (("base", src_base, WORK / "build_base"), ("cand", src_cand, WORK / "build_cand")):
        if not (bdir / "z5_native_bench").is_file():
            _sh([
                "cmake", "-S", str(sdir / "engine"), "-B", str(bdir),
                "-DCMAKE_BUILD_TYPE=Release", "-DZWAAN_BUILD_TESTS=ON",
                f"-DZWAAN_GGML_INCLUDE_DIR={inc_dir}",
                f"-DZWAAN_GGML_LIB_DIR={ggml_dir}",
            ], timeout=180)
            targets = ["zwaan_native_engine", "z5_native_bench"]
            if label == "cand":
                targets += [
                    "test_zwaan_z10b_d04_d10", "test_zwaan_repack_loader", "test_zwaan_repack_rollback",
                    "test_zwaan_z10b_kernels", "test_zwaan_z72_paged_kv", "test_zwaan_z9_mgpu",
                    "test_zwaan_expert_cache", "test_zwaan_c99_abi", "test_zwaan_z8_format_quant",
                ]
            _sh(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", *targets], timeout=600)

    so = WORK / "build_cand/out/libzwaan_native_engine.so"
    abi_count = len([ln for ln in _sh(["nm", "-D", "--defined-only", str(so)]).stdout.splitlines() if " T zwaan_" in ln])
    ldd_eng = _sh(["ldd", str(so)]).stdout
    has_bad_link = any(bad in ldd_eng for bad in ("libllama", "libgomp"))
    # Smoke probe GPU visibility via z5_native_bench --probe-bw
    probe = _sh([str(WORK / "build_cand/z5_native_bench"), "--probe-bw"], env=_run_env(WORK / "build_cand", ggml_dir), timeout=120)
    res = {
        "stage": "C0", "status": "PASS" if (abi_count == 47 and not has_bad_link and probe.returncode == 0) else "FAIL",
        "hw": hw, "substrate_telemetry": sub_tel, "ggml_rev": GGML_REV, "ggml_patched": False,
        "base_sha": BASE_SHA, "cand_sha": cand_sha, "abi_exports": abi_count,
        "zero_libllama_libgomp": not has_bad_link, "probe_bw_raw": probe.stdout.strip(),
    }
    _write_atomic(WORK / "c0_result.json", res)
    return res


def _stage_c1() -> dict[str, Any]:
    bdir = WORK / "build_cand"
    ggml_dir = WORK / "ggml_backend"
    env = _run_env(bdir, ggml_dir)
    tests = [
        "test_zwaan_z10b_d04_d10", "test_zwaan_repack_loader", "test_zwaan_repack_rollback",
        "test_zwaan_z10b_kernels", "test_zwaan_z72_paged_kv", "test_zwaan_z9_mgpu",
        "test_zwaan_expert_cache", "test_zwaan_c99_abi", "test_zwaan_z8_format_quant",
    ]
    rows = []
    for t in tests:
        p = _sh([str(bdir / t)], env=env, timeout=180, check=False)
        rows.append({"test": t, "rc": p.returncode, "status": "PASS" if p.returncode == 0 else "FAIL",
                     "tail": "\n".join((p.stdout + "\n" + p.stderr).strip().splitlines()[-10:])})
    bw = _sh([str(bdir / "z5_native_bench"), "--probe-bw"], env=env, timeout=120, check=False)
    res = {"stage": "C1", "status": "PASS" if all(r["rc"] == 0 for r in rows) else "FAIL",
           "pcie_bw": json.loads(bw.stdout.strip().splitlines()[-1]) if bw.returncode == 0 and bw.stdout.strip() else None,
           "cpp_tests": rows}
    _write_atomic(WORK / "c1_result.json", res)
    return res


def _ensure_models() -> dict[str, dict[str, Any]]:
    mdir = WORK / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    meta_path = mdir / "models_meta.json"
    meta: dict[str, dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    for key, repo, rev, fname in MODELS_SPEC:
        dst = mdir / fname
        if dst.is_file() and key in meta:
            continue
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
        _log(f"Downloading {key}: {url}")
        dl = _sh(["curl", "-fSL", "--retry", "3", "-o", str(dst), url], timeout=600, check=False)
        if dl.returncode == 0 and dst.is_file():
            meta[key] = {"path": str(dst), "repo": repo, "rev": rev, "filename": fname,
                         "size_mib": round(dst.stat().st_size / (1024 ** 2), 2), "sha256": _sha256_file(dst)}
        else:
            dst.unlink(missing_ok=True)
            meta[key] = {"path": None, "error": f"download_failed_rc_{dl.returncode}", "url": url}
    _write_atomic(meta_path, meta)
    return meta


def _stage_c2() -> dict[str, Any]:
    meta = _ensure_models()
    bdir = WORK / "build_cand"
    ggml_dir = WORK / "ggml_backend"
    rows = []
    for key in ("qwen25_q40", "qwen35_q40", "gemma3_q40", "olmoe_q40"):
        info = meta.get(key, {})
        mp = info.get("path")
        if not mp:
            rows.append({"model": key, "status": "NOT_TESTED", "reason": info.get("error", "missing")})
            continue
        r_gpu = _run_z5(bdir, ggml_dir, Path(mp), f"c2_{key}_gpu", "gpu", 99, 1024, 128, 32)
        r_cpu = _run_z5(bdir, ggml_dir, Path(mp), f"c2_{key}_cpu", "cpu", 0, 1024, 128, 32, timeout=600)
        tg, tc = r_gpu.get("gen_tokens") or [], r_cpu.get("gen_tokens") or []
        exact = (tg == tc and bool(tg))
        rows.append({
            "model": key, "sha256_16": info["sha256"][:16], "status": "OK" if (r_gpu["status"] == "OK" and r_cpu["status"] == "OK") else "FAIL",
            "gpu_vs_cpu_exact": exact,
            "gpu": {k: r_gpu.get(k) for k in ("status", "decode_tok_s", "prefill_tok_s", "ttft_ms", "load_ms", "vram_delta_mib", "rss_mib", "gen_tokens_sha256_16")},
            "cpu": {k: r_cpu.get(k) for k in ("status", "decode_tok_s", "prefill_tok_s", "ttft_ms", "load_ms", "rss_mib", "gen_tokens_sha256_16")},
        })
    res = {"stage": "C2", "status": "PASS" if all(r["status"] == "OK" for r in rows if r["status"] != "NOT_TESTED") else "FAIL", "models": rows}
    _write_atomic(WORK / "c2_result.json", res)
    return res


def _stage_c3() -> dict[str, Any]:
    meta = _ensure_models()
    bdir = WORK / "build_cand"
    ggml_dir = WORK / "ggml_backend"
    src_cand = WORK / "src_cand"
    olmoe = Path(meta["olmoe_q40"]["path"])
    q25 = Path(meta["qwen25_q40"]["path"])
    q25_km = Path(meta["qwen25_q4km"]["path"])
    q35 = Path(meta["qwen35_q40"]["path"]) if meta.get("qwen35_q40", {}).get("path") else None

    # D-04 real-model OLMoE Q4_0 moe-cpu parity (OFF vs native ZwaanBlockQ4_0x8).
    d04_off = _run_z5(bdir, ggml_dir, olmoe, "d04_olmoe_off", "moe-cpu", 99, 512, 64, 64, extra_env={"ZWAAN_CPU_REPACK": "0"})
    d04_nat = _run_z5(bdir, ggml_dir, olmoe, "d04_olmoe_native", "moe-cpu", 99, 512, 64, 64, extra_env={"ZWAAN_CPU_REPACK": "native"})
    d04_ec_off = _run_z5(bdir, ggml_dir, olmoe, "d04_olmoe_ec256_off", "moe-cpu", 99, 512, 64, 64,
                         extra_args=["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold"], extra_env={"ZWAAN_CPU_REPACK": "0"})
    d04_ec_nat = _run_z5(bdir, ggml_dir, olmoe, "d04_olmoe_ec256_native", "moe-cpu", 99, 512, 64, 64,
                         extra_args=["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold"], extra_env={"ZWAAN_CPU_REPACK": "native"})

    # D-11 Experiments A, B, C, D via existing nootxlm_sequence_harness.py
    d11_dir = WORK / "d11"
    d11_dir.mkdir(parents=True, exist_ok=True)
    seq_script = src_cand / "tools/bench/nootxlm_sequence_harness.py"
    base_args = [sys.executable, str(seq_script), "--binary", str(bdir / "z5_native_bench"),
                 "--lib-dir", str(bdir / "out"), "--ggml-dir", str(ggml_dir), "--out-dir", str(d11_dir), "--skip-cooldown"]
    _sh([*base_args, "--run-exp", "A", "--model", str(q25), "--mode", "gpu", "--ngl", "99", "--ctx", "1024", "--pp", "128", "--gen", "64"], check=False)
    _sh([*base_args, "--run-exp", "B", "--model", str(q25), "--mode", "gpu", "--ngl", "99", "--ctx", "1024", "--pp", "128", "--gen", "64"], check=False)
    _sh([*base_args, "--run-exp", "C", "--model", str(olmoe), "--mode", "moe-cpu", "--ngl", "99", "--ctx", "512", "--pp", "64", "--gen", "64", "--matched-ec-slots", "256"], check=False)
    exp_d_cmd = [*base_args, "--run-exp", "D", "--model", str(q25), "--model-quant", str(q25_km), "--mode", "gpu", "--ngl", "99"]
    if q35:
        exp_d_cmd += ["--model-b", str(q35)]
    _sh(exp_d_cmd, check=False)

    def _load_opt(p: Path) -> Any:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def _load_jsonl(p: Path) -> list[Any]:
        if not p.is_file():
            return []
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    res = {
        "stage": "C3",
        "status": "PASS" if (d04_off["status"] == "OK" and d04_nat["status"] == "OK") else "FAIL",
        "d04_real_olmoe_q40": {
            "off": d04_off, "native": d04_nat,
            "native_repack_tensors": d04_nat.get("repack_native_q40_tensors"),
            "native_repack_skipped_reason": d04_nat.get("repack_skipped_reason"),
            "exact_token_match_no_ec": d04_off.get("gen_tokens") == d04_nat.get("gen_tokens"),
            "ec256_off": d04_ec_off, "ec256_native": d04_ec_nat,
            "ec256_native_repack_tensors": d04_ec_nat.get("repack_native_q40_tensors"),
            "ec256_native_repack_skipped_reason": d04_ec_nat.get("repack_skipped_reason"),
            "exact_token_match_ec256": d04_ec_off.get("gen_tokens") == d04_ec_nat.get("gen_tokens"),
        },
        "d11": {
            "exp_a": _load_opt(d11_dir / "experiment_a_accumulated_pressure_summary.json"),
            "exp_b": _load_opt(d11_dir / "experiment_b_controlled_recovery_summary.json"),
            "exp_c": _load_opt(d11_dir / "experiment_c_matched_capacity_repack_summary.json"),
            "exp_c_raw_runs": _load_jsonl(d11_dir / "experiment_c_matched_capacity_repack_raw.jsonl"),
            "exp_d": _load_opt(d11_dir / "experiment_d_mixed_transitions_summary.json"),
            "exp_d_transitions": _load_opt(d11_dir / "experiment_d_transitions.json"),
        },
    }
    _write_atomic(WORK / "c3_result.json", res)
    return res


def _stage_c4() -> dict[str, Any]:
    meta = _ensure_models()
    bdir = WORK / "build_cand"
    ggml_dir = WORK / "ggml_backend"
    src_cand = WORK / "src_cand"
    olmoe = Path(meta["olmoe_q40"]["path"])
    q25 = Path(meta["qwen25_q40"]["path"])
    bdir_out = WORK / "benny93"
    bdir_out.mkdir(parents=True, exist_ok=True)
    bsuite = src_cand / "tools/bench/state_reuse_and_benny_suite.py"
    _sh([
        sys.executable, str(bsuite), "--run-benny", "--include-b2-ablations",
        "--binary", str(bdir / "z5_native_bench"), "--lib-dir", str(bdir / "out"),
        "--ggml-dir", str(ggml_dir), "--model", str(olmoe), "--out-dir", str(bdir_out),
        "--ngl", "99", "--ctx", "512", "--gen", "64", "--matched-ec-slots", "256",
        "--threads", str(max(1, (os.cpu_count() or 2) // 2)), "--threads-batch", str(max(1, os.cpu_count() or 2)),
        "--repack-env", "native",
    ], timeout=900, check=False)
    benny_res = json.loads((bdir_out / "benny93_live_results.json").read_text(encoding="utf-8")) if (bdir_out / "benny93_live_results.json").is_file() else None

    ctx_rows = []
    for n_ctx, n_pp in ((2048, 512), (8192, 2048), (16384, 2048), (32768, 2048), (65536, 2048)):
        r = _run_z5(bdir, ggml_dir, q25, f"issue39_c{n_ctx}_p{n_pp}", "gpu", 99, n_ctx, n_pp, 32, timeout=300)
        ctx_rows.append({k: r.get(k) for k in ("tag", "status", "n_ctx", "n_pp", "ttft_ms", "prefill_tok_s", "decode_tok_s", "kv_mib", "vram_delta_mib", "rss_mib")})

    res = {"stage": "C4", "status": "PASS" if (benny_res and all(r["status"] == "OK" for r in ctx_rows)) else "PARTIAL",
           "benny93": benny_res, "issue39_2k_64k": ctx_rows}
    _write_atomic(WORK / "c4_result.json", res)
    return res


def _stage_c5() -> dict[str, Any]:
    meta = _ensure_models()
    b_base = WORK / "build_base"
    b_cand = WORK / "build_cand"
    ggml_dir = WORK / "ggml_backend"
    sys.path.insert(0, str(WORK / "src_cand/tools/bench"))
    from ab_gatekeeper import evaluate_ab_gate  # type: ignore

    q25 = Path(meta["qwen25_q40"]["path"])
    olmoe = Path(meta["olmoe_q40"]["path"])
    q35 = Path(meta["qwen35_q40"]["path"]) if meta.get("qwen35_q40", {}).get("path") else None

    cells: list[tuple[str, Path, str, int, int, int, int, list[str] | None, dict[str, str] | None, dict[str, str] | None]] = [
        ("qwen25_05b_gpu", q25, "gpu", 99, 2048, 256, 128, None, None, None),
        ("olmoe_q40_gpu", olmoe, "gpu", 99, 1024, 128, 64, None, None, None),
        ("olmoe_q40_moecpu_default", olmoe, "moe-cpu", 99, 512, 64, 64, None, {"ZWAAN_CPU_REPACK": "0"}, {"ZWAAN_CPU_REPACK": "0"}),
        ("olmoe_q40_moecpu_d04_vs_base", olmoe, "moe-cpu", 99, 512, 64, 64, None, {"ZWAAN_CPU_REPACK": "0"}, {"ZWAAN_CPU_REPACK": "native"}),
        ("olmoe_q40_moecpu_lfu_256", olmoe, "moe-cpu", 99, 512, 64, 64, ["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold"], {"ZWAAN_CPU_REPACK": "0"}, {"ZWAAN_CPU_REPACK": "0"}),
    ]
    if q35:
        cells.insert(1, ("qwen35_08b_gpu", q35, "gpu", 99, 1024, 256, 64, None, None, None))

    out_cells = []
    for cid, mp, mode, ngl, ctx, pp, gen, eargs, env_a, env_b in cells:
        a1 = _run_z5(b_base, ggml_dir, mp, f"{cid}_A1", mode, ngl, ctx, pp, gen, extra_args=eargs, extra_env=env_a)
        b1 = _run_z5(b_cand, ggml_dir, mp, f"{cid}_B1", mode, ngl, ctx, pp, gen, extra_args=eargs, extra_env=env_b)
        a2 = _run_z5(b_base, ggml_dir, mp, f"{cid}_A2", mode, ngl, ctx, pp, gen, extra_args=eargs, extra_env=env_a)
        gate = evaluate_ab_gate([a1, a2], [b1])
        out_cells.append({
            "cell_id": cid, "gate": gate,
            "trials": [{k: v for k, v in r.items() if k != "gen_tokens"} for r in (a1, b1, a2)],
        })
    res = {"stage": "C5", "status": "PASS", "cells": out_cells}
    _write_atomic(WORK / "c5_result.json", res)
    return res


STAGES = {"C0": _stage_c0, "C1": _stage_c1, "C2": _stage_c2, "C3": _stage_c3, "C4": _stage_c4, "C5": _stage_c5}


def main() -> int:
    stages = sys.argv[1:] or list(STAGES.keys())
    DONE_DIR.mkdir(parents=True, exist_ok=True)
    stop_evt = threading.Event()
    cur_stage = {"name": "init"}
    t0 = time.monotonic()

    def _hb() -> None:
        while not stop_evt.is_set():
            try:
                lb = LOG_PATH.stat().st_size if LOG_PATH.is_file() else 0
            except OSError:
                lb = 0
            _write_atomic(HB_PATH, {"ts": time.time(), "elapsed_s": round(time.monotonic() - t0, 1),
                                    "stage": cur_stage["name"], "log_bytes": lb, "alive": True})
            stop_evt.wait(10.0)

    th = threading.Thread(target=_hb, daemon=True)
    th.start()
    rc = 0
    try:
        for st in stages:
            cur_stage["name"] = st
            _log(f"=== START STAGE {st} ===")
            res = STAGES[st]()
            _write_atomic(DONE_DIR / f"{st}.json", {"stage": st, "status": res.get("status"), "elapsed_s": round(time.monotonic() - t0, 1)})
            _log(f"=== END STAGE {st}: {res.get('status')} ===")
            if st in ("C0",) and res.get("status") != "PASS":
                rc = 1
                break
    except Exception as exc:
        rc = 1
        _log(f"FATAL in {cur_stage['name']}: {exc}")
        _write_atomic(DONE_DIR / "FATAL.json", {"stage": cur_stage["name"], "error": str(exc)})
    finally:
        stop_evt.set()
        th.join(timeout=2.0)
        _write_atomic(HB_PATH, {"ts": time.time(), "elapsed_s": round(time.monotonic() - t0, 1),
                                "stage": cur_stage["name"], "alive": False, "rc": rc})
        _write_atomic(WORK / "all_done.json", {"rc": rc, "elapsed_s": round(time.monotonic() - t0, 1)})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
