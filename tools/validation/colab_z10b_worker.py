#!/usr/bin/env python3
"""Detached remote Colab worker for Z10-B/Z10-Final SM75 validation (Stages C0-C5).

Runs inside the Colab VM (NEVER classifies results as RTX 3050 Ti measurements).
Reuses PyPI release wheel ONLY for `libggml-cuda.so` substrate (zero `libzwaan_*`
extraction), builds unmodified upstream GGML rev 1579b0254527 CPU/base libraries
(zero patches), and builds both baseline (b9894d9c) and candidate (HEAD) from the
uploaded git bundle.

Self-contained pure Python stdlib module (uploaded directly to the remote VM).
Also exports `check_hw_compatibility` and `validate_build_fingerprint` for reuse
by `colab_z10b_suite.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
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
CAND_TAR = WORK / "src_cand.tar.gz"
BASE_TAR = WORK / "src_base.tar.gz"
SRC_META = WORK / "src_meta.json"
CUDA_WHEEL_PKG = "zwaan-inference-cuda==0.1.0b5"

MODELS_SPEC = [
    ("qwen25_q40", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67", "qwen2.5-0.5b-instruct-q4_0.gguf"),
    ("qwen25_q4km", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ("qwen35_q40", "unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e20", "Qwen3.5-0.8B-Q4_0.gguf"),
    ("gemma3_q40", "unsloth/gemma-3-270m-it-GGUF", "c90975dbd40c", "gemma-3-270m-it-Q4_0.gguf"),
    ("olmoe_q40", "allenai/OLMoE-1B-7B-0924-Instruct-GGUF", "02ab6ea6894a", "olmoe-1b-7b-0924-instruct-q4_0.gguf"),
]

_CUR_STAGE: dict[str, str] = {"name": "init", "substage": "startup"}
_REQUIRED_ISA = ("avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl")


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


def _set_substage(substage: str) -> None:
    _CUR_STAGE["substage"] = substage
    _log(f"SUBSTAGE: {substage}")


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


def _cuda_major_minor(nvcc_version: str) -> str:
    m = re.search(r"release\s+(\d+\.\d+)", nvcc_version)
    return m.group(1) if m else nvcc_version.strip()


def check_hw_compatibility(expected: dict[str, Any], actual: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Compare resumed VM hardware fingerprint against baseline.

    Returns (errors, warnings). Non-empty errors mean measurements MUST NOT be combined.
    """
    errors: list[str] = []
    warnings: list[str] = []
    eg, ag = expected.get("gpu") or {}, actual.get("gpu") or {}
    if eg.get("name") != ag.get("name"):
        errors.append(f"gpu.name mismatch: expected={eg.get('name')!r} actual={ag.get('name')!r}")
    if eg.get("compute_cap") != ag.get("compute_cap"):
        errors.append(f"gpu.compute_cap mismatch: expected={eg.get('compute_cap')!r} actual={ag.get('compute_cap')!r}")
    ev, av = eg.get("vram_total_mib"), ag.get("vram_total_mib")
    if ev is not None and av is not None and abs(float(ev) - float(av)) > 256.0:
        errors.append(f"gpu.vram_total_mib mismatch: expected={ev} actual={av}")
    if eg.get("driver") != ag.get("driver"):
        warnings.append(f"gpu.driver changed: expected={eg.get('driver')!r} actual={ag.get('driver')!r}")
    if expected.get("logical_cpus") != actual.get("logical_cpus"):
        errors.append(f"logical_cpus mismatch: expected={expected.get('logical_cpus')} actual={actual.get('logical_cpus')}")
    ei, ai = expected.get("cpu_isa") or {}, actual.get("cpu_isa") or {}
    for flag in _REQUIRED_ISA:
        if bool(ei.get(flag)) != bool(ai.get(flag)):
            errors.append(f"cpu_isa.{flag} mismatch: expected={ei.get(flag)} actual={ai.get(flag)}")
    ec = _cuda_major_minor(str(expected.get("nvcc_version", "")))
    ac = _cuda_major_minor(str(actual.get("nvcc_version", "")))
    if ec and ac and ec != ac:
        errors.append(f"nvcc major.minor mismatch: expected={ec!r} actual={ac!r}")
    if expected.get("gxx_version") != actual.get("gxx_version"):
        warnings.append(f"gxx_version changed: expected={expected.get('gxx_version')!r} actual={actual.get('gxx_version')!r}")
    em, am = (expected.get("mem_mib") or {}).get("MemTotal"), (actual.get("mem_mib") or {}).get("MemTotal")
    if em is not None and am is not None and abs(float(em) - float(am)) > 4096.0:
        warnings.append(f"mem_mib.MemTotal changed: expected={em} actual={am}")
    return errors, warnings


def make_build_fingerprint(*, source_sha: str, ggml_rev: str, compiler: str, cuda_version: str, sm_arch: str, cmake_flags: list[str], artifact_path: Path) -> dict[str, Any]:
    return {"schema_version": 1, "source_sha": source_sha, "ggml_rev": ggml_rev, "compiler": compiler,
            "cuda_version": cuda_version, "sm_arch": sm_arch, "cmake_flags": sorted(cmake_flags),
            "artifact_path": str(artifact_path), "artifact_sha256": _sha256_file(artifact_path)}


def validate_build_fingerprint(fp_path: Path, artifact_path: Path, expected: dict[str, Any]) -> bool:
    """Return True iff cached artifact exists and matches every fingerprint field + SHA-256."""
    if not fp_path.is_file() or not artifact_path.is_file():
        return False
    try:
        cached = json.loads(fp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for k in ("source_sha", "ggml_rev", "compiler", "cuda_version", "sm_arch", "cmake_flags"):
        val = sorted(expected[k]) if k == "cmake_flags" else expected[k]
        if cached.get(k) != val:
            return False
    actual_sha = _sha256_file(artifact_path)
    return cached.get("artifact_sha256") == actual_sha


def _c5_status_from_cells(out_cells: list[dict[str, Any]]) -> str:
    if not out_cells:
        return "FAIL"
    all_trials_ok = all(
        len(c.get("trials", [])) == 3 and all(t.get("status") == "OK" for t in c["trials"])
        for c in out_cells
    )
    verdicts = [c.get("gate", {}).get("verdict") for c in out_cells]
    if all_trials_ok and all(v == "PASS" for v in verdicts):
        return "PASS"
    if any(t.get("status") == "OK" for c in out_cells for t in c.get("trials", [])):
        return "PARTIAL"
    return "FAIL"


def _evaluate_c5_cell_gate(evaluate_ab_gate_fn: Any, a1: dict[str, Any], b1: dict[str, Any], a2: dict[str, Any]) -> dict[str, Any]:
    gate = evaluate_ab_gate_fn([a1, a2], [b1])
    bad = [r.get("tag", "unknown") for r in (a1, b1, a2) if r.get("status") != "OK"]
    if bad:
        gate["verdict"] = "REJECT"
        gate.setdefault("reasons", []).append(f"non-OK trials: {', '.join(bad)}")
    return gate


def _c3_status(d04_off: dict[str, Any], d04_nat: dict[str, Any], d04_ec_off: dict[str, Any], d04_ec_nat: dict[str, Any], d11_runs: dict[str, Any]) -> str:
    d04_ok = all(r.get("status") == "OK" for r in (d04_off, d04_nat, d04_ec_off, d04_ec_nat))
    d11_ok = all((info or {}).get("status") == "PASS" for info in d11_runs.values())
    if d04_ok and d11_ok:
        return "PASS"
    if d04_off.get("status") == "OK" or d04_nat.get("status") == "OK" or any((i or {}).get("status") == "PASS" for i in d11_runs.values()):
        return "PARTIAL"
    return "FAIL"


def _c4_status(benny_rc: int | None, benny_res: dict[str, Any] | None, ctx_rows: list[dict[str, Any]]) -> str:
    arms = (benny_res or {}).get("arms") or []
    benny_ok = benny_rc == 0 and bool(arms) and all(
        (a.get("eval_in_domain") or {}).get("status") == "OK" and (a.get("eval_out_of_domain") or {}).get("status") == "OK"
        for a in arms
    )
    ctx_ok = bool(ctx_rows) and all(r.get("status") == "OK" for r in ctx_rows)
    if benny_ok and ctx_ok:
        return "PASS"
    if benny_ok or any(r.get("status") == "OK" for r in ctx_rows):
        return "PARTIAL"
    return "FAIL"


def _run_env(build_dir: Path, ggml_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    ld_parts = [str(build_dir / "out"), str(ggml_dir), "/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib"]
    for sp in (str(WORK / "cu12_libs"), *sys.path):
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


def _run_z5(
    build_dir: Path,
    ggml_dir: Path,
    model: Path,
    tag: str,
    mode: str,
    ngl: int,
    ctx: int,
    pp: int,
    gen: int,
    *,
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    timeout: int = 420,
) -> dict[str, Any]:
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
    return {
        "tag": tag,
        "exit_code": p.returncode,
        "status": "OK" if (p.returncode == 0 and raw) else "FAILED",
        "stderr_tail": (p.stderr or "").strip()[-300:],
        **raw,
    }


def _discover_hw() -> dict[str, Any]:
    gpu_raw = _sh(
        ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,memory.free,power.limit",
         "--format=csv,noheader,nounits"],
        check=False,
    ).stdout.strip()
    parts = [x.strip() for x in gpu_raw.split(",")] if gpu_raw else []
    lscpu = _sh(["lscpu"], check=False).stdout
    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    flags_line = next((ln for ln in cpuinfo.splitlines() if ln.startswith("flags")), "")
    isa = {f: (f in flags_line.split()) for f in ("avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512vnni")}
    mem: dict[str, float] = {}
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


def _check_cuda_wheel_sm(so_path: Path, sm_digits: str) -> bool:
    if not shutil.which("cuobjdump"):
        return True
    out = _sh(["cuobjdump", "--list-ptx", str(so_path)], check=False).stdout
    out_elf = _sh(["cuobjdump", "--list-elf", str(so_path)], check=False).stdout
    target_int = int(sm_digits)
    if f"sm_{sm_digits}" in out_elf:
        return True
    return any(int(m.group(1)) <= target_int for m in re.finditer(r"sm_(\d+)", out))


def _resolve_wheel_cuda_substrate(whl_dir: Path, cuda_so: Path, ggml_dir: Path, sm_digits: str) -> dict[str, Any]:
    sub_tel: dict[str, Any] = {"source": "none", "fallback_reasons": []}
    whl_dir.mkdir(parents=True, exist_ok=True)
    dl = _sh([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:", "-d", str(whl_dir), CUDA_WHEEL_PKG], check=False, timeout=180)
    whls = sorted(whl_dir.glob("zwaan_inference_cuda-*.whl")) if dl.returncode == 0 else []
    if not whls:
        sub_tel["fallback_reasons"].append("wheel_download_failed")
        return sub_tel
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
        if not extracted:
            sub_tel["fallback_reasons"].append("wheel_missing_libggml_cuda")
            return sub_tel
        if not _check_cuda_wheel_sm(cuda_so, sm_digits):
            sub_tel["fallback_reasons"].append(f"wheel_missing_sm{sm_digits}")
            cuda_so.unlink(missing_ok=True)
            return sub_tel
        ldd_out = _sh(["ldd", str(cuda_so)], env=_run_env(ggml_dir, ggml_dir), check=False).stdout
        cu12_pkgs: list[str] = []
        if "not found" in ldd_out and any(k in ldd_out for k in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")):
            cu12_pkgs = ["nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"]
            _sh([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(WORK / "cu12_libs"), *cu12_pkgs], check=False, timeout=300)
            ldd_out = _sh(["ldd", str(cuda_so)], env=_run_env(ggml_dir, ggml_dir), check=False).stdout
        if "not found" in ldd_out:
            sub_tel["fallback_reasons"].append("wheel_ldd_missing: " + "; ".join(ln.strip() for ln in ldd_out.splitlines() if "not found" in ln))
            cuda_so.unlink(missing_ok=True)
            return sub_tel
        return {"source": "release_wheel_substrate_only", "wheel": whls[0].name, "cu12_runtime_pkgs": cu12_pkgs, "sha256": _sha256_file(cuda_so), "fallback_reasons": []}
    except Exception as exc:
        sub_tel["fallback_reasons"].append(f"wheel_extract_err: {exc}")
        cuda_so.unlink(missing_ok=True)
        return sub_tel


def ensure_extracted_source(dst: Path, tar_p: Path, expected_sha: str, expected_tar_sha: str) -> bool:
    prov_p = dst / ".src_provenance.json"
    if dst.exists() and prov_p.is_file():
        try:
            prov = json.loads(prov_p.read_text(encoding="utf-8"))
            if prov.get("source_sha") == expected_sha and prov.get("tar_sha256") == expected_tar_sha:
                return False
        except (OSError, json.JSONDecodeError):
            pass
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    _sh(["tar", "-xzf", str(tar_p), "-C", str(dst)])
    _write_atomic(prov_p, {"source_sha": expected_sha, "tar_sha256": expected_tar_sha})
    return True


def _stage_c0(expected_hw: dict[str, Any] | None = None, expected_cand_sha: str | None = None) -> dict[str, Any]:
    _set_substage("discover_hw")
    hw = _discover_hw()
    _write_atomic(WORK / "hw_fingerprint.json", hw)

    hw_compat: dict[str, Any] = {"checked": expected_hw is not None, "errors": [], "warnings": []}
    if expected_hw is not None:
        errs, warns = check_hw_compatibility(expected_hw, hw)
        hw_compat = {"checked": True, "errors": errs, "warnings": warns}
        for w in warns:
            _log(f"HW_WARN: {w}")
        if errs:
            msg = "HW_MISMATCH: " + "; ".join(errs)
            _log(msg)
            res = {"stage": "C0", "status": "HW_MISMATCH", "hw": hw, "hw_compat": hw_compat, "error": msg}
            _write_atomic(WORK / "c0_result.json", res)
            return res

    cc_str = hw["gpu"]["compute_cap"]
    sm_digits = cc_str.replace(".", "") if "." in cc_str else "75"
    compiler = hw["gxx_version"]
    cuda_ver = _cuda_major_minor(hw["nvcc_version"])

    _set_substage("unpack_sources")
    src_base = WORK / "src_base"
    src_cand = WORK / "src_cand"
    if CAND_TAR.is_file() and BASE_TAR.is_file() and SRC_META.is_file():
        smeta = json.loads(SRC_META.read_text(encoding="utf-8"))
        cand_sha = str(smeta["cand_sha"])
        base_actual = str(smeta["base_sha"])
        engine_tree_sha = str(smeta["engine_tree_sha"])
        if _sha256_file(CAND_TAR) != smeta["cand_tar_sha256"]:
            raise RuntimeError("src_cand.tar.gz SHA-256 mismatch")
        if _sha256_file(BASE_TAR) != smeta["base_tar_sha256"]:
            raise RuntimeError("src_base.tar.gz SHA-256 mismatch")
        ensure_extracted_source(src_cand, CAND_TAR, cand_sha, smeta["cand_tar_sha256"])
        ensure_extracted_source(src_base, BASE_TAR, base_actual, smeta["base_tar_sha256"])
    else:
        cand_bundle = WORK / "z10b.bundle"
        for d_s, ref_s, exp_s in ((src_cand, "HEAD", expected_cand_sha), (src_base, BASE_SHA, BASE_SHA)):
            if d_s.exists() and exp_s:
                cur_s = _sh(["git", "-C", str(d_s), "rev-parse", "HEAD"], check=False).stdout.strip()
                if cur_s != exp_s:
                    shutil.rmtree(d_s, ignore_errors=True)
            if not d_s.exists():
                _sh(["git", "clone", str(cand_bundle), str(d_s)])
                _sh(["git", "-C", str(d_s), "checkout", "--detach", ref_s])
        cand_sha = _sh(["git", "-C", str(src_cand), "rev-parse", "HEAD"]).stdout.strip()
        base_actual = _sh(["git", "-C", str(src_base), "rev-parse", "HEAD"]).stdout.strip()
        engine_tree_sha = _sh(["git", "-C", str(src_cand), "rev-parse", "HEAD:engine"]).stdout.strip()
    if expected_cand_sha and cand_sha != expected_cand_sha:
        raise RuntimeError(f"source cand_sha mismatch: {cand_sha} != {expected_cand_sha}")
    if base_actual != BASE_SHA:
        raise RuntimeError(f"source base_sha mismatch: {base_actual} != {BASE_SHA}")
    substrate_cmake = src_cand / "engine/cmake/ggml_substrate"

    _set_substage("fetch_ggml")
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
    build_fps: dict[str, Any] = {}

    cpu_flags = [
        "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_OPENMP=OFF", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=OFF",
        "-DGGML_NATIVE=OFF", f"-DGGML_AVX2={avx2_flag}", f"-DGGML_FMA={fma_flag}",
        f"-DGGML_F16C={f16c_flag}", f"-DGGML_AVX512={avx512_flag}", "-DGGML_CUDA=OFF",
    ]
    cpu_so = ggml_dir / "libggml-base.so"
    cpu_fp_path = ggml_dir / ".ggml_cpu_fp.json"
    cpu_spec = {
        "source_sha": GGML_REV, "ggml_rev": GGML_REV, "compiler": compiler,
        "cuda_version": "none", "sm_arch": f"cpu_avx512={avx512_flag}", "cmake_flags": sorted(cpu_flags),
    }
    if not validate_build_fingerprint(cpu_fp_path, cpu_so, cpu_spec):
        _set_substage("build_ggml_cpu")
        if ggml_build.exists():
            shutil.rmtree(ggml_build)
        _sh(["cmake", "-S", str(substrate_cmake), "-B", str(ggml_build),
             f"-DZWAAN_GGML_SRC_DIR={ggml_src / 'ggml'}", *cpu_flags], timeout=300)
        _sh(["cmake", "--build", str(ggml_build), f"-j{os.cpu_count() or 2}"], timeout=300)
        for p in (ggml_build / "bin").glob("libggml*.so*"):
            dst = ggml_dir / p.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copy2(p, dst, follow_symlinks=False)
        cpu_fp = make_build_fingerprint(
            source_sha=GGML_REV, ggml_rev=GGML_REV, compiler=compiler,
            cuda_version="none", sm_arch=cpu_spec["sm_arch"], cmake_flags=cpu_flags, artifact_path=cpu_so,
        )
        _write_atomic(cpu_fp_path, cpu_fp)
    build_fps["ggml_cpu"] = json.loads(cpu_fp_path.read_text(encoding="utf-8"))

    _set_substage("resolve_ggml_cuda")
    sub_tel: dict[str, Any] = {"source": "none", "fallback_reasons": []}
    cuda_so = ggml_dir / "libggml-cuda.so"
    cuda_fp_path = ggml_dir / ".ggml_cuda_fp.json"
    cuda_flags = [
        "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_OPENMP=OFF", "-DGGML_BACKEND_DL=ON", "-DGGML_NATIVE=OFF",
        "-DGGML_CUDA=ON", "-DGGML_CUDA_FA=ON", "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
        "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16",
        "-DGGML_CUDA_GRAPHS=ON", f"-DCMAKE_CUDA_ARCHITECTURES={sm_digits}",
    ]
    cuda_spec = {
        "source_sha": GGML_REV, "ggml_rev": GGML_REV, "compiler": compiler,
        "cuda_version": cuda_ver, "sm_arch": f"sm_{sm_digits}", "cmake_flags": sorted(cuda_flags),
    }
    if validate_build_fingerprint(cuda_fp_path, cuda_so, cuda_spec):
        sub_tel = {"source": f"cached_sm{sm_digits}", "sha256": _sha256_file(cuda_so), "fallback_reasons": []}
    else:
        cuda_so.unlink(missing_ok=True)
        sub_tel = _resolve_wheel_cuda_substrate(WORK / "whl_dl", cuda_so, ggml_dir, sm_digits)
        if not cuda_so.is_file():
            _set_substage(f"build_ggml_cuda_sm{sm_digits}")
            gb_cuda = WORK / "build_ggml_cuda"
            if gb_cuda.exists():
                shutil.rmtree(gb_cuda)
            _sh(["cmake", "-S", str(substrate_cmake), "-B", str(gb_cuda), f"-DZWAAN_GGML_SRC_DIR={ggml_src / 'ggml'}", *cuda_flags], timeout=300)
            _sh(["cmake", "--build", str(gb_cuda), f"-j{os.cpu_count() or 2}", "--target", "ggml-cuda"], timeout=2400)
            shutil.copy2(gb_cuda / "bin/libggml-cuda.so", cuda_so)
            sub_tel["source"] = f"source_build_sm{sm_digits}"
            sub_tel["sha256"] = _sha256_file(cuda_so)
        cuda_fp = make_build_fingerprint(source_sha=GGML_REV, ggml_rev=GGML_REV, compiler=compiler, cuda_version=cuda_ver, sm_arch=f"sm_{sm_digits}", cmake_flags=cuda_flags, artifact_path=cuda_so)
        _write_atomic(cuda_fp_path, cuda_fp)
    build_fps["ggml_cuda"] = json.loads(cuda_fp_path.read_text(encoding="utf-8"))

    inc_dir = ggml_src / "ggml/include"
    for label, sdir, s_sha, bdir in (
        ("base", src_base, BASE_SHA, WORK / "build_base"),
        ("cand", src_cand, cand_sha, WORK / "build_cand"),
    ):
        eng_flags = ["-DCMAKE_BUILD_TYPE=Release", "-DZWAAN_BUILD_TESTS=ON",
                     f"-DZWAAN_GGML_INCLUDE_DIR={inc_dir}", f"-DZWAAN_GGML_LIB_DIR={ggml_dir}"]
        bench_bin = bdir / "z5_native_bench"
        fp_path = bdir / ".build_fingerprint.json"
        spec = {
            "source_sha": s_sha, "ggml_rev": GGML_REV, "compiler": compiler,
            "cuda_version": cuda_ver, "sm_arch": f"sm_{sm_digits}", "cmake_flags": sorted(eng_flags),
        }
        if not validate_build_fingerprint(fp_path, bench_bin, spec):
            _set_substage(f"build_{label}")
            if bdir.exists():
                shutil.rmtree(bdir)
            _sh(["cmake", "-S", str(sdir / "engine"), "-B", str(bdir), *eng_flags], timeout=180)
            targets = ["zwaan_native_engine", "z5_native_bench", *(C1_TESTS if label == "cand" else ())]
            _sh(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", *targets], timeout=900)
            eng_fp = make_build_fingerprint(
                source_sha=s_sha, ggml_rev=GGML_REV, compiler=compiler,
                cuda_version=cuda_ver, sm_arch=f"sm_{sm_digits}", cmake_flags=eng_flags, artifact_path=bench_bin,
            )
            _write_atomic(fp_path, eng_fp)
        build_fps[f"engine_{label}"] = json.loads(fp_path.read_text(encoding="utf-8"))

    _write_atomic(WORK / "build_fingerprints.json", build_fps)
    _set_substage("abi_and_probe")
    so = WORK / "build_cand/out/libzwaan_native_engine.so"
    abi_count = len([ln for ln in _sh(["nm", "-D", "--defined-only", str(so)]).stdout.splitlines() if " T zwaan_" in ln])
    ldd_eng = _sh(["ldd", str(so)]).stdout
    has_bad_link = any(bad in ldd_eng for bad in ("libllama", "libgomp"))
    probe = _sh([str(WORK / "build_cand/z5_native_bench"), "--probe-bw"], env=_run_env(WORK / "build_cand", ggml_dir), timeout=120)
    res = {
        "stage": "C0",
        "status": "PASS" if (abi_count == 47 and not has_bad_link and probe.returncode == 0) else "FAIL",
        "hw": hw,
        "hw_compat": hw_compat,
        "substrate_telemetry": sub_tel,
        "build_fingerprints_sha256": _sha256_file(WORK / "build_fingerprints.json"),
        "ggml_rev": GGML_REV,
        "ggml_patched": False,
        "base_sha": BASE_SHA,
        "cand_sha": cand_sha,
        "engine_tree_sha": engine_tree_sha,
        "abi_exports": abi_count,
        "zero_libllama_libgomp": not has_bad_link,
        "probe_bw_raw": probe.stdout.strip(),
    }
    _write_atomic(WORK / "c0_result.json", res)
    return res


C1_TESTS: tuple[str, ...] = (
    "test_zwaan_z10b_d04_d10", "test_zwaan_repack_loader", "test_zwaan_repack_rollback",
    "test_zwaan_z10b_kernels", "test_zwaan_z72_paged_kv", "test_zwaan_z9_mgpu",
    "test_zwaan_expert_cache", "test_zwaan_c99_abi", "test_zwaan_z8_format_quant",
    "test_zwaan_arch_dense_moe_expanded", "test_zwaan_arch_hybrid_ssm", "test_zwaan_hybrid_e2e",
    "test_zwaan_arch_encoder_embed", "test_zwaan_z10f_adaptive_serving",
    "test_zwaan_z4_architectures", "test_zwaan_z4_hybrid",
)

def _first_diff(a: list[Any], b: list[Any]) -> int:
    lim = min(len(a), len(b))
    for i in range(lim):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else lim

def _stage_c1() -> dict[str, Any]:
    bdir = WORK / "build_cand"
    ggml_dir = WORK / "ggml_backend"
    env = _run_env(bdir, ggml_dir)
    rows = []
    for t in C1_TESTS:
        _set_substage(f"test:{t}")
        p = _sh([str(bdir / t)], env=env, timeout=300, check=False)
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
        if dst.is_file() and key in meta and meta[key].get("path"):
            continue
        _set_substage(f"download:{key}")
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
        _log(f"Downloading {key}: {url}")
        dl = _sh(["curl", "-fSL", "--retry", "3", "--retry-delay", "3", "-o", str(dst), url], timeout=600, check=False)
        if dl.returncode == 0 and dst.is_file():
            meta[key] = {
                "path": str(dst), "repo": repo, "rev": rev, "filename": fname,
                "size_bytes": dst.stat().st_size, "size_mib": round(dst.stat().st_size / (1024 ** 2), 2),
                "sha256": _sha256_file(dst),
            }
        else:
            dst.unlink(missing_ok=True)
            meta[key] = {"path": None, "repo": repo, "rev": rev, "filename": fname,
                         "error": f"download_failed_rc_{dl.returncode}", "url": url}
        _write_atomic(meta_path, meta)
        _write_atomic(WORK / "models_meta.json", meta)
    _write_atomic(WORK / "models_meta.json", meta)
    return meta


def _stage_c2() -> dict[str, Any]:
    meta = _ensure_models()
    bdir = WORK / "build_cand"
    ggml_dir = WORK / "ggml_backend"
    rows: list[dict[str, Any]] = []
    for key in ("qwen25_q40", "qwen35_q40", "gemma3_q40", "olmoe_q40"):
        info = meta.get(key, {})
        mp = info.get("path")
        if not mp:
            rows.append({"model": key, "status": "NOT_TESTED", "reason": info.get("error", "missing")})
            _write_atomic(WORK / "c2_result.json", {"stage": "C2", "status": "IN_PROGRESS", "models": rows})
            continue
        _set_substage(f"{key}:gpu")
        r_gpu = _run_z5(bdir, ggml_dir, Path(mp), f"c2_{key}_gpu", "gpu", 99, 1024, 128, 32)
        _set_substage(f"{key}:cpu")
        r_cpu = _run_z5(bdir, ggml_dir, Path(mp), f"c2_{key}_cpu", "cpu", 0, 1024, 128, 32, timeout=600)
        tg, tc = r_gpu.get("gen_tokens") or [], r_cpu.get("gen_tokens") or []
        exact = (tg == tc and bool(tg))
        rows.append({
            "model": key,
            "sha256_16": info["sha256"][:16],
            "status": "OK" if (r_gpu["status"] == "OK" and r_cpu["status"] == "OK") else "FAIL",
            "gpu_vs_cpu_exact": exact,
            "gpu": {k: r_gpu.get(k) for k in ("status", "exit_code", "decode_tok_s", "prefill_tok_s", "ttft_ms", "load_ms", "vram_delta_mib", "rss_mib", "gen_tokens_sha256_16", "stderr_tail")},
            "cpu": {k: r_cpu.get(k) for k in ("status", "exit_code", "decode_tok_s", "prefill_tok_s", "ttft_ms", "load_ms", "rss_mib", "gen_tokens_sha256_16", "stderr_tail")},
        })
        _write_atomic(WORK / "c2_result.json", {"stage": "C2", "status": "IN_PROGRESS", "models": rows})
    tested = [r for r in rows if r["status"] != "NOT_TESTED"]
    status = "PASS" if (len(tested) == 4 and all(r["status"] == "OK" for r in tested)) else ("PARTIAL" if any(r["status"] == "OK" for r in tested) else "FAIL")
    res = {"stage": "C2", "status": status, "models": rows}
    _write_atomic(WORK / "c2_result.json", res)
    return res


def _load_opt(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _load_jsonl(p: Path) -> list[Any]:
    if not p.is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _stage_c3() -> dict[str, Any]:
    meta = _ensure_models()
    bdir = WORK / "build_cand"
    ggml_dir = WORK / "ggml_backend"
    src_cand = WORK / "src_cand"
    missing = [k for k in ("olmoe_q40", "qwen25_q40", "qwen25_q4km") if not meta.get(k, {}).get("path")]
    if missing:
        res = {"stage": "C3", "status": "FAIL", "error": f"missing models: {', '.join(missing)}"}
        _write_atomic(WORK / "c3_result.json", res)
        return res

    olmoe = Path(meta["olmoe_q40"]["path"])
    q25 = Path(meta["qwen25_q40"]["path"])
    q25_km = Path(meta["qwen25_q4km"]["path"])
    q35 = Path(meta["qwen35_q40"]["path"]) if meta.get("qwen35_q40", {}).get("path") else None

    _set_substage("d04_olmoe_off")
    d04_off = _run_z5(bdir, ggml_dir, olmoe, "d04_olmoe_off", "moe-cpu", 99, 512, 64, 64, extra_env={"ZWAAN_CPU_REPACK": "0"})
    _set_substage("d04_olmoe_native")
    d04_nat = _run_z5(bdir, ggml_dir, olmoe, "d04_olmoe_native", "moe-cpu", 99, 512, 64, 64, extra_env={"ZWAAN_CPU_REPACK": "native"})
    _set_substage("d04_olmoe_ec256_off")
    d04_ec_off = _run_z5(
        bdir, ggml_dir, olmoe, "d04_olmoe_ec256_off", "moe-cpu", 99, 512, 64, 64,
        extra_args=["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold"],
        extra_env={"ZWAAN_CPU_REPACK": "0"},
    )
    _set_substage("d04_olmoe_ec256_native")
    d04_ec_nat = _run_z5(
        bdir, ggml_dir, olmoe, "d04_olmoe_ec256_native", "moe-cpu", 99, 512, 64, 64,
        extra_args=["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold"],
        extra_env={"ZWAAN_CPU_REPACK": "native"},
    )
    d04_block = {
        "off": d04_off, "native": d04_nat,
        "native_repack_tensors": d04_nat.get("repack_native_q40_tensors"),
        "native_repack_skipped_reason": d04_nat.get("repack_skipped_reason"),
        "exact_token_match_no_ec": d04_off.get("gen_tokens") == d04_nat.get("gen_tokens") and bool(d04_off.get("gen_tokens")),
        "no_ec_first_diff_pos": _first_diff(d04_off.get("gen_tokens") or [], d04_nat.get("gen_tokens") or []),
        "off_head_8": (d04_off.get("gen_tokens") or [])[:8],
        "native_head_8": (d04_nat.get("gen_tokens") or [])[:8],
        "ec256_off": d04_ec_off, "ec256_native": d04_ec_nat,
        "ec256_off_head_8": (d04_ec_off.get("gen_tokens") or [])[:8],
        "ec256_native_head_8": (d04_ec_nat.get("gen_tokens") or [])[:8],
        "ec256_native_repack_tensors": d04_ec_nat.get("repack_native_q40_tensors"),
        "ec256_native_repack_skipped_reason": d04_ec_nat.get("repack_skipped_reason"),
        "exact_token_match_ec256": d04_ec_off.get("gen_tokens") == d04_ec_nat.get("gen_tokens") and bool(d04_ec_off.get("gen_tokens")),
        "native_matches_ec256_off": (d04_nat.get("gen_tokens") == d04_ec_off.get("gen_tokens")) and bool(d04_nat.get("gen_tokens")),
    }
    _write_atomic(WORK / "c3_result.json", {"stage": "C3", "status": "IN_PROGRESS", "d04_real_olmoe_q40": d04_block, "d11": {}})

    d11_dir = WORK / "d11"
    d11_dir.mkdir(parents=True, exist_ok=True)
    seq_script = src_cand / "tools/bench/nootxlm_sequence_harness.py"
    base_args = [
        sys.executable, str(seq_script), "--binary", str(bdir / "z5_native_bench"),
        "--lib-dir", str(bdir / "out"), "--ggml-dir", str(ggml_dir), "--out-dir", str(d11_dir), "--skip-cooldown",
    ]
    d11_exec: dict[str, Any] = {}
    exp_cmds = [
        ("exp_a", [*base_args, "--run-exp", "A", "--model", str(q25), "--mode", "gpu", "--ngl", "99", "--ctx", "1024", "--pp", "128", "--gen", "64"]),
        ("exp_b", [*base_args, "--run-exp", "B", "--model", str(q25), "--mode", "gpu", "--ngl", "99", "--ctx", "1024", "--pp", "128", "--gen", "64"]),
        ("exp_c", [*base_args, "--run-exp", "C", "--model", str(olmoe), "--mode", "moe-cpu", "--ngl", "99", "--ctx", "512", "--pp", "64", "--gen", "64", "--matched-ec-slots", "256"]),
        ("exp_d", [*base_args, "--run-exp", "D", "--model", str(q25), "--model-quant", str(q25_km), "--mode", "gpu", "--ngl", "99", *(["--model-b", str(q35)] if q35 else [])]),
    ]
    for ename, cmd in exp_cmds:
        _set_substage(f"d11:{ename}")
        p = _sh(cmd, env=_run_env(bdir, ggml_dir), timeout=900, check=False)
        d11_exec[ename] = {"rc": p.returncode, "stderr_tail": (p.stderr or "").strip()[-400:]}

    d11_summaries = {
        "exp_a": _load_opt(d11_dir / "experiment_a_accumulated_pressure_summary.json"),
        "exp_b": _load_opt(d11_dir / "experiment_b_controlled_recovery_summary.json"),
        "exp_c": _load_opt(d11_dir / "experiment_c_matched_capacity_repack_summary.json"),
        "exp_d": _load_opt(d11_dir / "experiment_d_mixed_transitions_summary.json"),
    }
    res = {
        "stage": "C3",
        "status": _c3_status(d04_off, d04_nat, d04_ec_off, d04_ec_nat, d11_summaries),
        "d04_real_olmoe_q40": d04_block,
        "d11": {
            **d11_summaries,
            "exec": d11_exec,
            "exp_a_raw_runs": _load_jsonl(d11_dir / "experiment_a_accumulated_pressure_raw.jsonl"),
            "exp_b_raw_runs": _load_jsonl(d11_dir / "experiment_b_controlled_recovery_raw.jsonl"),
            "exp_c_raw_runs": _load_jsonl(d11_dir / "experiment_c_matched_capacity_repack_raw.jsonl"),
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
    missing = [k for k in ("olmoe_q40", "qwen25_q40") if not meta.get(k, {}).get("path")]
    if missing:
        res = {"stage": "C4", "status": "FAIL", "error": f"missing models: {', '.join(missing)}"}
        _write_atomic(WORK / "c4_result.json", res)
        return res

    olmoe = Path(meta["olmoe_q40"]["path"])
    q25 = Path(meta["qwen25_q40"]["path"])
    bdir_out = WORK / "benny93"
    bdir_out.mkdir(parents=True, exist_ok=True)
    bsuite = src_cand / "tools/bench/state_reuse_and_benny_suite.py"
    _set_substage("benny93_4way_and_b2_ablations")
    bp = _sh([
        sys.executable, str(bsuite), "--run-benny", "--include-b2-ablations",
        "--binary", str(bdir / "z5_native_bench"), "--lib-dir", str(bdir / "out"),
        "--ggml-dir", str(ggml_dir), "--model", str(olmoe), "--out-dir", str(bdir_out),
        "--ngl", "99", "--ctx", "512", "--gen", "64", "--matched-ec-slots", "256",
        "--threads", str(max(1, (os.cpu_count() or 2) // 2)), "--threads-batch", str(max(1, os.cpu_count() or 2)),
        "--repack-env", "native",
    ], env=_run_env(bdir, ggml_dir), timeout=1800, check=False)
    benny_res = _load_opt(bdir_out / "benny93_live_results.json")
    _write_atomic(WORK / "c4_result.json", {
        "stage": "C4", "status": "IN_PROGRESS", "benny93_rc": bp.returncode,
        "benny93_stderr_tail": (bp.stderr or "").strip()[-400:], "benny93": benny_res, "issue39_2k_64k": [],
    })

    ctx_rows: list[dict[str, Any]] = []
    for n_ctx, n_pp in ((2048, 512), (8192, 2048), (16384, 2048), (32768, 2048), (65536, 2048)):
        _set_substage(f"issue39_c{n_ctx}_p{n_pp}")
        r = _run_z5(bdir, ggml_dir, q25, f"issue39_c{n_ctx}_p{n_pp}", "gpu", 99, n_ctx, n_pp, 32, timeout=420)
        ctx_rows.append({k: r.get(k) for k in ("tag", "status", "exit_code", "n_ctx", "n_pp", "ttft_ms", "prefill_tok_s", "decode_tok_s", "kv_mib", "vram_delta_mib", "rss_mib", "gen_tokens_sha256_16", "stderr_tail")})
        _write_atomic(WORK / "c4_result.json", {
            "stage": "C4", "status": "IN_PROGRESS", "benny93_rc": bp.returncode,
            "benny93_stderr_tail": (bp.stderr or "").strip()[-400:], "benny93": benny_res, "issue39_2k_64k": ctx_rows,
        })

    res = {
        "stage": "C4",
        "status": _c4_status(bp.returncode, benny_res, ctx_rows),
        "benny93_rc": bp.returncode,
        "benny93_stderr_tail": (bp.stderr or "").strip()[-400:],
        "benny93": benny_res,
        "issue39_2k_64k": ctx_rows,
    }
    _write_atomic(WORK / "c4_result.json", res)
    return res


def _stage_c5() -> dict[str, Any]:
    meta = _ensure_models()
    missing = [k for k in ("qwen25_q40", "olmoe_q40") if not meta.get(k, {}).get("path")]
    if missing:
        res = {"stage": "C5", "status": "FAIL", "error": f"missing models: {', '.join(missing)}"}
        _write_atomic(WORK / "c5_result.json", res)
        return res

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

    out_cells: list[dict[str, Any]] = []
    for cid, mp, mode, ngl, ctx, pp, gen, eargs, env_a, env_b in cells:
        _set_substage(f"{cid}:A1")
        a1 = _run_z5(b_base, ggml_dir, mp, f"{cid}_A1", mode, ngl, ctx, pp, gen, extra_args=eargs, extra_env=env_a)
        _set_substage(f"{cid}:B1")
        b1 = _run_z5(b_cand, ggml_dir, mp, f"{cid}_B1", mode, ngl, ctx, pp, gen, extra_args=eargs, extra_env=env_b)
        _set_substage(f"{cid}:A2")
        a2 = _run_z5(b_base, ggml_dir, mp, f"{cid}_A2", mode, ngl, ctx, pp, gen, extra_args=eargs, extra_env=env_a)
        gate = _evaluate_c5_cell_gate(evaluate_ab_gate, a1, b1, a2)
        out_cells.append({"cell_id": cid, "gate": gate, "trials": [{k: v for k, v in r.items() if k != "gen_tokens"} for r in (a1, b1, a2)]})
        _write_atomic(WORK / "c5_result.json", {"stage": "C5", "status": "IN_PROGRESS", "cells": out_cells})

    res = {"stage": "C5", "status": _c5_status_from_cells(out_cells), "cells": out_cells}
    _write_atomic(WORK / "c5_result.json", res)
    return res


STAGES = {"C0": _stage_c0, "C1": _stage_c1, "C2": _stage_c2, "C3": _stage_c3, "C4": _stage_c4, "C5": _stage_c5}


def _self_test() -> int:
    base_hw = {
        "gpu": {"name": "Tesla T4", "driver": "580.82.07", "compute_cap": "7.5", "vram_total_mib": 15360.0},
        "logical_cpus": 8, "cpu_isa": {"avx2": True, "fma": True, "f16c": True, "avx512f": True, "avx512bw": True, "avx512vl": True},
        "nvcc_version": "Cuda compilation tools, release 13.0, V13.0.88", "gxx_version": "g++ 13.3.0", "mem_mib": {"MemTotal": 52214.0},
    }
    e, w = check_hw_compatibility(base_hw, {**base_hw, "gpu": {**base_hw["gpu"], "driver": "580.99.00"}})
    assert e == [] and len(w) == 1
    bad_hw = {**base_hw, "gpu": {**base_hw["gpu"], "name": "NVIDIA L4", "compute_cap": "8.9"}}
    e2, _ = check_hw_compatibility(base_hw, bad_hw)
    assert any("gpu.name" in x for x in e2) and any("compute_cap" in x for x in e2)
    bad_cuda = {**base_hw, "nvcc_version": "release 12.8, V12.8.0"}
    assert any("nvcc" in x for x in check_hw_compatibility(base_hw, bad_cuda)[0])

    with tempfile.TemporaryDirectory() as td:
        art = Path(td) / "bin.so"
        fpp = Path(td) / "fp.json"
        art.write_bytes(b"hello")
        fp = make_build_fingerprint(source_sha="abc", ggml_rev="rev1", compiler="g++ 13", cuda_version="13.0", sm_arch="sm_75", cmake_flags=["-DB=2", "-DA=1"], artifact_path=art)
        _write_atomic(fpp, fp)
        spec = {"source_sha": "abc", "ggml_rev": "rev1", "compiler": "g++ 13", "cuda_version": "13.0", "sm_arch": "sm_75", "cmake_flags": ["-DA=1", "-DB=2"]}
        assert validate_build_fingerprint(fpp, art, spec) is True
        assert validate_build_fingerprint(fpp, art, {**spec, "source_sha": "def"}) is False
        assert validate_build_fingerprint(fpp, art, {**spec, "sm_arch": "sm_86"}) is False
        art.write_bytes(b"tampered")
        assert validate_build_fingerprint(fpp, art, spec) is False

    def _fake_gate(_a: Any, _b: Any) -> dict[str, Any]:
        return {"verdict": "PASS", "reasons": []}

    g_bad = _evaluate_c5_cell_gate(_fake_gate, {"tag": "a1", "status": "OK"}, {"tag": "b1", "status": "FAILED"}, {"tag": "a2", "status": "OK"})
    assert g_bad["verdict"] == "REJECT" and "b1" in g_bad["reasons"][0]
    assert _c5_status_from_cells([{"gate": {"verdict": "PASS"}, "trials": [{"status": "OK"}] * 3}]) == "PASS"
    assert _c5_status_from_cells([{"gate": {"verdict": "REJECT"}, "trials": [{"status": "OK"}] * 3}]) == "PARTIAL"
    assert _c5_status_from_cells([{"gate": {"verdict": "REJECT"}, "trials": [{"status": "FAILED"}] * 3}]) == "FAIL"
    assert _c4_status(0, {"arms": [{"eval_in_domain": {"status": "OK"}, "eval_out_of_domain": {"status": "OK"}}]}, [{"status": "OK"}]) == "PASS"
    assert _c4_status(1, {"arms": []}, [{"status": "OK"}]) == "PARTIAL"
    print("colab_z10b_worker self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--expected-hw", type=Path, default=None)
    parser.add_argument("--expected-cand-sha", default=None)
    parser.add_argument("stages", nargs="*")
    args = parser.parse_args()
    if args.self_test:
        return _self_test()

    stages = args.stages or list(STAGES.keys())
    expected_hw = _load_opt(args.expected_hw) if args.expected_hw else None
    DONE_DIR.mkdir(parents=True, exist_ok=True)
    stop_evt = threading.Event()
    t0 = time.monotonic()

    def _hb() -> None:
        while not stop_evt.is_set():
            try:
                lb = LOG_PATH.stat().st_size if LOG_PATH.is_file() else 0
            except OSError:
                lb = 0
            _write_atomic(HB_PATH, {"ts": time.time(), "elapsed_s": round(time.monotonic() - t0, 1), "stage": _CUR_STAGE["name"], "substage": _CUR_STAGE["substage"], "log_bytes": lb, "alive": True})
            stop_evt.wait(10.0)

    th = threading.Thread(target=_hb, daemon=True)
    th.start()
    rc = 0
    try:
        for st in stages:
            _CUR_STAGE["name"] = st
            _CUR_STAGE["substage"] = "start"
            _log(f"=== START STAGE {st} ===")
            if st == "C0":
                res = _stage_c0(expected_hw=expected_hw, expected_cand_sha=args.expected_cand_sha)
            else:
                res = STAGES[st]()
            _write_atomic(DONE_DIR / f"{st}.json", {"stage": st, "status": res.get("status"), "elapsed_s": round(time.monotonic() - t0, 1)})
            _log(f"=== END STAGE {st}: {res.get('status')} ===")
            if st == "C0" and res.get("status") != "PASS":
                rc = 2 if res.get("status") == "HW_MISMATCH" else 1
                _write_atomic(DONE_DIR / "FATAL.json", {"stage": "C0", "status": res.get("status"), "error": res.get("error", "C0 failed")})
                break
            if res.get("status") in ("FAIL", "HW_MISMATCH"):
                rc = 1
    except Exception as exc:
        rc = 1
        _log(f"FATAL in {_CUR_STAGE['name']}/{_CUR_STAGE['substage']}: {exc}")
        _write_atomic(DONE_DIR / "FATAL.json", {"stage": _CUR_STAGE["name"], "substage": _CUR_STAGE["substage"], "error": str(exc)})
    finally:
        stop_evt.set()
        th.join(timeout=2.0)
        _write_atomic(HB_PATH, {"ts": time.time(), "elapsed_s": round(time.monotonic() - t0, 1), "stage": _CUR_STAGE["name"], "substage": _CUR_STAGE["substage"], "alive": False, "rc": rc})
        _write_atomic(WORK / "all_done.json", {"rc": rc, "elapsed_s": round(time.monotonic() - t0, 1)})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
