#!/usr/bin/env python3
"""Embedded probe import and build/download/llama-ref helpers for Phase S1/S2 Colab SM75."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from colab_z10f_qwen4_probes import LLAMA_TIMING_PROBE_CPP
from colab_z10f_real_models import _write_atomic
from colab_z10f_s1_probe_src import S1_PROBE_CPP

S1_BATCH_METRIC_KEYS: tuple[str, ...] = (
    "batch_calls", "batch_tokens", "batch_hit_pairs",
    "batch_miss_pairs", "batch_unique_hits", "batch_unique_misses",
)

__all__ = [
    "S1_BATCH_METRIC_KEYS", "S1_PROBE_CPP", "collect_build_fingerprint",
    "extract_batch_metrics", "_emit_hb", "run_cmd_with_output_hb",
    "run_subproc_with_file_hb", "download_pinned_file",
    "validate_llama_ref_cache", "verify_llama_ref_runtime_libs",
    "build_llama_ref_once", "parse_expert_cache_runtime_stderr",
    "parse_split_timers_stderr", "parse_layer_trace_diff",
    "parse_repack_runtime_stderr", "parse_z4k_kernel_runtime_stderr",
    "verify_cpu_repack_oracle_proof", "summarize_matched_context",
    "verify_hybrid_split_proof", "parse_s1_rows",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def collect_build_fingerprint(cand_sha: str, engine_tree_sha: str, hw: dict[str, Any], cmake_config: str) -> dict[str, str]:
    return {
        "source_sha": cand_sha,
        "engine_tree_sha": engine_tree_sha,
        "compiler": str(hw.get("gxx_version") or "unknown"),
        "cuda_version": str(hw.get("nvcc_version") or "unknown"),
        "sm_arch": str((hw.get("gpu") or {}).get("compute_cap") or "unknown"),
        "cmake_config": cmake_config,
    }


def extract_batch_metrics(trial: dict[str, Any]) -> dict[str, Any]:
    return {k: trial.get(k) for k in S1_BATCH_METRIC_KEYS}


def _emit_hb(hb_path: Path | None, phase: str, **extra: Any) -> None:
    if hb_path is None:
        return
    _write_atomic(hb_path, {"ts": time.time(), "phase": phase, "alive": True, **extra})


def run_cmd_with_output_hb(
    cmd: list[str], *, hb_path: Path | None = None, phase: str = "",
    env: dict[str, str] | None = None, timeout: int = 600, poll_s: float = 10.0,
) -> None:
    """Run a command and update heartbeat ONLY when stdout/stderr produces new lines."""
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", bufsize=1,
    )
    lock = threading.Lock()
    state = {"lines": 0}

    def _reader() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            sys.stdout.write(ln)
            sys.stdout.flush()
            with lock:
                state["lines"] += 1

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    t0 = time.monotonic()
    last_emit_lines = 0
    last_emit_t = t0
    _emit_hb(hb_path, phase, progress=0, pid=proc.pid)
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if (now - t0) >= timeout:
                proc.kill()
                proc.wait(timeout=10)
                th.join(timeout=5)
                raise subprocess.TimeoutExpired(cmd, timeout)
            with lock:
                cur_lines = state["lines"]
            if cur_lines > last_emit_lines and (now - last_emit_t) >= poll_s:
                _emit_hb(hb_path, phase, progress=cur_lines, pid=proc.pid)
                last_emit_lines = cur_lines
                last_emit_t = now
            time.sleep(min(poll_s, 0.25))
        th.join(timeout=10)
        with lock:
            final_lines = state["lines"]
        if final_lines > last_emit_lines:
            _emit_hb(hb_path, phase, progress=final_lines, pid=proc.pid)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        th.join(timeout=5)


def run_subproc_with_file_hb(
    cmd: list[str], *, hb_path: Path | None = None, phase: str = "",
    env: dict[str, str] | None = None, stderr_path: Path | None = None,
    watch_paths: tuple[Path, ...] = (), timeout_s: int = 360, poll_s: float = 10.0,
    merge_stdout: bool = False,
) -> int | str:
    """Run a child process and update heartbeat ONLY when watched file sizes change."""
    se_fh = stderr_path.open("w", encoding="utf-8") if stderr_path is not None else None
    try:
        if merge_stdout and se_fh is not None:
            out_dst: Any = se_fh
            err_dst: Any = subprocess.STDOUT
        else:
            out_dst = subprocess.DEVNULL
            err_dst = se_fh if se_fh is not None else subprocess.DEVNULL
        proc = subprocess.Popen(cmd, env=env, stdout=out_dst, stderr=err_dst)
        t0 = time.monotonic()
        jsonl_p = next((p for p in watch_paths if p.suffix == ".jsonl"), None)

        def _sig() -> tuple[int, ...]:
            return tuple(p.stat().st_size if p.is_file() else 0 for p in watch_paths)

        def _jsonl_lines() -> int:
            if jsonl_p is None or not jsonl_p.is_file():
                return 0
            return sum(1 for ln in jsonl_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())

        last_sig = _sig()
        last_emit_t = t0
        _emit_hb(hb_path, phase, progress=_jsonl_lines(), bytes=sum(last_sig), pid=proc.pid)
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if (now - t0) >= timeout_s:
                    proc.kill()
                    proc.wait(timeout=10)
                    return f"TIMEOUT_{timeout_s}S"
                cur_sig = _sig()
                if cur_sig != last_sig and (now - last_emit_t) >= poll_s:
                    _emit_hb(hb_path, phase, progress=_jsonl_lines(), bytes=sum(cur_sig), pid=proc.pid)
                    last_sig = cur_sig
                    last_emit_t = now
                time.sleep(min(poll_s, 0.25))
            cur_sig = _sig()
            if cur_sig != last_sig:
                _emit_hb(hb_path, phase, progress=_jsonl_lines(), bytes=sum(cur_sig), pid=proc.pid)
            return proc.returncode
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
    finally:
        if se_fh is not None:
            se_fh.close()


def _link_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def download_pinned_file(
    spec: dict[str, Any], dst_dir: Path, *, timeout: int = 900,
    hb_path: Path | None = None, hb_phase: str = "", poll_s: float = 10.0,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    dst = dst_dir / spec["filename"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    exp_sha = spec.get("expected_sha256")
    safe_repo = spec["repo"].replace("/", "__")
    cache_p = (cache_dir / f"{safe_repo}__{spec['rev']}__{spec['filename']}") if cache_dir is not None else None
    cache_sha_p = (cache_p.with_suffix(cache_p.suffix + ".sha256")) if cache_p is not None else None

    if cache_p is not None and cache_p.is_file() and cache_p.stat().st_size == spec["size_bytes"]:
        cached_sha = cache_sha_p.read_text(encoding="utf-8").strip() if (cache_sha_p and cache_sha_p.is_file()) else _sha256_file(cache_p)
        if exp_sha is None or cached_sha == exp_sha:
            if cache_p.resolve() != dst.resolve():
                _link_file(cache_p, dst)
            if hb_phase:
                _emit_hb(hb_path, f"{hb_phase}:cache_hit", bytes=spec["size_bytes"])
            return {
                "status": "OK", "path": str(dst), "repo": spec["repo"], "rev": spec["rev"],
                "size_bytes": spec["size_bytes"], "expected_size_bytes": spec["size_bytes"], "size_match": True,
                "sha256": cached_sha, "expected_sha256": exp_sha,
                "sha256_match": (cached_sha == exp_sha) if exp_sha else None, "cache_hit": True,
            }

    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['rev']}/{spec['path']}"
    cmd = [
        "curl", "-fSL", "--retry", "3", "--speed-limit", "65536", "--speed-time", "120",
        "-o", str(dst), url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    stderr_chunks: list[str] = []

    def _drain_err() -> None:
        assert proc.stderr is not None
        stderr_chunks.append(proc.stderr.read())

    th = threading.Thread(target=_drain_err, daemon=True)
    th.start()
    t0 = time.monotonic()
    last_bytes = 0
    last_emit_t = t0
    if hb_phase:
        _emit_hb(hb_path, f"{hb_phase}:dl", bytes=0, pid=proc.pid)
    timed_out = False
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if (now - t0) >= timeout:
                proc.kill()
                proc.wait(timeout=10)
                timed_out = True
                break
            cur_bytes = dst.stat().st_size if dst.is_file() else 0
            if hb_phase and cur_bytes > last_bytes and (now - last_emit_t) >= poll_s:
                _emit_hb(hb_path, f"{hb_phase}:dl", bytes=cur_bytes, pid=proc.pid)
                last_bytes = cur_bytes
                last_emit_t = now
            time.sleep(min(poll_s, 0.5))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        th.join(timeout=10)
    rc = proc.returncode if proc.returncode is not None else -1
    stderr_tail = ("".join(stderr_chunks))[-240:]
    if timed_out or rc != 0 or not dst.is_file() or dst.stat().st_size == 0:
        dst.unlink(missing_ok=True)
        return {"status": "DOWNLOAD_FAIL", "spec": spec, "rc": "TIMEOUT" if timed_out else rc, "stderr_tail": stderr_tail}
    size_bytes = dst.stat().st_size
    if hb_phase and size_bytes > last_bytes:
        _emit_hb(hb_path, f"{hb_phase}:dl", bytes=size_bytes, pid=proc.pid)
    h = hashlib.sha256()
    hashed = 0
    next_hb = 1024 * 1024 * 1024
    with dst.open("rb") as fh:
        while True:
            buf = fh.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
            hashed += len(buf)
            if hb_phase and hashed >= next_hb:
                _emit_hb(hb_path, f"{hb_phase}:sha256", bytes=hashed)
                next_hb += 1024 * 1024 * 1024
    digest = h.hexdigest()
    size_ok = (size_bytes == spec["size_bytes"])
    sha_ok = (digest == exp_sha) if exp_sha else None
    ok = size_ok and (sha_ok is not False)
    if ok and cache_p is not None:
        try:
            _link_file(dst, cache_p)
            assert cache_sha_p is not None
            cache_sha_p.write_text(digest + "\n", encoding="utf-8")
        except OSError:
            pass
    return {
        "status": "OK" if ok else "PIN_MISMATCH",
        "path": str(dst), "repo": spec["repo"], "rev": spec["rev"],
        "size_bytes": size_bytes, "expected_size_bytes": spec["size_bytes"], "size_match": size_ok,
        "sha256": digest, "expected_sha256": exp_sha, "sha256_match": sha_ok,
    }


def validate_llama_ref_cache(
    lbin: Path, fp_path: Path, expected_spec: dict[str, Any], *, extra_files: tuple[Path, ...] = (),
) -> bool:
    if not lbin.is_file() or not fp_path.is_file():
        return False
    try:
        fp = json.loads(fp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    for k, v in expected_spec.items():
        if fp.get(k) != v:
            return False
    cur_bin = _sha256_file(lbin)
    if fp.get("bin_sha256") != cur_bin:
        return False
    for ef in extra_files:
        if not ef.is_file():
            return False
        if fp.get(f"file:{ef.name}") != _sha256_file(ef):
            return False
    return True


def verify_llama_ref_runtime_libs(lbin: Path, lbuild_bin: Path) -> bool:
    """Confirm ldd resolves libllama.so (and libggml-cuda.so if linked) strictly under lbuild_bin."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{lbuild_bin}:{env.get('LD_LIBRARY_PATH', '')}"
    rp = subprocess.run(["ldd", str(lbin)], env=env, text=True, capture_output=True, check=False)
    if rp.returncode != 0:
        return False
    want_dir = str(lbuild_bin.resolve())
    saw_llama = False
    for ln in rp.stdout.splitlines():
        if "=>" not in ln:
            continue
        lib, rhs = ln.split("=>", 1)
        lib = lib.strip()
        target = rhs.strip().split()[0] if rhs.strip() else ""
        if lib.startswith("libllama.so"):
            if target == "not" or not target:
                return False
            if str(Path(target).resolve().parent) != want_dir:
                return False
            saw_llama = True
        elif lib.startswith("libggml-cuda.so"):
            if target == "not" or not target:
                return False
            if str(Path(target).resolve().parent) != want_dir:
                return False
    return saw_llama


def build_llama_ref_once(
    work: Path, ggml_dir: Path, hw: dict[str, Any], *, hb_path: Path | None = None,
) -> tuple[Path, Path]:
    llama_src, lbuild = work / "llama_ggml", work / "build_llama_ref"
    lbuild_bin = lbuild / "bin"
    lbin, fp_path = Path("/tmp/s1_llama_ref"), Path("/tmp/s1_llama_ref.fp.json")
    isa = hw["cpu_isa"]
    avx512 = "ON" if (isa.get("avx512f") and isa.get("avx512bw") and isa.get("avx512vl")) else "OFF"
    ggml_rev = "unknown"
    rp = subprocess.run(["git", "-C", str(llama_src), "rev-parse", "HEAD"], text=True, capture_output=True, check=False)
    if rp.returncode == 0 and rp.stdout.strip():
        ggml_rev = rp.stdout.strip()
    cuda_so = ggml_dir / "libggml-cuda.so"
    cuda_sha = _sha256_file(cuda_so) if cuda_so.is_file() else "missing"
    extra_deps = (lbuild_bin / "libllama.so", lbuild_bin / "libggml-cuda.so")
    spec = {
        "probe_src_sha256": hashlib.sha256(LLAMA_TIMING_PROBE_CPP.encode("utf-8")).hexdigest(),
        "ggml_rev": ggml_rev,
        "compiler": str(hw.get("gxx_version") or "unknown"),
        "avx512": avx512,
        "cuda_so_sha256": cuda_sha,
        "lbuild_dir": str(lbuild.resolve()),
    }
    if validate_llama_ref_cache(lbin, fp_path, spec, extra_files=extra_deps) and verify_llama_ref_runtime_libs(lbin, lbuild_bin):
        return lbin, lbuild_bin
    lbin.unlink(missing_ok=True)
    fp_path.unlink(missing_ok=True)
    run_cmd_with_output_hb([
        "cmake", "-S", str(llama_src), "-B", str(lbuild), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_BACKEND_DL=ON", "-DGGML_CUDA=OFF", "-DGGML_OPENMP=OFF", "-DGGML_NATIVE=OFF",
        f"-DGGML_AVX2={'ON' if isa.get('avx2') else 'OFF'}", f"-DGGML_FMA={'ON' if isa.get('fma') else 'OFF'}",
        f"-DGGML_F16C={'ON' if isa.get('f16c') else 'OFF'}", f"-DGGML_AVX512={avx512}",
        "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_APP=OFF",
    ], hb_path=hb_path, phase="llama_ref_cmake", timeout=300)
    run_cmd_with_output_hb([
        "cmake", "--build", str(lbuild), f"-j{max(1, hw.get('logical_cpus', 2))}", "--target", "llama", "ggml-cpu",
    ], hb_path=hb_path, phase="llama_ref_build", timeout=600)
    shutil.copy2(cuda_so, lbuild_bin / "libggml-cuda.so")
    lsrc = Path("/tmp/s1_llama_ref.cpp")
    lsrc.write_text(LLAMA_TIMING_PROBE_CPP, encoding="utf-8")
    run_cmd_with_output_hb([
        "g++", "-std=c++17", "-O2", f"-I{llama_src / 'include'}", f"-I{llama_src / 'ggml/include'}",
        str(lsrc), f"-L{lbuild_bin}", f"-Wl,-rpath,{lbuild_bin}", "-lllama", "-lggml", "-lggml-base", "-o", str(lbin),
    ], hb_path=hb_path, phase="llama_ref_link", timeout=120)
    lsrc.unlink(missing_ok=True)
    if not verify_llama_ref_runtime_libs(lbin, lbuild_bin):
        raise RuntimeError(f"llama_ref runtime library check failed for {lbin} against {lbuild_bin}")
    fp_payload = {
        **spec,
        "bin_sha256": _sha256_file(lbin),
        **{f"file:{ef.name}": _sha256_file(ef) for ef in extra_deps},
    }
    _write_atomic(fp_path, fp_payload)
    return lbin, lbuild_bin


def parse_expert_cache_runtime_stderr(stderr_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"expert_cache_runtime"' in s:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "expert_cache_runtime":
                out.append(obj)
    return out


def parse_split_timers_stderr(stderr_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"hybrid_split_timers"' in s:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "hybrid_split_timers":
                out.append({k: obj.get(k) for k in ("eval_tokens", "moe_hit_launches", "moe_miss_launches", "sync_calls", *S1_BATCH_METRIC_KEYS)})
    return out


def parse_layer_trace_diff(stderr_text: str, *, target_nt: int | None = None) -> dict[str, Any]:
    """Compare L=1 vs L>1 layer_trace stderr records (or per-path) to pinpoint first diverging layer."""
    by_nt: dict[int, dict[int, dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"layer_trace"' in s:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "layer_trace" and isinstance(obj.get("il"), int) and isinstance(obj.get("nt"), int):
                all_rows.append(obj)
                # Keep latest occurrence per (nt, il) so prompt prefill with n_prompt == target_nt does not shadow L>1 batch trace.
                by_nt.setdefault(obj["nt"], {})[obj["il"]] = obj
    paths_by_nt = {
        str(nt): sorted({str(r.get("path") or "") for r in layers.values()})
        for nt, layers in sorted(by_nt.items())
    }
    nt1 = by_nt.get(1, {})
    cmp_nts = sorted(k for k in by_nt if k > 1)
    cmp_nt: int | None = None
    if target_nt is not None and target_nt in by_nt and target_nt > 1:
        cmp_nt = target_nt
    elif cmp_nts:
        cmp_nt = cmp_nts[0]
    first_div: dict[str, Any] | None = None
    if nt1 and cmp_nt is not None:
        other = by_nt[cmp_nt]
        for il in sorted(set(nt1) & set(other)):
            a, b = nt1[il], other[il]
            l2_diff = abs(float(a.get("out_l2", 0.0)) - float(b.get("out_l2", 0.0)))
            if a.get("topk") != b.get("topk") or l2_diff > 1e-3:
                first_div = {
                    "il": il, "nt_a": 1, "nt_b": cmp_nt, "path_a": a.get("path"), "path_b": b.get("path"),
                    "tok_idx_a": a.get("tok_idx"), "tok_idx_b": b.get("tok_idx"),
                    "topk_a": a.get("topk"), "topk_b": b.get("topk"),
                    "out_l2_a": a.get("out_l2"), "out_l2_b": b.get("out_l2"), "out_l2_abs_diff": round(l2_diff, 8),
                }
                break
    return {
        "trace_rows": len(all_rows), "nts_seen": sorted(by_nt), "compared_nt": cmp_nt,
        "paths_by_nt": paths_by_nt, "first_diverging_layer": first_div,
    }


def verify_hybrid_split_proof(
    timers: list[dict[str, Any]], ec_runtime: list[dict[str, Any]],
    trace_diff: dict[str, Any] | None = None, *, target_nt: int = 5,
) -> dict[str, Any]:
    reasons: list[str] = []
    ec_ok = any(int(r.get("active") or 0) == 1 and int(r.get("hybrid_split_active") or 0) == 1 for r in ec_runtime)
    if not ec_ok:
        reasons.append("expert_cache_runtime missing active=1 hybrid_split_active=1")
    tm_ok = any(
        int(r.get("eval_tokens") or 0) > 0 and (
            int(r.get("batch_calls") or 0) > 0 or
            int(r.get("moe_hit_launches") or 0) > 0 or
            int(r.get("moe_miss_launches") or 0) > 0
        )
        for r in timers
    )
    if not tm_ok:
        reasons.append("hybrid_split_timers missing non-zero execution counters")
    if trace_diff is not None:
        pbn = trace_diff.get("paths_by_nt") or {}
        p1 = pbn.get("1") or []
        pn = pbn.get(str(target_nt)) or []
        if "hybrid_split_tok" not in p1:
            reasons.append("trace nt=1 missing hybrid_split_tok")
        if "hybrid_split_batch" not in pn:
            reasons.append(f"trace nt={target_nt} missing hybrid_split_batch")
        if "monolithic" in p1 or "monolithic" in pn:
            reasons.append("monolithic fallback observed on hybrid_split run")
    return {"proved": not reasons, "ec_active_split": ec_ok, "timers_active": tm_ok, "reasons": reasons}


def parse_repack_runtime_stderr(stderr_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"repack_runtime"' in s:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "repack_runtime":
                out.append(obj)
    return out


def parse_z4k_kernel_runtime_stderr(stderr_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"z4k_kernel_runtime"' in s:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "z4k_kernel_runtime":
                out.append(obj)
    return out


def verify_cpu_repack_oracle_proof(
    requested_repack: str, repack_rt: list[dict[str, Any]], z4k_rt: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fail-closed proof that requested native CPU repack actually packed Q4_K AND executed Z4K kernels."""
    reasons: list[str] = []
    active = any(int(r.get("active") or 0) == 1 and str(r.get("skipped_reason") or "") == "none" for r in repack_rt)
    q4k_max = max((int(r.get("q4k_tensors") or 0) for r in repack_rt), default=0)
    z4k_calls = sum(int(r.get("z4k_mul_mat_calls") or 0) + int(r.get("z4k_mul_mat_id_calls") or 0) for r in z4k_rt)
    if requested_repack == "native":
        if not repack_rt:
            reasons.append("missing repack_runtime stderr record")
        elif not active:
            skips = sorted({str(r.get("skipped_reason") or "unknown") for r in repack_rt})
            reasons.append(f"repack requested=native but inactive (skipped_reason={skips})")
        if q4k_max <= 0:
            reasons.append("repack_runtime reports zero Q4_K tensors repacked")
        if z4k_calls <= 0:
            reasons.append("z4k_kernel_runtime reports zero Z4K kernel calls")
    return {
        "proved": not reasons,
        "requested_repack": requested_repack,
        "repack_active": active,
        "q4k_tensors": q4k_max,
        "z4k_calls": z4k_calls,
        "reasons": reasons,
    }


def summarize_matched_context(c_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute strict median-to-median, mean-to-mean, and cold-vs-warm config drift summaries."""
    zw = c_rec.get("zwaan") or {}
    ll = c_rec.get("llama_ref") or {}
    cold_fps = (zw.get("cold") or {}).get("trial_exec_fingerprints") or []
    warm_fps = (zw.get("warm") or {}).get("trial_exec_fingerprints") or []
    struct_keys = (
        "repack_active", "repack_skipped_reason", "ple_storage_backed",
        "prefill_op_offload_enabled", "op_offload_enabled", "ec_active", "hs_active",
    )
    flipped: list[str] = []
    if cold_fps and warm_fps:
        for k in struct_keys:
            c_v = cold_fps[-1].get(k)
            w_vals = [fp.get(k) for fp in warm_fps]
            if any(wv != c_v for wv in w_vals):
                flipped.append(k)
    cfg_cat = "CONFIG_FLIP" if flipped else "SAME_EXEC_CONFIG"
    zw_ds = (((zw.get("warm") or {}).get("trial_stats") or {}).get("decode_tok_s")) or {}
    ll0_ds = (((ll.get("op_offload_0") or {}).get("trial_stats") or {}).get("decode_tok_s")) or {}
    ll1_ds = (((ll.get("op_offload_1") or {}).get("trial_stats") or {}).get("decode_tok_s")) or {}

    def _ratio(num: Any, den: Any) -> float | None:
        if isinstance(num, (int, float)) and isinstance(den, (int, float)) and float(den) > 0.0:
            return round(float(num) / float(den), 4)
        return None

    from colab_z10f_qwen4_probes import compare_greedy_tokens

    cold_toks = (zw.get("cold") or {}).get("gen_tokens")
    warm_trials_toks = (zw.get("warm") or {}).get("trial_gen_tokens") or []
    cold_vs_warm_per_trial = [
        compare_greedy_tokens(cold_toks, wt).get("full_sequence_exact_vs_llama")
        for wt in warm_trials_toks
    ]
    return {
        "cold_vs_warm_config_diff": {"category": cfg_cat, "flipped_keys": flipped},
        "matched_summary": {
            "config_category": cfg_cat,
            "zwaan_warm_decode_median": zw_ds.get("median"),
            "zwaan_warm_decode_mean": zw_ds.get("mean"),
            "zwaan_warm_decode_min": zw_ds.get("min"),
            "zwaan_warm_decode_max": zw_ds.get("max"),
            "zwaan_warm_decode_last": zw_ds.get("last"),
            "llama_oo0_warm_decode_median": ll0_ds.get("median"),
            "llama_oo0_warm_decode_mean": ll0_ds.get("mean"),
            "llama_oo1_warm_decode_median": ll1_ds.get("median"),
            "llama_oo1_warm_decode_mean": ll1_ds.get("mean"),
            "speedup_median_vs_oo0": _ratio(zw_ds.get("median"), ll0_ds.get("median")),
            "speedup_mean_vs_oo0": _ratio(zw_ds.get("mean"), ll0_ds.get("mean")),
            "speedup_median_vs_oo1": _ratio(zw_ds.get("median"), ll1_ds.get("median")),
            "speedup_mean_vs_oo1": _ratio(zw_ds.get("mean"), ll1_ds.get("mean")),
            "cold_vs_warm_exact_per_trial": cold_vs_warm_per_trial,
            "warm_all_trials_exact": ((zw.get("warm") or {}).get("within_run_token_parity") or {}).get("all_trials_exact"),
        },
    }


def parse_s1_rows(rows_path: Path) -> dict[str, Any]:
    if not rows_path.is_file():
        return {
            "caps_probes": [], "phase_marks": [], "ablation": [], "runs": [],
            "companion_checks": [], "sched_lifecycle": [], "sched_lifecycle_summary": [],
            "memory_snapshots": [], "load_fails": [], "fatals": [], "raw_row_count": 0,
        }
    rows = [json.loads(ln) for ln in rows_path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("{")]
    runs = [r for r in rows if r.get("type") == "run"]
    nat_ref = {r["workload"]: r.get("tokens") for r in runs if r.get("arm") == "native_off" and r.get("rep") == 0 and r.get("rc") == 0}
    for r in runs:
        ref = nat_ref.get(r.get("workload"))
        r["greedy_token_exact_vs_native"] = (r.get("tokens") == ref) if (ref is not None and r.get("rc") == 0 and "rep" in r) else None
    return {
        "caps_probes": [r for r in rows if r.get("type") == "caps"],
        "phase_marks": [r for r in rows if r.get("type") == "phase_mark"],
        "ablation": [r for r in rows if r.get("type") == "ablation"],
        "runs": runs,
        "companion_checks": [r for r in rows if r.get("type") == "companion_checks"],
        "sched_lifecycle": [r for r in rows if r.get("type") == "sched_lifecycle"],
        "sched_lifecycle_summary": [r for r in rows if r.get("type") == "sched_lifecycle_summary"],
        "memory_snapshots": [r for r in rows if r.get("type") == "memory_snapshot"],
        "load_fails": [r for r in rows if r.get("type") == "load_fail"],
        "fatals": [r for r in rows if r.get("type") == "fatal"],
        "raw_row_count": len(rows),
    }
