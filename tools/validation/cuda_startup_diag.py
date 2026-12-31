#!/usr/bin/env python3
"""CUDA startup, runtime discovery, packaging mode, and SM75 PTX JIT diagnostic.

Motivated by John6666's independent v0.1.0-beta.6 review (section 5):
  https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2

Separates:
  1. Packaging install mode (`standard_cuda_extra` vs `--no-deps` vs `cpu_only`).
  2. Library discovery & Linux CUDA 12/13 glob-ordering conflict check.
  3. `cuobjdump` PTX-virtual vs native-SASS target classification (e.g. SM75).
  4. Phase-separated startup wall time, `/proc/self/io` `read_bytes`, `majflt`/`minflt`, and `mincore`.
  5. Optional isolated two-process `CUDA_CACHE_PATH` cold-vs-warm JIT check (never clears `~/.nv`).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BENCH_DIR = _REPO_ROOT / "tools" / "bench"
for _p in (str(_REPO_ROOT), str(_BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import john6666_telemetry as jtel  # noqa: E402
from zwaan import _native_loader  # noqa: E402


def classify_cuda_install(installed_versions: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, Any]:
    """Classify whether CUDA wheels were installed via `[cuda]` extra, `--no-deps`, or CPU-only."""
    if installed_versions is None:
        pkgs = (
            "zwaan-inference",
            "zwaan-inference-cuda",
            "nvidia-cuda-runtime-cu12",
            "nvidia-cublas-cu12",
        )
        installed_versions = {}
        for name in pkgs:
            try:
                installed_versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                installed_versions[name] = None

    has_plugin = bool(installed_versions.get("zwaan-inference-cuda"))
    has_rt = bool(installed_versions.get("nvidia-cuda-runtime-cu12"))
    has_blas = bool(installed_versions.get("nvidia-cublas-cu12"))
    if not has_plugin:
        mode = "cpu_only"
    elif has_rt and has_blas:
        mode = "standard_cuda_extra"
    else:
        mode = "cuda_plugin_without_cu12_deps"
    return {"install_mode": mode, "packages": dict(installed_versions)}


def audit_cuda_discovery() -> Dict[str, Any]:
    """Inspect discovered plugin and CUDA runtime dirs and flag `.13` before `.12` glob hazards."""
    eng_lib = _native_loader.native_library_path()
    lib_dir = eng_lib.parent if eng_lib is not None else _native_loader._bundled_lib_dir()
    plugin_dirs = _native_loader._cuda_plugin_lib_dirs(lib_dir)
    rt_dirs = _native_loader._discover_cuda_runtime_dirs()

    glob_hazards: List[str] = []
    dt_needed: Optional[List[str]] = None
    plugin_so: Optional[Path] = None
    search_dirs: List[Path] = list(plugin_dirs)
    if lib_dir not in search_dirs:
        search_dirs.append(lib_dir)
    plugin_names = ("ggml-cuda.dll", "libggml-cuda.so")
    for pd in search_dirs:
        if not pd.is_dir():
            continue
        for pname in plugin_names:
            cand = pd / pname
            if cand.is_file():
                plugin_so = cand
                break
        if plugin_so is None:
            for cand in sorted(pd.glob("libggml-cuda.so*")):
                if cand.is_file():
                    plugin_so = cand
                    break
        if plugin_so is not None:
            break

    if plugin_so is not None and shutil.which("readelf"):
        proc = subprocess.run(["readelf", "-d", str(plugin_so)], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            dt_needed = re.findall(r"Shared library:\s*\[([^\]]+)\]", proc.stdout)

    for d in rt_dirs:
        for base in ("libcudart.so", "libcublasLt.so", "libcublas.so"):
            matches = sorted((p.name for p in d.glob(f"{base}.*")), reverse=True)
            has_12 = any(".so.12" in m for m in matches)
            has_13 = any(".so.13" in m for m in matches)
            if has_12 and has_13 and matches and ".so.13" in matches[0]:
                glob_hazards.append(f"{d}:{base}:reverse_sort_selects_{matches[0]}_before_12")

    return {
        "engine_lib_path": str(eng_lib) if eng_lib is not None else None,
        "plugin_dirs": [str(p) for p in plugin_dirs],
        "plugin_so": str(plugin_so) if plugin_so is not None else None,
        "runtime_dirs": [str(p) for p in rt_dirs],
        "dt_needed": dt_needed,
        "linux_glob_hazards": glob_hazards,
    }


def parse_cuobjdump_arch_summary(elf_stdout: str, ptx_stdout: str) -> Dict[str, Any]:
    """Classify architectures present as native SASS (`real`) vs PTX-only (`virtual`)."""
    elf_archs = sorted(set(re.findall(r"sm_(\d+)", elf_stdout)))
    ptx_archs = sorted(set(re.findall(r"sm_(\d+)", ptx_stdout)))
    all_archs = sorted(set(elf_archs) | set(ptx_archs), key=lambda x: int(x))
    targets: Dict[str, str] = {}
    for arch in all_archs:
        key = f"sm_{arch}"
        if arch in elf_archs and arch in ptx_archs:
            targets[key] = "native_sass_and_ptx"
        elif arch in elf_archs:
            targets[key] = "native_sass_real"
        else:
            targets[key] = "ptx_only_virtual"
    return {
        "elf_sm": [f"sm_{a}" for a in elf_archs],
        "ptx_sm": [f"sm_{a}" for a in ptx_archs],
        "targets": targets,
        "sm75_jit_expected": targets.get("sm_75") == "ptx_only_virtual",
    }


def inspect_plugin_ptx_sass(plugin_so: Optional[Path]) -> Dict[str, Any]:
    if plugin_so is None or not plugin_so.is_file():
        return {"available": False, "reason": "plugin_so_absent"}
    if not shutil.which("cuobjdump"):
        return {"available": False, "reason": "cuobjdump_missing"}
    p_elf = subprocess.run(["cuobjdump", "--list-elf", str(plugin_so)], capture_output=True, text=True, check=False)
    p_ptx = subprocess.run(["cuobjdump", "--list-ptx", str(plugin_so)], capture_output=True, text=True, check=False)
    if p_elf.returncode != 0 and p_ptx.returncode != 0:
        return {"available": False, "reason": "cuobjdump_failed"}
    summary = parse_cuobjdump_arch_summary(p_elf.stdout, p_ptx.stdout)
    summary["available"] = True
    return summary


def snapshot_cuda_cache(cache_dir: Path) -> Dict[str, int]:
    if not cache_dir.is_dir():
        return {"files": 0, "bytes": 0}
    files = 0
    total_bytes = 0
    for item in cache_dir.rglob("*"):
        if item.is_file():
            files += 1
            try:
                total_bytes += item.stat().st_size
            except OSError:
                continue
    return {"files": files, "bytes": total_bytes}


def summarize_jit_isolation(
    cache_before: Dict[str, int],
    cache_after_cold: Dict[str, int],
    cache_after_warm: Dict[str, int],
    cold_worker: Dict[str, Any],
    warm_worker: Dict[str, Any],
) -> Dict[str, Any]:
    def _phase_ms(w: Dict[str, Any], name: str) -> Optional[float]:
        ph = (w.get("phases") or {}).get(name) or {}
        return ph.get("wall_ms")

    cold_ctx = _phase_ms(cold_worker, "context_create_and_hw_probe")
    warm_ctx = _phase_ms(warm_worker, "context_create_and_hw_probe")
    cold_pp = _phase_ms(cold_worker, "first_prefill")
    warm_pp = _phase_ms(warm_worker, "first_prefill")
    warm_init = _phase_ms(warm_worker, "engine_init")
    warm_steady = _phase_ms(warm_worker, "steady_prefill")
    cold_model_load = _phase_ms(cold_worker, "model_load")
    cold_model_phase = (cold_worker.get("phases") or {}).get("model_load") or {}
    cold_mincore_before = cold_worker.get("mincore_before_mib")
    cold_mincore_after = cold_worker.get("mincore_after_mib")
    mincore_delta_mib = (
        (cold_mincore_after - cold_mincore_before)
        if (cold_mincore_before is not None and cold_mincore_after is not None)
        else None
    )
    jit_ctx_delta = (cold_ctx - warm_ctx) if (cold_ctx is not None and warm_ctx is not None) else None
    jit_pp_delta = (cold_pp - warm_pp) if (cold_pp is not None and warm_pp is not None) else None
    jit_est = (
        (jit_ctx_delta + jit_pp_delta)
        if (jit_ctx_delta is not None and jit_pp_delta is not None)
        else None
    )
    cuda_init_probe = (
        (warm_init + warm_ctx) if (warm_init is not None and warm_ctx is not None) else None
    )
    cublas_vmm_warmup = (
        (warm_pp - warm_steady) if (warm_pp is not None and warm_steady is not None) else None
    )
    files_added = cache_after_cold["files"] - cache_before["files"]
    bytes_added = cache_after_cold["bytes"] - cache_before["bytes"]
    return {
        "cache_files_before": cache_before["files"],
        "cache_files_after_cold": cache_after_cold["files"],
        "cache_files_after_warm": cache_after_warm["files"],
        "cache_files_added_cold": files_added,
        "cache_files_added_warm": cache_after_warm["files"] - cache_after_cold["files"],
        "cache_bytes_added_cold": bytes_added,
        "cold_minus_warm_ctx_create_ms": jit_ctx_delta,
        "cold_minus_warm_first_prefill_ms": jit_pp_delta,
        "phase_attribution": {
            "model_io_cold_ms": cold_model_load,
            "model_io_cold_read_bytes": cold_model_phase.get("read_bytes_delta"),
            "model_io_mincore_delta_mib": mincore_delta_mib,
            "cuda_init_and_hw_probe_warm_ms": cuda_init_probe,
            "ptx_jit_estimated_ms": jit_est,
            "ptx_jit_cache_files_added": files_added,
            "ptx_jit_cache_bytes_added": bytes_added,
            "cublas_vmm_warmup_ms": cublas_vmm_warmup,
        },
    }


def _measure_phase(fn):
    io0 = jtel.read_proc_self_io_read_bytes()
    ru0 = jtel.read_rusage_faults()
    t0 = time.perf_counter()
    res = fn()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    io1 = jtel.read_proc_self_io_read_bytes()
    ru1 = jtel.read_rusage_faults()
    return res, {
        "wall_ms": wall_ms,
        "read_bytes_delta": jtel.delta_optional_int(io0, io1),
        "majflt_delta": jtel.delta_optional_int(ru0["majflt"], ru1["majflt"]),
        "minflt_delta": jtel.delta_optional_int(ru0["minflt"], ru1["minflt"]),
    }


def _run_worker(args: argparse.Namespace) -> Dict[str, Any]:
    from zwaan import NativeEngine

    discovery = audit_cuda_discovery()
    install = classify_cuda_install()
    ptx_sass = inspect_plugin_ptx_sass(Path(discovery["plugin_so"]) if discovery["plugin_so"] else None)

    phases: Dict[str, Any] = {}
    gpu_clocks_before = jtel.read_gpu_clocks_and_util()
    model_path = Path(args.model)
    mincore_before = jtel.probe_file_mincore_residency([model_path])

    eng, phases["engine_init"] = _measure_phase(lambda: NativeEngine(quiet_logs=False, enable_timing=True))
    try:
        devs = eng.devices()
        caps = eng.capabilities()
        has_gpu = any(d.backend_kind == "cuda" for d in devs) and args.n_gpu_layers != 0
        model, phases["model_load"] = _measure_phase(
            lambda: eng.load_model(model_path, n_gpu_layers=args.n_gpu_layers, n_cpu_moe=args.n_cpu_moe)
        )
        try:
            mincore_after = jtel.probe_file_mincore_residency([model_path])
            ctx, phases["context_create_and_hw_probe"] = _measure_phase(
                lambda: model.create_context(
                    n_ctx=args.n_ctx,
                    n_ubatch=min(512, args.n_ctx),
                    n_threads=args.n_threads,
                    kv_type="f16",
                    kv_offload=has_gpu,
                    flash_attn=has_gpu,
                )
            )
            try:
                vocab = int(model.info().vocab_size)
                vlim = max(128, min(vocab, 50000))
                prompt = [100 + ((97 * i + 17) % (vlim - 100)) for i in range(args.n_pp)]

                def _do_prefill():
                    ctx.reset()
                    ctx.prefill(prompt)
                    return int(ctx.sample_greedy())

                tok0, phases["first_prefill"] = _measure_phase(_do_prefill)
                tok1, phases["steady_prefill"] = _measure_phase(_do_prefill)
                exec_stats = ctx.exec_stats()
            finally:
                ctx.close()
        finally:
            model.close()
    finally:
        eng.close()

    return {
        "pid": os.getpid(),
        "cuda_cache_path": os.environ.get("CUDA_CACHE_PATH"),
        "jit_cache": _native_loader.cuda_jit_cache_status(),
        "install": install,
        "discovery": discovery,
        "ptx_sass": ptx_sass,
        "capabilities": {
            "implementation_name": caps.implementation_name,
            "backend_name": caps.backend_name,
        },
        "gpu_clocks_before": gpu_clocks_before,
        "mincore_before_mib": mincore_before["resident_mib"] if mincore_before else None,
        "mincore_after_mib": mincore_after["resident_mib"] if mincore_after else None,
        "first_token_cold": tok0,
        "first_token_steady": tok1,
        "exec_stats_after_steady_prefill": exec_stats,
        "phases": phases,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CUDA startup, discovery, and SM75 PTX JIT diagnostic")
    ap.add_argument("--model", required=True, help="Path to GGUF model")
    ap.add_argument("--n-ctx", type=int, default=512)
    ap.add_argument("--n-pp", type=int, default=16)
    ap.add_argument("--n-threads", type=int, default=2)
    ap.add_argument("--n-gpu-layers", type=int, default=0, help="Default 0 (CPU-safe); opt in explicitly for GPU")
    ap.add_argument("--n-cpu-moe", type=int, default=1)
    ap.add_argument("--isolate-jit-cache", action="store_true", help="Run cold + warm workers with fresh temp CUDA_CACHE_PATH")
    ap.add_argument("--cuda-cache-maxsize", type=str, default="1073741824", help="CUDA_CACHE_MAXSIZE for isolated workers (default: 1 GiB)")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args._worker or not args.isolate_jit_cache:
        payload = _run_worker(args)
    else:
        with tempfile.TemporaryDirectory(prefix="zwaan_cuda_jit_cache_") as tmp:
            cache_dir = Path(tmp) / "nv_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            before = snapshot_cuda_cache(cache_dir)

            def _spawn() -> Dict[str, Any]:
                env = os.environ.copy()
                env["CUDA_CACHE_PATH"] = str(cache_dir)
                env["CUDA_CACHE_DISABLE"] = "0"
                env["CUDA_CACHE_MAXSIZE"] = str(args.cuda_cache_maxsize)
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--_worker",
                    "--model", args.model,
                    "--n-ctx", str(args.n_ctx),
                    "--n-pp", str(args.n_pp),
                    "--n-threads", str(args.n_threads),
                    "--n-gpu-layers", str(args.n_gpu_layers),
                    "--n-cpu-moe", str(args.n_cpu_moe),
                ]
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
                return json.loads(proc.stdout)

            cold = _spawn()
            after_cold = snapshot_cuda_cache(cache_dir)
            warm = _spawn()
            after_warm = snapshot_cuda_cache(cache_dir)
            payload = {
                "jit_isolation": summarize_jit_isolation(before, after_cold, after_warm, cold, warm),
                "cold_worker": cold,
                "warm_worker": warm,
            }

    text = json.dumps(payload, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
