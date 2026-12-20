#!/usr/bin/env python3
"""Verified GGML/CUDA substrate reuse for Colab hardware validation runs.

Directly reuses the content-addressed identity, manifest, ELF/symbol/arch inspection,
and fail-closed verifier from tools/packaging/cuda_substrate_cache.py (#48) without
duplicating hashing, key derivation, or verification logic.

Resolution order (never reuses released Zwaan engine binaries):
  1. Compatible official release CUDA wheel (substrate-only extraction; libzwaan_* excluded).
  2. Content-addressed persistent cache directory (ggml-cuda-v1-<digest32>).
  3. Full source compilation (only on verified miss/incompatibility, after smoke preflight).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

_PACKAGING_DIR = str(Path(__file__).resolve().parents[1] / "packaging")
if _PACKAGING_DIR not in sys.path:
    sys.path.insert(0, _PACKAGING_DIR)

import cuda_substrate_cache as csc  # noqa: E402

FORBIDDEN_ENGINE_PREFIXES = ("libzwaan_", "libargus_", "libllama")


@dataclass
class SubstrateTelemetry:
    source: str = "unknown"  # "release_wheel" | "persistent_cache" | "source_build"
    cache_hit: bool = False
    cache_key: str = ""
    fallback_reasons: list[str] = field(default_factory=list)
    substrate_resolve_s: float = 0.0
    engine_build_s: float = 0.0
    validation_s: float = 0.0
    total_s: float = 0.0
    compute_units_before: float | None = None
    compute_units_after: float | None = None
    compute_units_delta: float | None = None
    session_terminated: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_substrate_only_from_wheel(cuda_wheel: Path, out_dir: Path) -> Path:
    """Extract ONLY libggml-cuda.so from a release CUDA wheel (never libzwaan_* engine libs)."""
    if cuda_wheel.is_symlink() or not cuda_wheel.is_file():
        raise FileNotFoundError(f"release CUDA wheel must be a regular file: {cuda_wheel}")
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: Path | None = None
    with zipfile.ZipFile(cuda_wheel, "r") as zf:
        for name in zf.namelist():
            base = Path(name).name
            if any(base.startswith(pfx) for pfx in FORBIDDEN_ENGINE_PREFIXES):
                # Enforce rule: candidate validation must never pull released engine binaries.
                continue
            if base == csc.ARTIFACT_NAME and name.endswith(f"_lib/{csc.ARTIFACT_NAME}"):
                if extracted is not None:
                    raise ValueError(f"multiple {csc.ARTIFACT_NAME} entries found in {cuda_wheel}")
                dst = out_dir / csc.ARTIFACT_NAME
                with zf.open(name, "r") as src, dst.open("wb") as out:
                    shutil.copyfileobj(src, out)
                extracted = dst
    if extracted is None:
        raise ValueError(f"no {csc.ARTIFACT_NAME} found in release wheel {cuda_wheel}")
    return extracted


def verify_gpu_arch_compat(compute_cap: str, cuda_architectures: str) -> list[str]:
    """Fail-fast check that runtime GPU compute capability (e.g. '7.5') is covered by target archs."""
    m = re.fullmatch(r"(\d+)\.(\d+)", compute_cap.strip())
    if not m:
        return [f"invalid GPU compute capability string: {compute_cap!r}"]
    sm_num = f"{m.group(1)}{m.group(2)}"
    target_tag = f"sm_{sm_num}"
    exp_elf, exp_ptx = csc.parse_expected_archs(cuda_architectures)
    if target_tag in exp_elf:
        return []
    # PTX with compute_XX <= runtime sm_YY is forward-compatible via JIT.
    sm_int = int(sm_num)
    for tag in exp_ptx:
        pm = re.fullmatch(r"sm_(\d+)", tag)
        if pm and int(pm.group(1)) <= sm_int:
            return []
    return [
        f"runtime GPU {target_tag} is not covered by CMAKE_CUDA_ARCHITECTURES={cuda_architectures!r} "
        f"(elf={sorted(exp_elf)}, ptx={sorted(exp_ptx)})"
    ]


def run_compat_smoke(
    *,
    cuda_architectures: str,
    runtime_compute_cap: str | None = None,
    required_bins: tuple[str, ...] = ("nvcc", "g++", "cmake", "readelf", "nm", "cuobjdump", "python3"),
    smoke_so: Path | None = None,
) -> list[str]:
    """Run fail-fast compatibility & toolchain smoke checks before expensive compilation."""
    errs: list[str] = []
    if runtime_compute_cap is not None:
        errs.extend(verify_gpu_arch_compat(runtime_compute_cap, cuda_architectures))
    errs.extend(csc.run_preflight(required_bins=required_bins, smoke_so=smoke_so))
    return errs


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def resolve_substrate(
    *,
    identity: dict[str, Any],
    dest_dir: Path,
    release_cuda_wheel: Path | None = None,
    release_manifest_path: Path | None = None,
    persistent_cache_dir: Path | None = None,
    compile_fn: Callable[[Path], Path] | None = None,
    source_ref: str = "colab-validation",
    live_inspect: bool = True,
    runtime_compute_cap: str | None = None,
) -> tuple[Path, SubstrateTelemetry]:
    """Resolve verified libggml-cuda.so via release wheel -> persistent cache -> source compile.

    Returns (path_to_libggml_cuda_so, telemetry).
    Never silently reuses incompatible, corrupt, symlinked, or wrong-architecture binaries.
    """
    t0 = time.monotonic()
    key = csc.compute_cache_key(identity)
    tel = SubstrateTelemetry(cache_key=key)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_so = dest_dir / csc.ARTIFACT_NAME
    dest_man = dest_dir / "manifest.json"

    # Tier 1: Compatible official release CUDA wheel (substrate only — never engine libs).
    if release_cuda_wheel is not None:
        try:
            if release_manifest_path is None:
                raise FileNotFoundError("release wheel reuse requires a matching manifest.json")
            staged_dir = dest_dir / "_release_stage"
            shutil.rmtree(staged_dir, ignore_errors=True)
            staged_so = extract_substrate_only_from_wheel(release_cuda_wheel, staged_dir)
            errs = csc.verify_cached_artifact(
                identity=identity,
                so_path=staged_so,
                manifest_path=release_manifest_path,
                live_inspect=live_inspect,
            )
            if errs:
                tel.fallback_reasons.append("release_wheel: " + "; ".join(errs))
                shutil.rmtree(staged_dir, ignore_errors=True)
            else:
                _atomic_copy(staged_so, dest_so)
                _atomic_copy(release_manifest_path, dest_man)
                shutil.rmtree(staged_dir, ignore_errors=True)
                tel.source = "release_wheel"
                tel.cache_hit = True
                tel.substrate_resolve_s = round(time.monotonic() - t0, 3)
                return dest_so, tel
        except Exception as exc:
            tel.fallback_reasons.append(f"release_wheel: {exc}")

    # Tier 2: Content-addressed persistent storage cache.
    if persistent_cache_dir is not None:
        entry = persistent_cache_dir / key
        cached_so = entry / csc.ARTIFACT_NAME
        cached_man = entry / "manifest.json"
        errs = csc.verify_cached_artifact(
            identity=identity,
            so_path=cached_so,
            manifest_path=cached_man,
            live_inspect=live_inspect,
        )
        if not errs:
            _atomic_copy(cached_so, dest_so)
            _atomic_copy(cached_man, dest_man)
            tel.source = "persistent_cache"
            tel.cache_hit = True
            tel.substrate_resolve_s = round(time.monotonic() - t0, 3)
            return dest_so, tel
        tel.fallback_reasons.append("persistent_cache: " + "; ".join(errs))

    # Tier 3: Source compilation (only on verified miss/incompatibility).
    if compile_fn is None:
        raise RuntimeError(
            "no verified CUDA substrate found and no compile_fn supplied: " + " | ".join(tel.fallback_reasons)
        )
    if runtime_compute_cap is not None:
        arch_errs = verify_gpu_arch_compat(runtime_compute_cap, identity["cuda_architectures"])
        if arch_errs:
            raise RuntimeError("pre-compile compatibility smoke failed: " + "; ".join(arch_errs))

    built_so = compile_fn(dest_dir)
    if live_inspect:
        needed, runpaths, exported = csc.inspect_elf(built_so)
        arch_elf, arch_ptx = csc.inspect_cuda_archs(built_so)
    else:
        needed = [csc.REQUIRED_NEEDED_SONAME]
        runpaths = list(csc.REQUIRED_RUNPATH_TOKENS)
        exported = list(csc.REQUIRED_EXPORTED_SYMBOLS)
        exp_elf, exp_ptx = csc.parse_expected_archs(identity["cuda_architectures"])
        arch_elf, arch_ptx = sorted(exp_elf), sorted(exp_ptx)

    manifest = csc.create_manifest(
        identity=identity,
        so_path=built_so,
        source_ref=source_ref,
        elf_needed=needed,
        elf_runpath=runpaths,
        exported_symbols=exported,
        arch_elf=arch_elf,
        arch_ptx=arch_ptx,
    )
    if built_so.resolve() != dest_so.resolve():
        _atomic_copy(built_so, dest_so)
    tmp_man = dest_man.with_name(f".{dest_man.name}.{os.getpid()}.tmp")
    tmp_man.write_text(json_dumps(manifest), encoding="utf-8")
    os.replace(tmp_man, dest_man)

    # Persist atomically only after fail-closed verification of the built artifact + manifest.
    if persistent_cache_dir is not None:
        v_errs = csc.verify_cached_artifact(
            identity=identity,
            so_path=dest_so,
            manifest_path=dest_man,
            live_inspect=live_inspect,
        )
        if v_errs:
            raise RuntimeError("newly compiled CUDA substrate failed verification: " + "; ".join(v_errs))
        entry = persistent_cache_dir / key
        _atomic_copy(dest_so, entry / csc.ARTIFACT_NAME)
        _atomic_copy(dest_man, entry / "manifest.json")

    tel.source = "source_build"
    tel.cache_hit = False
    tel.substrate_resolve_s = round(time.monotonic() - t0, 3)
    return dest_so, tel


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def discover_cuda_runtime_env(
    backend_dir: Path,
    base_env: dict[str, str] | None = None,
    *,
    extra_search_roots: tuple[Path, ...] = (),
) -> dict[str, str]:
    """Centralized CUDA runtime & GGML backend discovery for Colab/Linux runners.

    Returns a copy of `base_env` with `ZWAAN_BACKEND_DIR` and `LD_LIBRARY_PATH`
    augmented so split `cu12`/`cu13` wheels and `libggml-cuda.so` resolve cleanly
    without manual per-script env hacks.
    """
    env = dict(os.environ if base_env is None else base_env)
    bdir = str(backend_dir)
    cur_bdir = env.get("ZWAAN_BACKEND_DIR", "")
    bdirs = [p for p in cur_bdir.split(":") if p]
    if bdir not in bdirs:
        bdirs.insert(0, bdir)
    env["ZWAAN_BACKEND_DIR"] = ":".join(bdirs)

    lib_dirs: list[str] = []
    # Check ldd for missing CUDA runtime shared objects (e.g. cu12 PyPI wheel on CUDA 13 Colab).
    so_path = backend_dir / csc.ARTIFACT_NAME
    missing_cuda = False
    if so_path.is_file() and shutil.which("ldd"):
        try:
            out = subprocess.check_output(["ldd", str(so_path)], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                if "not found" in line and any(k in line for k in ("libcudart", "libcublas", "libcuda")):
                    missing_cuda = True
                    break
        except Exception:
            pass

    if missing_cuda or extra_search_roots:
        roots: list[Path] = list(extra_search_roots)
        for sp in sys.path:
            if not sp:
                continue
            sp_p = Path(sp)
            for sub in ("nvidia/cuda_runtime/lib", "nvidia/cublas/lib", "nvidia/cuda_nvrtc/lib"):
                cand = sp_p / sub
                if cand.is_dir():
                    roots.append(cand)
        for r in roots:
            rs = str(r)
            if r.is_dir() and rs not in lib_dirs:
                lib_dirs.append(rs)

    if lib_dirs:
        cur_ld = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
        for d in reversed(lib_dirs):
            if d not in cur_ld:
                cur_ld.insert(0, d)
        env["LD_LIBRARY_PATH"] = ":".join(cur_ld)
    return env


def parse_compute_units(usage_stdout: str) -> float | None:
    """Parse 'Current balance: 3825.30 compute units' from `colab usage` output."""
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", usage_stdout, re.IGNORECASE)
    return float(m.group(1)) if m else None


def stop_and_verify_session(
    session: str,
    invoke_fn: Callable[..., str],
    *,
    timeout: int = 30,
) -> bool:
    """Terminate a Colab session and verify it is no longer active."""
    try:
        invoke_fn(timeout, "stop", "-s", session)
    except Exception:
        return False
    try:
        out = invoke_fn(timeout, "sessions")
        return session not in out or "No active sessions found" in out
    except Exception:
        return False
