#!/usr/bin/env python3
"""Package portable Windows x86_64 release ZIP archives for Zwaan Inference (Z4.4).

Produces separate CPU and CUDA archives:
  - zwaan-inference-{version}-windows-x86_64-cpu.zip
  - zwaan-inference-{version}-windows-x86_64-cuda.zip

Enforces:
  - Zero `llama.dll` / `libllama` bundling.
  - Zero proprietary NVIDIA runtime DLL redistribution (`cudart*`, `cublas*`, `nvrtc*`).
  - SHA256SUMS + provenance manifest (`BUILD_PROVENANCE.json`).
  - Stdlib-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

FORBIDDEN_SUBSTRINGS = ("libllama", "llama.dll", "cudart", "cublas", "cublaslt", "nvrtc", "cudnn", "libargus")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_allowed(name: str) -> None:
    low = name.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"refusing to bundle forbidden binary in Windows ZIP: {name!r} (matched {bad!r})")


def _quick_start_text(version: str, variant: str) -> str:
    cuda_note = (
        "\nCUDA Runtime Requirement:\n"
        "  This archive does NOT redistribute proprietary NVIDIA DLLs.\n"
        "  Install NVIDIA CUDA Toolkit 12.8 runtime (cudart64_12.dll, cublas64_12.dll,\n"
        "  cublasLt64_12.dll) and ensure its bin\\ directory is on PATH.\n"
        if variant == "cuda"
        else ""
    )
    return (
        f"Zwaan Inference {version} (windows-x86_64-{variant})\n"
        "=================================================\n\n"
        "Contents:\n"
        "  - zwaan.exe, zwaand.exe (Rust CLI & OpenAI-compatible HTTP/SSE daemon)\n"
        "  - zwaan_native_*.dll (zero-libllama native inference engine)\n"
        "  - ggml*.dll (isolated GGML compute backend)\n"
        "  - start-zwaan.ps1, start-zwaan.cmd (CLI launcher helpers)\n"
        "  - LICENSE, THIRD_PARTY_LICENSES.txt, BUILD_PROVENANCE.json\n"
        f"{cuda_note}\n"
        "Quick Start (PowerShell):\n"
        "  .\\start-zwaan.ps1 --version\n"
        "  .\\start-zwaan.ps1 doctor --json\n"
        "  .\\zwaand.exe --host 127.0.0.1 --port 18080\n"
    )


def _launcher_ps1(variant: str) -> str:
    cuda_probe = ""
    if variant == "cuda":
        cuda_probe = (
            "$cudaBin = $null\n"
            "if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH 'bin'))) {\n"
            "    $cudaBin = Join-Path $env:CUDA_PATH 'bin'\n"
            "} else {\n"
            "    $cudaRoot = 'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA'\n"
            "    if (Test-Path $cudaRoot) {\n"
            "        $latest = Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1\n"
            "        if ($latest -and (Test-Path (Join-Path $latest.FullName 'bin'))) {\n"
            "            $cudaBin = Join-Path $latest.FullName 'bin'\n"
            "        }\n"
            "    }\n"
            "}\n"
            "if ($cudaBin) {\n"
            "    $env:PATH = \"$cudaBin;$env:PATH\"\n"
            "} else {\n"
            "    Write-Warning 'CUDA runtime bin directory not found. Install CUDA Toolkit 12.8 runtime or set CUDA_PATH.'\n"
            "}\n"
        )
    return (
        "# Portable CLI launcher for Zwaan Inference (no GUI).\n"
        "$here = Split-Path -Parent $MyInvocation.MyCommand.Path\n"
        "$env:PATH = \"$here;$env:PATH\"\n"
        "$env:ZWAAN_BACKEND_DIR = $here\n"
        "$env:ZWAAN_NATIVE_ENGINE_LIB = Join-Path $here 'zwaan_native_engine.dll'\n"
        f"{cuda_probe}"
        "$exe = Join-Path $here 'zwaan.exe'\n"
        "if ($args.Count -eq 0) {\n"
        "    Write-Host 'Zwaan Inference portable CLI'\n"
        "    & $exe --help\n"
        "} else {\n"
        "    & $exe @args\n"
        "}\n"
        "exit $LASTEXITCODE\n"
    )


def _launcher_cmd() -> str:
    return (
        "@echo off\r\n"
        "setlocal\r\n"
        "set \"HERE=%~dp0\"\r\n"
        "set \"PATH=%HERE%;%PATH%\"\r\n"
        "set \"ZWAAN_BACKEND_DIR=%HERE%\"\r\n"
        "set \"ZWAAN_NATIVE_ENGINE_LIB=%HERE%zwaan_native_engine.dll\"\r\n"
        "if \"%~1\"==\"\" (\r\n"
        "  \"%HERE%zwaan.exe\" --help\r\n"
        ") else (\r\n"
        "  \"%HERE%zwaan.exe\" %*\r\n"
        ")\r\n"
    )


def build_zip(
    *,
    repo_root: Path,
    version: str,
    variant: str,
    rust_bin_dir: Path,
    engine_lib_dir: Path,
    ggml_lib_dir: Path,
    out_dir: Path,
    git_sha: str | None = None,
    cuda_toolkit: str | None = None,
    cuda_archs: str | None = None,
    msvc_toolset: str | None = None,
) -> Path:
    if variant not in ("cpu", "cuda"):
        raise ValueError(f"variant must be 'cpu' or 'cuda', got {variant!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"zwaan-inference-{version}-windows-x86_64-{variant}.zip"
    root_folder = archive_name[:-4]
    archive_path = out_dir / archive_name

    files: list[tuple[Path, str]] = []
    for exe in ("zwaan.exe", "zwaand.exe"):
        p = rust_bin_dir / exe
        if not p.is_file():
            raise FileNotFoundError(f"missing required executable: {p}")
        files.append((p, exe))

    for scan_dir in (engine_lib_dir, ggml_lib_dir):
        for p in sorted(scan_dir.glob("*.dll")):
            _check_allowed(p.name)

    engine_dlls = sorted(engine_lib_dir.glob("zwaan_native_*.dll"))
    if not engine_dlls:
        raise FileNotFoundError(f"no zwaan_native_*.dll found in {engine_lib_dir}")
    for p in engine_dlls:
        _check_allowed(p.name)
        files.append((p, p.name))

    ggml_dlls = sorted(ggml_lib_dir.glob("ggml*.dll"))
    if not ggml_dlls:
        raise FileNotFoundError(f"no ggml*.dll found in {ggml_lib_dir}")
    for p in ggml_dlls:
        if variant == "cpu" and "cuda" in p.name.lower():
            continue
        _check_allowed(p.name)
        files.append((p, p.name))

    if variant == "cuda" and not any("ggml-cuda" in name.lower() for _, name in files):
        raise FileNotFoundError(f"variant='cuda' requires ggml-cuda.dll in {ggml_lib_dir}")

    for doc in ("LICENSE", "THIRD_PARTY_LICENSES.txt"):
        p = repo_root / doc
        if p.is_file():
            files.append((p, doc))

    provenance = {
        "product": "zwaan-inference",
        "version": version,
        "platform": "windows-x86_64",
        "variant": variant,
        "git_sha": git_sha or "unknown",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_toolkit": cuda_toolkit if variant == "cuda" else None,
        "cuda_architectures": cuda_archs if variant == "cuda" else None,
        "msvc_toolset": msvc_toolset,
        "files": [
            {"name": arc, "size_bytes": src.stat().st_size, "sha256": sha256_file(src)}
            for src, arc in files
        ],
    }

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in files:
            zf.write(src, f"{root_folder}/{arc}")
        zf.writestr(f"{root_folder}/start-zwaan.ps1", _launcher_ps1(variant))
        zf.writestr(f"{root_folder}/start-zwaan.cmd", _launcher_cmd())
        zf.writestr(f"{root_folder}/QUICKSTART.txt", _quick_start_text(version, variant))
        zf.writestr(f"{root_folder}/BUILD_PROVENANCE.json", json.dumps(provenance, indent=2) + "\n")

    checksum_path = out_dir / f"{archive_name}.sha256"
    digest = sha256_file(archive_path)
    checksum_path.write_text(f"{digest}  {archive_name}\n", encoding="utf-8")
    return archive_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--version", required=True)
    ap.add_argument("--variant", choices=("cpu", "cuda"), required=True)
    ap.add_argument("--rust-bin-dir", type=Path, required=True)
    ap.add_argument("--engine-lib-dir", type=Path, required=True)
    ap.add_argument("--ggml-lib-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--git-sha", default=None)
    ap.add_argument("--cuda-toolkit", default=None)
    ap.add_argument("--cuda-archs", default=None)
    ap.add_argument("--msvc-toolset", default=None)
    args = ap.parse_args(argv)

    path = build_zip(
        repo_root=args.repo_root,
        version=args.version,
        variant=args.variant,
        rust_bin_dir=args.rust_bin_dir,
        engine_lib_dir=args.engine_lib_dir,
        ggml_lib_dir=args.ggml_lib_dir,
        out_dir=args.out_dir,
        git_sha=args.git_sha,
        cuda_toolkit=args.cuda_toolkit,
        cuda_archs=args.cuda_archs,
        msvc_toolset=args.msvc_toolset,
    )
    print(f"WROTE {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
