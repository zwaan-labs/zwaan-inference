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

FORBIDDEN_SUBSTRINGS = ("libllama", "llama.dll", "libmtmd", "mtmd.dll", "cudart", "cublas", "cublaslt", "nvrtc", "cudnn", "libargus")
EXT_HEADERS = ("zwaan_encode.h", "zwaan_encdec.h", "zwaan_mm.h", "zwaan_spec.h", "zwaan_diffusion.h")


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
        "\nExternal Runtime Requirements (NOT bundled in this Apache-2.0 archive):\n"
        "  This CUDA ZIP is NOT fully standalone. You need:\n"
        "    1. NVIDIA display driver compatible with CUDA 12.8.\n"
        "    2. Microsoft Visual C++ Redistributable (x64) -- vcruntime140.dll / msvcp140.dll.\n"
        "    3. CUDA 12.8 runtime DLLs (cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll)\n"
        "       on PATH or under CUDA_PATH\\bin (full developer Toolkit/nvcc is NOT required).\n"
        "       NOTE: CUDA 13.x (*_13.dll, e.g. under bin\\x64) is NOT binary-compatible with\n"
        "       CUDA 12.8 builds; install CUDA 12.8 side-by-side and point CUDA_PATH to v12.8.\n"
        if variant == "cuda"
        else "\nExternal Runtime Requirement:\n"
        "  Requires Microsoft Visual C++ Redistributable (x64) -- vcruntime140.dll / msvcp140.dll.\n"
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
            "function Test-Cuda12Bin([string]$dir) {\n"
            "    if (-not $dir -or -not (Test-Path $dir)) { return $false }\n"
            "    return (Test-Path (Join-Path $dir 'cudart64_12.dll')) -and\n"
            "           (Test-Path (Join-Path $dir 'cublas64_12.dll')) -and\n"
            "           (Test-Path (Join-Path $dir 'cublasLt64_12.dll'))\n"
            "}\n"
            "$cudaBin = $null\n"
            "if ($env:CUDA_PATH) {\n"
            "    $cand = Join-Path $env:CUDA_PATH 'bin'\n"
            "    if (Test-Cuda12Bin $cand) { $cudaBin = $cand }\n"
            "}\n"
            "if (-not $cudaBin -and $env:PATH) {\n"
            "    foreach ($seg in ($env:PATH -split ';')) {\n"
            "        if (Test-Cuda12Bin $seg.Trim()) { $cudaBin = $seg.Trim(); break }\n"
            "    }\n"
            "}\n"
            "if (-not $cudaBin) {\n"
            "    $cudaRoot = 'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA'\n"
            "    if (Test-Path $cudaRoot) {\n"
            "        $dirs = Get-ChildItem $cudaRoot -Directory -Filter 'v12.*' |\n"
            "            ForEach-Object {\n"
            "                $raw = $_.Name.TrimStart('v','V')\n"
            "                if ($raw -match '^(\\d+)\\.(\\d+)(?:\\.(\\d+))?$') {\n"
            "                    [pscustomobject]@{ Major=[int]$Matches[1]; Minor=[int]$Matches[2]; Patch=$(if ($Matches[3]) { [int]$Matches[3] } else { 0 }); Dir=$_ }\n"
            "                }\n"
            "            } | Sort-Object Major,Minor,Patch -Descending\n"
            "        foreach ($item in $dirs) {\n"
            "            $cand = Join-Path $item.Dir.FullName 'bin'\n"
            "            if (Test-Cuda12Bin $cand) { $cudaBin = $cand; break }\n"
            "        }\n"
            "    }\n"
            "}\n"
            "if ($cudaBin) {\n"
            "    $env:PATH = \"$cudaBin;$env:PATH\"\n"
            "} else {\n"
            "    $cuda13Hits = @()\n"
            "    $cudaRoot = 'C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA'\n"
            "    if (Test-Path $cudaRoot) {\n"
            "        Get-ChildItem $cudaRoot -Directory -Filter 'v13.*' | ForEach-Object {\n"
            "            foreach ($rel in @('bin\\x64', 'bin')) {\n"
            "                $cand = Join-Path $_.FullName $rel\n"
            "                if ((Test-Path (Join-Path $cand 'cudart64_13.dll')) -and (Test-Path (Join-Path $cand 'cublas64_13.dll'))) { $cuda13Hits += $cand; break }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    if ($cuda13Hits.Count -gt 0) {\n"
            "        Write-Warning \"CUDA 12.x DLLs not found, but CUDA 13.x (*_13.dll) was detected at: $($cuda13Hits -join ', '). CUDA 12.8 builds are NOT binary-compatible with CUDA 13.x; install CUDA 12.8 side-by-side and set CUDA_PATH to v12.8.\"\n"
            "    } else {\n"
            "        Write-Warning 'CUDA 12.x runtime bin containing cudart64_12.dll, cublas64_12.dll, and cublasLt64_12.dll not found. Install CUDA 12.8 runtime or set CUDA_PATH.'\n"
            "    }\n"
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


def _launcher_cmd(variant: str) -> str:
    cuda_probe = ""
    if variant == "cuda":
        cuda_probe = (
            "set \"CUDA_BIN=\"\r\n"
            "if defined CUDA_PATH (\r\n"
            "  if exist \"%CUDA_PATH%\\bin\\cudart64_12.dll\" if exist \"%CUDA_PATH%\\bin\\cublas64_12.dll\" if exist \"%CUDA_PATH%\\bin\\cublasLt64_12.dll\" set \"CUDA_BIN=%CUDA_PATH%\\bin\"\r\n"
            ")\r\n"
            "if not defined CUDA_BIN (\r\n"
            "  set \"BEST_KEY=000000000\"\r\n"
            "  for /f \"delims=\" %%D in ('dir /b /ad \"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.*\" 2^>nul') do (\r\n"
            "    if exist \"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%D\\bin\\cudart64_12.dll\" if exist \"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%D\\bin\\cublas64_12.dll\" if exist \"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%D\\bin\\cublasLt64_12.dll\" (\r\n"
            "      for /f \"tokens=1-3 delims=.vV\" %%A in (\"%%D\") do (\r\n"
            "        set \"MAJ=000%%A\"\r\n"
            "        set \"MIN=000%%B\"\r\n"
            "        set \"PAT=000%%C\"\r\n"
            "        call set \"VERKEY=%%MAJ:~-3%%%%MIN:~-3%%%%PAT:~-3%%\"\r\n"
            "        call if \"%%VERKEY%%\" gtr \"%%BEST_KEY%%\" (set \"BEST_KEY=%%VERKEY%%\" & set \"CUDA_BIN=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%D\\bin\")\r\n"
            "      )\r\n"
            "    )\r\n"
            "  )\r\n"
            ")\r\n"
            "if defined CUDA_BIN (\r\n"
            "  set \"PATH=%CUDA_BIN%;%PATH%\"\r\n"
            ") else (\r\n"
            "  set \"CUDA13_FOUND=\"\r\n"
            "  for /f \"delims=\" %%D in ('dir /b /ad \"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.*\" 2^>nul') do (\r\n"
            "    if exist \"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%D\\bin\\x64\\cudart64_13.dll\" set \"CUDA13_FOUND=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%D\\bin\\x64\"\r\n"
            "    if not defined CUDA13_FOUND if exist \"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%D\\bin\\cudart64_13.dll\" set \"CUDA13_FOUND=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%D\\bin\"\r\n"
            "  )\r\n"
            "  if defined CUDA13_FOUND (\r\n"
            "    echo WARNING: CUDA 12.x DLLs not found, but CUDA 13.x ^(*_13.dll^) was detected at %CUDA13_FOUND%. Install CUDA 12.8 side-by-side and point CUDA_PATH to v12.8. 1>&2\r\n"
            "  ) else (\r\n"
            "    echo WARNING: CUDA 12.x runtime bin containing cudart64_12.dll, cublas64_12.dll, and cublasLt64_12.dll not found. Install CUDA 12.8 runtime or set CUDA_PATH. 1>&2\r\n"
            "  )\r\n"
            ")\r\n"
        )
    return (
        "@echo off\r\n"
        "setlocal\r\n"
        "set \"HERE=%~dp0\"\r\n"
        "set \"PATH=%HERE%;%PATH%\"\r\n"
        "set \"ZWAAN_BACKEND_DIR=%HERE%\"\r\n"
        "set \"ZWAAN_NATIVE_ENGINE_LIB=%HERE%zwaan_native_engine.dll\"\r\n"
        f"{cuda_probe}"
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
    if not any(p.name.lower() == "zwaan_native_ext.dll" for p in engine_dlls):
        raise FileNotFoundError(f"required extension library missing: zwaan_native_ext.dll in {engine_lib_dir}")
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
    for hdr in EXT_HEADERS:
        p = repo_root / "include" / hdr
        if p.is_file():
            files.append((p, f"include/{hdr}"))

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
        zf.writestr(f"{root_folder}/start-zwaan.cmd", _launcher_cmd(variant))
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
    ap.add_argument("--require-provenance", action="store_true", help="Fail if git-sha or msvc-toolset is missing")
    args = ap.parse_args(argv)

    if args.require_provenance:
        if not args.git_sha or args.git_sha == "unknown":
            ap.error("--require-provenance requires a valid --git-sha")
        if not args.msvc_toolset or args.msvc_toolset == "unknown":
            ap.error("--require-provenance requires the activated --msvc-toolset")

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
