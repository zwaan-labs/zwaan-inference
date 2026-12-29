#!/usr/bin/env python3
"""Package portable macOS (arm64 / x86_64) release tar.gz archives for Zwaan Inference (Z4.5).

Produces separate CPU and experimental Metal archives:
  - zwaan-inference-{version}-macos-{arch}-cpu.tar.gz   (+ .sha256)
  - zwaan-inference-{version}-macos-{arch}-metal.tar.gz (+ .sha256)

Design choice:
  Unlike NVIDIA CUDA (external proprietary runtime DLLs, 80+ MiB kernels), Apple's
  Metal/Foundation/MetalKit frameworks ship with macOS and GGML_METAL_EMBED_LIBRARY=ON
  embeds shaders directly inside libggml-metal.dylib. Separate CPU and Metal archives
  guarantee CPU-only users never ship or touch Metal while keeping Metal packaging simple
  and transparent (no separate plugin wheel required).

Enforces:
  - Zero `libllama` / `libargus` bundling or Mach-O dependency.
  - Zero personal/build absolute paths in LC_RPATH or install names (enforces @rpath / @loader_path).
  - Exact Mach-O architecture verification when `lipo` / `otool` are available on macOS.
  - SHA256SUMS + BUILD_PROVENANCE.json (never claims Apple Developer signing or notarization).
  - Stdlib-only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

FORBIDDEN_SUBSTRINGS = ("libllama", "libargus", "libmtmd", "libcudart", "libcublas", "libnvidia")
EXT_HEADERS = ("zwaan_encode.h", "zwaan_encdec.h", "zwaan_mm.h", "zwaan_spec.h", "zwaan_diffusion.h")
ALLOWED_SYSTEM_PREFIXES = ("/usr/lib/", "/System/Library/Frameworks/", "@rpath/", "@loader_path/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_allowed_name(name: str, variant: str) -> None:
    low = name.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"refusing to bundle forbidden binary in macOS archive: {name!r} (matched {bad!r})")
    if variant == "cpu" and "metal" in low:
        raise ValueError(f"refusing to bundle Metal binary in CPU-only archive: {name!r}")


def _parse_ver_tuple(ver: str) -> tuple[int, ...]:
    parts = [int(p) for p in ver.strip().split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def parse_macho_minos(otool_l_output: str) -> str | None:
    """Extract minimum macOS version from `otool -l` (`LC_BUILD_VERSION` or `LC_VERSION_MIN_MACOSX`)."""
    m = re.search(r"cmd LC_BUILD_VERSION\b.*?^\s*minos\s+(\d+(?:\.\d+)*)\s*$", otool_l_output, flags=re.S | re.M)
    if m:
        return m.group(1)
    m = re.search(r"cmd LC_VERSION_MIN_MACOSX\b.*?^\s*version\s+(\d+(?:\.\d+)*)\s*$", otool_l_output, flags=re.S | re.M)
    if m:
        return m.group(1)
    return None


def audit_macho(
    path: Path,
    expected_arch: str,
    variant: str,
    *,
    is_dylib: bool,
    expected_deployment_target: str | None = None,
) -> dict[str, object]:
    """Audit Mach-O architecture, install name, and dependencies using otool/lipo when present."""
    info: dict[str, object] = {"file": path.name, "audited": False}
    lipo = shutil.which("lipo")
    otool = shutil.which("otool")
    if not lipo or not otool:
        return info

    arch_res = subprocess.run([lipo, "-archs", str(path)], capture_output=True, text=True, check=True)
    archs = arch_res.stdout.strip().split()
    if expected_arch not in archs:
        raise RuntimeError(f"Mach-O arch mismatch for {path.name}: expected {expected_arch!r}, got {archs!r}")

    deps_res = subprocess.run([otool, "-L", str(path)], capture_output=True, text=True, check=True)
    dep_lines = [ln.strip().split(" (", 1)[0] for ln in deps_res.stdout.splitlines()[1:] if ln.strip()]
    bad_deps = []
    for dep in dep_lines:
        low = dep.lower()
        if any(bad in low for bad in FORBIDDEN_SUBSTRINGS):
            bad_deps.append(f"forbidden:{dep}")
            continue
        if variant == "cpu" and ("metal.framework" in low or "libggml-metal" in low):
            bad_deps.append(f"metal_in_cpu:{dep}")
            continue
        if not dep.startswith(ALLOWED_SYSTEM_PREFIXES):
            bad_deps.append(f"non_relocatable:{dep}")
    if bad_deps:
        raise RuntimeError(f"Mach-O dependency audit failed for {path.name}: {bad_deps}")

    if is_dylib:
        id_res = subprocess.run([otool, "-D", str(path)], capture_output=True, text=True, check=True)
        id_lines = [ln.strip() for ln in id_res.stdout.splitlines()[1:] if ln.strip()]
        install_id = id_lines[0] if id_lines else ""
        if install_id and ("/Users/" in install_id or "/home/" in install_id):
            raise RuntimeError(f"Dirty install_name in {path.name}: {install_id!r}")
        info["install_name"] = install_id

    rpath_res = subprocess.run([otool, "-l", str(path)], capture_output=True, text=True, check=True)
    rpaths = re.findall(r"cmd LC_RPATH.*?path\s+(.+?)\s+\(offset", rpath_res.stdout, flags=re.S)
    for rp in rpaths:
        if "/Users/" in rp or "/home/" in rp or "/tmp/" in rp:
            raise RuntimeError(f"Dirty LC_RPATH in {path.name}: {rp!r}")

    minos = parse_macho_minos(rpath_res.stdout)
    if expected_deployment_target:
        if not minos:
            raise RuntimeError(
                f"Mach-O missing minimum macOS version metadata (LC_BUILD_VERSION/LC_VERSION_MIN_MACOSX) in {path.name}"
            )
        if _parse_ver_tuple(minos) > _parse_ver_tuple(expected_deployment_target):
            raise RuntimeError(
                f"Mach-O minos mismatch for {path.name}: built for macOS {minos}, "
                f"exceeds deployment target {expected_deployment_target}"
            )

    info.update({"audited": True, "archs": archs, "deps": dep_lines, "rpaths": rpaths, "minos": minos})
    return info


def _quick_start_text(version: str, arch: str, variant: str) -> str:
    metal_note = (
        "\nMetal Backend Status: EXPERIMENTAL\n"
        "  libggml-metal.dylib is bundled with embedded Metal shaders (no separate .metallib needed).\n"
        "  Run CPU-only mode at any time with ZWAAN_DISABLE_METAL=1.\n"
        "  Physical Mac Metal runtime validation is community-assisted.\n"
        if variant == "metal"
        else "\nBackend: CPU-only (zero Metal dependency or initialization).\n"
    )
    return (
        f"Zwaan Inference {version} (macos-{arch}-{variant})\n"
        "===================================================\n\n"
        "Unsigned / un-notarized GitHub Actions build.\n"
        "On macOS Gatekeeper quarantine, inspect SHA256SUMS first, then optionally run:\n"
        "  xattr -dr com.apple.quarantine <extracted-dir>\n\n"
        "Contents:\n"
        "  - zwaan, zwaand (Rust CLI & OpenAI-compatible HTTP/SSE daemon)\n"
        "  - libzwaan_native_*.dylib (zero-libllama native inference engine)\n"
        "  - libggml*.dylib (isolated GGML compute backend)\n"
        "  - start-zwaan.sh (portable CLI launcher)\n"
        "  - LICENSE, THIRD_PARTY_LICENSES.txt, BUILD_PROVENANCE.json\n"
        f"{metal_note}\n"
        "Quick Start:\n"
        "  ./start-zwaan.sh --version\n"
        "  ./start-zwaan.sh doctor --json\n"
        "  ./zwaand --host 127.0.0.1 --port 18080\n"
    )


def _launcher_sh(variant: str) -> str:
    disable_line = 'export ZWAAN_DISABLE_METAL="${ZWAAN_DISABLE_METAL:-1}"\n' if variant == "cpu" else ""
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'export DYLD_LIBRARY_PATH="${HERE}${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"\n'
        'export ZWAAN_BACKEND_DIR="${HERE}"\n'
        'export ZWAAN_NATIVE_ENGINE_LIB="${HERE}/libzwaan_native_engine.dylib"\n'
        f"{disable_line}"
        'if [ "$#" -eq 0 ]; then\n'
        '  exec "${HERE}/zwaan" --help\n'
        "fi\n"
        'exec "${HERE}/zwaan" "$@"\n'
    )


def _collect_real_dylibs(directory: Path, pattern: str, variant: str) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    seen_names: set[str] = set()
    for p in sorted(directory.glob(pattern)):
        if not p.is_file():
            continue
        _check_allowed_name(p.name, variant)
        if p.name in seen_names:
            continue
        # Follow symlinks into the archive as regular files so extraction is always portable.
        out.append((p.resolve(), p.name))
        seen_names.add(p.name)
    return out


def build_tarball(
    *,
    repo_root: Path,
    version: str,
    arch: str,
    variant: str,
    rust_bin_dir: Path,
    engine_lib_dir: Path,
    ggml_lib_dir: Path,
    out_dir: Path,
    git_sha: str | None = None,
    compiler_version: str | None = None,
    sdk_version: str | None = None,
    deployment_target: str | None = None,
    validation_status: str = "ci_build_only",
    skip_macho_audit: bool = False,
) -> Path:
    if arch not in ("arm64", "x86_64"):
        raise ValueError(f"arch must be 'arm64' or 'x86_64', got {arch!r}")
    if variant not in ("cpu", "metal"):
        raise ValueError(f"variant must be 'cpu' or 'metal', got {variant!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"zwaan-inference-{version}-macos-{arch}-{variant}.tar.gz"
    root_folder = archive_name[:-7]
    archive_path = out_dir / archive_name

    bins: list[tuple[Path, str]] = []
    for exe in ("zwaan", "zwaand"):
        p = rust_bin_dir / exe
        if not p.is_file():
            raise FileNotFoundError(f"missing required executable: {p}")
        bins.append((p, exe))

    for scan_dir in (engine_lib_dir, ggml_lib_dir):
        for pat in ("*.dylib", "*.so"):
            for p in sorted(scan_dir.glob(pat)):
                if variant == "cpu" and "metal" in p.name.lower():
                    continue
                _check_allowed_name(p.name, variant)

    engine_dylibs = _collect_real_dylibs(engine_lib_dir, "libzwaan_native_*.dylib", variant)
    if not engine_dylibs:
        raise FileNotFoundError(f"no libzwaan_native_*.dylib found in {engine_lib_dir}")
    if not any(name == "libzwaan_native_ext.dylib" or name.startswith("libzwaan_native_ext.") for _, name in engine_dylibs):
        raise FileNotFoundError(f"required extension library missing: libzwaan_native_ext.dylib in {engine_lib_dir}")

    # On macOS, CMake emits SHARED libraries as libggml*.dylib and GGML_BACKEND_DL
    # MODULE backend plugins (cpu, blas, metal) as libggml-*.so.
    ggml_dylibs: list[tuple[Path, str]] = []
    seen_ggml: set[str] = set()
    for pat in ("libggml*.dylib", "libggml*.so"):
        for p in sorted(ggml_lib_dir.glob(pat)):
            if not p.is_file():
                continue
            if variant == "cpu" and "metal" in p.name.lower():
                continue
            _check_allowed_name(p.name, variant)
            if p.name in seen_ggml:
                continue
            ggml_dylibs.append((p.resolve(), p.name))
            seen_ggml.add(p.name)
    if not ggml_dylibs:
        raise FileNotFoundError(f"no libggml*.dylib or libggml*.so found in {ggml_lib_dir}")
    if variant == "metal" and not any("libggml-metal" in name.lower() for _, name in ggml_dylibs):
        raise FileNotFoundError(f"variant='metal' requires libggml-metal.{{so,dylib}} in {ggml_lib_dir}")

    # Deduplicate archive filenames (keep first occurrence).
    files: list[tuple[Path, str, int]] = []
    seen: set[str] = set()
    for src, name in bins:
        files.append((src, name, 0o755))
        seen.add(name)
    for src, name in engine_dylibs + ggml_dylibs:
        if name in seen:
            continue
        files.append((src, name, 0o755))
        seen.add(name)

    macho_audits: list[dict[str, object]] = []
    if not skip_macho_audit:
        for src, name, _ in files:
            is_dylib = name.endswith((".dylib", ".so"))
            macho_audits.append(
                audit_macho(
                    src,
                    arch,
                    variant,
                    is_dylib=is_dylib,
                    expected_deployment_target=deployment_target,
                )
            )

    doc_files: list[tuple[Path, str, int]] = []
    for doc in ("LICENSE", "THIRD_PARTY_LICENSES.txt"):
        p = repo_root / doc
        if p.is_file():
            doc_files.append((p, doc, 0o644))
    for hdr in EXT_HEADERS:
        p = repo_root / "include" / hdr
        if p.is_file():
            doc_files.append((p, f"include/{hdr}", 0o644))

    provenance = {
        "product": "zwaan-inference",
        "version": version,
        "platform": f"macos-{arch}",
        "arch": arch,
        "variant": variant,
        "git_sha": git_sha or "unknown",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "compiler_version": compiler_version or "unknown",
        "sdk_version": sdk_version or "unknown",
        "deployment_target": deployment_target or "unknown",
        "signed": False,
        "notarized": False,
        "validation_status": validation_status,
        "backend_capabilities": ["cpu", "metal_experimental"] if variant == "metal" else ["cpu"],
        "metal_shader_packaging": "embedded_in_plugin" if variant == "metal" else None,
        "macho_audits": macho_audits,
        "files": [
            {"name": arc, "size_bytes": src.stat().st_size, "sha256": sha256_file(src)}
            for src, arc, _ in (files + doc_files)
        ],
    }

    def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int) -> None:
        ti = tarfile.TarInfo(name=arcname)
        ti.size = len(data)
        ti.mode = mode
        ti.mtime = 0
        tf.addfile(ti, io.BytesIO(data))

    with tarfile.open(archive_path, "w:gz") as tf:
        for src, arc, mode in files + doc_files:
            data = src.read_bytes()
            _add_bytes(tf, f"{root_folder}/{arc}", data, mode)
        _add_bytes(tf, f"{root_folder}/start-zwaan.sh", _launcher_sh(variant).encode("utf-8"), 0o755)
        _add_bytes(tf, f"{root_folder}/QUICKSTART.txt", _quick_start_text(version, arch, variant).encode("utf-8"), 0o644)
        _add_bytes(
            tf,
            f"{root_folder}/BUILD_PROVENANCE.json",
            (json.dumps(provenance, indent=2) + "\n").encode("utf-8"),
            0o644,
        )

    checksum_path = out_dir / f"{archive_name}.sha256"
    digest = sha256_file(archive_path)
    checksum_path.write_text(f"{digest}  {archive_name}\n", encoding="utf-8")
    return archive_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--version", required=True)
    ap.add_argument("--arch", choices=("arm64", "x86_64"), required=True)
    ap.add_argument("--variant", choices=("cpu", "metal"), required=True)
    ap.add_argument("--rust-bin-dir", type=Path, required=True)
    ap.add_argument("--engine-lib-dir", type=Path, required=True)
    ap.add_argument("--ggml-lib-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--git-sha", default=None)
    ap.add_argument("--compiler-version", default=None)
    ap.add_argument("--sdk-version", default=None)
    ap.add_argument("--deployment-target", default=None)
    ap.add_argument("--validation-status", default="ci_build_only")
    ap.add_argument("--require-provenance", action="store_true")
    ap.add_argument("--skip-macho-audit", action="store_true")
    args = ap.parse_args(argv)

    if args.require_provenance:
        if not args.git_sha or args.git_sha == "unknown":
            ap.error("--require-provenance requires --git-sha")
        if not args.compiler_version or args.compiler_version == "unknown":
            ap.error("--require-provenance requires --compiler-version")
        if not args.sdk_version or args.sdk_version == "unknown":
            ap.error("--require-provenance requires --sdk-version")

    path = build_tarball(
        repo_root=args.repo_root,
        version=args.version,
        arch=args.arch,
        variant=args.variant,
        rust_bin_dir=args.rust_bin_dir,
        engine_lib_dir=args.engine_lib_dir,
        ggml_lib_dir=args.ggml_lib_dir,
        out_dir=args.out_dir,
        git_sha=args.git_sha,
        compiler_version=args.compiler_version,
        sdk_version=args.sdk_version,
        deployment_target=args.deployment_target,
        validation_status=args.validation_status,
        skip_macho_audit=args.skip_macho_audit,
    )
    print(f"WROTE {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
