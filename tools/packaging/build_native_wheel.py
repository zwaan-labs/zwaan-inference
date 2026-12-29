#!/usr/bin/env python3
"""Build self-contained Linux x86_64 native wheels for Zwaan Inference (ZERO libllama).

Supports two disjoint, non-colliding distributions so `pip install zwaan-inference`
and `pip install "zwaan-inference[cuda]"` work cleanly with zero filename collision,
zero file-ownership overlap, and zero duplicate native libraries:

  1. `--variant cpu` -> `zwaan_inference-<ver>-py3-none-<plat>.whl`
     Owns `zwaan/` (`zwaan/_lib/libzwaan_native_{core,runtime,engine}.so.1`,
     `libggml.so.1`, `libggml-base.so.1`, `libggml-cpu.so`, `zwaan/_bin/{zwaan,zwaand}`,
     Python APIs, Apache-2.0 + GGML MIT).

  2. `--variant cuda` -> `zwaan_inference_cuda-<ver>-py3-none-<plat>.whl`
     Separate CUDA backend plugin distribution referenced by the `[cuda]` extra of
     `zwaan-inference`. Owns EXCLUSIVELY `zwaan_cuda/` (`zwaan_cuda/__init__.py` +
     `zwaan_cuda/_lib/libggml-cuda.so` ONLY — zero overlap with `zwaan/`, zero duplicate
     libraries, zero proprietary NVIDIA CUDA runtime redistribution).

Enforces strict security and hygiene gates before emitting either wheel:
  - ZERO `libllama` or `libargus` in `DT_NEEDED` or exported symbols
  - ZERO personal/build absolute paths in `DT_RUNPATH` (enforces `$ORIGIN`)
  - ZERO proprietary NVIDIA CUDA runtime libraries staged inside wheels
  - Optional maximum wheel size check (`--max-mib`, default 95 MiB for PyPI safety)
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _readelf_dynamic(path: Path) -> str:
    res = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True, check=True)
    return res.stdout


def _extract_soname(dyn: str) -> Optional[str]:
    m = re.search(r"\(SONAME\).*\[([^\]]+)\]", dyn)
    return m.group(1) if m else None


def _extract_needed(dyn: str) -> List[str]:
    return re.findall(r"\(NEEDED\).*\[([^\]]+)\]", dyn)


def _extract_runpath(dyn: str) -> List[str]:
    return re.findall(r"\((?:RUNPATH|RPATH)\).*\[([^\]]+)\]", dyn)


_PACKAGING_DIR = str(Path(__file__).resolve().parent)
if _PACKAGING_DIR not in sys.path:
    sys.path.insert(0, _PACKAGING_DIR)
import cuda_substrate_cache as _csc  # noqa: E402


def _strip_and_patch_elf(
    src: Path, dst: Path, *, is_shared: bool, enforce_origin: bool, rpath: str = "$ORIGIN"
) -> None:
    _csc.strip_and_patch_elf(src, dst, is_shared=is_shared, enforce_origin=enforce_origin, rpath=rpath)


_CUDA_NEEDED_WHITELIST = (
    "libggml-base.so.1",
    "libcuda.so.1",
    "libstdc++.so.6",
    "libm.so.6",
    "libgcc_s.so.1",
    "libc.so.6",
    "ld-linux-x86-64.so.2",
    "libpthread.so.0",
    "libdl.so.2",
    "librt.so.1",
)


def _audit_manylinux_glibc(path: Path, max_glibc: Tuple[int, int]) -> None:
    res = subprocess.run(["readelf", "--version-info", "-W", str(path)], capture_output=True, text=True, check=False)
    bad: List[str] = []
    for major_s, minor_s in re.findall(r"GLIBC_(\d+)\.(\d+)", res.stdout):
        ver = (int(major_s), int(minor_s))
        if ver > max_glibc:
            bad.append(f"GLIBC_{major_s}.{minor_s}")
    if bad:
        raise RuntimeError(
            f"GLIBC symbols {sorted(set(bad))} in {path.name} exceed manylinux cap GLIBC_{max_glibc[0]}.{max_glibc[1]}"
        )


def _audit_elf(path: Path, *, is_shared: bool, variant: str, plat_name: str = "") -> None:
    dyn = _readelf_dynamic(path)
    needed = _extract_needed(dyn)
    runpaths = _extract_runpath(dyn)

    for lib in needed:
        low = lib.lower()
        if "llama" in low or "argus" in low or "mtmd" in low:
            raise RuntimeError(f"FORBIDDEN DT_NEEDED {lib!r} in {path.name}")
        if variant == "cpu" and ("cuda" in low or "cublas" in low or "libgomp" in low):
            raise RuntimeError(f"Non-portable dependency {lib!r} leaked into CPU wheel in {path.name}")
        if variant == "cuda":
            if "libgomp" in low:
                raise RuntimeError(f"Non-portable dependency {lib!r} leaked into CUDA wheel in {path.name}")
            if lib not in _CUDA_NEEDED_WHITELIST and not lib.startswith(
                ("libcudart.so.", "libcublas.so.", "libcublasLt.so.")
            ):
                raise RuntimeError(f"Unexpected non-whitelisted DT_NEEDED {lib!r} in CUDA plugin {path.name}")

    low_name = path.name.lower()
    if low_name.startswith(("libcudart", "libcublas", "libnvidia", "libnvrtc", "libcudnn")) or low_name == "libcuda.so" or low_name.startswith("libcuda.so."):
        raise RuntimeError(f"FORBIDDEN proprietary NVIDIA library staged inside wheel: {path.name}")

    for rp in runpaths:
        if "/home/" in rp or "/Users/" in rp or "llama" in rp.lower():
            raise RuntimeError(f"Dirty RUNPATH {rp!r} in {path.name}; rebuild with BUILD_WITH_INSTALL_RPATH=ON or install patchelf")

    m_ml = re.search(r"manylinux_(\d+)_(\d+)", plat_name)
    if m_ml:
        _audit_manylinux_glibc(path, (int(m_ml.group(1)), int(m_ml.group(2))))

    if is_shared:
        nm = subprocess.run(["nm", "-D", str(path)], capture_output=True, text=True, check=False)
        if re.search(r"\bllama_", nm.stdout):
            raise RuntimeError(f"FORBIDDEN llama_* dynamic symbol in {path.name}")


def _ggml_search_dirs(ggml_lib_dir: Path) -> List[Path]:
    dirs: List[Path] = [ggml_lib_dir]
    # GGML_BACKEND_DL may emit plugin .so modules under <build>/bin even when
    # core libggml.so sits in <build>/ggml/src.
    for cand in (ggml_lib_dir.parent / "bin", ggml_lib_dir.parents[1] / "bin" if len(ggml_lib_dir.parents) >= 2 else None):
        if cand is not None and cand.is_dir() and cand not in dirs:
            dirs.append(cand)
    return dirs


def _collect_shared_libs(
    zwaan_lib_dir: Path, ggml_lib_dir: Path, variant: str, stage_lib: Path, plat_name: str = ""
) -> List[Path]:
    stage_lib.mkdir(parents=True, exist_ok=True)
    collected: Dict[str, Path] = {}
    search_dirs = _ggml_search_dirs(ggml_lib_dir)

    def add_lib(src_file: Path) -> None:
        real = src_file.resolve()
        if not real.is_file():
            return
        dyn = _readelf_dynamic(real)
        soname = _extract_soname(dyn)
        # GGML_BACKEND_DL plugins (e.g. libggml-cpu*.so, libggml-cuda.so) are loaded by `.so` filename.
        is_dl_plugin = src_file.name.startswith(("libggml-cpu", "libggml-cuda")) and soname is None
        out_name = src_file.name if is_dl_plugin else (soname or src_file.name)
        if out_name in collected:
            return
        dst = stage_lib / out_name
        _strip_and_patch_elf(real, dst, is_shared=True, enforce_origin=True)
        _audit_elf(dst, is_shared=True, variant=variant, plat_name=plat_name)
        collected[out_name] = dst

    for req in ("libzwaan_native_core.so", "libzwaan_native_runtime.so", "libzwaan_native_engine.so", "libzwaan_native_ext.so"):
        cand = zwaan_lib_dir / req
        if not cand.exists():
            cand = zwaan_lib_dir / f"{req}.1"
        if not cand.exists():
            raise FileNotFoundError(f"Required native library missing: {zwaan_lib_dir / req}")
        add_lib(cand)

    for base_name in ("libggml-base.so", "libggml.so"):
        found_base: Optional[Path] = None
        for d in search_dirs:
            for suffix in ("", ".1"):
                cand = d / f"{base_name}{suffix}"
                if cand.exists():
                    found_base = cand
                    break
            if found_base is not None:
                break
        if found_base is None:
            raise FileNotFoundError(f"Required GGML library missing: {base_name} in {search_dirs}")
        add_lib(found_base)

    # Collect all CPU backend libs (handles both libggml-cpu.so.1 and GGML_BACKEND_DL libggml-cpu-*.so)
    cpu_found = False
    for d in search_dirs:
        for p in sorted(d.glob("libggml-cpu*.so*")):
            if p.is_file() and not p.is_symlink():
                add_lib(p)
                cpu_found = True
    if not cpu_found:
        for d in search_dirs:
            for p in sorted(d.glob("libggml-cpu*.so*")):
                if p.exists():
                    add_lib(p)
                    cpu_found = True
    if not cpu_found:
        raise FileNotFoundError(f"No libggml-cpu*.so found in {search_dirs}")

    if variant == "cuda":
        cuda_found = False
        for d in search_dirs:
            for p in sorted(d.glob("libggml-cuda*.so*")):
                if p.is_file() and not p.is_symlink():
                    add_lib(p)
                    cuda_found = True
        if not cuda_found:
            raise FileNotFoundError(f"--variant cuda requested, but no libggml-cuda*.so found in {search_dirs}")

    return [collected[k] for k in sorted(collected)]


def _collect_rust_bins(rust_bin_dir: Path, stage_bin: Path, variant: str, plat_name: str = "") -> List[Path]:
    stage_bin.mkdir(parents=True, exist_ok=True)
    out: List[Path] = []
    for name in ("zwaan", "zwaand"):
        src = rust_bin_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Required Rust binary missing: {src}")
        dst = stage_bin / name
        _strip_and_patch_elf(src, dst, is_shared=False, enforce_origin=False)
        _audit_elf(dst, is_shared=False, variant=variant, plat_name=plat_name)
        out.append(dst)
    return out


def _record_entry(arcname: str, data: bytes) -> Tuple[str, str, str]:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return (arcname, f"sha256={b64}", str(len(data)))


def _write_zip_entry(zf: zipfile.ZipFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    zi = zipfile.ZipInfo(arcname)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = (stat.S_IFREG | mode) << 16
    zf.writestr(zi, data)


def build_native_wheel(
    repo_root: Path,
    zwaan_lib_dir: Path,
    ggml_lib_dir: Path,
    rust_bin_dir: Path,
    variant: str,
    plat_name: str,
    out_dir: Path,
    max_mib: float,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="zwaan_wheel_") as tmp:
        tmp_path = Path(tmp)
        base_out = tmp_path / "base_whl"
        stage_lib = tmp_path / "_lib"
        stage_bin = tmp_path / "_bin"

        # 1. Build clean declarative base wheel via PEP 517
        subprocess.run(
            [sys.executable, "-m", "build", "--no-isolation", "--wheel", "--outdir", str(base_out), str(repo_root)],
            check=True,
        )
        base_whls = list(base_out.glob("zwaan_inference-*.whl"))
        if len(base_whls) != 1:
            raise RuntimeError(f"Expected 1 base wheel, found {base_whls}")
        base_whl = base_whls[0]

        # 2. Collect, strip, RPATH-clean, and audit native libraries + Rust binaries
        libs = _collect_shared_libs(zwaan_lib_dir, ggml_lib_dir, variant, stage_lib, plat_name=plat_name)
        bins = _collect_rust_bins(rust_bin_dir, stage_bin, variant, plat_name=plat_name)
        lib_sizes = [(p.name, p.stat().st_size) for p in libs]
        bin_sizes = [(p.name, p.stat().st_size) for p in bins]

        # 3. Repackage with platform tag, Root-Is-Purelib: false, and fresh SHA-256 RECORD
        stem_parts = base_whl.stem.split("-")
        dist_ver = f"{stem_parts[0]}-{stem_parts[1]}"
        new_tag = f"py3-none-{plat_name}"
        final_whl = out_dir / f"{dist_ver}-{new_tag}.whl"

        records: List[Tuple[str, str, str]] = []
        dist_info_prefix = ""

        with zipfile.ZipFile(base_whl, "r") as zin, zipfile.ZipFile(final_whl, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                name = item.filename
                if name.endswith(".dist-info/RECORD"):
                    dist_info_prefix = name.rsplit("/", 1)[0]
                    continue
                data = zin.read(name)
                if name.endswith(".dist-info/WHEEL"):
                    lines = []
                    for line in data.decode("utf-8").splitlines():
                        if line.startswith("Root-Is-Purelib:"):
                            lines.append("Root-Is-Purelib: false")
                        elif line.startswith("Tag:"):
                            lines.append(f"Tag: {new_tag}")
                        else:
                            lines.append(line)
                    data = ("\n".join(lines) + "\n").encode("utf-8")
                mode = (item.external_attr >> 16) & 0o777
                _write_zip_entry(zout, name, data, mode=mode or 0o644)
                records.append(_record_entry(name, data))

            for lib_path in libs:
                arc = f"zwaan/_lib/{lib_path.name}"
                data = lib_path.read_bytes()
                _write_zip_entry(zout, arc, data, mode=0o755)
                records.append(_record_entry(arc, data))

            for bin_path in bins:
                arc = f"zwaan/_bin/{bin_path.name}"
                data = bin_path.read_bytes()
                _write_zip_entry(zout, arc, data, mode=0o755)
                records.append(_record_entry(arc, data))

            for hdr in ("zwaan_encode.h", "zwaan_encdec.h", "zwaan_mm.h", "zwaan_spec.h", "zwaan_diffusion.h"):
                hdr_path = repo_root / "include" / hdr
                if hdr_path.is_file():
                    arc = f"zwaan/_include/{hdr}"
                    data = hdr_path.read_bytes()
                    _write_zip_entry(zout, arc, data, mode=0o644)
                    records.append(_record_entry(arc, data))

            if not dist_info_prefix:
                raise RuntimeError("Missing .dist-info/RECORD in base wheel")
            rec_arc = f"{dist_info_prefix}/RECORD"
            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            for row in records:
                writer.writerow(row)
            writer.writerow([rec_arc, "", ""])
            _write_zip_entry(zout, rec_arc, buf.getvalue().encode("utf-8"), mode=0o644)

    size_mib = final_whl.stat().st_size / (1024.0 * 1024.0)
    print(f"Built native wheel: {final_whl} ({size_mib:.2f} MiB, variant={variant}, libs={len(lib_sizes)}, bins={len(bin_sizes)})")
    for name, nbytes in lib_sizes:
        print(f"  _lib/{name} ({nbytes / 1024.0:.1f} KiB)")
    for name, nbytes in bin_sizes:
        print(f"  _bin/{name} ({nbytes / 1024.0:.1f} KiB)")
    if max_mib > 0 and size_mib > max_mib:
        raise RuntimeError(f"Wheel size {size_mib:.2f} MiB exceeds --max-mib={max_mib:.2f} MiB budget")
    return final_whl


def _collect_cuda_plugin_libs(ggml_lib_dir: Path, stage_lib: Path, plat_name: str = "") -> List[Path]:
    """Collect ONLY `libggml-cuda*.so*` for the disjoint `zwaan-inference-cuda` plugin wheel."""
    stage_lib.mkdir(parents=True, exist_ok=True)
    collected: Dict[str, Path] = {}
    search_dirs = _ggml_search_dirs(ggml_lib_dir)

    for d in search_dirs:
        for p in sorted(d.glob("libggml-cuda*.so*")):
            if not p.is_file() or p.is_symlink():
                continue
            real = p.resolve()
            dyn = _readelf_dynamic(real)
            soname = _extract_soname(dyn)
            # GGML_BACKEND_DL plugin is loaded by filename `libggml-cuda.so`
            out_name = "libggml-cuda.so" if soname is None else soname
            if out_name in collected:
                continue
            dst = stage_lib / out_name
            _strip_and_patch_elf(
                real, dst, is_shared=True, enforce_origin=True, rpath="$ORIGIN:$ORIGIN/../../zwaan/_lib"
            )
            _audit_elf(dst, is_shared=True, variant="cuda", plat_name=plat_name)
            collected[out_name] = dst

    if not collected:
        raise FileNotFoundError(f"--variant cuda requested, but no libggml-cuda*.so found in {search_dirs}")
    return [collected[k] for k in sorted(collected)]


def build_cuda_plugin_wheel(
    repo_root: Path,
    ggml_lib_dir: Path,
    plat_name: str,
    out_dir: Path,
    max_mib: float,
    cuda_runtime_deps: str = "none",
) -> Path:
    """Build the disjoint `zwaan-inference-cuda` plugin wheel (owns ONLY `zwaan_cuda/`)."""
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(pyproject["project"]["version"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="zwaan_cuda_wheel_") as tmp:
        stage_lib = Path(tmp) / "_lib"
        libs = _collect_cuda_plugin_libs(ggml_lib_dir, stage_lib, plat_name=plat_name)
        lib_sizes = [(p.name, p.stat().st_size) for p in libs]

        new_tag = f"py3-none-{plat_name}"
        dist_info = f"zwaan_inference_cuda-{version}.dist-info"
        final_whl = out_dir / f"zwaan_inference_cuda-{version}-{new_tag}.whl"

        init_py = (
            '"""CUDA compute backend plugin for Zwaan Inference (`zwaan-inference[cuda]`)."""\n\n'
            "from pathlib import Path\n\n"
            f'__version__ = "{version}"\n\n\n'
            "def plugin_dir() -> Path:\n"
            '    return Path(__file__).resolve().parent / "_lib"\n'
        ).encode("utf-8")

        long_desc = (
            "# Zwaan Inference CUDA Backend Plugin (`zwaan-inference-cuda`)\n\n"
            "Disjoint NVIDIA CUDA GGML compute backend plugin for "
            "[Zwaan Inference](https://github.com/zwaan-labs/zwaan-inference) "
            "(`pip install \"zwaan-inference[cuda]\"`).\n\n"
            "- Owns exclusively `zwaan_cuda/_lib/libggml-cuda.so` (zero file overlap with `zwaan-inference`, "
            "zero duplicate `libggml` / `libzwaan_native_*` libraries, zero `libllama`).\n"
            "- Dynamically links against the user's installed system CUDA runtime or official NVIDIA PyPI "
            "runtime wheels (`nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`); proprietary NVIDIA CUDA "
            "libraries are **never** redistributed inside Apache-2.0 wheels.\n"
            "- Uninstalling `zwaan-inference-cuda` cleanly returns `zwaan-inference` to CPU execution.\n"
        )

        requires_lines = [f"Requires-Dist: zwaan-inference=={version}"]
        if cuda_runtime_deps == "cu12":
            requires_lines.extend(
                [
                    "Requires-Dist: nvidia-cuda-runtime-cu12>=12.0,<13.0",
                    "Requires-Dist: nvidia-cublas-cu12>=12.0,<13.0",
                ]
            )
        requires_block = "\n".join(requires_lines) + "\n"

        metadata = (
            "Metadata-Version: 2.4\n"
            "Name: zwaan-inference-cuda\n"
            f"Version: {version}\n"
            "Summary: NVIDIA CUDA compute backend plugin for Zwaan Inference (zero libllama, disjoint zwaan_cuda namespace).\n"
            "Author: Muhammed Emin Çelik\n"
            "License-Expression: Apache-2.0\n"
            "License-File: LICENSE\n"
            "License-File: THIRD_PARTY_LICENSES.txt\n"
            "Project-URL: Homepage, https://github.com/zwaan-labs/zwaan-inference\n"
            "Project-URL: Repository, https://github.com/zwaan-labs/zwaan-inference\n"
            "Classifier: Development Status :: 3 - Alpha\n"
            "Classifier: Operating System :: POSIX :: Linux\n"
            "Classifier: Environment :: GPU :: NVIDIA CUDA\n"
            "Requires-Python: >=3.10\n"
            + requires_block
            + "Description-Content-Type: text/markdown\n\n"
            + long_desc
        ).encode("utf-8")

        wheel_meta = (
            "Wheel-Version: 1.0\n"
            "Generator: zwaan-build-native-wheel\n"
            "Root-Is-Purelib: false\n"
            f"Tag: {new_tag}\n"
        ).encode("utf-8")

        records: List[Tuple[str, str, str]] = []
        with zipfile.ZipFile(final_whl, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            static_entries = [
                ("zwaan_cuda/__init__.py", init_py, 0o644),
                (f"{dist_info}/METADATA", metadata, 0o644),
                (f"{dist_info}/WHEEL", wheel_meta, 0o644),
                (f"{dist_info}/top_level.txt", b"zwaan_cuda\n", 0o644),
                (f"{dist_info}/licenses/LICENSE", (repo_root / "LICENSE").read_bytes(), 0o644),
                (
                    f"{dist_info}/licenses/THIRD_PARTY_LICENSES.txt",
                    (repo_root / "THIRD_PARTY_LICENSES.txt").read_bytes(),
                    0o644,
                ),
            ]
            for arc, data, mode in static_entries:
                _write_zip_entry(zout, arc, data, mode=mode)
                records.append(_record_entry(arc, data))

            for lib_path in libs:
                arc = f"zwaan_cuda/_lib/{lib_path.name}"
                data = lib_path.read_bytes()
                _write_zip_entry(zout, arc, data, mode=0o755)
                records.append(_record_entry(arc, data))

            rec_arc = f"{dist_info}/RECORD"
            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            for row in records:
                writer.writerow(row)
            writer.writerow([rec_arc, "", ""])
            _write_zip_entry(zout, rec_arc, buf.getvalue().encode("utf-8"), mode=0o644)

    size_mib = final_whl.stat().st_size / (1024.0 * 1024.0)
    print(f"Built CUDA plugin wheel: {final_whl} ({size_mib:.2f} MiB, libs={len(lib_sizes)})")
    for name, nbytes in lib_sizes:
        print(f"  zwaan_cuda/_lib/{name} ({nbytes / 1024.0:.1f} KiB)")
    if max_mib > 0 and size_mib > max_mib:
        raise RuntimeError(f"Wheel size {size_mib:.2f} MiB exceeds --max-mib={max_mib:.2f} MiB budget")
    return final_whl


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Linux x86_64 native CPU or CUDA plugin wheel for Zwaan Inference")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--zwaan-lib-dir", type=Path, default=None, help="Required for --variant cpu")
    ap.add_argument("--ggml-lib-dir", type=Path, required=True)
    ap.add_argument("--rust-bin-dir", type=Path, default=None, help="Required for --variant cpu")
    ap.add_argument("--variant", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument(
        "--cuda-runtime-deps",
        choices=["none", "cu12"],
        default="none",
        help="Optional PyPI NVIDIA CUDA 12 runtime wheel dependencies for --variant cuda (never bundles proprietary blobs)",
    )
    ap.add_argument("--plat-name", default="manylinux_2_28_x86_64")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-mib", type=float, default=95.0, help="Fail if wheel exceeds MiB cap (0 disables)")
    args = ap.parse_args()
    if args.variant == "cuda":
        build_cuda_plugin_wheel(
            repo_root=args.repo_root.resolve(),
            ggml_lib_dir=args.ggml_lib_dir.resolve(),
            plat_name=args.plat_name,
            out_dir=args.out_dir.resolve(),
            max_mib=args.max_mib,
            cuda_runtime_deps=args.cuda_runtime_deps,
        )
    else:
        if args.zwaan_lib_dir is None or args.rust_bin_dir is None:
            ap.error("--zwaan-lib-dir and --rust-bin-dir are required for --variant cpu")
        build_native_wheel(
            repo_root=args.repo_root.resolve(),
            zwaan_lib_dir=args.zwaan_lib_dir.resolve(),
            ggml_lib_dir=args.ggml_lib_dir.resolve(),
            rust_bin_dir=args.rust_bin_dir.resolve(),
            variant="cpu",
            plat_name=args.plat_name,
            out_dir=args.out_dir.resolve(),
            max_mib=args.max_mib,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
