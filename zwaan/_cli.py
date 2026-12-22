"""Console entry points for bundled `zwaan` CLI and `zwaand` daemon binaries."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path


def _exec_bundled(binary_name: str) -> None:
    sys_name = platform.system().lower()
    is_windows = os.name == "nt" or sys_name.startswith("win")
    is_macos = sys_name == "darwin"
    exe_name = f"{binary_name}.exe" if is_windows else binary_name
    pkg_dir = Path(__file__).resolve().parent
    bin_dir = Path(os.environ.get("ZWAAN_BIN_DIR", str(pkg_dir / "_bin")))
    exe = bin_dir / exe_name
    if not exe.is_file():
        sys.stderr.write(
            f"zwaan-inference: bundled `{exe_name}` binary not found at {exe} "
            f"(host: {platform.system()} {platform.machine()}).\n"
            "Prebuilt native wheels target Linux x86_64; portable archives are published on "
            "GitHub Releases for Windows x86_64 (ZIP) and macOS (tar.gz). On other platforms or "
            "source-only installs, build `zwaan`/`zwaand` from source:\n"
            "  https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/installation/building-from-source.md\n"
        )
        raise SystemExit(1)

    if is_windows:
        lib_names = ("zwaan_native_engine.dll",)
    elif is_macos:
        lib_names = ("libzwaan_native_engine.dylib", "libzwaan_native_engine.1.dylib")
    else:
        lib_names = ("libzwaan_native_engine.so.1", "libzwaan_native_engine.so")
    if not os.environ.get("ZWAAN_NATIVE_ENGINE_LIB"):
        for lib_name in lib_names:
            lib_cand = pkg_dir / "_lib" / lib_name
            if lib_cand.is_file():
                os.environ["ZWAAN_NATIVE_ENGINE_LIB"] = str(lib_cand)
                break

    # If the optional `zwaan-inference-cuda` plugin is installed, expose any
    # user-installed CUDA runtime dirs (pip runtime wheels or system CUDA toolkit)
    # so dynamic loading resolves CUDA runtime libraries without manual env setup.
    from .native import _cuda_plugin_lib_dirs, _discover_cuda_runtime_dirs

    cuda_plugins = _cuda_plugin_lib_dirs(pkg_dir / "_lib")
    if cuda_plugins:
        extra_dirs = [str(d) for d in _discover_cuda_runtime_dirs()]
        if extra_dirs:
            env_key = "PATH" if is_windows else "LD_LIBRARY_PATH"
            sep = ";" if is_windows else ":"
            existing = [p for p in os.environ.get(env_key, "").split(sep) if p]
            merged = [d for d in extra_dirs if d not in existing] + existing
            os.environ[env_key] = sep.join(merged)

    if is_windows:
        raise SystemExit(subprocess.call([str(exe), *sys.argv[1:]]))
    os.execv(str(exe), [binary_name, *sys.argv[1:]])


def run_zwaan() -> None:
    _exec_bundled("zwaan")


def run_zwaand() -> None:
    _exec_bundled("zwaand")
