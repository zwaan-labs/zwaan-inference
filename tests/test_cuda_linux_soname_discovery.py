"""Unit tests for Linux CUDA major-SONAME and versioned toolkit discovery (`zwaan._native_loader`).

Regression coverage motivated by John6666's independent v0.1.0-beta.6 review:
https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2

R5 Loader Consolidation Contract — these 4 invariants must survive when plugin discovery
is consolidated out of `zwaan/_native_loader.py`, `zwaan/_cli.py`,
`engine/include_internal/zwaan_backend_loader.h`, and `rust/crates/zwaan-core/src/engine/ffi.rs`:
1. Detect required CUDA major SONAME from `libggml-cuda.so` `.dynstr` (`libcudart.so.<N>\\0`),
   defaulting to `12` when absent.
2. Search directories in priority order: `nvidia.*` wheel `lib/` -> `CUDA_HOME`/`CUDA_PATH`
   `lib64/` -> descending numeric versioned `cuda-{major}*` `lib64/` -> unversioned fallback
   (`/usr/local/cuda/lib64`, `/opt/cuda/lib64`).
3. Preload exact `{lib_base}.{major}` before descending numeric-sorted `{lib_base}.{major}.*`.
4. Never cross-load `.13` for a `.12` plugin or `.12` for a `.13` plugin.
"""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
from typing import List

import pytest

from zwaan import _native_loader


def test_detect_linux_cuda_plugin_major_from_dynstr(tmp_path: Path) -> None:
    so12 = tmp_path / "libggml-cuda.so"
    so12.write_bytes(b"\x7fELF" + b"\x00" * 16 + b"libcudart.so.12\x00libcublas.so.12\x00")
    assert _native_loader._detect_linux_cuda_plugin_major([tmp_path]) == 12

    so13_dir = tmp_path / "cu13"
    so13_dir.mkdir()
    (so13_dir / "libggml-cuda.so").write_bytes(b"\x7fELF\x00libcudart.so.13\x00")
    assert _native_loader._detect_linux_cuda_plugin_major([so13_dir]) == 13

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert _native_loader._detect_linux_cuda_plugin_major([empty_dir]) == 12


def test_linux_discover_prefers_matching_versioned_toolkit_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys_root = tmp_path / "usr_local"
    cu12_lib = sys_root / "cuda-12.8" / "lib64"
    cu12_lib.mkdir(parents=True)
    cu12_old = sys_root / "cuda-12.4" / "lib64"
    cu12_old.mkdir(parents=True)
    cu13_lib = sys_root / "cuda-13.0" / "lib64"
    cu13_lib.mkdir(parents=True)
    cu_sym = sys_root / "cuda" / "lib64"
    cu_sym.mkdir(parents=True)

    monkeypatch.setattr(_native_loader, "_IS_WINDOWS", False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)

    dirs12 = _native_loader._discover_cuda_runtime_dirs(cuda_major=12, sys_cuda_root=sys_root)
    assert dirs12[:2] == [cu12_lib, cu12_old]
    assert cu13_lib not in dirs12

    dirs13 = _native_loader._discover_cuda_runtime_dirs(cuda_major=13, sys_cuda_root=sys_root)
    assert dirs13[0] == cu13_lib
    assert cu12_lib not in dirs13


def test_linux_preload_never_loads_cuda13_for_cuda12_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "libggml-cuda.so").write_bytes(b"\x7fELF\x00libcudart.so.12\x00")

    lib_dir = tmp_path / "cuda_mixed"
    lib_dir.mkdir()
    for base in ("libcudart.so", "libcublasLt.so", "libcublas.so"):
        (lib_dir / f"{base}.12.8.90").write_bytes(b"")
        (lib_dir / f"{base}.13.0.1").write_bytes(b"")
    (lib_dir / "libcudart.so.12").write_bytes(b"")

    loaded_calls: List[str] = []

    def fake_cdll(path: str, mode: int = 0) -> object:
        loaded_calls.append(Path(path).name)
        return object()

    monkeypatch.setattr(_native_loader, "_IS_WINDOWS", False)
    monkeypatch.setattr(_native_loader, "_cuda_plugin_lib_dirs", lambda _d: [plugin_dir])
    monkeypatch.setattr(
        _native_loader,
        "_discover_cuda_runtime_dirs",
        lambda cuda_major=12: [lib_dir] if cuda_major == 12 else [],
    )
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    _native_loader._preload_optional_cuda_runtime(plugin_dir)
    assert loaded_calls == [
        "libcudart.so.12",
        "libcublasLt.so.12.8.90",
        "libcublas.so.12.8.90",
    ]


def test_linux_preload_selects_cuda13_when_plugin_links_cuda13(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin_dir = tmp_path / "plugin13"
    plugin_dir.mkdir()
    (plugin_dir / "libggml-cuda.so").write_bytes(b"\x7fELF\x00libcudart.so.13\x00")

    lib_dir = tmp_path / "cuda_mixed"
    lib_dir.mkdir()
    for base in ("libcudart.so", "libcublasLt.so", "libcublas.so"):
        (lib_dir / f"{base}.12.8.90").write_bytes(b"")
        (lib_dir / f"{base}.13.0.1").write_bytes(b"")

    loaded_calls: List[str] = []

    def fake_cdll(path: str, mode: int = 0) -> object:
        loaded_calls.append(Path(path).name)
        return object()

    monkeypatch.setattr(_native_loader, "_IS_WINDOWS", False)
    monkeypatch.setattr(_native_loader, "_cuda_plugin_lib_dirs", lambda _d: [plugin_dir])
    monkeypatch.setattr(
        _native_loader,
        "_discover_cuda_runtime_dirs",
        lambda cuda_major=12: [lib_dir] if cuda_major == 13 else [],
    )
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    _native_loader._preload_optional_cuda_runtime(plugin_dir)
    assert loaded_calls == [
        "libcudart.so.13.0.1",
        "libcublasLt.so.13.0.1",
        "libcublas.so.13.0.1",
    ]
