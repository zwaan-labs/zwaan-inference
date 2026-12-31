"""Unit tests for #34 CUDA PTX JIT cache defaults and startup phase attribution."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

from tools.validation import cuda_startup_diag as csd
from zwaan import _native_loader


def test_cuda_jit_cache_defaults_respect_env_guards(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "zwaan_cuda" / "_lib"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "libggml-cuda.so").write_bytes(b"")

    with mock.patch.dict(os.environ, {}, clear=True):
        assert _native_loader._apply_cuda_jit_cache_defaults([]) is False
        assert "CUDA_CACHE_MAXSIZE" not in os.environ

        assert _native_loader._apply_cuda_jit_cache_defaults([plugin_dir]) is True
        assert os.environ["CUDA_CACHE_MAXSIZE"] == "1073741824"

    with mock.patch.dict(os.environ, {"CUDA_CACHE_MAXSIZE": "536870912"}, clear=True):
        assert _native_loader._apply_cuda_jit_cache_defaults([plugin_dir]) is False
        assert os.environ["CUDA_CACHE_MAXSIZE"] == "536870912"

    with mock.patch.dict(os.environ, {"CUDA_CACHE_DISABLE": "1"}, clear=True):
        assert _native_loader._apply_cuda_jit_cache_defaults([plugin_dir]) is False
        assert "CUDA_CACHE_MAXSIZE" not in os.environ

    with mock.patch.dict(os.environ, {"ZWAAN_NO_CUDA_CACHE_DEFAULTS": "1"}, clear=True):
        assert _native_loader._apply_cuda_jit_cache_defaults([plugin_dir]) is False
        assert "CUDA_CACHE_MAXSIZE" not in os.environ


def test_cuda_jit_cache_status_reports_files_and_bytes(tmp_path: Path) -> None:
    cache_dir = tmp_path / "nv_cache"
    nested = cache_dir / "sub"
    nested.mkdir(parents=True)
    (nested / "entry1.bin").write_bytes(b"a" * 12)
    (nested / "entry2.bin").write_bytes(b"b" * 20)

    with mock.patch.dict(
        os.environ,
        {"CUDA_CACHE_PATH": str(cache_dir), "CUDA_CACHE_MAXSIZE": "1073741824"},
        clear=True,
    ):
        st = _native_loader.cuda_jit_cache_status()
    assert st["disabled"] is False
    assert st["cache_path"] == str(cache_dir)
    assert st["cache_maxsize_bytes"] == 1073741824
    assert st["existing_files"] == 2
    assert st["existing_bytes"] == 32
    assert st["default_applied"] is True


def test_audit_cuda_discovery_finds_local_engine_sibling_plugin(tmp_path: Path) -> None:
    out_dir = tmp_path / "build_out"
    out_dir.mkdir()
    eng = out_dir / "libzwaan_native_engine.so"
    plugin = out_dir / "libggml-cuda.so.1"
    eng.write_bytes(b"")
    plugin.write_bytes(b"")

    with (
        mock.patch.object(_native_loader, "native_library_path", return_value=eng),
        mock.patch.object(_native_loader, "_cuda_plugin_lib_dirs", return_value=[]),
        mock.patch.object(_native_loader, "_discover_cuda_runtime_dirs", return_value=[]),
        mock.patch("shutil.which", return_value=None),
    ):
        res = csd.audit_cuda_discovery()
    assert res["plugin_so"] == str(plugin)


def test_summarize_jit_isolation_matches_t4_phase_attribution() -> None:
    cold_worker = {
        "mincore_before_mib": 0.0,
        "mincore_after_mib": 238.46,
        "phases": {
            "engine_init": {"wall_ms": 821.51},
            "model_load": {"wall_ms": 986.96, "read_bytes_delta": 250167296},
            "context_create_and_hw_probe": {"wall_ms": 15032.51},
            "first_prefill": {"wall_ms": 112669.72},
            "steady_prefill": {"wall_ms": 801.37},
        },
    }
    warm_worker = {
        "mincore_before_mib": 3513.75,
        "mincore_after_mib": 3513.75,
        "phases": {
            "engine_init": {"wall_ms": 461.38},
            "model_load": {"wall_ms": 104.92, "read_bytes_delta": 0},
            "context_create_and_hw_probe": {"wall_ms": 509.74},
            "first_prefill": {"wall_ms": 1233.85},
            "steady_prefill": {"wall_ms": 824.71},
        },
    }
    summary = csd.summarize_jit_isolation(
        {"files": 0, "bytes": 0},
        {"files": 19, "bytes": 89187389},
        {"files": 19, "bytes": 89187389},
        cold_worker,
        warm_worker,
    )
    pa = summary["phase_attribution"]
    assert abs(pa["model_io_cold_ms"] - 986.96) < 1e-6
    assert abs(pa["model_io_mincore_delta_mib"] - 238.46) < 1e-6
    assert abs(pa["cuda_init_and_hw_probe_warm_ms"] - (461.38 + 509.74)) < 1e-6
    assert abs(pa["ptx_jit_estimated_ms"] - (14522.77 + 111435.87)) < 1e-3
    assert abs(pa["cublas_vmm_warmup_ms"] - (1233.85 - 824.71)) < 1e-6
    assert pa["ptx_jit_cache_files_added"] == 19
    assert pa["ptx_jit_cache_bytes_added"] == 89187389
