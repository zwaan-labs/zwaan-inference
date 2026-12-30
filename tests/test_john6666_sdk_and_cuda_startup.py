"""SDK `n_cpu_moe`, `[cuda]` extra vs `--no-deps` packaging, and Linux CUDA discovery tests.

Regression coverage motivated by John6666's independent v0.1.0-beta.6 review:
https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import tomllib
from pathlib import Path
from typing import Any, List
from unittest.mock import MagicMock

import pytest

from zwaan import NativeEngine, _native_loader
from zwaan._native_abi import _ModelParams

REPO = Path(__file__).resolve().parent.parent


class _FakeModelLib:
    def __init__(self) -> None:
        self.captured_params: List[_ModelParams] = []

    def zwaan_model_default_params(self) -> _ModelParams:
        p = _ModelParams()
        p.struct_size = ctypes.sizeof(_ModelParams)
        p.abi_version = 1
        p.n_gpu_layers = 0
        p.n_cpu_moe = -1
        return p

    def zwaan_model_load(
        self,
        _engine_handle: ctypes.c_void_p,
        _path_b: bytes,
        params_ptr: Any,
        out_handle_ptr: Any,
    ) -> int:
        snap = _ModelParams()
        ctypes.memmove(ctypes.byref(snap), params_ptr, ctypes.sizeof(_ModelParams))
        self.captured_params.append(snap)
        out_handle_ptr._obj.value = 0x1234
        return 0

    def zwaan_model_free(self, _handle: ctypes.c_void_p) -> None:
        return None


def _make_mock_engine(fake_lib: _FakeModelLib) -> NativeEngine:
    eng = NativeEngine.__new__(NativeEngine)
    eng._lib = fake_lib  # type: ignore[attr-defined]
    eng._core_lib = None  # type: ignore[attr-defined]
    eng._handle = ctypes.c_void_p(0xCAFE)  # type: ignore[attr-defined]
    eng.devices = lambda: []  # type: ignore[method-assign]
    return eng


def test_model_params_abi_layout_has_n_cpu_moe() -> None:
    field_names = [name for name, _ in _ModelParams._fields_]
    assert "n_cpu_moe" in field_names
    assert _ModelParams.n_cpu_moe.offset == 12
    assert ctypes.sizeof(_ModelParams) >= 48


@pytest.mark.parametrize("n_cpu_moe", [-1, 0, 1, 40])
def test_load_model_forwards_n_cpu_moe_without_abi_change(n_cpu_moe: int) -> None:
    fake_lib = _FakeModelLib()
    eng = _make_mock_engine(fake_lib)
    model = eng.load_model("/tmp/fake.gguf", n_gpu_layers=99, n_cpu_moe=n_cpu_moe)
    try:
        assert len(fake_lib.captured_params) == 1
        captured = fake_lib.captured_params[0]
        assert captured.n_gpu_layers == 99
        assert captured.n_cpu_moe == n_cpu_moe
        assert captured.struct_size == ctypes.sizeof(_ModelParams)
        assert captured.abi_version == 1
    finally:
        model.close()


def test_load_model_rejects_n_cpu_moe_below_minus_one() -> None:
    fake_lib = _FakeModelLib()
    eng = _make_mock_engine(fake_lib)
    with pytest.raises(ValueError, match="n_cpu_moe must be >= -1"):
        eng.load_model("/tmp/fake.gguf", n_gpu_layers=0, n_cpu_moe=-2)
    assert fake_lib.captured_params == []


def test_load_model_live_cpu_n_cpu_moe() -> None:
    lib_env = os.environ.get("ZWAAN_NATIVE_ENGINE_LIB", "")
    model_env = os.environ.get("ZWAAN_TEST_MODEL", "")
    if not lib_env or not Path(lib_env).is_file():
        pytest.skip("ZWAAN_NATIVE_ENGINE_LIB not set")
    if not model_env or not Path(model_env).is_file():
        pytest.skip("ZWAAN_TEST_MODEL not set")
    with NativeEngine(library_path=lib_env) as eng:
        with pytest.raises(ValueError, match="n_cpu_moe must be >= -1"):
            eng.load_model(model_env, n_gpu_layers=0, n_cpu_moe=-2)
        for val in (-1, 0, 1):
            with eng.load_model(model_env, n_gpu_layers=0, n_cpu_moe=val) as model:
                assert model.info().n_layers > 0


def test_cuda_extra_and_publish_workflow_declare_cu12_runtime_deps() -> None:
    """Distinguish standard `zwaan-inference[cuda]` metadata from `--no-deps` installs."""
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    ver = pyproject["project"]["version"]
    cuda_extra = pyproject["project"]["optional-dependencies"]["cuda"]
    assert any(
        req.startswith(f"zwaan-inference-cuda=={ver}")
        and "sys_platform == 'linux'" in req
        and "platform_machine == 'x86_64'" in req
        for req in cuda_extra
    ), cuda_extra

    workflow = (REPO / ".github" / "workflows" / "publish-pypi.yml").read_text(encoding="utf-8")
    assert "--cuda-runtime-deps cu12" in workflow
    assert 'nvidia-cuda-runtime-cu12' in workflow
    assert 'nvidia-cublas-cu12' in workflow

    wheel_script = (REPO / "tools" / "packaging" / "build_native_wheel.py").read_text(encoding="utf-8")
    assert 'if cuda_runtime_deps == "cu12":' in wheel_script
    assert "Requires-Dist: nvidia-cuda-runtime-cu12>=12.0,<13.0" in wheel_script
    assert "Requires-Dist: nvidia-cublas-cu12>=12.0,<13.0" in wheel_script


def test_linux_discover_cuda_runtime_dirs_prefers_nvidia_wheels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel_rt = tmp_path / "nvidia" / "cuda_runtime"
    wheel_rt_lib = wheel_rt / "lib"
    wheel_rt_lib.mkdir(parents=True)
    wheel_cb = tmp_path / "nvidia" / "cublas"
    wheel_cb_lib = wheel_cb / "lib"
    wheel_cb_lib.mkdir(parents=True)

    fake_specs = {
        "nvidia.cuda_runtime": MagicMock(submodule_search_locations=[str(wheel_rt)]),
        "nvidia.cublas": MagicMock(submodule_search_locations=[str(wheel_cb)]),
    }

    def fake_find_spec(name: str):
        return fake_specs.get(name)

    monkeypatch.setattr(_native_loader, "_IS_WINDOWS", False)
    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    dirs = _native_loader._discover_cuda_runtime_dirs()
    assert dirs[0] == wheel_rt_lib
    assert dirs[1] == wheel_cb_lib


def test_cuda_startup_diag_install_classification_glob_hazard_and_cuobjdump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    sys.path.insert(0, str(REPO / "tools" / "validation"))
    import cuda_startup_diag as cdiag

    std = cdiag.classify_cuda_install(
        {
            "zwaan-inference": "0.1.0b6",
            "zwaan-inference-cuda": "0.1.0b6",
            "nvidia-cuda-runtime-cu12": "12.8.90",
            "nvidia-cublas-cu12": "12.8.4.1",
        }
    )
    assert std["install_mode"] == "standard_cuda_extra"

    nodeps = cdiag.classify_cuda_install(
        {
            "zwaan-inference": "0.1.0b6",
            "zwaan-inference-cuda": "0.1.0b6",
            "nvidia-cuda-runtime-cu12": None,
            "nvidia-cublas-cu12": None,
        }
    )
    assert nodeps["install_mode"] == "cuda_plugin_without_cu12_deps"

    cpu = cdiag.classify_cuda_install({"zwaan-inference": "0.1.1a1", "zwaan-inference-cuda": None})
    assert cpu["install_mode"] == "cpu_only"

    mixed_dir = tmp_path / "cuda_mixed"
    mixed_dir.mkdir()
    for base in ("libcudart.so", "libcublasLt.so", "libcublas.so"):
        (mixed_dir / f"{base}.12.8.90").write_bytes(b"")
        (mixed_dir / f"{base}.13.0.1").write_bytes(b"")
    monkeypatch.setattr(_native_loader, "_cuda_plugin_lib_dirs", lambda _d: [])
    monkeypatch.setattr(_native_loader, "_discover_cuda_runtime_dirs", lambda: [mixed_dir])
    disc = cdiag.audit_cuda_discovery()
    assert len(disc["linux_glob_hazards"]) == 3

    arch = cdiag.parse_cuobjdump_arch_summary(
        elf_stdout="ELF file 1: foo.1.sm_86.cubin\nELF file 2: foo.2.sm_89.cubin\n",
        ptx_stdout="PTX file 1: foo.1.sm_75.ptx\nPTX file 2: foo.2.sm_80.ptx\n",
    )
    assert arch["targets"]["sm_75"] == "ptx_only_virtual"
    assert arch["targets"]["sm_80"] == "ptx_only_virtual"
    assert arch["targets"]["sm_86"] == "native_sass_real"
    assert arch["targets"]["sm_89"] == "native_sass_real"
    assert arch["sm75_jit_expected"] is True

    jit = cdiag.summarize_jit_isolation(
        {"files": 0, "bytes": 0},
        {"files": 12, "bytes": 4096},
        {"files": 12, "bytes": 4096},
        {"phases": {"context_create_and_hw_probe": {"wall_ms": 15460.0}, "first_prefill": {"wall_ms": 92500.0}}},
        {"phases": {"context_create_and_hw_probe": {"wall_ms": 340.0}, "first_prefill": {"wall_ms": 1500.0}}},
    )
    assert jit["cache_files_added_cold"] == 12
    assert jit["cache_files_added_warm"] == 0
    assert jit["cold_minus_warm_ctx_create_ms"] == 15120.0
    assert jit["cold_minus_warm_first_prefill_ms"] == 91000.0


def test_cuda_startup_diag_live_cpu_end_to_end() -> None:
    import json
    import subprocess
    import sys

    lib_env = os.environ.get("ZWAAN_NATIVE_ENGINE_LIB", "")
    model_env = os.environ.get("ZWAAN_TEST_MODEL", "")
    if not lib_env or not Path(lib_env).is_file():
        pytest.skip("ZWAAN_NATIVE_ENGINE_LIB not set")
    if not model_env or not Path(model_env).is_file():
        pytest.skip("ZWAAN_TEST_MODEL not set")

    env = os.environ.copy()
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools" / "validation" / "cuda_startup_diag.py"),
            "--model",
            model_env,
            "--n-gpu-layers",
            "0",
            "--n-cpu-moe",
            "1",
            "--n-ctx",
            "128",
            "--n-pp",
            "16",
            "--n-threads",
            "2",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    for phase in ("engine_init", "model_load", "context_create_and_hw_probe", "first_prefill", "steady_prefill"):
        assert phase in data["phases"]
        assert data["phases"][phase]["wall_ms"] >= 0.0
    assert data["first_token_cold"] == data["first_token_steady"]
    assert data["ptx_sass"]["available"] is False

