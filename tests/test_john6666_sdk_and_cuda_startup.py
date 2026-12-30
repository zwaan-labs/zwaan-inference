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

