"""Unit & optional-runtime tests for `zwaan._ext_ffi` (unified libzwaan_native_ext)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pytest

from zwaan import _ext_ffi as ext


def test_missing_ext_library_fails_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZWAAN_NATIVE_EXT_LIB", "/nonexistent/libzwaan_native_ext.so")
    assert ext.is_available() is False
    with pytest.raises(FileNotFoundError):
        ext.load_extension_library()


def test_symbol_count_and_lp64_struct_sizes() -> None:
    assert len(ext.ALL_EXT_SYMBOLS) == 48
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(ext.EncodeParams) == 40
        assert ctypes.sizeof(ext.EncodeInfo) == 56
        assert ctypes.sizeof(ext.EncodeInput) == 56
        assert ctypes.sizeof(ext.EncodeView) == 32
        assert ctypes.sizeof(ext.EncDecParams) == 32
        assert ctypes.sizeof(ext.EncDecInfo) == 64
        assert ctypes.sizeof(ext.EncDecLogitsView) == 32
        assert ctypes.sizeof(ext.DiffusionParams) == 32
        assert ctypes.sizeof(ext.DiffusionInfo) == 48
        assert ctypes.sizeof(ext.DiffusionStepParams) == 56
        assert ctypes.sizeof(ext.DiffusionStepResult) == 16
        assert ctypes.sizeof(ext.MmParams) == 32
        assert ctypes.sizeof(ext.MmInfo) == 112
        assert ctypes.sizeof(ext.MediaDesc) == 48
        assert ctypes.sizeof(ext.MediaEmbdView) == 80
        assert ctypes.sizeof(ext.MixedBatch) == 104
        assert ctypes.sizeof(ext.SpecParams) == 32
        assert ctypes.sizeof(ext.SpecInfo) == 104
        assert ctypes.sizeof(ext.SpecDraftRequest) == 88


def test_live_ext_library_abi_mismatch_when_present() -> None:
    env_lib = os.environ.get("ZWAAN_NATIVE_EXT_LIB", "").strip()
    if not env_lib or not Path(env_lib).is_file():
        pytest.skip("ZWAAN_NATIVE_EXT_LIB not set")
    handle = ext.load_extension_library(env_lib)
    assert handle.abi_versions() == {
        "encode": 1,
        "encdec": 1,
        "diffusion": 1,
        "mm": 1,
        "spec": 1,
    }
    lib = handle.lib
    out = ctypes.c_void_p()

    ep = lib.zwaan_encode_default_params()
    assert ep.struct_size == ctypes.sizeof(ext.EncodeParams)
    ep.struct_size = 4
    assert lib.zwaan_encode_load(b"x.gguf", ctypes.byref(ep), ctypes.byref(out)) == 3
    ep = lib.zwaan_encode_default_params()
    ep.abi_version = 99
    assert lib.zwaan_encode_load(b"x.gguf", ctypes.byref(ep), ctypes.byref(out)) == 3

    dp = lib.zwaan_encdec_default_params()
    dp.abi_version = 99
    assert lib.zwaan_encdec_load(b"x.gguf", ctypes.byref(dp), ctypes.byref(out)) == 3

    fp = lib.zwaan_diffusion_default_params()
    fp.abi_version = 99
    assert lib.zwaan_diffusion_load(b"x.gguf", ctypes.byref(fp), ctypes.byref(out)) == 3

    mp = lib.zwaan_mm_default_params()
    mp.abi_version = 99
    assert lib.zwaan_mm_load(None, b"x.gguf", ctypes.byref(mp), ctypes.byref(out)) == 3

    sp = lib.zwaan_spec_default_params()
    sp.abi_version = 99
    assert lib.zwaan_spec_load(None, b"x.gguf", None, ctypes.byref(sp), ctypes.byref(out)) == 3
