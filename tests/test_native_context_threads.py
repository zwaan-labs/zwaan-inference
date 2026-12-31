"""Unit tests for NativeModel.create_context n_threads / n_threads_batch handling (O9)."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import pytest

from zwaan.native import NativeModel


class _FakeContextParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_int32),
        ("n_batch", ctypes.c_int32),
        ("n_ubatch", ctypes.c_int32),
        ("n_seq_max", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("kv_offload", ctypes.c_bool),
        ("flash_attn", ctypes.c_bool),
        ("kv_type_k", ctypes.c_int32),
        ("kv_type_v", ctypes.c_int32),
    ]


def _make_fake_model():
    captured = {}

    def _create(_handle, params_ptr, out_ptr):
        p = params_ptr._obj
        captured["n_threads"] = p.n_threads
        captured["n_threads_batch"] = p.n_threads_batch
        out_ptr._obj.value = 0x1234
        return 0

    lib = SimpleNamespace(
        zwaan_context_default_params=lambda: _FakeContextParams(),
        zwaan_context_create=_create,
        zwaan_context_free=lambda _h: None,
    )
    model = NativeModel.__new__(NativeModel)
    model._lib = lib
    model._core_lib = None
    model._handle = ctypes.c_void_p(0x100)
    return model, captured


def test_default_threads_preserve_legacy_cap_and_mirror_batch():
    model, captured = _make_fake_model()
    with model.create_context(n_ctx=128):
        pass
    assert 1 <= captured["n_threads"] <= 4
    assert captured["n_threads_batch"] == captured["n_threads"]


def test_asymmetric_n_threads_and_n_threads_batch():
    model, captured = _make_fake_model()
    with model.create_context(n_ctx=128, n_threads=4, n_threads_batch=8):
        pass
    assert captured["n_threads"] == 4
    assert captured["n_threads_batch"] == 8


def test_explicit_zero_passes_through_for_native_auto_policy():
    model, captured = _make_fake_model()
    with model.create_context(n_ctx=128, n_threads=0):
        pass
    assert captured["n_threads"] == 0
    assert captured["n_threads_batch"] == 0

    with model.create_context(n_ctx=128, n_threads=4, n_threads_batch=0):
        pass
    assert captured["n_threads"] == 4
    assert captured["n_threads_batch"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_threads": -1},
        {"n_threads": 2, "n_threads_batch": -3},
    ],
)
def test_negative_threads_raise_value_error(kwargs):
    model, _ = _make_fake_model()
    with pytest.raises(ValueError):
        model.create_context(n_ctx=128, **kwargs)


def test_generate_and_generate_stream_forward_n_threads_batch():
    model, _ = _make_fake_model()
    seen = {}

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def generate_tokens_stream(self, _tokens, *, max_tokens, sampling):
            yield "ok"

    def _fake_create_context(**kwargs):
        seen.update(kwargs)
        return _DummyCtx()

    model.tokenize = lambda _prompt, **_kw: [1, 2, 3]
    model.create_context = _fake_create_context

    out = model.generate("hi", n_threads=4, n_threads_batch=8, max_tokens=4)
    assert out == "ok"
    assert seen["n_threads"] == 4
    assert seen["n_threads_batch"] == 8
