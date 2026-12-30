"""Unit tests for O4 reusable recent_tokens sampling buffer and fast penalty skip."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

from zwaan.native import NativeContext, SamplingParams


class _FakeSamplingParams(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("repeat_last_n", ctypes.c_int32),
        ("seed", ctypes.c_uint32),
    ]


class _FakeSamplingExParams(ctypes.Structure):
    _fields_ = [
        ("base", _FakeSamplingParams),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("stop_tokens", ctypes.POINTER(ctypes.c_int32)),
        ("n_stop_tokens", ctypes.c_size_t),
    ]


class _FakeLib:
    def __init__(self, script_tokens: list[int]) -> None:
        self._tokens = list(script_tokens)
        self.calls: list[tuple[str, list[int] | None, int]] = []

    def zwaan_sampling_default_params(self) -> _FakeSamplingParams:
        return _FakeSamplingParams(temperature=0.0, top_k=40, top_p=0.95, min_p=0.0, repeat_penalty=1.0, repeat_last_n=64, seed=42)

    def zwaan_sampling_ex_default_params(self) -> _FakeSamplingExParams:
        return _FakeSamplingExParams(base=self.zwaan_sampling_default_params())

    def zwaan_sample_next(self, _h, _oi, _sp, recent_ptr, n_recent, out_ptr) -> int:
        vals = [int(recent_ptr[i]) for i in range(n_recent)] if recent_ptr and n_recent > 0 else None
        self.calls.append(("base", vals, int(n_recent)))
        out_ptr._obj.value = self._tokens.pop(0)
        return 0

    def zwaan_sample_next_ex(self, _h, _oi, _ex, recent_ptr, n_recent, out_ptr) -> int:
        vals = [int(recent_ptr[i]) for i in range(n_recent)] if recent_ptr and n_recent > 0 else None
        self.calls.append(("ex", vals, int(n_recent)))
        out_ptr._obj.value = self._tokens.pop(0)
        return 0

    def zwaan_eval_prefill(self, *_args) -> int:
        return 0

    def zwaan_eval_decode(self, *_args) -> int:
        return 0


class _FakeStreamFilter:
    def __init__(self, _core: object, _stops: list[str]) -> None:
        pass

    def push(self, data: bytes) -> tuple[str, bool]:
        return (data.decode("utf-8"), False)

    def finish(self) -> tuple[str, bool]:
        return ("", False)

    def close(self) -> None:
        pass


def _make_ctx(script_tokens: list[int]) -> tuple[NativeContext, _FakeLib]:
    lib = _FakeLib(script_tokens)
    model = SimpleNamespace(
        _lib=lib,
        _core_lib=object(),
        is_eog=lambda t: t == 999,
        token_to_bytes=lambda t: f"{t},".encode("utf-8"),
    )
    return NativeContext(model, ctypes.c_void_p(1)), lib  # type: ignore[arg-type]


def test_inactive_penalties_skip_recent_tokens_copy() -> None:
    ctx, lib = _make_ctx([10, 11])
    assert ctx.sample_next(SamplingParams(temperature=0.0), recent_tokens=list(range(2000))) == 10
    assert lib.calls[-1] == ("base", None, 0)
    assert ctx._recent_buf is None

    assert ctx.sample_next(SamplingParams(repeat_penalty=1.2, repeat_last_n=0), recent_tokens=[1, 2, 3]) == 11
    assert lib.calls[-1] == ("base", None, 0)
    assert ctx._recent_buf is None


def test_active_penalties_slice_window_and_reuse_buffer() -> None:
    ctx, lib = _make_ctx([20, 21, 22])
    cfg = SamplingParams(repeat_penalty=1.1, repeat_last_n=3)
    assert ctx.sample_next(cfg, recent_tokens=[1, 2, 3, 4, 5]) == 20
    assert lib.calls[-1] == ("base", [3, 4, 5], 3)
    buf_id = id(ctx._recent_buf)

    assert ctx.sample_next(cfg, recent_tokens=(9, 8, 7, 6)) == 21
    assert lib.calls[-1] == ("base", [8, 7, 6], 3)
    assert id(ctx._recent_buf) == buf_id

    cfg_ex = SamplingParams(frequency_penalty=0.3, repeat_last_n=-1)
    assert ctx.sample_next(cfg_ex, recent_tokens=[4, 5, 6, 7]) == 22
    assert lib.calls[-1] == ("ex", [4, 5, 6, 7], 4)
    assert id(ctx._recent_buf) == buf_id


def test_generate_tokens_stream_window_and_growth(monkeypatch) -> None:
    import zwaan.native as mod

    monkeypatch.setattr(mod, "_NativeStreamFilter", _FakeStreamFilter)

    ctx, lib = _make_ctx([101, 102, 103, 104, 105])
    out = "".join(ctx.generate_tokens_stream([1, 2, 3], max_tokens=5, sampling=SamplingParams(temperature=0.0)))
    assert out == "101,102,103,104,105,"
    assert all(c == ("base", None, 0) for c in lib.calls)

    ctx2, lib2 = _make_ctx([10, 11, 12, 13, 14])
    cfg = SamplingParams(presence_penalty=0.5, repeat_last_n=3)
    out2 = "".join(ctx2.generate_tokens_stream([1, 2], max_tokens=5, sampling=cfg))
    assert out2 == "10,11,12,13,14,"
    assert [c[1] for c in lib2.calls] == [
        [1, 2],
        [1, 2, 10],
        [2, 10, 11],
        [10, 11, 12],
        [11, 12, 13],
    ]

    ctx3, lib3 = _make_ctx([7, 8, 9, 999])
    cfg_all = SamplingParams(repeat_penalty=1.1, repeat_last_n=-1)
    out3 = "".join(ctx3.generate_tokens_stream([1, 2], max_tokens=10, sampling=cfg_all))
    assert out3 == "7,8,9,"
    assert [c[1] for c in lib3.calls] == [
        [1, 2],
        [1, 2, 7],
        [1, 2, 7, 8],
        [1, 2, 7, 8, 9],
    ]
