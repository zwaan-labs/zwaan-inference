"""R2c parity tests for canonical Rust PCG32 sampling and streaming UTF-8 stop filtering."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Dict, List

import pytest

from zwaan import NativeContext, SamplingParams
from zwaan._native_loader import _load_sibling_core_lib


class _CSamplingConfig(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("repeat_last_n", ctypes.c_int32),
        ("seed", ctypes.c_uint32),
    ]


def _load_core():
    eng_env = os.environ.get("ZWAAN_NATIVE_ENGINE_LIB", "").strip()
    if not eng_env or not Path(eng_env).is_file():
        pytest.skip("ZWAAN_NATIVE_ENGINE_LIB not set")
    core = _load_sibling_core_lib(eng_env)
    if core is None:
        pytest.skip("sibling libzwaan_native_core not present")
    core.zwaan_internal_pcg32_seed.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    core.zwaan_internal_pcg32_seed.restype = None
    core.zwaan_internal_pcg32_next_u32.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    core.zwaan_internal_pcg32_next_u32.restype = ctypes.c_uint32
    core.zwaan_internal_sample_logits.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(_CSamplingConfig),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    core.zwaan_internal_sample_logits.restype = ctypes.c_int32
    return core


def _py_pcg32_seq(seed: int, stream: int, count: int) -> List[int]:
    mask64 = (1 << 64) - 1
    mask32 = (1 << 32) - 1
    inc = ((stream << 1) | 1) & mask64
    state = 0

    def next_u32() -> int:
        nonlocal state
        old = state
        state = (old * 6364136223846793005 + inc) & mask64
        xorshifted = (((old >> 18) ^ old) >> 27) & mask32
        rot = (old >> 59) & 31
        return ((xorshifted >> rot) | (xorshifted << ((-rot) & 31))) & mask32

    next_u32()
    state = (state + seed) & mask64
    next_u32()
    return [next_u32() for _ in range(count)]


def test_sampling_config_layout_size() -> None:
    assert ctypes.sizeof(_CSamplingConfig) == 36


def test_live_rust_core_pcg32_and_sample_logits_parity() -> None:
    core = _load_core()
    st = ctypes.c_uint64(0)
    inc = ctypes.c_uint64(0)
    core.zwaan_internal_pcg32_seed(ctypes.byref(st), ctypes.byref(inc), 12345, 1)
    got = [int(core.zwaan_internal_pcg32_next_u32(ctypes.byref(st), ctypes.byref(inc))) for _ in range(16)]
    assert got == _py_pcg32_seq(12345, 1, 16)

    def sample(logits: List[float], cfg: _CSamplingConfig, recent: List[int] = (), seed: int = 42):
        arr = (ctypes.c_float * len(logits))(*logits)
        rec = (ctypes.c_int32 * len(recent))(*recent) if recent else None
        s = ctypes.c_uint64(0)
        i = ctypes.c_uint64(0)
        core.zwaan_internal_pcg32_seed(ctypes.byref(s), ctypes.byref(i), seed, 1)
        out = ctypes.c_int32(-1)
        err = ctypes.create_string_buffer(256)
        rc = int(
            core.zwaan_internal_sample_logits(
                arr, len(logits), ctypes.byref(cfg), rec, len(recent),
                ctypes.byref(s), ctypes.byref(i), None, ctypes.byref(out), err, len(err),
            )
        )
        return rc, int(out.value), err.value.decode("utf-8", "replace")

    greedy = _CSamplingConfig(0.0, 40, 0.95, 0.0, 1.0, 0.0, 0.0, 64, 42)
    assert sample([1.0, 3.5, 2.0, 3.5, 0.5], greedy)[:2] == (0, 1)
    assert sample([-0.0, 0.0, -1.0], greedy)[:2] == (0, 0)

    stoch_tie = _CSamplingConfig(1.0, 2, 0.5, 0.0, 1.0, 0.0, 0.0, 64, 42)
    assert sample([-0.0, 0.0, -1.0], stoch_tie)[:2] == (0, 0)

    pinf_rc, _, pinf_err = sample([1.0, math.inf, 2.0], greedy)
    assert pinf_rc != 0 and "+inf" in pinf_err

    stoch = _CSamplingConfig(0.8, 4, 0.9, 0.0, 1.0, 0.0, 0.0, 64, 42)
    assert sample([math.nan, -math.inf, -2.5, -math.inf], stoch)[:2] == (0, 2)

    rp_once = _CSamplingConfig(0.0, 40, 0.95, 0.0, 1.05, 0.0, 0.0, 8, 42)
    assert sample([2.0, 1.8, 1.0], rp_once, [0, 0, 0])[:2] == (0, 0)
    fp = _CSamplingConfig(0.0, 40, 0.95, 0.0, 1.0, 0.2, 0.0, 8, 42)
    assert sample([2.0, 1.8, 1.0], fp, [0, 0, 0])[:2] == (0, 1)
    pp = _CSamplingConfig(0.0, 40, 0.95, 0.0, 1.0, 0.0, 0.5, 8, 42)
    assert sample([2.0, 1.8, 1.0], pp, [0, 0, 0])[:2] == (0, 1)


def test_live_rust_core_python_stream_filter_edge_cases() -> None:
    core = _load_core()

    class StubModel:
        def __init__(self, pieces: Dict[int, bytes]) -> None:
            self._pieces = pieces

        def is_eog(self, tok: int) -> bool:
            return tok == 999

        def token_to_bytes(self, tok: int) -> bytes:
            return self._pieces.get(tok, b"")

    def run_stream(pieces: Dict[int, bytes], seq: List[int], stops=()):
        class StubCtx(NativeContext):
            def __init__(self) -> None:
                self._model = StubModel(pieces)
                self._lib = object()
                self._core_lib = core
                self._handle = ctypes.c_void_p()
                self._seq = list(seq)

            def prefill(self, tokens, *, pos_start=0, seq_id=0, compute_last_logits=True):
                pass

            def decode(self, token, *, pos, seq_id=0, compute_logits=True):
                pass

            def sample_next(self, sampling=None, *, output_index=-1, recent_tokens=()):
                return self._seq.pop(0)

        return list(
            StubCtx().generate_tokens_stream(
                [1], max_tokens=len(seq), sampling=SamplingParams(stop_sequences=tuple(stops))
            )
        )

    # 2/3/4-byte UTF-8 splits + invalid UTF-8 replacement
    assert "".join(
        run_stream({1: b"\xC4", 2: b"\x9F", 3: b"\xE2\x82", 4: b"\xAC", 5: b"\xF0\x9F", 6: b"\x9A\x80", 7: b"!\xFF?"}, [1, 2, 3, 4, 5, 6, 7])
    ) == "ğ€🚀!\uFFFD?"

    # Overlapping stops pick earliest start then longest match
    assert "".join(run_stream({1: b"aST", 2: b"OPb"}, [1, 2], stops=("ST", "STOP", "X"))) == "a"

    # False-alarm prefix flushes at EOF
    assert "".join(run_stream({1: b"hi\nU", 2: b"ser"}, [1, 2], stops=("\nUser:",))) == "hi\nUser"

    # Stop completed during finish() flush is suppressed
    assert "".join(run_stream({1: b"hi\xC4"}, [1], stops=("\uFFFD",))) == "hi"

    # Empty stops bypasses native stream filter FFI completely while keeping UTF-8 replacement parity.
    class FailIfCalledCore:
        def __getattr__(self, name: str):
            raise AssertionError(f"unexpected native stream filter call: {name}")

    class NoStopCtx(NativeContext):
        def __init__(self, pieces: Dict[int, bytes], seq: List[int]) -> None:
            self._model = StubModel(pieces)
            self._lib = object()
            self._core_lib = FailIfCalledCore()
            self._handle = ctypes.c_void_p()
            self._seq = list(seq)

        def prefill(self, tokens, *, pos_start=0, seq_id=0, compute_last_logits=True):
            pass

        def decode(self, token, *, pos, seq_id=0, compute_logits=True):
            pass

        def sample_next(self, sampling=None, *, output_index=-1, recent_tokens=()):
            return self._seq.pop(0)

    assert "".join(
        NoStopCtx({1: b"\xC4", 2: b"\x9F", 3: b"\xF0\x9F", 4: b"\x9A\x80", 5: b"!\xFF\xC4"}, [1, 2, 3, 4, 5]).generate_tokens_stream(
            [1], max_tokens=5, sampling=SamplingParams(stop_sequences=("",))
        )
    ) == "ğ🚀!\uFFFD\uFFFD"
