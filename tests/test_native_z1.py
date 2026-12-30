"""Tests for Z1.0 native sampling and Z1.1 multi-sequence execution in `zwaan.native`."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict, List

import pytest

from zwaan import NativeContext, NativeEngine, NativeEngineError, SamplingParams
from zwaan.native import _BatchView, _SamplingExParams


def test_ctypes_layouts_match_z1_abi() -> None:
    assert ctypes.sizeof(_BatchView) == 48
    assert ctypes.sizeof(_SamplingExParams) == 80
    sp = SamplingParams()
    assert sp.temperature == 0.0
    assert sp.seed == 42


def test_python_stream_stop_sequences_and_utf8_split_unit() -> None:
    """Verify streaming delegates UTF-8 + stop holdback to sibling Rust filter (or fake stub)."""
    from zwaan._native_loader import _load_sibling_core_lib, native_library_path

    class FakeModel:
        def __init__(self, pieces: Dict[int, bytes], eog: int = 999) -> None:
            self._pieces = pieces
            self._eog = eog

        def is_eog(self, tok: int) -> bool:
            return tok == self._eog

        def token_to_bytes(self, tok: int) -> bytes:
            return self._pieces.get(tok, b"")

    class FakeLib:
        pass

    class _FakeCoreFilter:
        def __init__(self) -> None:
            self._handles: Dict[int, Dict[str, object]] = {}
            self._next_id = 1
            self.destroyed = 0

        def _buf(self, data: bytes):
            if not data:
                return ctypes.c_void_p(0), ctypes.c_size_t(0)
            arr = ctypes.create_string_buffer(data, len(data))
            return ctypes.c_void_p(ctypes.addressof(arr)), ctypes.c_size_t(len(data))

        def zwaan_internal_stream_filter_create(self, c_stops, c_lens, n_stops):
            stops = [ctypes.string_at(c_stops[i], int(c_lens[i])).decode("utf-8") for i in range(int(n_stops))]
            hid = self._next_id
            self._next_id += 1
            self._handles[hid] = {"stops": stops, "buf": b"", "stopped": False, "keep": None}
            return hid

        def zwaan_internal_stream_filter_push(self, hid, data, length, out_ptr, out_len, out_stopped):
            st = self._handles[hid]
            if data and length:
                st["buf"] = st["buf"] + data[: int(length)]  # type: ignore[operator]
            raw: bytes = st["buf"]  # type: ignore[assignment]
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                text = raw[: exc.start].decode("utf-8")
                st["buf"] = raw[exc.start :]
            else:
                st["buf"] = b""
            prev = str(st.get("text", "")) + text
            for s in st["stops"]:  # type: ignore[attr-defined]
                idx = prev.find(s)
                if idx >= 0:
                    emit = prev[:idx].encode("utf-8")
                    st["stopped"] = True
                    st["text"] = ""
                    buf = ctypes.create_string_buffer(emit, len(emit)) if emit else None
                    st["keep"] = buf
                    out_ptr._obj.value = ctypes.addressof(buf) if buf else 0
                    out_len._obj.value = len(emit)
                    out_stopped._obj.value = 1
                    return 0
            hold = max(
                (k for s in st["stops"] for k in range(1, min(len(prev), len(s) - 1) + 1) if prev.endswith(s[:k])),  # type: ignore[attr-defined]
                default=0,
            )
            emit_str = prev[: len(prev) - hold]
            st["text"] = prev[len(prev) - hold :]
            emit = emit_str.encode("utf-8")
            buf = ctypes.create_string_buffer(emit, len(emit)) if emit else None
            st["keep"] = buf
            out_ptr._obj.value = ctypes.addressof(buf) if buf else 0
            out_len._obj.value = len(emit)
            out_stopped._obj.value = 0
            return 0

        def zwaan_internal_stream_filter_finish(self, hid, out_ptr, out_len, out_stopped):
            st = self._handles[hid]
            emit = b"" if st["stopped"] else str(st.get("text", "")).encode("utf-8")
            buf = ctypes.create_string_buffer(emit, len(emit)) if emit else None
            st["keep"] = buf
            out_ptr._obj.value = ctypes.addressof(buf) if buf else 0
            out_len._obj.value = len(emit)
            out_stopped._obj.value = 1 if st["stopped"] else 0
            return 0

        def zwaan_internal_stream_filter_destroy(self, hid):
            self._handles.pop(hid, None)
            self.destroyed += 1

    eng_path = native_library_path()
    live_core = _load_sibling_core_lib(eng_path) if eng_path is not None and eng_path.is_file() else None
    fake_core = None if live_core is not None else _FakeCoreFilter()
    core_lib = live_core if live_core is not None else fake_core

    seq_out = [1, 2, 3, 4, 5]

    class StubCtx(NativeContext):
        def __init__(self, core) -> None:
            self._model = FakeModel(
                {
                    1: b"Mer",
                    2: b"\xc4",     # lead byte of UTF-8 'ğ'
                    3: b"\x9fhaba ", # trail byte + 'haba '
                    4: b"<ST",       # strict prefix of '<STOP>'
                    5: b"AR>!",      # false stop -> should flush '<STAR>!'
                }
            )
            self._lib = FakeLib()
            self._core_lib = core
            self._handle = ctypes.c_void_p()
            self._idx = 0
            self.prefills: List[int] = []
            self.decodes: List[int] = []

        def prefill(self, tokens, *, pos_start=0, seq_id=0, compute_last_logits=True):
            self.prefills = list(tokens)

        def decode(self, token, *, pos, seq_id=0, compute_logits=True):
            self.decodes.append(token)

        def sample_next(self, sampling=None, *, output_index=-1, recent_tokens=()):
            tok = seq_out[self._idx]
            self._idx += 1
            return tok

    # Missing sibling libzwaan_native_core must fail cleanly instead of falling back silently.
    no_core_ctx = StubCtx(None)
    with pytest.raises(NativeEngineError, match="libzwaan_native_core"):
        list(no_core_ctx.generate_tokens_stream([10], max_tokens=1))

    ctx = StubCtx(core_lib)
    chunks = list(
        ctx.generate_tokens_stream(
            [10],
            max_tokens=5,
            sampling=SamplingParams(stop_sequences=("<STOP>",)),
        )
    )
    assert chunks == ["Mer", "ğhaba ", "<STAR>!"]

    # Now verify true stop sequence truncates cleanly before stop string
    seq_out2 = [1, 2, 3]
    ctx2 = StubCtx(core_lib)
    ctx2._model = FakeModel({1: b"abc ", 2: b"<ST", 3: b"OP>extra"})
    ctx2.sample_next = lambda *a, **k: seq_out2.pop(0)  # type: ignore[method-assign]
    text = "".join(
        ctx2.generate_tokens_stream(
            [10],
            max_tokens=3,
            sampling=SamplingParams(stop_sequences=("<STOP>",)),
        )
    )
    assert text == "abc "
    if fake_core is not None:
        assert fake_core.destroyed == 2


def _live_model_and_lib():
    lib = os.environ.get("ZWAAN_NATIVE_ENGINE_LIB")
    model = os.environ.get("ZWAAN_TEST_MODEL")
    if not lib or not model or not Path(lib).exists() or not Path(model).exists():
        pytest.skip("Set ZWAAN_NATIVE_ENGINE_LIB and ZWAAN_TEST_MODEL to run live Python Z1 tests")
    return lib, model


def test_live_python_z1_sampling_and_multi_sequence() -> None:
    lib, model_path = _live_model_and_lib()
    with NativeEngine(library_path=lib, quiet_logs=True) as eng:
        with eng.load_model(model_path, n_gpu_layers=0) as model:
            prompt_a = "Explain in one clear sentence why memory bandwidth limits LLM token generation:"
            toks_a = model.tokenize(prompt_a, add_special=True, parse_special=False)

            with model.create_context(n_ctx=256, n_ubatch=128, n_seq_max=3, kv_offload=False) as ctx:
                # Z1.0 invalid parameter validation
                ctx.prefill(toks_a, pos_start=0, compute_last_logits=True)
                with pytest.raises(NativeEngineError):
                    ctx.sample_next(SamplingParams(temperature=-0.2))

                # Z1.0 stochastic seed reproducibility & reset
                st_cfg = SamplingParams(temperature=0.8, top_k=40, top_p=0.95, min_p=0.02, seed=2026)
                ctx.seq_set_seed(0, 2026)
                first = ctx.sample_next(st_cfg, recent_tokens=toks_a)
                ctx.seq_set_seed(0, 2026)
                second = ctx.sample_next(st_cfg, recent_tokens=toks_a)
                assert first == second

                # Z1.0 high penalty suppresses greedy token 330
                assert ctx.sample_greedy() == 330
                pen_cfg = SamplingParams(temperature=0.0, frequency_penalty=50.0, presence_penalty=50.0, repeat_last_n=4)
                assert ctx.sample_next(pen_cfg, recent_tokens=[330, 330]) != 330

                # Z1.1 multi-sequence lifecycle + batched parity
                s1 = ctx.seq_create()
                assert s1 == 1
                toks_b = model.tokenize("Count three prime numbers:", add_special=True, parse_special=False)
                ctx.prefill(toks_b, pos_start=0, seq_id=s1, compute_last_logits=True)
                ref_b0 = ctx.sample_greedy()
                ctx.seq_reset(s1)
                ctx.seq_reset(0)

                b_toks = toks_a + toks_b
                b_pos = list(range(len(toks_a))) + list(range(len(toks_b)))
                b_seqs = [0] * len(toks_a) + [s1] * len(toks_b)
                b_mask = [0] * (len(toks_a) - 1) + [1] + [0] * (len(toks_b) - 1) + [1]
                ctx.eval_batch(b_toks, b_pos, seq_ids=b_seqs, logits_mask=b_mask)
                assert ctx.sample_greedy(output_index=0) == 330
                assert ctx.sample_greedy(output_index=1) == ref_b0

                ctx.kv_rollback(len(toks_a) - 1, seq_id=0)
                assert ctx.kv_pos_max(0) == len(toks_a) - 2
                assert ctx.kv_pos_max(s1) == len(toks_b) - 1

                ctx.seq_destroy(s1)
                assert ctx.seq_create() == 1

            # Streaming stop sequence + stop token end-to-end
            out = model.generate(
                "Count from 1 to 10 separated by commas:",
                max_tokens=32,
                n_ctx=256,
                kv_type="f16",
                sampling=SamplingParams(temperature=0.0, stop_sequences=(", 4",)),
            )
            assert ", 4" not in out
            assert len(out) > 0
