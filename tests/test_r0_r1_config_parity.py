"""ABI layout parity checks for `zwaan._native_abi` (LP64)."""

from __future__ import annotations

import ctypes

from zwaan import _native_abi as abi

EXPECTED_LP64_SIZES = {
    abi._EngineParams: 12,
    abi._EngineCapabilities: 112,
    abi._DeviceInfo: 200,
    abi._ModelParams: 56,
    abi._ModelInfo: 120,
    abi._ContextParams: 104,
    abi._BatchView: 48,
    abi._LogitsView: 32,
    abi._SamplingParams: 40,
    abi._SamplingExParams: 80,
    abi._ChatMessage: 16,
    abi._Telemetry: 120,
    abi._PagedKvParams: 48,
    abi._PagedKvStats: 160,
    abi._ExecStats: 112,
}


def test_native_abi_struct_sizes_match_lp64_c_and_rust() -> None:
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return
    assert len(EXPECTED_LP64_SIZES) == 15
    for cls, expected in EXPECTED_LP64_SIZES.items():
        actual = ctypes.sizeof(cls)
        assert actual == expected, f"{cls.__name__}: expected {expected}, got {actual}"
