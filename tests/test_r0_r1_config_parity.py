"""ABI layout parity & live config semantics checks for `zwaan._native_abi` (LP64)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pytest

from zwaan import _native_abi as abi
from zwaan.native import NativeEngine, NativeEngineError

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


class _ZwaanInternalPolicyV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("policy_source", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("ple_cache_bytes", ctypes.c_uint64),
        ("glm_rust_max_slab_bytes", ctypes.c_uint64),
        ("glm_rust_init_ec_slots", ctypes.c_uint32),
        ("glm_rust_max_kv_blocks", ctypes.c_uint32),
        ("cpu_tp_poll", ctypes.c_int32),
        ("routing_ring_cap", ctypes.c_uint32),
        ("glm_kv_reserve_min_chunks", ctypes.c_uint32),
        ("glm_borrow_quantum", ctypes.c_uint32),
        ("glm_has_rust_budget_plan", ctypes.c_uint8),
        ("rust_admission_evaluated", ctypes.c_uint8),
        ("rust_p3_plan_kind", ctypes.c_int8),
        ("rust_op_offload_decided", ctypes.c_uint8),
        ("rust_d11_action", ctypes.c_uint8),
        ("disable_metal", ctypes.c_uint8),
        ("draft_ngl_zero", ctypes.c_uint8),
        ("glm_elastic", ctypes.c_uint8),
        ("hybrid_split_disable", ctypes.c_uint8),
        ("kv_rot_disable", ctypes.c_uint8),
        ("mixed_kv_dtype_mode", ctypes.c_uint8),
        ("native_gpu_argmax_disable", ctypes.c_uint8),
        ("parity_trace_layers", ctypes.c_uint8),
        ("phase_timers", ctypes.c_uint8),
        ("pin_p_cores_mode", ctypes.c_uint8),
        ("ple_o_direct", ctypes.c_uint8),
        ("quiet_logs", ctypes.c_uint8),
        ("recr_d2d_backup_disable", ctypes.c_uint8),
        ("repack_trace", ctypes.c_uint8),
        ("routing_trace", ctypes.c_uint8),
        ("split_timers", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8 * 3),
        ("backend_dir", ctypes.c_char * 512),
        ("device_backend", ctypes.c_char * 64),
        ("device_pci_bus_id", ctypes.c_char * 64),
        ("expert_cache_mode", ctypes.c_char * 32),
        ("expert_cache_slots_raw", ctypes.c_char * 32),
        ("cpu_repack_raw", ctypes.c_char * 32),
        ("ple_cont", ctypes.c_char * 16),
        ("ple_storage", ctypes.c_char * 16),
        ("sched_op_offload", ctypes.c_char * 16),
    ]


def test_native_abi_struct_sizes_match_lp64_c_and_rust() -> None:
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return
    assert len(EXPECTED_LP64_SIZES) == 15
    for cls, expected in EXPECTED_LP64_SIZES.items():
        actual = ctypes.sizeof(cls)
        assert actual == expected, f"{cls.__name__}: expected {expected}, got {actual}"
    assert ctypes.sizeof(_ZwaanInternalPolicyV1) == 864


def test_live_python_ctypes_policy_abi_and_invalid_backend_semantics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    eng_lib_env = os.environ.get("ZWAAN_NATIVE_ENGINE_LIB", "").strip()
    if not eng_lib_env or not Path(eng_lib_env).is_file():
        pytest.skip("ZWAAN_NATIVE_ENGINE_LIB not set")
    eng_path = Path(eng_lib_env)
    core_path = eng_path.parent / "libzwaan_native_core.so"
    if not core_path.is_file():
        pytest.skip("sibling libzwaan_native_core.so not present")

    core = ctypes.CDLL(str(core_path))
    core.zwaan_internal_policy_defaults.restype = _ZwaanInternalPolicyV1
    core.zwaan_internal_policy_push_thread.argtypes = [ctypes.POINTER(_ZwaanInternalPolicyV1)]
    core.zwaan_internal_policy_push_thread.restype = ctypes.c_int32
    core.zwaan_internal_policy_pop_thread.restype = ctypes.c_int32
    core.zwaan_internal_policy_resolve_effective.argtypes = [ctypes.POINTER(_ZwaanInternalPolicyV1)]
    core.zwaan_internal_policy_resolve_effective.restype = ctypes.c_int32

    monkeypatch.setenv("ZWAAN_DEVICE_BACKEND", "bogus_backend_r1")
    monkeypatch.setenv("ZWAAN_CPU_TP_POLL", "17")
    eff = core.zwaan_internal_policy_defaults()
    assert core.zwaan_internal_policy_resolve_effective(ctypes.byref(eff)) == 0
    assert eff.policy_source == 1
    assert eff.cpu_tp_poll == 17
    assert eff.device_backend == b"bogus_backend_r1"

    # Push/pop round-trip overrides env on the current thread and restores it on pop.
    override = core.zwaan_internal_policy_defaults()
    override.policy_source = 1
    override.cpu_tp_poll = 23
    override.device_backend = b"invalid_from_frame"
    assert core.zwaan_internal_policy_push_thread(ctypes.byref(override)) == 0
    try:
        eff2 = core.zwaan_internal_policy_defaults()
        assert core.zwaan_internal_policy_resolve_effective(ctypes.byref(eff2)) == 0
        assert eff2.policy_source == 1
        assert eff2.cpu_tp_poll == 23
        assert eff2.device_backend == b"invalid_from_frame"

        fake_model = tmp_path / "missing.gguf"
        fake_model.write_bytes(b"")
        with NativeEngine(library_path=eng_path) as eng:
            with pytest.raises(NativeEngineError) as exc_info:
                eng.load_model(fake_model, n_gpu_layers=1)
            assert exc_info.value.status == 1  # ZWAAN_STATUS_INVALID_ARGUMENT
            assert "invalid_from_frame" in str(exc_info.value)
    finally:
        assert core.zwaan_internal_policy_pop_thread() == 0

    eff3 = core.zwaan_internal_policy_defaults()
    assert core.zwaan_internal_policy_resolve_effective(ctypes.byref(eff3)) == 0
    assert eff3.policy_source == 1
    assert eff3.cpu_tp_poll == 17
    assert eff3.device_backend == b"bogus_backend_r1"
