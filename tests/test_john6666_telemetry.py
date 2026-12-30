"""Unit and live-CPU tests for John6666 Section 3 benchmark telemetry upgrades.

Source report:
  https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "bench"))

import john6666_telemetry as jtel  # noqa: E402


def test_missing_telemetry_distinct_from_zero(tmp_path: Path) -> None:
    missing_io = tmp_path / "no_such_io"
    assert jtel.read_proc_self_io_read_bytes(missing_io) is None
    assert jtel.delta_optional_int(None, 100) is None
    assert jtel.delta_optional_int(100, None) is None
    assert jtel.delta_optional_int(200, 100) is None
    assert jtel.delta_optional_int(100, 100) == 0

    missing_freq = tmp_path / "no_freq"
    assert jtel.read_cpu_freq_mhz(missing_freq) is None
    assert jtel.read_cpu_freq_mhz(tmp_path) is None

    fake_io = tmp_path / "io"
    fake_io.write_text("rchar: 12\nread_bytes: 0\n", encoding="utf-8")
    assert jtel.read_proc_self_io_read_bytes(fake_io) == 0


def test_live_proc_self_io_and_mincore_read_only(tmp_path: Path) -> None:
    val = jtel.read_proc_self_io_read_bytes()
    assert val is None or isinstance(val, int)

    f = tmp_path / "sample.bin"
    f.write_bytes(b"A" * 16384)
    mc = jtel.probe_file_mincore_residency([f])
    if sys.platform == "linux":
        assert mc is not None
        assert mc["total_bytes"] == 16384
        assert 0 <= mc["resident_bytes"] <= 16384
        assert len(mc["shards"]) == 1
    else:
        assert mc is None


def test_id_hash_and_percentiles() -> None:
    synth = [100 + ((97 * i + 17) % 49900) for i in range(64)]
    assert jtel.id_hash(synth) == "713de0f31ef2"
    pct = jtel.percentiles_ms([10.0, 20.0, 30.0, 40.0, 50.0])
    assert pct == {"p50_ms": 30.0, "p95_ms": 48.0, "p99_ms": 49.6}
    assert jtel.percentiles_ms([]) == {"p50_ms": None, "p95_ms": None, "p99_ms": None}


def test_classify_zero_read_variance_john6666_block4_r1_vs_r2() -> None:
    # Missing EC/clock telemetry must yield inconclusive, never silently assume 0.
    base_a = {
        "output_token_hash": "f91c3a3a5618",
        "proc_io_read_bytes_decode": 0,
        "decode_tok_s": 18.738,
        "degenerate_repetition": False,
        "prefill_sched_splits": 82,
        "decode_sched_splits": 82,
        "op_offload_switches_trial": 0,
    }
    base_b = {
        **base_a,
        "decode_tok_s": 22.854,
    }
    r_miss = jtel.classify_zero_read_variance(base_a, base_b)
    assert r_miss["classification"] == "inconclusive_missing_telemetry"

    # With EC occupancy delta across reset(), attribute to GPU expert cache state/churn.
    ec_a = {**base_a, "ec_res_start": 400, "ec_trial_hits": 1200, "ec_trial_misses": 1800, "ec_trial_promos_done": 140}
    ec_b = {**base_b, "ec_res_start": 540, "ec_trial_hits": 1600, "ec_trial_misses": 1400, "ec_trial_promos_done": 60}
    r_ec = jtel.classify_zero_read_variance(ec_a, ec_b)
    assert r_ec["classification"] == "gpu_expert_cache_state_or_churn_delta"

    # With identical EC stats and clock shift, attribute to clocks.
    clk_a = {**ec_a, "gpu_clock_sm_mhz": 900.0, "cpu_freq_mhz": 2000.0, "gpu_util_pct": 60.0}
    clk_b = {**ec_a, "decode_tok_s": 22.854, "gpu_clock_sm_mhz": 1590.0, "cpu_freq_mhz": 2000.0, "gpu_util_pct": 60.0}
    r_clk = jtel.classify_zero_read_variance(clk_a, clk_b)
    assert r_clk["classification"] == "clock_or_utilization_shift"

    # Missing read_bytes (None) must stay inconclusive (never treated as 0).
    rb_none = jtel.classify_zero_read_variance({**ec_a, "proc_io_read_bytes_decode": None}, ec_b)
    assert rb_none["classification"] == "inconclusive_missing_telemetry"


def test_z5_native_bench_emits_extended_telemetry_on_cpu() -> None:
    bench_bin = REPO / "build" / "native-cpu" / "z5_native_bench"
    model_env = os.environ.get("ZWAAN_TEST_MODEL", "")
    if not bench_bin.is_file():
        pytest.skip("build/native-cpu/z5_native_bench not built")
    if not model_env or not Path(model_env).is_file():
        pytest.skip("ZWAAN_TEST_MODEL not set")

    env = os.environ.copy()
    env["ZWAAN_BACKEND_DIR"] = str(REPO / "build" / "ggml-cpu" / "bin")
    env["LD_LIBRARY_PATH"] = f"{REPO / 'build' / 'native-cpu' / 'out'}:{REPO / 'build' / 'ggml-cpu' / 'bin'}"
    proc = subprocess.run(
        [
            str(bench_bin),
            "--model", model_env,
            "--mode", "cpu",
            "--ctx", "128",
            "--pp", "16",
            "--gen", "8",
            "--trials", "2",
            "--no-warmup",
            "--emit-per-token-latency",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    assert len(rows) == 2
    for idx, row in enumerate(rows):
        assert isinstance(row["pid"], int) and row["pid"] > 0
        assert row["trial_order"] == idx
        expected_prompt = [100 + ((i * 97 + 17) % (min(row["vocab"], 50000) - 100)) for i in range(16)]
        assert row["input_token_hash"] == jtel.id_hash(expected_prompt)
        assert row["output_token_hash"] == jtel.id_hash(row["gen_tokens"])
        assert len(row["itl_ms"]) == 7
        assert row["gpu_clock_sm_mhz"] is None
        assert row["gpu_util_pct"] is None
        assert row["ec_res_start"] is None
        assert row["ec_trial_hits"] is None
        assert row["ec_trial_misses"] is None
        assert row["ec_trial_promos_done"] is None
        assert row["ec_trial_evictions"] is None
        assert "prefill_sched_splits" in row and row["prefill_sched_splits"] > 0
        assert "decode_sched_splits" in row and row["decode_sched_splits"] > 0
        assert row["proc_io_read_bytes_total"] is None or isinstance(row["proc_io_read_bytes_total"], int)
        assert row["host_page_residency_before_mib"] is None or isinstance(row["host_page_residency_before_mib"], (int, float))
        assert row["host_page_residency_after_mib"] is None or isinstance(row["host_page_residency_after_mib"], (int, float))
        assert "degenerate_repetition" in row and isinstance(row["degenerate_repetition"], bool)
