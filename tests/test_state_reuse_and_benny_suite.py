"""Unit tests for #39 dense + hybrid/recurrent long-context state-reuse suite."""

from __future__ import annotations

import pytest

from tools.bench.state_reuse_and_benny_suite import (
    CONTEXT_TIERS,
    build_benny_4way_plan,
    build_state_reuse_matrix_plan,
    compute_amortized_reuse_economics,
    evaluate_state_compatibility_matrix,
)


def test_dense_and_hybrid_state_reuse_matrix_tiers() -> None:
    dense = build_state_reuse_matrix_plan("dense-0.5b", 12288, 3784.0, 330.0)
    assert [r["n_ctx"] for r in dense] == list(CONTEXT_TIERS)
    assert all(r["architecture"] == "dense" and r["est_recurrent_state_mib"] == 0.0 for r in dense)

    hybrid = build_state_reuse_matrix_plan(
        "hybrid-moe",
        8192,
        1024.0,
        512.0,
        vram_reserve_mib=128.0,
        architecture="hybrid",
        recurrent_state_mib=256.0,
    )
    assert [r["n_ctx"] for r in hybrid] == list(CONTEXT_TIERS)
    assert all(r["est_recurrent_state_mib"] == 256.0 for r in hybrid)
    assert all(r["est_total_state_mib"] == pytest.approx(r["est_kv_mib"] + 256.0, abs=0.02) for r in hybrid)
    assert hybrid[0]["status"] == "PLANNED"
    assert hybrid[-1]["status"] == "HARDWARE_BLOCKED"
    assert "hybrid_recurrent_checkpoint_restore" in hybrid[0]["workloads"]
    assert "hybrid_partial_doc_recurrent_replay" in hybrid[0]["workloads"]

    with pytest.raises(ValueError, match="unsupported architecture"):
        build_state_reuse_matrix_plan("bad", 1024, 2048.0, 100.0, architecture="cnn")
    with pytest.raises(ValueError, match="recurrent_state_mib"):
        build_state_reuse_matrix_plan("bad", 1024, 2048.0, 100.0, architecture="hybrid", recurrent_state_mib=-1.0)


def test_compatibility_boundary_matrix_and_economics() -> None:
    compat = evaluate_state_compatibility_matrix()
    by_name = {row["transition"]: row["expected"] for row in compat}
    assert by_name["gpu_to_host_same_layout_checksum_verified"] == "COMPATIBLE"
    assert by_name["host_to_gpu_same_layout_checksum_verified"] == "COMPATIBLE"
    assert by_name["kv_precision_change_f16_to_q8_0"] == "REJECTED"
    assert by_name["kv_layout_change_contiguous_to_paged"] == "REJECTED"
    assert by_name["model_quant_change_q4_0_to_q4_k_m"] == "REJECTED"
    assert by_name["cross_tenant_default_policy"] == "REJECTED"

    econ_low = compute_amortized_reuse_economics(
        hit_rate=0.08, compatible_hit_rate=0.08, cold_ttft_ms=200.0, warm_ttft_ms=30.0, lookup_ms=0.5, restore_ms=2.0
    )
    econ_hi = compute_amortized_reuse_economics(
        hit_rate=1.0, compatible_hit_rate=1.0, cold_ttft_ms=200.0, warm_ttft_ms=30.0, lookup_ms=0.5, restore_ms=2.0
    )
    assert econ_low["amortized_ttft_ms"] > econ_hi["amortized_ttft_ms"]
    assert build_benny_4way_plan(256)["attribution"] == "Benny Labs"
