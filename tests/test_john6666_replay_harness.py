"""Tests for the John6666 fixed-history teacher-forced replay harness.

Source report:
  https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "validation"))

import john6666_replay_diag as jrep  # noqa: E402


def test_preserved_john6666_constants_and_hash() -> None:
    assert len(jrep.JOHN6666_SYNTHETIC_64) == 64
    assert jrep.id_hash(jrep.JOHN6666_SYNTHETIC_64) == "713de0f31ef2"
    assert len(jrep.JOHN6666_REFERENCE_64) == 64
    assert jrep.JOHN6666_REFERENCE_64[0] == 1165
    assert jrep.JOHN6666_REFERENCE_64[-1] == 1822
    assert jrep.JOHN6666_OBSERVE_STEPS == (0, 1, 4, 6, 7, 9, 13, 17, 30, 50, 52, 54, 63)
    assert jrep.JOHN6666_PASSAGE.endswith("set our alarm. ")


def test_compare_step_logits_mutual_scores_and_ranks_idx50_style() -> None:
    # Mimics John6666 idx 50: Off picks 1467 over 557 (margin 0.1309); LFU picks 557 over 3738 (0.1242),
    # with 1467 ranked 3rd trailing 557 by 0.1694.
    base = [0.0] * 4000
    base[1467] = 10.1309
    base[557] = 10.0000
    base[3738] = 9.5000

    cand = [0.0] * 4000
    cand[557] = 10.1694
    cand[3738] = 10.0452
    cand[1467] = 10.0000

    res = jrep.compare_step_logits(base, cand, top_k=5)
    assert res["greedy_match"] is False
    assert res["base_greedy"] == 1467
    assert res["cand_greedy"] == 557
    assert pytest.approx(res["base_margin"], abs=1e-4) == 0.1309
    assert pytest.approx(res["cand_margin"], abs=1e-4) == 0.1242
    assert res["cand_rank_of_base_choice"] == 3
    assert pytest.approx(res["cand_logit_gap_vs_base_choice"], abs=1e-4) == 0.1694
    assert res["base_rank_of_cand_choice"] == 2


def test_detect_degenerate_repetition_flags_62x_token_15() -> None:
    seq = [220, 16] + [15] * 62
    rep = jrep.detect_degenerate_repetition(seq)
    assert rep["degenerate_repetition"] is True
    assert rep["max_run_length"] == 62
    assert rep["max_run_token"] == 15
    assert rep["unique_tokens"] == 3


def test_isolation_and_strict_parity_never_relaxed() -> None:
    base = {
        "choices": [10, 20, 30],
        "argmax_readback_mismatch_count": 0,
        "exec_stats_after_prefill": {"last_sched_splits": 82, "compute_workspace_gpu": 144 * 1024 * 1024},
        "exec_stats_after_decode": {"last_sched_splits": 82, "compute_workspace_gpu": 144 * 1024 * 1024},
        "_captured_logits": {1: [1.0001, 1.0000]},
    }
    cand = {
        "choices": [10, 21, 30],
        "argmax_readback_mismatch_count": 0,
        "exec_stats_after_prefill": {"last_sched_splits": 121, "compute_workspace_gpu": 144 * 1024 * 1024},
        "exec_stats_after_decode": {"last_sched_splits": 121, "compute_workspace_gpu": 0},
        "_captured_logits": {1: [1.0000, 1.0001]},
    }
    ev = jrep.evaluate_trial_pair(
        base,
        cand,
        base_meta={"hybrid_split_active": 0, "ec_active": 0},
        cand_meta={"hybrid_split_active": 1, "ec_active": 1},
    )
    assert ev["parity_pass"] is False
    assert ev["first_diff_step"] == 1
    assert ev["mismatch_steps"] == [1]
    assert ev["execution_path_isolated"] is False
    assert "hybrid_split_active:0!=1" in ev["confounding_factors"]
    assert "prefill_last_sched_splits:82!=121" in ev["confounding_factors"]
    assert "compute_workspace_gpu_after_decode:150994944!=0" in ev["confounding_factors"]


class _MismatchCtx:
    def __init__(self) -> None:
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def prefill(self, _ids: Sequence[int]) -> None:
        return None

    def decode(self, _tok: int, *, pos: int) -> None:
        self._step = pos

    def sample_greedy(self) -> int:
        return 1  # Disagrees with logits_view argmax (0).

    def logits_view(self) -> Tuple[List[float], int]:
        return [5.0, 2.0, 1.0], self._step + 1

    def exec_stats(self):
        return {"last_sched_splits": 1}


def test_readback_mismatch_detected() -> None:
    tr = jrep.run_teacher_forced_trial(_MismatchCtx(), [1, 2, 3], [0, 0], observe_steps=(0,))
    assert tr["argmax_readback_mismatch_count"] == 1
    assert tr["parity_pass"] is False


def test_live_cpu_lifecycle_replay() -> None:
    lib_env = os.environ.get("ZWAAN_NATIVE_ENGINE_LIB", "")
    model_env = os.environ.get("ZWAAN_TEST_MODEL", "")
    if not lib_env or not Path(lib_env).is_file():
        pytest.skip("ZWAAN_NATIVE_ENGINE_LIB not set")
    if not model_env or not Path(model_env).is_file():
        pytest.skip("ZWAAN_TEST_MODEL not set")
    from zwaan import NativeEngine

    with NativeEngine(library_path=lib_env) as eng:
        with eng.load_model(model_env, n_gpu_layers=0, n_cpu_moe=1) as model:
            prompt, forced = jrep._resolve_prompt_and_forced(model, "synthetic-64", 16, 12)
            report = jrep.run_lifecycle_matrix(
                model,
                prompt,
                forced,
                n_ctx=128,
                n_threads=2,
                kv_offload=False,
                flash_attn=False,
                reuses=2,
                observe_steps=(0, 1, 6, 11),
            )
            labels = [t["label"] for t in report["trials"]]
            assert labels == ["A_fresh", "A_reuse_1", "A_reuse_2", "B_fresh", "C_fresh"]
            for t in report["trials"]:
                assert t["mismatch_steps"] == []
                assert t["first_diff_step"] is None
                assert t["argmax_readback_mismatch_count"] == 0
                assert t["vs_A_fresh_parity_pass"] is True
