"""Offline unit tests for the Phase S1 Colab SM75 harness (0 network calls, 0.00 CU)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = REPO_ROOT / "tools" / "validation"
sys.path.insert(0, str(VAL_DIR))

import colab_z10f_s1_manifests as man  # noqa: E402
import colab_z10f_s1_probes as prb  # noqa: E402
import colab_z10f_s1_spec_ud35 as drv  # noqa: E402


def test_sha_pins_and_s0c_sizes() -> None:
    old = man.QWEN4_UD35_VARIANTS["ud_q4_k_m_3260a77d"]
    iq3 = man.QWEN4_UD35_VARIANTS["ud_iq3_xxs_e1bd2361"]
    q4xl = man.QWEN4_UD35_VARIANTS["ud_q4_k_xl_e1bd2361"]
    assert old["is_immutable_baseline"] is True
    assert old["rev"] != iq3["rev"]
    assert old["shards"][0]["size_bytes"] == 23_664_328_800
    assert iq3["shards"][0]["size_bytes"] == 17_301_864_544
    assert q4xl["shards"][0]["size_bytes"] == 25_096_552_544
    assert man.QWEN4_UD35_VARIANTS["ud_q3_k_xl_e1bd2361"]["shards"][0]["size_bytes"] == 19_360_743_520
    assert man.QWEN4_UD35_VARIANTS["ud_iq3_s_e1bd2361"]["shards"][0]["size_bytes"] == 18_365_120_608
    for v in man.QWEN4_UD35_VARIANTS.values():
        assert man.HEX40_RE.match(v["rev"])
        assert len(v["shards"]) == 2
        assert v["shards"][1]["size_bytes"] == 11_520_258_240
    for pk, p in man.S1_COMPANION_PAIRS.items():
        assert man.HEX40_RE.match(p["draft"]["rev"]), pk
        if "target" in p:
            assert man.HEX40_RE.match(p["target"]["rev"]), pk
    assert man.S1_COMPANION_PAIRS["lfm3_dflash2"]["draft"]["rev"] == "d061c25fbbc1c516a1e0ff077e0195bf860d2277"
    assert man.S1_COMPANION_PAIRS["qwen3_8b_eagle3"]["draft"]["rev"] == "44480ff4ea6330788818f7f5fc9a69b326dc4c06"
    assert man.S1_COMPANION_PAIRS["gemma4_e2b_assistant"]["draft"]["rev"] == "c540008a0f33650558acdc87c823f7d1591191e3"
    assert man.S1_COMPANION_PAIRS["qwen4_dflash2"]["draft"]["expected_sha256"] == "6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca"
    assert man.MUSE_GLIMMER_PIN["target"]["rev"] == "3fd47b689ebdc2e160b537717cae869a85e1811a"
    assert man.MUSE_GLIMMER_PIN["optional_draft"]["rev"] == "4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa"


def test_budget_validation_enforces_ceilings() -> None:
    ok = man.validate_budget(9.86, 0.85, 1200, 20.0)
    assert ok["remaining_after_cap"] == pytest.approx(9.29)
    with pytest.raises(ValueError, match="budget exceeded"):
        man.validate_budget(19.50, 0.85, 1200, 20.0)
    with pytest.raises(ValueError, match="ceiling"):
        man.validate_budget(0.0, 0.5, 600, 25.0)
    with pytest.raises(ValueError, match="max_cu_session"):
        man.validate_budget(0.0, 3.5, 600, 20.0)
    with pytest.raises(ValueError, match="max_wait_s"):
        man.validate_budget(0.0, 0.5, 1800, 20.0)
    with pytest.raises(ValueError, match="prior_cu"):
        man.validate_budget(-0.1, 0.5, 600, 20.0)


def test_result_schema_validator() -> None:
    good = {
        **man.COLAB_ENV_META,
        "mode": "ud35_matched",
        "cand_sha": "1" * 40,
        "engine_tree_sha": "2" * 40,
        "model_rev": "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
        "build_fingerprint": prb.collect_build_fingerprint("1" * 40, "2" * 40, {"gxx_version": "g++ 13", "nvcc_version": "13.0", "gpu": {"compute_cap": "7.5"}}, "Release"),
        "native_metrics": {"decode_tok_s": 17.5},
        "speculative_metrics": {"draft_proposals": 10, "draft_accepted": 8, "acceptance_rate": 0.8},
    }
    assert man.validate_result_record(good) == []
    bad = {**good, "is_rtx_3050_ti": True, "zero_competitor_claims": False, "cand_sha": "short", "native_metrics": {"draft_accepted": 1}, "build_fingerprint": {"source_sha": "x"}}
    errs = man.validate_result_record(bad)
    assert any("is_rtx_3050_ti" in e for e in errs)
    assert any("zero_competitor_claims" in e for e in errs)
    assert any("cand_sha" in e for e in errs)
    assert any("build_fingerprint" in e for e in errs)
    assert any("strictly separate" in e for e in errs)


def test_deterministic_eval_checks() -> None:
    assert man.check_deterministic_eval("code", "a + b")["passed"] is True
    assert man.check_deterministic_eval("code", "1")["passed"] is False
    assert man.check_deterministic_eval("json", 'Sure: {"sum": 42}')["passed"] is True
    assert man.check_deterministic_eval("json", '{"sum": 41}')["passed"] is False
    assert man.check_deterministic_eval("math", "The answer is 102.")["passed"] is True
    assert man.check_deterministic_eval("math", "103")["passed"] is False


def test_cli_dry_run_all_modes_and_self_test() -> None:
    script = str(VAL_DIR / "colab_z10f_s1_spec_ud35.py")
    st = subprocess.run([sys.executable, script, "--self-test"], text=True, capture_output=True, check=False)
    assert st.returncode == 0 and "PASS" in st.stdout
    for mode in man.S1_MODES:
        r = subprocess.run([sys.executable, script, "--mode", mode, "--dry-run"], text=True, capture_output=True, check=False)
        assert r.returncode == 0, f"{mode}: {r.stderr}"
        plan = json.loads(r.stdout)
        assert plan["dry_run"] is True and plan["network_calls"] == 0
        assert plan["mode"] == mode and plan["environment"] == "COLAB_INDEPENDENT_HW"
        assert plan["is_rtx_3050_ti"] is False and plan["zero_competitor_claims"] is True


def test_probe_cpp_contract_and_batch_metrics() -> None:
    for sym in (
        "zwaan_spec_probe_capabilities", "zwaan_spec_session_create", "zwaan_spec_session_generate",
        "ZWAAN_SPEC_METHOD_DFLASH2", "ZWAAN_SPEC_METHOD_EAGLE3", "ZWAAN_SPEC_METHOD_GEMMA4_ASSISTANT",
        "ZWAAN_HYBRID_SPLIT", "ZWAAN_SCHED_OP_OFFLOAD", "ZWAAN_RECR_D2D_BACKUP",
        "fallback_events", "method_switches", "xfer_us", "draft_ngl",
    ):
        assert sym in prb.S1_PROBE_CPP, sym
    bm = prb.extract_batch_metrics({"batch_calls": 5, "batch_unique_hits": 12})
    assert bm["batch_calls"] == 5 and bm["batch_unique_hits"] == 12 and bm["batch_miss_pairs"] is None
    assert drv.RESULT_FILENAME == "s1_result.json"
