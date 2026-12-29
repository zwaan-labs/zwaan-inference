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
    for sym in ("zwaan_detokenize", "eval_task", "run_eval_tasks"):
        assert sym in prb.S1_PROBE_CPP, sym


def test_split_timers_and_layer_trace_parsers() -> None:
    timer_line = (
        '{"type":"hybrid_split_timers","eval_tokens":32,"moe_hit_launches":10,'
        '"moe_miss_launches":30,"sync_calls":40,"batch_calls":5,"batch_tokens":25,'
        '"batch_hit_pairs":120,"batch_miss_pairs":200,"batch_unique_hits":45,"batch_unique_misses":90}'
    )
    parsed = prb.parse_split_timers_stderr(f"noise line\n{timer_line}\n{{bad json\n")
    assert len(parsed) == 1
    assert parsed[0]["batch_calls"] == 5 and parsed[0]["batch_unique_hits"] == 45 and parsed[0]["batch_unique_misses"] == 90

    trace_txt = "\n".join([
        '{"type":"layer_trace","path":"hybrid_split_tok","nt":1,"il":0,"topk":[1,2],"topw":[0.6,0.4],"out_l2":1.5,"out_max_abs":0.5}',
        '{"type":"layer_trace","path":"hybrid_split_tok","nt":1,"il":1,"topk":[3,4],"topw":[0.7,0.3],"out_l2":2.0,"out_max_abs":0.8}',
        '{"type":"layer_trace","path":"hybrid_split_batch","nt":5,"il":0,"topk":[1,2],"topw":[0.6,0.4],"out_l2":1.5001,"out_max_abs":0.5}',
        '{"type":"layer_trace","path":"hybrid_split_batch","nt":5,"il":1,"topk":[3,9],"topw":[0.7,0.3],"out_l2":2.2,"out_max_abs":0.9}',
    ])
    diff = prb.parse_layer_trace_diff(trace_txt)
    assert diff["trace_rows"] == 4 and diff["nts_seen"] == [1, 5]
    assert diff["first_diverging_layer"] is not None
    assert diff["first_diverging_layer"]["il"] == 1
    assert diff["first_diverging_layer"]["topk_a"] == [3, 4]
    assert diff["first_diverging_layer"]["topk_b"] == [3, 9]

    same = "\n".join([
        '{"type":"layer_trace","path":"hybrid_split_tok","nt":1,"il":0,"topk":[1,2],"out_l2":1.5}',
        '{"type":"layer_trace","path":"hybrid_split_batch","nt":5,"il":0,"topk":[1,2],"out_l2":1.5002}',
    ])
    assert prb.parse_layer_trace_diff(same)["first_diverging_layer"] is None


def test_driver_preflight_wiring_flags() -> None:
    src = (VAL_DIR / "colab_z10f_s1_spec_ud35.py").read_text(encoding="utf-8")
    assert src.count('"ZWAAN_SPLIT_TIMERS": "1"') >= 4
    assert '"ZWAAN_PARITY_TRACE_LAYERS": "1"' in src
    assert "parse_layer_trace_diff(" in src and "parse_split_timers_stderr(" in src
    assert "check_deterministic_eval(" in src and "task_accuracy" in src and "time_to_completion_ms" in src
    assert "muse_llama_ref" in src and "_run_llama_ref_row(" in src


def test_progress_hb_advances_on_output_and_does_not_mask_hang(tmp_path: Path) -> None:
    hb_out = tmp_path / "hb_out.json"
    prb.run_cmd_with_output_hb(
        [sys.executable, "-c", "import time\nfor i in range(4):\n print(f'line {i}', flush=True)\n time.sleep(0.08)\n"],
        hb_path=hb_out, phase="emit_test", timeout=5, poll_s=0.05,
    )
    hb1 = json.loads(hb_out.read_text(encoding="utf-8"))
    assert hb1["phase"] == "emit_test" and hb1["progress"] == 4

    hb_hang = tmp_path / "hb_hang.json"
    orig_write = prb._write_atomic
    ts_seen: list[float] = []

    def _spy(path: Path, data: dict) -> None:
        ts_seen.append(data["ts"])
        orig_write(path, data)

    old = prb._write_atomic
    prb._write_atomic = _spy
    try:
        prb.run_cmd_with_output_hb(
            [sys.executable, "-c", "import time; time.sleep(0.6)"],
            hb_path=hb_hang, phase="silent_hang", timeout=5, poll_s=0.05,
        )
        assert len(ts_seen) == 1, f"expected only initial hb during silence, got {len(ts_seen)}"

        ts_seen.clear()
        watch = tmp_path / "watch.log"
        rc = prb.run_subproc_with_file_hb(
            [sys.executable, "-c", "import time; time.sleep(0.6)"],
            hb_path=hb_hang, phase="file_hang", watch_paths=(watch,), timeout_s=5, poll_s=0.05,
        )
        assert rc == 0 and len(ts_seen) == 1, f"file hb masked silent hang: {len(ts_seen)}"

        ts_seen.clear()
        rc2 = prb.run_subproc_with_file_hb(
            [sys.executable, "-c", f"import time, pathlib\np = pathlib.Path({str(watch)!r})\nfor i in range(3):\n p.write_text('x'*(i+1)*100)\n time.sleep(0.08)\n"],
            hb_path=hb_hang, phase="file_grow", watch_paths=(watch,), timeout_s=5, poll_s=0.05,
        )
        assert rc2 == 0 and len(ts_seen) >= 2
    finally:
        prb._write_atomic = old


def test_status_classifiers_separate_pass_partial_fail() -> None:
    st, bd = drv.classify_companions_status({
        "lfm3": {"rcs": {"draft_ngl_0": 0, "draft_ngl_99": 0}, "load_fails": 0, "fatals": 0, "unexpected_run_failures": 0, "parity_mismatches": 0},
        "qwen3": {"rcs": {"draft_ngl_0": 0, "draft_ngl_99": 0}, "load_fails": 0, "fatals": 0, "unexpected_run_failures": 0, "parity_mismatches": 0},
    })
    assert st == "PASS" and bd["passed_pairs"] == ["lfm3", "qwen3"]

    st, bd = drv.classify_companions_status({
        "lfm3_dflash2": {"rcs": {"draft_ngl_0": 0, "draft_ngl_99": 0}, "load_fails": 0, "fatals": 0, "unexpected_run_failures": 0, "parity_mismatches": 0},
        "qwen3_8b_eagle3": {"rcs": {"draft_ngl_0": 0, "draft_ngl_99": 0}, "load_fails": 0, "fatals": 0, "unexpected_run_failures": 0, "parity_mismatches": 0},
        "gemma4_e2b_assistant": {"rcs": {"draft_ngl_0": 1, "draft_ngl_99": 1}, "load_fails": 2, "fatals": 0, "unexpected_run_failures": 0, "parity_mismatches": 0},
    })
    assert st == "PARTIAL" and bd["failed_pairs"] == ["gemma4_e2b_assistant"] and len(bd["passed_pairs"]) == 2

    st, _ = drv.classify_companions_status({"gemma4": {"rcs": {"draft_ngl_0": 1}, "load_fails": 1}})
    assert st == "FAIL"

    assert drv.classify_ablation_status({"a": 0, "b": 0})[0] == "PASS"
    assert drv.classify_ablation_status({"a": 0, "b": 1})[0] == "PARTIAL"
    assert drv.classify_ablation_status({"a": 1, "b": "TIMEOUT_240S"})[0] == "FAIL"

    ok_ctx = {"zwaan": {"cold": {"status": "OK"}, "warm": {"status": "OK"}}, "llama_ref": {"op_offload_0": {"status": "OK"}, "op_offload_1": {"status": "OK"}}}
    fail_ctx = {"zwaan": {"cold": {"status": "FAIL"}, "warm": {"status": "OK"}}, "llama_ref": {"op_offload_0": {"status": "OK"}, "op_offload_1": {"status": "OK"}}}
    assert drv.classify_ud35_status({"v1": {"contexts": [ok_ctx], "task_evals": [{"rc": 0}]}})[0] == "PASS"
    assert drv.classify_ud35_status({"v1": {"contexts": [fail_ctx], "task_evals": [{"rc": 0}]}})[0] == "PARTIAL"
    assert drv.classify_ud35_status({"v1": {"status": "DOWNLOAD_FAILED"}})[0] == "FAIL"


def test_parse_s1_rows_preserves_load_fails_and_fatals(tmp_path: Path) -> None:
    rp = tmp_path / "rows.jsonl"
    rp.write_text("\n".join([
        '{"type":"load_fail","grp":"spec_matrix","err":"missing key"}',
        '{"type":"fatal","err":"oom"}',
        '{"type":"run","workload":"code","arm":"native_off","rep":0,"rc":0,"tokens":[1,2]}',
    ]) + "\n", encoding="utf-8")
    parsed = prb.parse_s1_rows(rp)
    assert len(parsed["load_fails"]) == 1 and parsed["load_fails"][0]["err"] == "missing key"
    assert len(parsed["fatals"]) == 1 and parsed["fatals"][0]["err"] == "oom"
    assert parsed["raw_row_count"] == 3


def test_batch2_heartbeat_wiring_present() -> None:
    drv_src = (VAL_DIR / "colab_z10f_s1_spec_ud35.py").read_text(encoding="utf-8")
    prb_src = (VAL_DIR / "colab_z10f_s1_probes.py").read_text(encoding="utf-8")
    for tok in ("run_cmd_with_output_hb(", "run_subproc_with_file_hb(", "classify_companions_status(", "classify_ud35_status(", "classify_ablation_status(", "shared_cache_dir="):
        assert tok in drv_src, tok
    assert "_run_spec_subproc" not in drv_src
    assert "--speed-limit" in prb_src and "--speed-time" in prb_src


def test_ablation_frozen_tokens_ec_groups_and_target_nt() -> None:
    grps = man.ABLATION_S1_GROUPS
    assert grps[0]["grp"] == "cpu_oracle_rp0" and grps[0]["subs"][0].endswith(":1")
    assert all("ec_mode" in g and "ec_slots" in g for g in grps)
    assert any(g["ec_mode"] == "off" and g["hybrid_split"] == "0" and g["ngl"] == 99 for g in grps)
    assert any(g["ec_mode"] == "lfu" and g["ec_slots"] == "2048" and g["hybrid_split"] == "1" for g in grps)
    for tok in ("--save-tokens", "--load-tokens", "ZWAAN_EXPERT_CACHE_MODE", "ZWAAN_EXPERT_CACHE_SLOTS", '\\"tok0\\"', '\\"bt\\"'):
        assert tok in prb.S1_PROBE_CPP, tok
    trace_txt = "\n".join([
        '{"type":"layer_trace","path":"monolithic","nt":23,"tok_idx":0,"il":0,"topk":[1,2],"out_l2":9.0}',
        '{"type":"layer_trace","path":"monolithic","nt":1,"tok_idx":0,"il":0,"topk":[1,2],"out_l2":1.5}',
        '{"type":"layer_trace","path":"monolithic","nt":5,"tok_idx":0,"il":0,"topk":[1,9],"out_l2":2.5}',
    ])
    diff = prb.parse_layer_trace_diff(trace_txt, target_nt=5)
    assert diff["compared_nt"] == 5
    fd = diff["first_diverging_layer"]
    assert fd is not None and fd["nt_b"] == 5 and fd["tok_idx_a"] == 0 and fd["tok_idx_b"] == 0


def test_ud35_equalized_gen_and_prefix_vs_full_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import colab_z10f_qwen4_probes as q4p

    c_pref = q4p.compare_greedy_tokens([1, 2, 3, 4], [1, 2, 3])
    assert c_pref["prefix_exact_vs_llama"] is True and c_pref["full_sequence_exact_vs_llama"] is False
    assert c_pref["greedy_exact_vs_llama"] is False and c_pref["zwaan_gen_len"] == 4 and c_pref["llama_gen_len"] == 3
    assert c_pref["compared_prefix_len"] == 3 and c_pref["matched_prefix_len"] == 3 and c_pref["first_mismatch_idx"] == 3

    c_full = q4p.compare_greedy_tokens([1, 2, 3], [1, 2, 3])
    assert c_full["prefix_exact_vs_llama"] is True and c_full["full_sequence_exact_vs_llama"] is True and c_full["first_mismatch_idx"] is None

    c_mis = q4p.compare_greedy_tokens([1, 9, 3], [1, 2, 3])
    assert c_mis["prefix_exact_vs_llama"] is False and c_mis["full_sequence_exact_vs_llama"] is False
    assert c_mis["matched_prefix_len"] == 1 and c_mis["first_mismatch_idx"] == 1

    z_gens: list[int] = []
    l_gens: list[int] = []
    monkeypatch.setattr(drv, "build_llama_ref_once", lambda *a, **kw: (tmp_path / "lref", tmp_path))
    monkeypatch.setattr(drv, "_download_variant", lambda *a, **kw: (tmp_path / "m.gguf", [{"status": "OK"}]))
    monkeypatch.setattr(drv, "_run_z5_metrics", lambda _b, _e, _m, _t, _c, _p, gen, **kw: (z_gens.append(gen), {"status": "OK", "trials": [], "gen_tokens": [1] * gen, "prompt_ids_sha256": "a" * 64})[1])
    monkeypatch.setattr(drv, "_run_llama_ref_row", lambda *a, gen_len=32, **kw: (l_gens.append(gen_len), {"status": "OK"})[1])
    monkeypatch.setattr(drv, "run_subproc_with_file_hb", lambda *a, **kw: 0)
    res: dict = {"downloads": {}}
    drv._run_mode_ud35(tmp_path, tmp_path, tmp_path, tmp_path / "p", {}, {}, 2, ["ud_q4_k_m_3260a77d"], tmp_path / "out.json", res, ud35_gen=64)
    assert z_gens == [64] * 6 and l_gens == [64] * 6
    assert all(c["matched_gen_len"] == 64 for c in res["native_metrics"]["variants"]["ud_q4_k_m_3260a77d"]["contexts"])

    script = str(VAL_DIR / "colab_z10f_s1_spec_ud35.py")
    ok_dr = subprocess.run([sys.executable, script, "--mode", "ud35_matched", "--ud35-gen", "64", "--dry-run"], text=True, capture_output=True, check=False)
    assert ok_dr.returncode == 0 and json.loads(ok_dr.stdout)["selected"]["ud35_gen"] == 64
    bad_dr = subprocess.run([sys.executable, script, "--mode", "ud35_matched", "--ud35-gen", "0", "--dry-run"], text=True, capture_output=True, check=False)
    assert bad_dr.returncode != 0
