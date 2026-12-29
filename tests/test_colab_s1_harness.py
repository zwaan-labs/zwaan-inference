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
    assert man.HEX40_RE.match(man.GEMMA4_26B_PIN["target"]["rev"])
    assert man.GEMMA4_26B_PIN["target"]["size_bytes"] == 14_439_363_584
    assert man.HEX64_RE.match(man.GEMMA4_26B_PIN["target"]["expected_sha256"])
    assert man.DEFAULT_PRIOR_CU_SPENT == pytest.approx(2.61)


def test_budget_validation_enforces_ceilings() -> None:
    ok = man.validate_budget(9.86, 15.0, 1800, 1000.0)
    assert ok["remaining_after_cap"] == pytest.approx(975.14)
    with pytest.raises(ValueError, match="budget exceeded"):
        man.validate_budget(990.50, 15.0, 1800, 1000.0)
    with pytest.raises(ValueError, match="ceiling"):
        man.validate_budget(0.0, 1.0, 600, 1001.0)
    with pytest.raises(ValueError, match="max_cu_session"):
        man.validate_budget(0.0, 55.0, 600, 1000.0)
    with pytest.raises(ValueError, match="max_wait_s"):
        man.validate_budget(0.0, 1.0, 8000, 1000.0)
    with pytest.raises(ValueError, match="prior_cu"):
        man.validate_budget(-0.1, 1.0, 600, 1000.0)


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


def test_p1_2_ablation_fail_closed_and_hybrid_split_proof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "failed to load --load-tokens" in prb.S1_PROBE_CPP
    assert "failed to load --ref-l1" in prb.S1_PROBE_CPP
    assert '\\"requested_ec_mode\\"' in prb.S1_PROBE_CPP

    ec_txt = '{"type":"expert_cache_runtime","active":1,"mode":"lfu","capacity_slots":2048,"cached_layers":40,"hybrid_split_active":1,"reason":"ok"}\n'
    ecs = prb.parse_expert_cache_runtime_stderr("noise\n" + ec_txt)
    assert len(ecs) == 1 and ecs[0]["active"] == 1 and ecs[0]["hybrid_split_active"] == 1

    same_trace = "\n".join([
        '{"type":"layer_trace","path":"hybrid_split_tok","nt":1,"il":0,"topk":[1,2],"out_l2":1.5}',
        '{"type":"layer_trace","path":"hybrid_split_batch","nt":5,"il":0,"topk":[1,2],"out_l2":1.5002}',
    ])
    diff_same = prb.parse_layer_trace_diff(same_trace, target_nt=5)
    assert diff_same["first_diverging_layer"] is None
    assert diff_same["paths_by_nt"] == {"1": ["hybrid_split_tok"], "5": ["hybrid_split_batch"]}

    good_tm = [{"eval_tokens": 5, "moe_hit_launches": 1, "moe_miss_launches": 1, "batch_calls": 1}]
    assert prb.verify_hybrid_split_proof(good_tm, ecs, diff_same, target_nt=5)["proved"] is True

    mono_trace = "\n".join([
        '{"type":"layer_trace","path":"monolithic","nt":1,"il":0,"topk":[1,2],"out_l2":1.5}',
        '{"type":"layer_trace","path":"monolithic","nt":5,"il":0,"topk":[1,2],"out_l2":1.5}',
    ])
    mono_diff = prb.parse_layer_trace_diff(mono_trace, target_nt=5)
    bad_proof = prb.verify_hybrid_split_proof(good_tm, ecs, mono_diff, target_nt=5)
    assert bad_proof["proved"] is False
    st, bd = drv.classify_ablation_status({"cpu_oracle_rp0": 0, "gpu_ec_split1_rp1_fa01": 0}, {"trace_ec_split1_fa1": bad_proof})
    assert st == "PARTIAL" and bd["unproved_hybrid_splits"] == ["trace_ec_split1_fa1"]

    calls: list[str] = []
    monkeypatch.setattr(drv, "_download_variant", lambda *a, **kw: (tmp_path / "m.gguf", [{"status": "OK"}]))
    monkeypatch.setattr(drv, "run_subproc_with_file_hb", lambda cmd, **kw: (calls.append(cmd[cmd.index("--grp") + 1]), 1)[1])
    res: dict = {"downloads": {}}
    drv._run_mode_ablation(tmp_path, tmp_path / "p", {}, 2, tmp_path / "rows.jsonl", tmp_path / "out.json", res)
    assert calls == ["cpu_oracle_rp0"]
    assert res["status"] == "FAIL" and res["error"] == "canonical_cpu_oracle_missing"


def test_p1_4_ud35_hb_timeout_and_llama_warmup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import colab_z10f_qwen4_t4 as q4t

    assert drv.HOST_HB_STALL_S > drv.SUBPROC_TIMEOUT_S
    for tok in ("--warmup", "--trials", "llama_memory_clear", "measurement_mode", "cold_decode_tok_s", "trial_decode_tok_s", "[llama_probe]"):
        assert tok in prb.LLAMA_TIMING_PROBE_CPP, tok

    hb = tmp_path / "p14_hb.json"
    writes: list[dict] = []
    orig_w = q4t._write_atomic
    q4t._write_atomic = lambda p, d: (writes.append(d), orig_w(p, d))[1]
    try:
        rc, out, _ = q4t._run_proc_with_progress_hb(
            [sys.executable, "-c", "import time\nfor i in range(3):\n print(f'x{i}', flush=True)\n time.sleep(0.08)\n"],
            env={}, timeout_s=5, hb_path=hb, hb_phase="emit", poll_s=0.05,
        )
        assert rc == 0 and "x2" in out and len(writes) >= 2
        writes.clear()
        rc2, _, _ = q4t._run_proc_with_progress_hb(
            [sys.executable, "-c", "import time; time.sleep(0.4)"],
            env={}, timeout_s=5, hb_path=hb, hb_phase="silent", poll_s=0.05,
        )
        assert rc2 == 0 and len(writes) == 1
    finally:
        q4t._write_atomic = orig_w

    seen_kw: list[dict] = []
    monkeypatch.setattr(drv, "build_llama_ref_once", lambda *a, **kw: (tmp_path / "lref", tmp_path))
    monkeypatch.setattr(drv, "_download_variant", lambda *a, **kw: (tmp_path / "m.gguf", [{"status": "OK"}]))
    monkeypatch.setattr(drv, "_run_z5_metrics", lambda _b, _e, _m, _t, _c, _p, gen, **kw: {
        "status": "OK", "trials": [], "gen_tokens": [1, 2, 3] if kw.get("cold") else [1, 2, 4], "prompt_ids_sha256": "a" * 64,
    })
    monkeypatch.setattr(drv, "_run_llama_ref_row", lambda *a, **kw: (seen_kw.append(kw), {"status": "OK"})[1])
    monkeypatch.setattr(drv, "run_subproc_with_file_hb", lambda *a, **kw: 0)
    res: dict = {"downloads": {}}
    drv._run_mode_ud35(tmp_path, tmp_path, tmp_path, tmp_path / "p", {}, {}, 2, ["ud_q4_k_m_3260a77d"], tmp_path / "out.json", res, ud35_gen=64)
    c0 = res["native_metrics"]["variants"]["ud_q4_k_m_3260a77d"]["contexts"][0]
    assert c0["zwaan"]["cold"]["measurement_mode"] == "cold" and c0["zwaan"]["warm"]["measurement_mode"] == "warm"
    assert c0["cold_vs_warm_parity"]["first_mismatch_idx"] == 2
    assert all(k["warmup"] is True and k["trials"] == 3 and k["hb_path"] is not None for k in seen_kw)


def test_p1_5_source_aba_and_llama_ref_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import tarfile
    import colab_z10b_worker as zw

    monkeypatch.setattr(zw, "LOG_PATH", tmp_path / "worker.log")

    def _make_tar(name: str, content: bytes) -> tuple[Path, str]:
        src = tmp_path / f"mk_{name}"
        src.mkdir()
        (src / "ver.txt").write_bytes(content)
        tp = tmp_path / f"{name}.tar.gz"
        with tarfile.open(tp, "w:gz") as tf:
            tf.add(src / "ver.txt", arcname="ver.txt")
        return tp, hashlib.sha256(tp.read_bytes()).hexdigest()

    tar_a, sha_a = _make_tar("A", b"tree-A")
    tar_b, sha_b = _make_tar("B", b"tree-B")
    dst = tmp_path / "src_cand"
    assert zw.ensure_extracted_source(dst, tar_a, "a" * 40, sha_a) is True
    assert (dst / "ver.txt").read_bytes() == b"tree-A"
    assert zw.ensure_extracted_source(dst, tar_a, "a" * 40, sha_a) is False
    assert zw.ensure_extracted_source(dst, tar_b, "b" * 40, sha_b) is True
    assert (dst / "ver.txt").read_bytes() == b"tree-B"
    assert zw.ensure_extracted_source(dst, tar_a, "a" * 40, sha_a) is True
    assert (dst / "ver.txt").read_bytes() == b"tree-A"

    lbin = tmp_path / "s1_llama_ref"
    fpp = tmp_path / "s1_llama_ref.fp.json"
    lbin.write_bytes(b"bin-v1")
    spec = {"probe_src_sha256": "p1", "ggml_rev": "1579b02", "compiler": "g++ 13", "avx512": "ON", "cuda_so_sha256": "c1"}
    fpp.write_text(json.dumps({**spec, "bin_sha256": hashlib.sha256(b"bin-v1").hexdigest()}), encoding="utf-8")
    assert prb.validate_llama_ref_cache(lbin, fpp, spec) is True
    assert prb.validate_llama_ref_cache(lbin, fpp, {**spec, "probe_src_sha256": "p2"}) is False
    assert prb.validate_llama_ref_cache(lbin, fpp, {**spec, "ggml_rev": "other"}) is False
    assert prb.validate_llama_ref_cache(lbin, fpp, {**spec, "cuda_so_sha256": "c2"}) is False
    lbin.write_bytes(b"tampered")
    assert prb.validate_llama_ref_cache(lbin, fpp, spec) is False


def test_p2_4_trace_collision_and_sec6_session_conflict() -> None:
    # n_prompt == target_nt == 5: prompt prefill emits nt=5 first, batch verify emits nt=5 second.
    trace_txt = "\n".join([
        '{"type":"layer_trace","path":"hybrid_split_batch","nt":5,"il":0,"topk":[1,2],"out_l2":9.9}',
        '{"type":"layer_trace","path":"hybrid_split_tok","nt":1,"il":0,"topk":[3,4],"out_l2":1.5}',
        '{"type":"layer_trace","path":"hybrid_split_batch","nt":5,"il":0,"topk":[3,9],"out_l2":2.5}',
    ])
    diff = prb.parse_layer_trace_diff(trace_txt, target_nt=5)
    assert diff["first_diverging_layer"] is not None
    assert diff["first_diverging_layer"]["topk_b"] == [3, 9]
    assert diff["paths_by_nt"] == {"1": ["hybrid_split_tok"], "5": ["hybrid_split_batch"]}

    assert drv.check_active_sessions_for_conflict("No active sessions found on server.\n", "s1") == []
    assert drv.check_active_sessions_for_conflict("zaef-l4-train  RUNNING  L4\n", "s1") == ["zaef-l4-train"]
    assert "run_sched_lifecycle" in prb.S1_PROBE_CPP and "sched_lifecycle" in man.S1_MODES


def test_new1_llama_ref_extra_files_and_lbuild_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    def _mk_work(name: str, cuda_bytes: bytes) -> tuple[Path, Path]:
        w = tmp_path / name
        gd = w / "ggml_backend"
        lb = w / "build_llama_ref" / "bin"
        gd.mkdir(parents=True)
        lb.mkdir(parents=True)
        (gd / "libggml-cuda.so").write_bytes(cuda_bytes)
        return w, gd

    builds: list[str] = []
    lbin_fake = tmp_path / "s1_llama_ref"
    fp_fake = tmp_path / "s1_llama_ref.fp.json"
    orig_path = prb.Path

    def _fake_path(p: object) -> Path:
        if str(p) == "/tmp/s1_llama_ref":
            return lbin_fake
        if str(p) == "/tmp/s1_llama_ref.fp.json":
            return fp_fake
        if str(p) == "/tmp/s1_llama_ref.cpp":
            return tmp_path / "s1_llama_ref.cpp"
        return orig_path(str(p))

    monkeypatch.setattr(prb, "Path", _fake_path)

    def _fake_run_hb(cmd: list[str], **kw: object) -> None:
        if cmd[0] == "cmake" and "-B" in cmd:
            b = Path(cmd[cmd.index("-B") + 1]) / "bin"
            b.mkdir(parents=True, exist_ok=True)
            (b / "libllama.so").write_bytes(b"llama-" + str(b).encode())
            builds.append(str(b))
        elif cmd[0] == "g++":
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"elf-" + str(len(builds)).encode())

    orig_ver = prb.verify_llama_ref_runtime_libs
    monkeypatch.setattr(prb, "run_cmd_with_output_hb", _fake_run_hb)
    monkeypatch.setattr(prb, "verify_llama_ref_runtime_libs", lambda lb, lbb: (lbb / "libllama.so").is_file() and lb.is_file())
    hw = {"cpu_isa": {"avx2": True, "fma": True, "f16c": True, "avx512f": True, "avx512bw": True, "avx512vl": True}, "gxx_version": "g++ 13", "logical_cpus": 2}
    wa, gda = _mk_work("workA", b"cuda-A")
    wb, gdb = _mk_work("workB", b"cuda-B")

    prb.build_llama_ref_once(wa, gda, hw)
    assert len(builds) == 1
    prb.build_llama_ref_once(wa, gda, hw)
    assert len(builds) == 1  # cache hit
    # Missing dependency invalidates cache.
    (wa / "build_llama_ref/bin/libllama.so").unlink()
    prb.build_llama_ref_once(wa, gda, hw)
    assert len(builds) == 2
    # Changed dependency invalidates cache.
    (wa / "build_llama_ref/bin/libggml-cuda.so").write_bytes(b"tampered")
    prb.build_llama_ref_once(wa, gda, hw)
    assert len(builds) == 3
    # A -> B -> A work-dir switch invalidates cache.
    prb.build_llama_ref_once(wb, gdb, hw)
    assert len(builds) == 4
    prb.build_llama_ref_once(wa, gda, hw)
    assert len(builds) == 5

    # Runtime ldd guard rejects libllama.so resolved outside lbuild_bin.
    monkeypatch.setattr(prb, "Path", orig_path)
    monkeypatch.setattr(prb, "verify_llama_ref_runtime_libs", orig_ver)
    want_bin = wa / "build_llama_ref/bin"
    wrong_bin = wb / "build_llama_ref/bin"
    (wrong_bin / "libllama.so").write_bytes(b"x")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=f"\tlibllama.so => {wrong_bin / 'libllama.so'} (0x1)\n"))
    assert prb.verify_llama_ref_runtime_libs(lbin_fake, want_bin) is False
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=f"\tlibllama.so => {want_bin / 'libllama.so'} (0x1)\n"))
    assert prb.verify_llama_ref_runtime_libs(lbin_fake, want_bin) is True
    assert hashlib.sha256(b"x").hexdigest()  # keep import used


def test_new3_sched_lifecycle_gating_and_qwen4_pair() -> None:
    good_sum = {
        "abort_cb_preserved": True, "recreation_proved": True,
        "cuda_graph_reuse_recovered": True, "steady_vram_drift_mib": 4.0,
    }
    good_cyc = [{"cycle": 0, "exact_spec": True, "exact_post": True, "fallback_events": 0, "draft_proposals": 12, "graph_reuses_post": 10}]
    assert drv.classify_sched_lifecycle_pair(0, good_sum, good_cyc)[0] is True
    assert drv.classify_sched_lifecycle_pair(0, good_sum, [{**good_cyc[0], "fallback_events": 1}])[0] is False
    assert drv.classify_sched_lifecycle_pair(0, good_sum, [{**good_cyc[0], "draft_proposals": 0}])[0] is False
    assert drv.classify_sched_lifecycle_pair(0, {**good_sum, "abort_cb_preserved": False}, good_cyc)[0] is False
    assert drv.classify_sched_lifecycle_pair(0, {**good_sum, "recreation_proved": False}, good_cyc)[0] is False
    assert drv.classify_sched_lifecycle_pair(0, {**good_sum, "cuda_graph_reuse_recovered": False}, good_cyc)[0] is False
    assert drv.classify_sched_lifecycle_pair(0, {**good_sum, "steady_vram_drift_mib": 80.0}, good_cyc)[0] is False
    assert drv.classify_sched_lifecycle_pair(0, good_sum, [{**good_cyc[0], "graph_reuses_post": 0}])[0] is False

    script = str(VAL_DIR / "colab_z10f_s1_spec_ud35.py")
    dr = subprocess.run([sys.executable, script, "--mode", "sched_lifecycle", "--companions", "lfm3_dflash2,qwen4_dflash2", "--dry-run"], text=True, capture_output=True, check=False)
    assert dr.returncode == 0
    pairs = json.loads(dr.stdout)["selected"]["pairs"]
    assert [p["key"] for p in pairs] == ["lfm3_dflash2", "qwen4_dflash2"]


def test_new4_new5_and_reuse_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import colab_z10f_qwen4_t4 as q4t

    monkeypatch.setattr(q4t, "_run_proc_with_progress_hb", lambda *a, **kw: (0, json.dumps({"status": "OK", "gen_tokens": [1, 2], "cold_gen_tokens": [1, 3]}), ""))
    row = q4t._run_llama_ref_row(tmp_path / "lref", {}, tmp_path / "m.gguf", 512, 64, 2, 0, [1, 2], None, cold_tokens=[1, 3], hb_path=tmp_path / "hb.json")
    assert "zwaan_cold_vs_llama_cold_parity" in row and "cold_vs_warm_parity" not in row
    assert row["zwaan_cold_vs_llama_cold_parity"]["full_sequence_exact_vs_llama"] is True

    # NEW-5: missing stderr log on EC+split group still emits unproved hybrid_split_proof -> PARTIAL.
    monkeypatch.setattr(drv, "_download_variant", lambda *a, **kw: (tmp_path / "m.gguf", [{"status": "OK"}]))

    def _fake_sub(cmd: list[str], **kw: object) -> int:
        if "--save-tokens" in cmd:
            Path(cmd[cmd.index("--save-tokens") + 1]).write_text("1\n1\n1\n1\n1\n1\n1\n1\n1\n", encoding="utf-8")
        if "--save-l1" in cmd:
            Path(cmd[cmd.index("--save-l1") + 1]).write_bytes(b"\x00" * 16)
        return 0

    monkeypatch.setattr(drv, "run_subproc_with_file_hb", _fake_sub)
    res: dict = {"downloads": {}}
    drv._run_mode_ablation(tmp_path, tmp_path / "p", {}, 2, tmp_path / "rows.jsonl", tmp_path / "out.json", res)
    assert res["status"] == "PARTIAL"
    assert res["hybrid_split_proof"]["gpu_ec_split1_rp1_fa01"]["proved"] is False
    assert res["hybrid_split_proof"]["trace_ec_split1_fa1"]["proved"] is False

    # --reuse-session conflict checks.
    assert drv.check_active_sessions_for_conflict("s2  RUNNING  T4\n", "s2", allow_existing_target=True) == []
    assert drv.check_active_sessions_for_conflict("[s2] gpu-t4-hm | Hardware: T4\n", "s2", allow_existing_target=True) == []
    assert drv.check_active_sessions_for_conflict("zaef-l4  RUNNING  L4\ns2  RUNNING  T4\n", "s2", allow_existing_target=True) == ["zaef-l4"]
    assert drv.check_active_sessions_for_conflict("No active sessions found on server.\n", "s2", allow_existing_target=True) == ["s2(missing_for_reuse)"]


def test_s2_companion_checks_and_cpu_only_sanitizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import colab_z10f_s2_modes as s2m
    from colab_z10f_s1_probes import S1_PROBE_CPP

    assert "pbuf[512]" in S1_PROBE_CPP
    assert "companion_checks_skip" in S1_PROBE_CPP
    assert "run_companion_checks_only" in S1_PROBE_CPP

    rp = tmp_path / "cc.jsonl"
    rp.write_text('{"type":"companion_checks_skip","method":"dflash2","reason":"tokenize_or_short","rc":0,"np":5}\n', encoding="utf-8")
    c1 = drv._summarize_row_slice(rp, 0, require_companion_checks=False)
    assert c1["unexpected_run_failures"] == 1

    rp.write_text('{"type":"run","workload":"nl","arm":"native_off","rep":0,"rc":0,"tokens":[1]}\n', encoding="utf-8")
    assert drv._summarize_row_slice(rp, 0, require_companion_checks=False)["unexpected_run_failures"] == 0
    assert drv._summarize_row_slice(rp, 0, require_companion_checks=True)["unexpected_run_failures"] == 1

    rp.write_text('{"type":"companion_checks","method":"dflash2","chunked_prefill_exact":true,"stop_multiturn_exact":true,"post_rollback_native_exact":true}\n', encoding="utf-8")
    c3 = drv._summarize_row_slice(rp, 0, require_companion_checks=True)
    assert c3["unexpected_run_failures"] == 0 and c3["parity_mismatches"] == 0

    ggml_dir = tmp_path / "ggml"
    ggml_dir.mkdir()
    for name in ("libggml.so", "libggml-base.so", "libggml-cpu-x64.so", "libggml-cuda.so"):
        (ggml_dir / name).write_bytes(b"")
    captured: list[tuple[list[str], dict[str, str], bool]] = []
    monkeypatch.setattr(s2m, "run_cmd_with_output_hb", lambda *a, **kw: None)

    def _fake_san(cmd: list[str], **kw: object) -> int:
        captured.append((cmd, dict(kw["env"]), bool(kw.get("merge_stdout"))))  # type: ignore[arg-type]
        Path(kw["stderr_path"]).write_text("PASS\n", encoding="utf-8")  # type: ignore[arg-type]
        return 0

    monkeypatch.setattr(s2m, "run_subproc_with_file_hb", _fake_san)
    work = tmp_path / "work"
    res = s2m._run_san_suite(
        "asan", work / "build_asan", tmp_path / "src", tmp_path / "inc", ggml_dir,
        ("test_zwaan_c99_abi", "test_zwaan_ext_c99_abi", "test_zwaan_recurrent_tx"),
        "-fsanitize=address", {}, work / "hb.json", work, 2,
    )
    assert res["status"] == "PASS"
    cpu_dir = work / "ggml_cpu_only"
    names = sorted(p.name for p in cpu_dir.iterdir())
    assert names == ["libggml-base.so", "libggml-cpu-x64.so", "libggml.so"]
    assert captured[0][0] == [str(work / "build_asan/test_zwaan_c99_abi"), str(work / "build_asan/out/libzwaan_native_engine.so")]
    assert captured[1][0] == [str(work / "build_asan/test_zwaan_ext_c99_abi"), str(work / "build_asan/out/libzwaan_native_ext.so")]
    assert captured[2][0] == [str(work / "build_asan/test_zwaan_recurrent_tx")]
    assert all(env["ZWAAN_BACKEND_DIR"] == str(cpu_dir) and ms is True for _, env, ms in captured)
    assert drv._parse_draft_ngls("99") == [99]
    assert drv._parse_draft_ngls("0, 99") == [0, 99]
    assert drv._parse_draft_ngls("") == [0, 99]
    dr = subprocess.run([sys.executable, str(Path(drv.__file__).resolve()), "--mode", "companions_real", "--draft-ngls", "99", "--dry-run"], text=True, capture_output=True, check=False)
    assert dr.returncode == 0
    assert not (work / "build_asan").exists()
    assert len(s2m.TSAN_TARGETS) == 8
    assert "test_zwaan_spec_dflash2" in s2m.TSAN_TARGETS
    assert "test_zwaan_repack_loader" in s2m.TSAN_TARGETS
    assert "test_zwaan_hybrid_split_batch" in s2m.TSAN_TARGETS
    assert "t1_eq" in S1_PROBE_CPP and "sref2" in S1_PROBE_CPP

    # TSan retries ONLY unexpected memory mapping, NEVER real data race warnings.
    calls = {"n": 0}

    def _fake_aslr_then_ok(cmd: list[str], **kw: object) -> int:
        calls["n"] += 1
        p = Path(kw["stderr_path"])  # type: ignore[arg-type]
        if calls["n"] == 1:
            p.write_text("FATAL: ThreadSanitizer: unexpected memory mapping\n", encoding="utf-8")
            return 66
        p.write_text("PASS\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(s2m, "run_subproc_with_file_hb", _fake_aslr_then_ok)
    r_aslr = s2m._run_san_suite(
        "tsan", work / "b_tsan1", tmp_path / "src", tmp_path / "inc", ggml_dir,
        ("test_zwaan_recurrent_tx",), "-fsanitize=thread", {}, work / "hb.json", work, 2,
    )
    assert r_aslr["status"] == "PASS" and r_aslr["targets"][0]["aslr_retries"] == 1

    race_calls = {"n": 0}

    def _fake_race(cmd: list[str], **kw: object) -> int:
        race_calls["n"] += 1
        Path(kw["stderr_path"]).write_text("WARNING: ThreadSanitizer: data race\n", encoding="utf-8")  # type: ignore[arg-type]
        return 66

    monkeypatch.setattr(s2m, "run_subproc_with_file_hb", _fake_race)
    r_race = s2m._run_san_suite(
        "tsan", work / "b_tsan2", tmp_path / "src", tmp_path / "inc", ggml_dir,
        ("test_zwaan_spec_controller",), "-fsanitize=thread", {}, work / "hb.json", work, 2,
    )
    assert r_race["status"] == "FAIL" and race_calls["n"] == 1 and r_race["targets"][0]["aslr_retries"] == 0
    dr2 = subprocess.run([sys.executable, str(Path(drv.__file__).resolve()), "--mode", "sanitizer_gate", "--san-suites", "tsan", "--dry-run"], text=True, capture_output=True, check=False)
    assert dr2.returncode == 0


def test_s2_phase2_cpu_oracle_and_benchmark_integrity() -> None:
    import colab_z10f_qwen4_t4 as q4t

    # 1. CPU oracle proof fails closed when repack skipped or Z4K calls == 0.
    bad_skip = prb.verify_cpu_repack_oracle_proof(
        "native",
        [{"type": "repack_runtime", "active": 0, "q4k_tensors": 0, "skipped_reason": "experts_offloaded_gpu"}],
        [{"type": "z4k_kernel_runtime", "z4k_mul_mat_calls": 0, "z4k_mul_mat_id_calls": 0}],
    )
    assert bad_skip["proved"] is False and any("inactive" in r for r in bad_skip["reasons"])

    bad_no_calls = prb.verify_cpu_repack_oracle_proof(
        "native",
        [{"type": "repack_runtime", "active": 1, "q4k_tensors": 48, "skipped_reason": "none"}],
        [{"type": "z4k_kernel_runtime", "z4k_mul_mat_calls": 0, "z4k_mul_mat_id_calls": 0}],
    )
    assert bad_no_calls["proved"] is False and any("zero Z4K" in r for r in bad_no_calls["reasons"])

    good_oracle = prb.verify_cpu_repack_oracle_proof(
        "native",
        [{"type": "repack_runtime", "active": 1, "q4k_tensors": 48, "skipped_reason": "none"}],
        [{"type": "z4k_kernel_runtime", "z4k_mul_mat_calls": 0, "z4k_mul_mat_id_calls": 320}],
    )
    assert good_oracle["proved"] is True and good_oracle["z4k_calls"] == 320

    # classify_ablation_status rejects unproved repack oracle.
    st_rp, bd_rp = drv.classify_ablation_status({"cpu_oracle_rp1": 0}, None, None, {"cpu_oracle_rp1": bad_no_calls})
    assert st_rp == "PARTIAL" and bd_rp["unproved_repack_oracles"] == ["cpu_oracle_rp1"]

    # 2. EC hit-rate shift alone with IDENTICAL tokens is NOT classified as token divergence.
    tp_same, cls_same = q4t._compare_trial_tokens_and_routing(
        [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
        [
            {"repack_active": 1, "repack_skipped_reason": "none", "ple_storage_backed": 0, "prefill_op_offload_enabled": 0, "op_offload_enabled": 0, "ec_active": 1, "hs_active": 1, "ec_hit_rate": 0.25},
            {"repack_active": 1, "repack_skipped_reason": "none", "ple_storage_backed": 0, "prefill_op_offload_enabled": 0, "op_offload_enabled": 0, "ec_active": 1, "hs_active": 1, "ec_hit_rate": 0.65},
            {"repack_active": 1, "repack_skipped_reason": "none", "ple_storage_backed": 0, "prefill_op_offload_enabled": 0, "op_offload_enabled": 0, "ec_active": 1, "hs_active": 1, "ec_hit_rate": 0.80},
        ],
    )
    assert tp_same["all_trials_exact"] is True and cls_same == "IDENTICAL_TOKENS_EC_HITRATE_SHIFT_ONLY"

    tp_div, cls_div = q4t._compare_trial_tokens_and_routing(
        [[1, 2, 3], [1, 9, 3]],
        [
            {"repack_active": 1, "repack_skipped_reason": "none", "ple_storage_backed": 0, "prefill_op_offload_enabled": 0, "op_offload_enabled": 0, "ec_active": 1, "hs_active": 1, "ec_hit_rate": 0.25},
            {"repack_active": 1, "repack_skipped_reason": "none", "ple_storage_backed": 0, "prefill_op_offload_enabled": 0, "op_offload_enabled": 0, "ec_active": 1, "hs_active": 1, "ec_hit_rate": 0.55},
        ],
    )
    assert tp_div["all_trials_exact"] is False and cls_div == "TOKEN_DIVERGENCE_SAME_CONFIG"

    # 3. Matched context summary reports median-to-median, mean-to-mean, and config flips cleanly.
    c_rec = {
        "zwaan": {
            "cold": {"gen_tokens": [10, 20], "trial_exec_fingerprints": [{"repack_active": 1, "repack_skipped_reason": "none", "ple_storage_backed": 0, "prefill_op_offload_enabled": 0, "op_offload_enabled": 0, "ec_active": 1, "hs_active": 1}]},
            "warm": {
                "trial_gen_tokens": [[10, 20], [10, 99], [10, 20]],
                "trial_exec_fingerprints": [{"repack_active": 0, "repack_skipped_reason": "memory_pressure", "ple_storage_backed": 1, "prefill_op_offload_enabled": 1, "op_offload_enabled": 0, "ec_active": 1, "hs_active": 1}],
                "trial_stats": {"decode_tok_s": q4t._summarize_numeric_trials([21.16, 20.33, 27.21])},
                "within_run_token_parity": {"all_trials_exact": False},
            },
        },
        "llama_ref": {
            "op_offload_0": {"trial_stats": {"decode_tok_s": q4t._summarize_numeric_trials([14.52, 13.51, 14.52])}},
            "op_offload_1": {"trial_stats": {"decode_tok_s": q4t._summarize_numeric_trials([16.41, 16.00, 16.41])}},
        },
    }
    ms = prb.summarize_matched_context(c_rec)
    assert ms["cold_vs_warm_config_diff"]["category"] == "CONFIG_FLIP"
    assert set(ms["cold_vs_warm_config_diff"]["flipped_keys"]) >= {"repack_active", "ple_storage_backed", "prefill_op_offload_enabled"}
    s = ms["matched_summary"]
    assert s["zwaan_warm_decode_median"] == pytest.approx(21.16)
    assert s["zwaan_warm_decode_last"] == pytest.approx(27.21)
    assert s["cold_vs_warm_exact_per_trial"] == [True, False, True]
    assert s["speedup_median_vs_oo0"] == pytest.approx(round(21.16 / 14.52, 4))
