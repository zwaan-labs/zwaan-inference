#!/usr/bin/env python3
"""Wave 5 (Gemma 4 26B regression) and Release Sanitizer Gate modes for S2 Colab SM75."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from colab_z10f_qwen4_probes import compare_greedy_tokens
from colab_z10f_qwen4_t4 import _run_llama_ref_row, _run_z5_metrics
from colab_z10f_real_models import _strip_tokens, _write_atomic
from colab_z10f_s1_manifests import GEMMA4_26B_PIN, S1_COMPANION_PAIRS, S1_WORKLOADS
from colab_z10f_s1_probes import (
    _emit_hb, build_llama_ref_once, download_pinned_file,
    extract_batch_metrics, run_cmd_with_output_hb, run_subproc_with_file_hb,
    summarize_matched_context,
)

ASAN_TARGETS: tuple[str, ...] = (
    "test_zwaan_recurrent_tx", "test_zwaan_spec_controller", "test_zwaan_spec_sidecar",
    "test_zwaan_spec_dflash2", "test_zwaan_z4_architectures", "test_zwaan_z8_arch_expansion",
    "test_zwaan_arch_dsub4_internal", "test_zwaan_hybrid_split_batch",
    "test_zwaan_repack_loader",
    "test_zwaan_ext_c99_abi", "test_zwaan_c99_abi", "test_zwaan_arch_zero_abi",
)
TSAN_TARGETS: tuple[str, ...] = (
    "test_zwaan_recurrent_tx", "test_zwaan_spec_controller",
    "test_zwaan_spec_sidecar", "test_zwaan_spec_dflash2",
    "test_zwaan_hybrid_split_batch", "test_zwaan_repack_loader",
    "test_zwaan_ext_c99_abi", "test_zwaan_c99_abi",
)
RELEASE_GPU_TARGETS: tuple[str, ...] = (
    "test_zwaan_recurrent_tx", "test_zwaan_spec_controller", "test_zwaan_spec_sidecar",
    "test_zwaan_spec_dflash2", "test_zwaan_z4_architectures", "test_zwaan_z8_arch_expansion",
    "test_zwaan_arch_dsub4_internal", "test_zwaan_hybrid_split_batch",
    "test_zwaan_repack_loader", "test_zwaan_c99_abi", "test_zwaan_ext_c99_abi",
    "test_zwaan_cuda_graph_stress", "test_zwaan_expert_cache_gpu",
    "test_zwaan_expert_cache_hardening_gpu",
)


def run_mode_gemma4_26b(
    work: Path, bdir: Path, ggml_dir: Path, zenv: dict[str, str], hw: dict[str, Any],
    thr: int, out_p: Path, res: dict[str, Any], *, keep_models: bool = False,
    subproc_timeout_s: int = 600,
) -> None:
    hb_p = work / "closure_hb.json"
    cache_dir = (work / "models/_verified_cache") if keep_models else None
    ti = download_pinned_file(
        GEMMA4_26B_PIN["target"], work / "models/gemma4_26b", timeout=900,
        hb_path=hb_p, hb_phase="gemma4_26b_dl", cache_dir=cache_dir,
    )
    res["downloads"]["gemma4_26b"] = ti
    _write_atomic(out_p, res)
    if ti["status"] != "OK":
        res["status"] = "DOWNLOAD_FAILED"
        _write_atomic(out_p, res)
        return
    model_p = Path(ti["path"])
    lbin, ldir = build_llama_ref_once(work, ggml_dir, hw, hb_path=hb_p)
    lenv = {**zenv, "LD_LIBRARY_PATH": f"{ldir}:{zenv.get('LD_LIBRARY_PATH', '')}"}
    binary = bdir / "z5_native_bench"
    vrec: dict[str, Any] = {"pin": GEMMA4_26B_PIN["target"], "contexts": []}
    res["native_metrics"] = {"gemma4_26b": vrec}
    try:
        for ctx_len, pp_len in ((512, 64), (2048, 256)):
            cold_toks, warm_toks, warm_psha = None, None, None
            c_rec: dict[str, Any] = {
                "allocated_n_ctx": ctx_len, "real_filled_ctx_tokens": pp_len,
                "matched_gen_len": 64, "zwaan": {}, "llama_ref": {},
            }
            for kind, cold, trials in (("cold", True, 1), ("warm", False, 3)):
                _emit_hb(hb_p, f"gemma4_26b_{ctx_len}_{kind}")
                zr = _run_z5_metrics(
                    binary, zenv, model_p, f"s2_gemma4_26b_{ctx_len}_{kind}",
                    ctx_len, pp_len, 64, ngl=99, ec_mode="off", ec_slots=0,
                    cold=cold, threads=thr, trials=trials,
                    hb_path=hb_p, hb_phase=f"gemma4_26b_{ctx_len}_{kind}", timeout_s=subproc_timeout_s,
                )
                if zr.get("status") == "OK":
                    if cold:
                        cold_toks = zr.get("gen_tokens")
                    else:
                        warm_toks, warm_psha = zr.get("gen_tokens"), zr.get("prompt_ids_sha256")
                last_t = zr["trials"][-1] if zr.get("trials") else {}
                c_rec["zwaan"][kind] = {
                    "measurement_mode": kind, "batch_metrics": extract_batch_metrics(last_t),
                    "majflt": last_t.get("majflt"), "swap_delta_mib": last_t.get("swap_delta_mib"),
                    **_strip_tokens(zr),
                }
            c_rec["cold_vs_warm_parity"] = compare_greedy_tokens(cold_toks, warm_toks)
            for oo in (0, 1):
                _emit_hb(hb_p, f"gemma4_26b_{ctx_len}_llama_oo{oo}")
                c_rec["llama_ref"][f"op_offload_{oo}"] = _run_llama_ref_row(
                    lbin, lenv, model_p, ctx_len, pp_len, thr, oo, warm_toks, warm_psha,
                    gen_len=64, warmup=True, trials=3, cold_tokens=cold_toks,
                    hb_path=hb_p, hb_phase=f"gemma4_26b_{ctx_len}_llama_oo{oo}", timeout_s=subproc_timeout_s,
                )
            c_rec.update(summarize_matched_context(c_rec))
            vrec["contexts"].append(c_rec)
            _write_atomic(out_p, res)
    finally:
        if not keep_models:
            shutil.rmtree(work / "models/gemma4_26b", ignore_errors=True)
    all_ok = bool(vrec["contexts"]) and all(
        ((c["zwaan"].get("cold") or {}).get("status") == "OK")
        and ((c["zwaan"].get("warm") or {}).get("status") == "OK")
        and ((c["llama_ref"].get("op_offload_0") or {}).get("status") == "OK")
        for c in vrec["contexts"]
    )
    res["status"] = "PASS" if all_ok else "PARTIAL"


def _prepare_cpu_ggml_dir(ggml_dir: Path, work: Path) -> Path:
    cpu_dir = work / "ggml_cpu_only"
    if cpu_dir.exists():
        shutil.rmtree(cpu_dir, ignore_errors=True)
    cpu_dir.mkdir(parents=True, exist_ok=True)
    if ggml_dir.is_dir():
        for entry in sorted(ggml_dir.iterdir()):
            if "cuda" in entry.name.lower():
                continue
            dst = cpu_dir / entry.name
            dst.symlink_to(entry)
    return cpu_dir


def _san_target_cmd(bdir: Path, tgt: str) -> list[str]:
    if tgt == "test_zwaan_c99_abi":
        return [str(bdir / tgt), str(bdir / "out/libzwaan_native_engine.so")]
    if tgt == "test_zwaan_ext_c99_abi":
        return [str(bdir / tgt), str(bdir / "out/libzwaan_native_ext.so")]
    return [str(bdir / tgt)]


def _build_tsan_cpu_ggml(
    work: Path, src_dir: Path, san_flags: str, run_env: dict[str, str], hb_p: Path, ncpu: int,
) -> Path:
    gbuild = work / "build_ggml_tsan"
    if gbuild.exists():
        shutil.rmtree(gbuild, ignore_errors=True)
    cfg_cmd = [
        "cmake", "-S", str(src_dir / "engine/cmake/ggml_substrate"), "-B", str(gbuild),
        f"-DZWAAN_GGML_SRC_DIR={work / 'llama_ggml/ggml'}",
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_OPENMP=OFF", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=OFF",
        "-DGGML_NATIVE=OFF", "-DGGML_CUDA=OFF",
        f"-DCMAKE_C_FLAGS={san_flags}", f"-DCMAKE_CXX_FLAGS={san_flags}",
        "-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread",
    ]
    run_cmd_with_output_hb(cfg_cmd, hb_path=hb_p, phase="tsan_ggml_cmake", env=run_env, timeout=300)
    run_cmd_with_output_hb(
        ["cmake", "--build", str(gbuild), f"-j{ncpu}"],
        hb_path=hb_p, phase="tsan_ggml_build", env=run_env, timeout=600,
    )
    return gbuild / "bin"


def _run_san_suite(
    kind: str, bdir: Path, src_dir: Path, inc_dir: Path, ggml_dir: Path,
    targets: tuple[str, ...], san_flags: str, run_env: dict[str, str],
    hb_p: Path, work: Path, ncpu: int,
) -> dict[str, Any]:
    suite_res: dict[str, Any] = {"kind": kind, "targets": [], "status": "IN_PROGRESS"}
    if bdir.exists():
        shutil.rmtree(bdir, ignore_errors=True)
    link_flags = ["-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread", "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread"] if kind == "tsan" else []
    cfg_cmd = [
        "cmake", "-S", str(src_dir / "engine"), "-B", str(bdir),
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DZWAAN_BUILD_TESTS=ON",
        f"-DZWAAN_GGML_INCLUDE_DIR={inc_dir}", f"-DZWAAN_GGML_LIB_DIR={ggml_dir}",
        f"-DCMAKE_C_FLAGS={san_flags}", f"-DCMAKE_CXX_FLAGS={san_flags}", *link_flags,
    ]
    try:
        run_cmd_with_output_hb(cfg_cmd, hb_path=hb_p, phase=f"{kind}_cmake", env=run_env, timeout=300)
        run_cmd_with_output_hb(
            ["cmake", "--build", str(bdir), f"-j{ncpu}", "--target", "zwaan_native_engine", "zwaan_native_ext", *targets],
            hb_path=hb_p, phase=f"{kind}_build", env=run_env, timeout=900,
        )
        cpu_ggml_dir = _prepare_cpu_ggml_dir(ggml_dir, work)
        env = {
            **run_env,
            "CUDA_VISIBLE_DEVICES": "",
            "ZWAAN_BACKEND_DIR": str(cpu_ggml_dir),
            "LD_LIBRARY_PATH": f"{bdir / 'out'}:{cpu_ggml_dir}:{run_env.get('LD_LIBRARY_PATH', '')}",
        }
        all_ok = True
        max_attempts = 12 if kind == "tsan" else 1
        for tgt in targets:
            log_p = work / f"s2_{kind}_{tgt}.log"
            rc: int | str = 1
            txt = ""
            retries = 0
            for attempt in range(max_attempts):
                retries = attempt
                rc = run_subproc_with_file_hb(
                    _san_target_cmd(bdir, tgt), hb_path=hb_p, phase=f"{kind}_{tgt}",
                    env=env, stderr_path=log_p, watch_paths=(log_p,), timeout_s=300, merge_stdout=True,
                )
                txt = log_p.read_text(encoding="utf-8", errors="replace") if log_p.is_file() else ""
                aslr_clash = (
                    kind == "tsan" and rc != 0
                    and "unexpected memory mapping" in txt
                    and "WARNING: ThreadSanitizer" not in txt
                )
                if not aslr_clash:
                    break
            suite_res["targets"].append({
                "target": tgt, "rc": rc, "log": log_p.name, "tail": txt[-600:], "aslr_retries": retries,
            })
            if rc != 0:
                all_ok = False
        suite_res["status"] = "PASS" if all_ok else "FAIL"
    finally:
        shutil.rmtree(bdir, ignore_errors=True)
    return suite_res


def run_mode_sanitizer_gate(
    work: Path, ggml_dir: Path, zenv: dict[str, str], out_p: Path, res: dict[str, Any],
    *, suites: tuple[str, ...] = ("asan", "tsan"),
) -> None:
    req = tuple(s for s in suites if s)
    if not req or not set(req).issubset({"asan", "tsan"}):
        raise ValueError(f"invalid sanitizer suites: {suites}")
    hb_p = work / "closure_hb.json"
    src_dir = work / "src_cand"
    inc_dir = work / "llama_ggml/ggml/include"
    ncpu = max(1, os.cpu_count() or 2)
    base_env = {**zenv, "CUDA_VISIBLE_DEVICES": ""}
    asan_res: dict[str, Any] | None = None
    tsan_res: dict[str, Any] | None = None
    res["native_metrics"] = {"asan_ubsan": None, "tsan": None, "requested_suites": list(req)}
    if "asan" in req:
        asan_env = {
            **base_env,
            "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:allocator_may_return_null=1",
            "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
        }
        asan_res = _run_san_suite(
            "asan", work / "build_asan", src_dir, inc_dir, ggml_dir,
            ASAN_TARGETS, "-fsanitize=address,undefined -fno-omit-frame-pointer -O1",
            asan_env, hb_p, work, ncpu,
        )
        res["native_metrics"]["asan_ubsan"] = asan_res
        _write_atomic(out_p, res)
    if "tsan" in req:
        tsan_env = {**base_env, "TSAN_OPTIONS": "halt_on_error=1:second_deadlock_stack=1"}
        tsan_flags = "-fsanitize=thread -fno-omit-frame-pointer -O1"
        try:
            tsan_ggml_bin = _build_tsan_cpu_ggml(work, src_dir, tsan_flags, base_env, hb_p, ncpu)
            tsan_res = _run_san_suite(
                "tsan", work / "build_tsan", src_dir, inc_dir, tsan_ggml_bin,
                TSAN_TARGETS, tsan_flags, tsan_env, hb_p, work, ncpu,
            )
        finally:
            shutil.rmtree(work / "build_ggml_tsan", ignore_errors=True)
        res["native_metrics"]["tsan"] = tsan_res
    statuses = [r["status"] for r in (asan_res, tsan_res) if r is not None]
    res["status"] = "PASS" if (statuses and all(s == "PASS" for s in statuses)) else "FAIL"
    _write_atomic(out_p, res)


def run_mode_s2_diag(
    work: Path, bdir: Path, zenv: dict[str, str], thr: int, rows_p: Path, out_p: Path,
    res: dict[str, Any], download_variant_fn: Any, *, keep_models: bool = True,
) -> None:
    """Wave D1: targeted physical correctness diagnostics (z4k-parity, expert-bytes, determinism, spec-div-diag)."""
    hb_p = work / "closure_hb.json"
    shared_dir = (work / "models/_shared_shards") if keep_models else None
    cache_dir = (work / "models/_verified_cache") if keep_models else None
    run_cmd_with_output_hb(
        ["cmake", "--build", str(bdir), f"-j{max(1, os.cpu_count() or 2)}", "--target", "z10f_s2_diag"],
        hb_path=hb_p, phase="s2_diag_build", timeout=600,
    )
    dbin = bdir / "z10f_s2_diag"
    checks: list[dict[str, Any]] = []

    def _exec(tag: str, cmd: list[str], extra_env: dict[str, str] | None = None, timeout_s: int = 420) -> None:
        se_p = work / f"s2_diag_{tag}.log"
        env = {**zenv, "ZWAAN_SPLIT_TIMERS": "1", "ZWAAN_REPACK_TRACE": "1", **(extra_env or {})}
        rc = run_subproc_with_file_hb(
            cmd, hb_path=hb_p, phase=f"s2_diag_{tag}", env=env,
            stderr_path=se_p, watch_paths=(rows_p, se_p), timeout_s=timeout_s,
        )
        checks.append({"tag": tag, "rc": rc, "stderr_log": se_p.name})
        res["native_metrics"] = {"checks": checks}
        _write_atomic(out_p, res)

    # 1. Qwen4-35B-A3B UD-Q4_K_M: z4k-parity, expert-bytes, determinism, spec-div-diag.
    q4_p, q4_dl = download_variant_fn("ud_q4_k_m_3260a77d", work / "models/ud_q4_k_m", hb_path=hb_p, hb_prefix="s2d_q4", shared_cache_dir=shared_dir)
    res["downloads"]["ud_q4_k_m_3260a77d"] = q4_dl
    q4d_info = download_pinned_file(S1_COMPANION_PAIRS["qwen4_dflash2"]["draft"], work / "models/qwen4_dflash2/draft", timeout=480, hb_path=hb_p, hb_phase="s2d_q4d", cache_dir=cache_dir)
    res["downloads"]["qwen4_dflash2_draft"] = q4d_info
    if q4_p is not None:
        _exec("q4_z4k_parity", [str(dbin), "--mode", "z4k-parity", "--model", str(q4_p), "--threads", str(thr), "--jsonl-out", str(rows_p)])
        _exec("q4_expert_bytes", [str(dbin), "--mode", "expert-bytes", "--model", str(q4_p), "--ngl", "99", "--ec-slots", "2048", "--threads", str(thr), "--jsonl-out", str(rows_p)])
        for dtag, ec, rp, oo, ple in (
            ("det_ec_off_rp0", "off", "0", "0", "0"),
            ("det_ec_off_rp1", "off", "native", "0", "0"),
            ("det_ec_lfu_rp1", "lfu", "native", "0", "0"),
            ("det_ec_lfu_rp1_oo1", "lfu", "native", "1", "0"),
        ):
            _exec(f"q4_{dtag}", [str(dbin), "--mode", "determinism", "--model", str(q4_p), "--ngl", "99", "--cpu-moe", "1",
                                 "--repack", rp, "--ec", ec, "--ec-slots", "2048", "--oo", oo, "--ple-storage", ple,
                                 "--ctx", "512", "--pp", "64", "--gen", "32", "--trials", "3", "--threads", str(thr),
                                 "--jsonl-out", str(rows_p)])
        q4d_p = Path(q4d_info["path"]) if q4d_info.get("status") == "OK" else None
        for arm, wl_k, ec, hs in (
            ("ngram_force", "editing", "off", "0"),
            ("ngram_force", "editing", "lfu", "1"),
            ("ngram_force", "natural_language", "lfu", "1"),
            ("native_mtp_force", "editing", "lfu", "1"),
            ("companion_force", "editing", "off", "0"),
            ("companion_force", "editing", "lfu", "1"),
        ):
            if arm == "companion_force" and q4d_p is None:
                continue
            cmd = [str(dbin), "--mode", "spec-div-diag", "--scenario", "matrix", "--model", str(q4_p),
                   "--companion-method", "dflash2", "--arm", arm, "--workload", S1_WORKLOADS[wl_k],
                   "--ngl", "99", "--cpu-moe", "1", "--ec", ec, "--hybrid-split", hs, "--ctx", "512",
                   "--gen", "64", "--threads", str(thr), "--jsonl-out", str(rows_p)]
            if q4d_p is not None and arm == "companion_force":
                cmd.extend(["--draft", str(q4d_p)])
            _exec(f"q4_spec_{arm}_{wl_k}_{ec}", cmd, {"ZWAAN_PARITY_TRACE_LAYERS": "1"}, timeout_s=480)

    # 2. LFM3-1.7B DFlash2 turn-2 diagnostic (d2d=1, d2d=0, CPU ngl=0).
    lfm_t = download_pinned_file(S1_COMPANION_PAIRS["lfm3_dflash2"]["target"], work / "models/lfm3_dflash2/target", timeout=480, hb_path=hb_p, hb_phase="s2d_lfm_t", cache_dir=cache_dir)
    lfm_d = download_pinned_file(S1_COMPANION_PAIRS["lfm3_dflash2"]["draft"], work / "models/lfm3_dflash2/draft", timeout=360, hb_path=hb_p, hb_phase="s2d_lfm_d", cache_dir=cache_dir)
    res["downloads"]["lfm3_dflash2"] = {"target": lfm_t, "draft": lfm_d}
    if lfm_t.get("status") == "OK" and lfm_d.get("status") == "OK":
        for tag, ngl, d2d in (("d2d1", "99", "1"), ("d2d0", "99", "0"), ("cpu", "0", "0")):
            _exec(f"lfm3_mt_{tag}", [str(dbin), "--mode", "spec-div-diag", "--scenario", "multiturn",
                                     "--model", lfm_t["path"], "--draft", lfm_d["path"], "--companion-method", "dflash2",
                                     "--workload", S1_WORKLOADS["natural_language"], "--ngl", ngl, "--cpu-moe", "0",
                                     "--d2d", d2d, "--ctx", "512", "--threads", str(thr), "--jsonl-out", str(rows_p)], timeout_s=240)

    # 3. Gemma4 E2B + Assistant (ngram natural_language, companion reasoning; fa=1 vs fa=0).
    g4_t = download_pinned_file(S1_COMPANION_PAIRS["gemma4_e2b_assistant"]["target"], work / "models/gemma4_e2b_assistant/target", timeout=480, hb_path=hb_p, hb_phase="s2d_g4e_t", cache_dir=cache_dir)
    g4_d = download_pinned_file(S1_COMPANION_PAIRS["gemma4_e2b_assistant"]["draft"], work / "models/gemma4_e2b_assistant/draft", timeout=360, hb_path=hb_p, hb_phase="s2d_g4e_d", cache_dir=cache_dir)
    res["downloads"]["gemma4_e2b_assistant"] = {"target": g4_t, "draft": g4_d}
    if g4_t.get("status") == "OK" and g4_d.get("status") == "OK":
        for arm, wl_k, fa in (
            ("ngram_force", "natural_language", "1"),
            ("ngram_force", "natural_language", "0"),
            ("companion_force", "reasoning", "1"),
            ("companion_force", "reasoning", "0"),
        ):
            _exec(f"g4e_{arm}_{wl_k}_fa{fa}", [str(dbin), "--mode", "spec-div-diag", "--scenario", "matrix",
                                               "--model", g4_t["path"], "--draft", g4_d["path"], "--companion-method", "gemma4_assistant",
                                               "--arm", arm, "--workload", S1_WORKLOADS[wl_k], "--ngl", "99", "--cpu-moe", "0",
                                               "--fa", fa, "--ec", "off", "--ctx", "512", "--gen", "64", "--threads", str(thr),
                                               "--jsonl-out", str(rows_p)], timeout_s=240)

    res["status"] = "PASS" if (checks and all(c["rc"] == 0 for c in checks)) else "PARTIAL"
    _write_atomic(out_p, res)


def run_mode_release_gpu_tests(
    work: Path, bdir: Path, zenv: dict[str, str], thr: int, out_p: Path, res: dict[str, Any],
    *, keep_models: bool = True,
) -> None:
    """Build and execute all 14 Release GPU/concurrency tests including the 3 CLI-arg targets."""
    from colab_z10f_real_models import REAL_MODELS_MANIFEST

    hb_p = work / "closure_hb.json"
    cache_dir = (work / "models/_verified_cache") if keep_models else None
    run_cmd_with_output_hb(
        ["cmake", "--build", str(bdir), f"-j{max(1, os.cpu_count() or 2)}", "--target", "z5_native_bench", *RELEASE_GPU_TARGETS],
        hb_path=hb_p, phase="release_gpu_build", timeout=900,
    )
    manifest_map = {e["key"]: e for e in REAL_MODELS_MANIFEST}
    q2_spec = {**manifest_map["qwen2_q40"], "path": manifest_map["qwen2_q40"]["filename"], "expected_sha256": None}
    ol_spec = {**manifest_map["olmoe_q40"], "path": manifest_map["olmoe_q40"]["filename"], "expected_sha256": None}
    q2_dl = download_pinned_file(q2_spec, work / "models/rel_qwen2", timeout=360, hb_path=hb_p, hb_phase="rel_dl_qwen2", cache_dir=cache_dir)
    ol_dl = download_pinned_file(ol_spec, work / "models/rel_olmoe", timeout=600, hb_path=hb_p, hb_phase="rel_dl_olmoe", cache_dir=cache_dir)
    res["downloads"]["qwen2_q40"] = q2_dl
    res["downloads"]["olmoe_q40"] = ol_dl
    profile_p = work / "olmoe_q40.argetrc"
    if ol_dl.get("status") == "OK":
        run_subproc_with_file_hb(
            [str(bdir / "z5_native_bench"), "--model", ol_dl["path"], "--mode", "moe-cpu", "--ngl", "99",
             "--ctx", "512", "--pp", "64", "--gen", "32", "--trials", "1", "--threads", str(thr),
             "--routing-ring", "--export-trace", str(profile_p)],
            hb_path=hb_p, phase="rel_gen_argetrc", env=zenv, stderr_path=work / "rel_argetrc.log",
            watch_paths=(profile_p, work / "rel_argetrc.log"), timeout_s=300,
        )
    results: list[dict[str, Any]] = []
    all_ok = True
    for tgt in RELEASE_GPU_TARGETS:
        log_p = work / f"s2_rel_{tgt}.log"
        if tgt == "test_zwaan_c99_abi":
            cmd = [str(bdir / tgt), str(bdir / "out/libzwaan_native_engine.so")]
        elif tgt == "test_zwaan_ext_c99_abi":
            cmd = [str(bdir / tgt), str(bdir / "out/libzwaan_native_ext.so")]
        elif tgt == "test_zwaan_cuda_graph_stress":
            if q2_dl.get("status") != "OK":
                results.append({"target": tgt, "rc": "DL_FAIL"}); all_ok = False; continue
            cmd = [str(bdir / tgt), q2_dl["path"]]
        elif tgt in ("test_zwaan_expert_cache_gpu", "test_zwaan_expert_cache_hardening_gpu"):
            if ol_dl.get("status") != "OK" or not profile_p.is_file():
                results.append({"target": tgt, "rc": "MISSING_PROFILE"}); all_ok = False; continue
            cmd = [str(bdir / tgt), ol_dl["path"], str(profile_p)]
        else:
            cmd = [str(bdir / tgt)]
        rc = run_subproc_with_file_hb(
            cmd, hb_path=hb_p, phase=f"rel_{tgt}", env=zenv, stderr_path=log_p,
            watch_paths=(log_p,), timeout_s=600, merge_stdout=True,
        )
        tail = log_p.read_text(encoding="utf-8", errors="replace")[-500:] if log_p.is_file() else ""
        results.append({"target": tgt, "rc": rc, "log": log_p.name, "tail": tail})
        if rc != 0:
            all_ok = False
        res["native_metrics"] = {"release_gpu_tests": results}
        _write_atomic(out_p, res)
    res["status"] = "PASS" if all_ok else "FAIL"
    _write_atomic(out_p, res)
