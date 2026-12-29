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
from colab_z10f_s1_manifests import GEMMA4_26B_PIN
from colab_z10f_s1_probes import (
    _emit_hb, build_llama_ref_once, download_pinned_file,
    extract_batch_metrics, run_cmd_with_output_hb, run_subproc_with_file_hb,
)

ASAN_TARGETS: tuple[str, ...] = (
    "test_zwaan_recurrent_tx", "test_zwaan_spec_controller", "test_zwaan_spec_sidecar",
    "test_zwaan_spec_dflash2", "test_zwaan_z4_architectures", "test_zwaan_z8_arch_expansion",
    "test_zwaan_arch_dsub4_internal", "test_zwaan_hybrid_split_batch",
    "test_zwaan_ext_c99_abi", "test_zwaan_c99_abi", "test_zwaan_arch_zero_abi",
)
TSAN_TARGETS: tuple[str, ...] = (
    "test_zwaan_recurrent_tx", "test_zwaan_spec_controller",
    "test_zwaan_spec_sidecar", "test_zwaan_spec_dflash2",
    "test_zwaan_hybrid_split_batch", "test_zwaan_ext_c99_abi", "test_zwaan_c99_abi",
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
