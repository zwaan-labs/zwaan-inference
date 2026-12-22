#!/usr/bin/env python3
"""Run the same native validation checks against source libraries or installed wheels."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict
from functools import partial
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_VALIDATION_DIR = str(Path(__file__).resolve().parent)
if _VALIDATION_DIR not in sys.path:
    sys.path.insert(0, _VALIDATION_DIR)

from z02_matrix import (  # noqa: E402
    PROMPT_TEMPLATES,
    compare,
    describe_kernel_dispatch,
    evaluate_task_quality,
    pci_id,
    row_metrics,
    run_z02_matrix as _run_z02_matrix_impl,
    top_ranked,
)

CPU_PACKAGE = "zwaan-inference"
CUDA_PACKAGE = "zwaan-inference-cuda"
EXIT_CODES = {"PASS": 0, "FAIL": 1, "SKIP": 3, "NOT_TESTED": 4, "INFRASTRUCTURE_ERROR": 2}
ABI_INVALID_ARGUMENT = 1
ABI_CANCELLED = 6
MODEL_CASES = (
    "cold_prefill", "retained_prefix", "incremental_prefill", "rollback_reuse",
    "reset_and_reuse", "failed_append_rollback", "cancel_before_launch", "stale_prefix_fault",
)


class LogitsView(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("abi_version", ct.c_uint32),
        ("data", ct.POINTER(ct.c_float)), ("vocab_size", ct.c_int32),
        ("_pad", ct.c_uint32), ("generation", ct.c_uint64),
    ]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe(*cmd, cwd=None):
    try:
        result = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}
    if result.returncode:
        return {"error": result.stderr.strip() or result.stdout.strip() or str(result.returncode)}
    return {"output": result.stdout.strip()}


def mapped_libraries():
    maps_path = Path("/proc/self/maps")
    if maps_path.is_file():
        maps = maps_path.read_text()
        return sorted({Path(line.split(maxsplit=5)[-1]).name for line in maps.splitlines()
                       if re.search(r"/lib(?:ggml|llama|cuda|cublas)[^/]*\.so", line)})
    # On macOS, inspect loaded Mach-O images via dyld instead of Linux /proc/self/maps.
    if platform.system() == "Darwin":
        libc = ct.CDLL(None)
        libc._dyld_image_count.restype = ct.c_uint32
        libc._dyld_get_image_name.argtypes = [ct.c_uint32]
        libc._dyld_get_image_name.restype = ct.c_char_p
        found = set()
        for i in range(int(libc._dyld_image_count())):
            raw = libc._dyld_get_image_name(i)
            if not raw:
                continue
            name = Path(raw.decode("utf-8", "replace")).name
            if re.search(r"^lib(?:ggml|llama|cuda|cublas|zwaan)[^/]*\.(?:dylib|so)", name):
                found.add(name)
        return sorted(found)
    return []


def hardware():
    nv = probe("nvidia-smi", "-q", "-x")
    result = {
        "arch": platform.machine(), "os": platform.system(), "kernel": platform.release(),
        "python": platform.python_version(), "logical_cpus": os.cpu_count(),
        "environment": ("colab" if os.environ.get("COLAB_RELEASE_TAG")
                        else "ci" if os.environ.get("CI") else "local_or_server"),
        "nvidia": nv if "error" in nv else {},
    }
    if Path("/proc/cpuinfo").is_file():
        match = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)
        result["cpu"] = match[1] if match else None
    if Path("/proc/meminfo").is_file():
        match = re.search(r"^MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text(), re.MULTILINE)
        result["host_ram_bytes"] = int(match[1]) * 1024 if match else None
    if "output" in nv:
        try:
            info = ET.fromstring(nv["output"])
            result["nvidia"] = {
                "driver": info.findtext("driver_version"),
                "driver_cuda_max": info.findtext("cuda_version"),
                "gpus": [{
                    "name": gpu.findtext("product_name"),
                    "pci": pci_id(gpu.findtext("pci/pci_bus_id") or ""),
                    "compute_capability": gpu.findtext("compute_cap"),
                    "memory_total": gpu.findtext("fb_memory_usage/total"),
                    "memory_free": gpu.findtext("fb_memory_usage/free"),
                } for gpu in info.findall("gpu")],
            }
            cc = probe("nvidia-smi", "--query-gpu=pci.bus_id,compute_cap", "--format=csv,noheader")
            by_pci = {}
            for row in cc.get("output", "").splitlines():
                pci, _, capability = row.partition(",")
                by_pci[pci_id(pci)] = capability.strip()
            for gpu in result["nvidia"]["gpus"]:
                gpu["compute_capability"] = by_pci.get(gpu["pci"]) or gpu["compute_capability"]
        except (ET.ParseError, ValueError) as exc:
            result["nvidia"] = {"error": f"Could not parse NVIDIA inventory: {exc}"}
    return result


def record(report, name, outcome, **details):
    report["tests"][name] = {"outcome": outcome, **details}


def abi_position(ctx):
    fn = ctx._lib.zwaan_kv_seq_pos_max
    fn.argtypes = [ct.c_void_p, ct.c_int32, ct.POINTER(ct.c_int32)]
    fn.restype = ct.c_int32
    pos = ct.c_int32()
    status = fn(ctx._handle, 0, ct.byref(pos))
    check(status == 0, f"KV position query returned ABI status {status}")
    return pos.value


def abi_context_call(ctx, symbol, *args):
    fn = getattr(ctx._lib, symbol)
    fn.argtypes = [ct.c_void_p, *([ct.c_int32] * len(args))]
    fn.restype = (
        None if symbol in ("zwaan_context_cancel", "zwaan_context_reset_cancel") else ct.c_int32
    )
    status = fn(ctx._handle, *args)
    check(status in (0, None), f"{symbol} returned ABI status {status}")


def snapshot(ctx, vocab):
    token = ctx.sample_greedy()
    fn = ctx._lib.zwaan_context_get_logits_view
    fn.argtypes = [ct.c_void_p, ct.c_int32, ct.POINTER(LogitsView)]
    fn.restype = ct.c_int32
    view = LogitsView(ct.sizeof(LogitsView), 1)
    status = fn(ctx._handle, -1, ct.byref(view))
    check(status == 0 and view.vocab_size == vocab and bool(view.data),
          f"Invalid logits view (status {status}, vocab {view.vocab_size})")
    # The ABI view is borrowed. Copy before any mutation of this context.
    logits = view.data[:vocab]
    check(all(map(math.isfinite, logits)), "Non-finite logits")
    check(0 <= token < vocab and logits[token] == max(logits), "Greedy token disagrees with logits")
    return token, logits


def continuation(ctx, model, prompt_size, count, vocab, teacher_ids=None):
    rows = []
    for index in range(count):
        row = snapshot(ctx, vocab)
        rows.append(row)
        if index == count - 1 or (teacher_ids is None and model.is_eog(row[0])):
            break
        token = row[0] if teacher_ids is None else teacher_ids[index]
        ctx.decode(token, pos=prompt_size + index)
    return rows


def expect_status(call, expected):
    from zwaan.native import NativeEngineError

    try:
        call()
    except NativeEngineError as exc:
        check(exc.status == expected, f"Expected status {expected}, got {exc.status}: {exc}")
    else:
        raise ValueError(f"Expected ABI status {expected}, but operation succeeded")


def fixture_tokens(model, size, prompt_name="observatory_needle"):
    body_text, tail_text, _ = PROMPT_TEMPLATES[prompt_name]
    body = model.tokenize(body_text, add_special=False)
    tail = model.tokenize(tail_text, add_special=False)
    check(body and 0 < len(tail) < size, f"Prompt fixture {prompt_name!r} does not fit size={size}")
    repeat = size - len(tail)
    return (body * ((repeat + len(body) - 1) // len(body)))[:repeat] + tail


def run_shape_matrix(report, model, spec, config, tokens, cold, vocab, teacher_ids):
    size = len(tokens)
    for ubatch in spec["matrix_ubatches"]:
        cold_case = f"matrix_cold_{ubatch}"
        warm_case = f"matrix_matched_warm_{ubatch}"
        try:
            with model.create_context(n_ubatch=ubatch, **config) as ctx:
                check(abi_position(ctx) == -1, "Matrix cold context is not empty")
                ctx.prefill(tokens)
                shaped = continuation(ctx, model, size, len(cold), vocab, teacher_ids=teacher_ids)
            equal, details = compare(cold, shaped, spec)
            record(report, cold_case, "PASS" if equal else "FAIL", **details)
            if ubatch == size:
                record(report, warm_case, "NOT_TESTED", detail="No internal microbatch boundary")
                continue
            prefix = max(ubatch, spec["prefix_tokens"] // ubatch * ubatch)
            with model.create_context(n_ubatch=ubatch, **config) as ctx:
                ctx.prefill(tokens[:prefix], compute_last_logits=False)
                observed = abi_position(ctx)
                check(observed == prefix - 1, "Matrix prefix did not reach the intended boundary")
                ctx.prefill(tokens[prefix:], pos_start=prefix)
                warm = continuation(ctx, model, size, len(cold), vocab, teacher_ids=teacher_ids)
            _, details = compare(shaped, warm, spec)
            exact = details["bit_exact_logits"] and [token for token, _ in shaped] == details["greedy_token_ids"]
            record(report, warm_case, "PASS" if exact else "FAIL", retained_last_position=observed, **details)
        except (RuntimeError, ValueError) as exc:
            case = warm_case if cold_case in report["tests"] else cold_case
            record(report, case, "FAIL", detail=str(exc))


def run_z02_matrix(report, model, info, spec):
    return _run_z02_matrix_impl(
        report, model, info, spec,
        abi_position=abi_position, check=check, continuation=continuation,
        fixture_tokens=fixture_tokens, record=record,
    )


def run_model(report, model, spec):
    info = model.info()
    size, prefix = spec["prompt_tokens"], spec["prefix_tokens"]
    cold_ubatch = spec["cold_chunk_tokens"] or size
    primary_prompt = (spec.get("prompts") or ["observatory_needle"])[0]
    tokens = fixture_tokens(model, size, prompt_name=primary_prompt)
    report["model"]["info"] = asdict(info)
    report["prompt_token_ids"] = tokens
    report["kernel"] = describe_kernel_dispatch(spec, report.get("hardware"), spec["kv"], cold_ubatch)
    context_config = {
        "n_ctx": spec["context"], "n_threads": spec["threads"], "kv_type": spec["kv"],
        "kv_offload": spec["backend"] == "cuda", "flash_attn": spec["flash_attn"],
    }

    forced_ids = spec["teacher_token_ids"]
    if forced_ids is not None:
        check(all(0 <= token < info.vocab_size for token in forced_ids),
              "Teacher token ID is outside the loaded model vocabulary")
    with model.create_context(n_ubatch=cold_ubatch, **context_config) as ctx:
        check(abi_position(ctx) == -1, "Cold KV cache unexpectedly contains tokens")
        ctx.prefill(tokens)
        cold = continuation(ctx, model, size, spec["decode_tokens"], info.vocab_size, teacher_ids=forced_ids)
    cold_ids = [token for token, _ in cold]
    teacher_ids = forced_ids if forced_ids is not None else cold_ids[:-1]
    report["continuation_token_ids"] = teacher_ids
    record(report, "cold_prefill", "PASS", greedy_token_ids=cold_ids)

    for case in MODEL_CASES[1:]:
        observed = None
        try:
            ubatch = cold_ubatch
            if case in ("incremental_prefill", "failed_append_rollback"):
                ubatch = min(spec["chunk_tokens"], spec["context"] - prefix - 1)
            with model.create_context(n_ubatch=ubatch, **context_config) as ctx:
                if case == "reset_and_reuse":
                    ctx.prefill(tokens)
                    ctx.reset()
                    check(abi_position(ctx) == -1, "Reset did not clear KV position")
                    ctx.prefill(tokens)
                else:
                    cached = tokens[:prefix]
                    if case == "stale_prefix_fault":
                        wrong_token = next(token for token in tokens if token != tokens[0])
                        cached = [wrong_token if token != wrong_token else tokens[0] for token in cached]
                    ctx.prefill(cached, compute_last_logits=False)
                    if case == "rollback_reuse":
                        ctx.prefill(tokens[prefix:], pos_start=prefix)
                        abi_context_call(ctx, "zwaan_kv_rollback", 0, prefix, -1)
                    if case == "failed_append_rollback":
                        # The final invalid token is in a second microbatch, after the first append commits.
                        invalid_append = [tokens[prefix]] * ubatch + [info.vocab_size]
                        expect_status(partial(ctx.prefill, invalid_append, pos_start=prefix),
                                      ABI_INVALID_ARGUMENT)
                    if case == "cancel_before_launch":
                        abi_context_call(ctx, "zwaan_context_cancel")
                        expect_status(lambda: ctx.decode(tokens[prefix], pos=prefix), ABI_CANCELLED)
                        abi_context_call(ctx, "zwaan_context_reset_cancel")
                    observed = abi_position(ctx)
                    check(observed == prefix - 1,
                          f"Expected retained position {prefix - 1}, observed {observed}")
                    ctx.prefill(tokens[prefix:], pos_start=prefix)
                check(abi_position(ctx) == size - 1, "Prefill did not advance KV to end of prompt")
                rows = continuation(ctx, model, size, len(cold), info.vocab_size, teacher_ids=teacher_ids)
            equal, details = compare(cold, rows, spec)
            if case == "stale_prefix_fault":
                details["fault_detected"] = not equal
                equal = not equal
            record(report, case, "PASS" if equal else "FAIL", retained_last_position=observed, **details)
        except (RuntimeError, ValueError) as exc:
            record(report, case, "FAIL", retained_last_position=observed, detail=str(exc))

    if spec["matrix_ubatches"] and not spec.get("z02_enabled"):
        run_shape_matrix(report, model, spec, context_config, tokens, cold, info.vocab_size, teacher_ids)
    if spec.get("z02_enabled"):
        run_z02_matrix(report, model, info, spec)


def worker(spec):
    report = {"tests": {}, "hardware": hardware(), "backend": None, "kernel": None}
    report["memory"] = {"process_peak_rss_kib": None, "peak_vram_bytes": None}
    report["cuda_runtime_packages"] = {}
    if spec["library"]:
        sys.path.insert(0, spec["source_root"])

    try:
        from zwaan import NativeEngine, __version__

        report["package_version"] = __version__
        report["cuda_plugin_importable"] = importlib.util.find_spec("zwaan_cuda") is not None
        if not spec["library"]:
            check(metadata.version(CPU_PACKAGE) == __version__, "CPU wheel version disagrees with SDK")
        for package in (CUDA_PACKAGE, "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"):
            try:
                report["cuda_runtime_packages"][package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                pass

        if spec["plugin_cycle"]:
            check(report["cuda_runtime_packages"].get(CUDA_PACKAGE) == __version__
                  and report["cuda_plugin_importable"], "CUDA plugin is missing or mismatched")

        inventory = report["hardware"]["nvidia"].get("gpus", [])
        if spec["backend"] == "cuda" and not inventory:
            record(report, "backend_discovery", "SKIP", detail="No accessible NVIDIA GPU")
            return report
        if spec["backend"] == "cuda" and not spec["pci"] and len(inventory) != 1:
            record(report, "backend_discovery", "FAIL", detail="Select one GPU with --pci")
            return report

        with NativeEngine(library_path=spec["library"]) as engine:
            caps = engine.capabilities()
            devices = engine.devices()
            check(caps.implementation_name == "zwaan_native", f"Unexpected implementation {caps}")
            report["engine"] = {"capabilities": asdict(caps), "devices": [asdict(d) for d in devices]}
            selected_pci = None
            if spec["backend"] == "cuda":
                selected_pci = pci_id(spec["pci"]) if spec["pci"] else inventory[0]["pci"]
                check(any(gpu["pci"] == selected_pci for gpu in inventory), "PCI ID absent from physical inventory")
                check(any(d.backend_kind == "cuda" and pci_id(d.pci_bus_id) == selected_pci for d in devices),
                      "Requested physical GPU is absent from loaded GGML CUDA devices")
            else:
                check(any(d.backend_kind == "cpu" for d in devices),
                      "No loaded GGML CPU device; verify the backend plugin path")
            report["backend"] = {"requested": spec["backend"], "selected_pci": selected_pci}
            record(report, "backend_discovery", "PASS")
            if spec["model"]:
                model_path = Path(spec["model"])
                report["model"] = {
                    "file": model_path.name, "revision": spec["model_revision"],
                    "sha256": sha256(model_path), "weight_quantization": spec["weight_quantization"],
                }
                check(not spec["model_sha256"] or report["model"]["sha256"] == spec["model_sha256"],
                      "Model SHA256 mismatch")
                started = time.perf_counter()
                with engine.load_model(model_path, n_gpu_layers=spec["gpu_layers"], pci_bus_id=selected_pci) as model:
                    report["model"]["warm_file_load_seconds"] = time.perf_counter() - started
                    if spec.get("smoke_only"):
                        with model.create_context(n_ctx=128, n_ubatch=16, kv_offload=False) as ctx:
                            ctx.prefill(model.tokenize("Hello from Zwaan"))
                            check(ctx.sample_greedy() >= 0, "CPU inference after uninstall failed")
                        record(report, "cpu_inference_after_uninstall", "PASS")
                    else:
                        run_model(report, model, spec)
            libraries = mapped_libraries()
            report["engine"]["mapped_libraries"] = libraries
            check(not any(name.startswith("libllama") for name in libraries), "libllama loaded into native process")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        record(report, "model_execution" if report["backend"] else "backend_discovery",
               "FAIL", detail=str(exc))
    finally:
        # macOS reports ru_maxrss in bytes; Linux reports KiB.
        raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["memory"]["process_peak_rss_kib"] = (
            raw_rss // 1024 if platform.system() == "Darwin" else raw_rss
        )
    return report


def run_command(cmd, stage, report, *, cwd, env, timeout, native_worker=False):
    try:
        result = subprocess.run(cmd, cwd=cwd, env=env, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        record(report, stage, "INFRASTRUCTURE_ERROR", detail=str(exc))
        return None
    if result.returncode:
        crash_signals = (signal.SIGABRT, signal.SIGBUS, signal.SIGILL, signal.SIGSEGV)
        crashed = native_worker and -result.returncode in crash_signals
        record(report, stage, "FAIL" if crashed else "INFRASTRUCTURE_ERROR", returncode=result.returncode,
               stderr=result.stderr[-3000:], stdout=result.stdout[-1000:])
        return None
    return result.stdout


def run_worker(python, stage, spec, report, scratch, env):
    worker_report = scratch / f"{stage}.json"
    spec_path = scratch / f"{stage}-config.json"
    spec_path.write_text(json.dumps(spec))
    output = run_command([str(python), "-I", str(Path(__file__).resolve()), "--worker",
                          str(spec_path), str(worker_report)], stage, report,
                         cwd=scratch, env=env, timeout=spec["timeout"], native_worker=True)
    if output is None:
        return None
    try:
        return json.loads(worker_report.read_text())
    except (OSError, ValueError) as exc:
        record(report, stage, "INFRASTRUCTURE_ERROR", detail=str(exc))
        return None


def benchmark(spec, report, scratch, env):
    prompts = spec["benchmark_prompts"]
    try:
        binary_sha = sha256(spec["benchmark_bin"])
    except OSError as exc:
        record(report, "benchmark", "INFRASTRUCTURE_ERROR", detail=str(exc))
        return
    result = {
        "binary_sha256": binary_sha,
        "filesystem_cache": "warm_attempt_no_eviction_after_checksum",
        "kv_cache": "cold_after_single_token_warmup_and_reset",
        "concurrency": 1,
        "rss_kind": "end_of_trial_snapshot",
        "output_limit_hit_rate": None,
        "trials": {str(length): [] for length in prompts},
    }
    report["benchmark"] = result
    for repeat in range(spec["benchmark_repeats"]):
        offset = repeat % len(prompts)
        for length in prompts[offset:] + prompts[:offset]:
            stage = f"benchmark_{length}_{repeat + 1}"
            decode = spec["benchmark_decode_tokens"]
            context = max(2048, length + decode + 64)
            if context > report["model"]["info"]["n_ctx_train"]:
                record(report, stage, "SKIP", detail="Benchmark exceeds model context limit")
                continue
            command = [
                spec["benchmark_bin"], spec["library"], spec["model"], spec["kv"],
                str(length), str(decode), "0", "0", "--threads", str(spec["threads"]),
                "--ubatch", "512", "--n-ctx", str(context),
            ]
            output = run_command(command, stage, report, cwd=scratch, env=env,
                                 timeout=spec["timeout"], native_worker=True)
            if output is None:
                continue
            try:
                measurement = json.loads(output)
                matched = (measurement["impl"] == "zwaan_native" and measurement["backend"] == "cpu"
                           and not measurement["runtime_libllama"] and measurement["prompt_tokens"] == length
                           and measurement["decode_tokens"] == decode and measurement["e2e_ms"] > 0)
            except (TypeError, ValueError, KeyError) as exc:
                record(report, stage, "FAIL", detail=f"Invalid ABI benchmark output: {exc}")
                continue
            if not matched:
                record(report, stage, "FAIL", detail="ABI benchmark reported unexpected configuration")
                continue
            measurement["ttft_fraction_of_generation"] = measurement["ttft_ms"] / measurement["e2e_ms"]
            result["trials"][str(length)].append(measurement)
            record(report, stage, "PASS")
    for length, trials in result["trials"].items():
        if not trials:
            continue
        summaries = {}
        for field in ("ttft_ms", "prefill_tok_s", "decode_tok_s", "e2e_ms",
                      "ttft_fraction_of_generation", "rss_mib"):
            values = [trial[field] for trial in trials]
            summaries[field] = {
                "median": statistics.median(values), "min": min(values), "max": max(values),
                "sample_stdev": statistics.stdev(values) if len(values) > 1 else None,
            }
        result.setdefault("summary", {})[length] = summaries


def run_kv_probe(spec, report, scratch, env):
    kv_list = spec.get("matrix_kv") or [spec["kv"]]
    prompt_len = min(spec["prompt_tokens"], 200)
    prompts = spec.get("prompts") or ["observatory_needle"]
    probe_results = {}
    probe_env = dict(env)
    if spec.get("library"):
        lib_dir = str(Path(spec["library"]).parent)
        prev_ld = probe_env.get("LD_LIBRARY_PATH", "")
        probe_env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir
        if not probe_env.get("ZWAAN_BACKEND_DIR"):
            probe_env["ZWAAN_BACKEND_DIR"] = lib_dir
    for kv_type in kv_list:
        stage = f"kv_probe_{kv_type}"
        cmd = [
            spec["kv_probe_bin"], spec["model"], spec["backend"], kv_type,
            "1" if spec["flash_attn"] else "0", str(prompt_len), prompts[0],
        ]
        if spec.get("pci"):
            cmd += ["--pci", spec["pci"]]
        output = run_command(cmd, stage, report, cwd=scratch, env=probe_env,
                             timeout=spec["timeout"], native_worker=True)
        if output is None:
            continue
        try:
            parsed = json.loads(output)
            ok = bool(parsed.get("prefix_bytes_identical"))
            probe_results[kv_type] = parsed
            record(report, stage, "PASS" if ok else "FAIL", **parsed)
        except (ValueError, KeyError) as exc:
            record(report, stage, "FAIL", detail=f"Invalid kv_probe output: {exc}")
    report["kv_probe"] = probe_results


def run(spec):
    report = {"schema_version": 1, "tests": {}, "config": spec}
    checkout = spec["source_root"] if spec["library"] else ROOT
    report["git_sha"] = probe("git", "rev-parse", "HEAD", cwd=checkout).get("output")
    status = probe("git", "status", "--porcelain", cwd=checkout).get("output")
    report["git_dirty"] = bool(status) if status is not None else None
    report["artifact_revision"] = spec["artifact_revision"]
    report["runner_sha256"] = sha256(__file__)
    env = os.environ.copy()
    for name in ("ZWAAN_NATIVE_ENGINE_LIB", "ARGUS_NATIVE_ENGINE_LIB", "PYTHONPATH"):
        env.pop(name, None)

    with tempfile.TemporaryDirectory(prefix="zwaan-validation-") as temp:
        scratch = Path(temp)
        python = Path(sys.executable)
        if spec["pypi"] or spec["wheel"]:
            # Avoid ambient loader paths and package caches in wheel validation,
            # preserving only host NVIDIA driver directories free of engine/ggml libs.
            driver_ld = [
                p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
                if p == "/usr/lib64-nvidia" or (
                    p and Path(p, "libnvidia-ml.so.1").exists()
                    and not any(Path(p).glob("libggml*.so*"))
                    and not any(Path(p).glob("libzwaan*.so*"))
                )
            ]
            if driver_ld:
                env["LD_LIBRARY_PATH"] = os.pathsep.join(driver_ld)
            else:
                env.pop("LD_LIBRARY_PATH", None)
            env.pop("LD_PRELOAD", None)
            env.pop("ZWAAN_BACKEND_DIR", None)
            venv_dir = scratch / "venv"
            python = venv_dir / "bin" / "python"
            created = subprocess.run(
                [sys.executable, "-I", "-m", "venv", str(venv_dir)],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env, timeout=spec["timeout"], check=False,
            )
            if created.returncode != 0:
                shutil.rmtree(venv_dir, ignore_errors=True)
                uv_bin = shutil.which("uv")
                if uv_bin:
                    fallback_cmd = [uv_bin, "venv", "--python", sys.executable, "--seed", str(venv_dir)]
                else:
                    fallback_cmd = [sys.executable, "-I", "-m", "virtualenv", str(venv_dir)]
                if run_command(fallback_cmd, "venv", report, cwd=scratch, env=env, timeout=spec["timeout"]) is None:
                    return report
            pip = [str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
            install = [*pip, "install", "--no-deps", "--only-binary=:all:", "--no-cache-dir"]
            if spec["wheel"]:
                install += ["--no-index"]
                cpu = spec["wheel"]
                plugin = spec["cuda_wheel"]
            else:
                install += ["--index-url", "https://pypi.org/simple"]
                cpu = f'{CPU_PACKAGE}=={spec["pypi"]}'
                plugin = f'{CUDA_PACKAGE}=={spec["pypi"]}' if spec["plugin_cycle"] else None
            install_report = scratch / "cpu-install.json"
            if run_command([*install, "--report", str(install_report), cpu], "cpu_install", report,
                           cwd=scratch, env=env, timeout=spec["timeout"]) is None:
                return report
            report["cpu_wheel"] = json.loads(install_report.read_text())["install"][0]["download_info"]
            record(report, "cpu_install", "PASS")
            if plugin:
                plugin_install = [flag for flag in install
                                  if flag != "--no-deps" or spec["backend"] != "cuda" or spec["wheel"]]
                install_report = scratch / "cuda-install.json"
                if run_command([*plugin_install, "--report", str(install_report), plugin],
                               "plugin_install", report, cwd=scratch, env=env,
                               timeout=spec["timeout"]) is None:
                    return report
                report["cuda_wheel"] = next(
                    entry["download_info"] for entry in json.loads(install_report.read_text())["install"]
                    if entry["metadata"]["name"] == CUDA_PACKAGE
                )
                record(report, "plugin_install", "PASS")

        if spec["library"]:
            lib_dir = Path(spec["library"]).parent
            if not env.get("ZWAAN_BACKEND_DIR") and (
                any(lib_dir.glob("libggml*.so*")) or any(lib_dir.glob("libggml*.dylib"))
            ):
                env["ZWAAN_BACKEND_DIR"] = str(lib_dir)
            report["source_backend_dirs"] = env.get("ZWAAN_BACKEND_DIR")
            try:
                report["native_library_sha256"] = sha256(spec["library"])
            except OSError as exc:
                record(report, "source_library", "INFRASTRUCTURE_ERROR", detail=str(exc))
                return report
        native = run_worker(python, "native", spec, report, scratch, env)
        if native is not None:
            report["tests"].update(native.pop("tests"))
            report.update(native)

        if spec["benchmark_bin"]:
            cases = [report["tests"].get(case, {}).get("outcome") for case in MODEL_CASES]
            if all(outcome == "PASS" for outcome in cases):
                benchmark(spec, report, scratch, env)
            else:
                record(report, "benchmark", "NOT_TESTED", detail="Model correctness gate did not pass")

        if spec["plugin_cycle"]:
            if run_command([*pip, "uninstall", "-y", CUDA_PACKAGE], "plugin_uninstall", report,
                           cwd=scratch, env=env, timeout=spec["timeout"]) is None:
                return report
            restored = run_worker(python, "post_uninstall_cpu",
                                  dict(spec, backend="cpu", gpu_layers=0, pci=None,
                                       plugin_cycle=False, smoke_only=True),
                                  report, scratch, env)
            if restored is not None:
                cpu_ok = (all(result["outcome"] == "PASS" for result in restored["tests"].values())
                          and not restored.get("cuda_plugin_importable")
                          and not restored["cuda_runtime_packages"].get(CUDA_PACKAGE)
                          and not any(d["backend_kind"] == "cuda"
                                      for d in restored.get("engine", {}).get("devices", [])))
                record(report, "plugin_uninstall", "PASS" if cpu_ok else "FAIL", verification=restored)
        if spec.get("kv_probe_bin") and spec.get("model"):
            run_kv_probe(spec, report, scratch, env)
    return report


def write_report(path, report):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        json.dump(report, temp, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(path)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        write_report(Path(sys.argv[3]), worker(json.loads(Path(sys.argv[2]).read_text())))
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    install = parser.add_mutually_exclusive_group()
    install.add_argument("--library", type=Path, help="Build from source first, then supply libzwaan_native_engine.so")
    install.add_argument("--wheel", type=Path, help="Install a candidate CPU wheel in a fresh venv")
    install.add_argument("--pypi", help="Install this exact public version in a fresh venv")
    parser.add_argument("--source-root", type=Path, default=ROOT,
                        help="Source checkout that supplies the SDK for --library")
    parser.add_argument("--artifact-revision", help="Provenance of the engine artifact, e.g. a release tag or Git SHA")
    parser.add_argument("--cuda-wheel", type=Path)
    parser.add_argument("--plugin-cycle", action="store_true", help="Install and remove the CUDA plugin")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--pci", help="Physical CUDA PCI bus ID, required with multiple visible GPUs")
    parser.add_argument("--gpu-layers", type=int, default=None)
    parser.add_argument("--model", type=Path, help="Local, trusted Qwen2 dense GGUF fixture")
    parser.add_argument("--model-revision")
    parser.add_argument("--model-sha256")
    parser.add_argument("--weight-quantization")
    parser.add_argument("--kv", choices=("f16", "q8_0", "q4_0"), default="f16")
    parser.add_argument("--flash-attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--prompt-tokens", type=int, default=200)
    parser.add_argument("--prefix-tokens", type=int, default=63)
    parser.add_argument("--chunk-tokens", type=int, default=17)
    parser.add_argument("--matrix-ubatches", type=int, nargs="+", default=[],
                        help="Compare each cold microbatch shape and its exact matched warm control")
    parser.add_argument("--matrix-kv", nargs="+", choices=("f16", "q8_0", "q4_0"), default=[],
                        help="KV dtypes to sweep in the Z0.2 cross-shape matrix")
    parser.add_argument("--prompts", nargs="+", choices=tuple(PROMPT_TEMPLATES.keys()),
                        default=["observatory_needle"],
                        help="Deterministic prompt templates for Z0.2 validation")
    parser.add_argument("--matrix-contexts", type=int, nargs="+", default=[],
                        help="Prompt token lengths (short/medium/long) for Z0.2 validation")
    parser.add_argument("--check-task-quality", action="store_true",
                        help="Verify deterministic passkey/marker task completion")
    parser.add_argument("--z02-matrix", action="store_true",
                        help="Run the full Z0.2 cross-shape validation preset across KV dtypes, prompts, and contexts")
    parser.add_argument("--kv-probe-bin", type=Path,
                        help="Optional compiled z02_kv_probe binary for KV prefix byte integrity and attention output drift")
    parser.add_argument("--cold-chunk-tokens", type=int,
                        help="Microbatch limit for the cold and retained-prefix arms (default: full prompt)")
    parser.add_argument("--decode-tokens", type=int, default=4)
    parser.add_argument("--teacher-token-ids", type=int, nargs="+",
                        help="Explicit continuation input IDs, one fewer than --decode-tokens")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--logit-atol", type=float, default=0.2)
    parser.add_argument("--logprob-atol", type=float, default=0.05)
    parser.add_argument("--benchmark-bin", type=Path, help="Optional compiled tools/bench/zwaan_abi_bench")
    parser.add_argument("--benchmark-prompts", type=int, nargs="+", default=[200, 2000, 8000])
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--benchmark-decode-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.pypi and not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+(?:a[0-9]+|b[0-9]+|rc[0-9]+)?", args.pypi):
        parser.error("--pypi requires an exact version such as 0.1.0a5")
    if args.cuda_wheel and not args.wheel:
        parser.error("--cuda-wheel requires --wheel")
    if (args.plugin_cycle and not (args.pypi or args.cuda_wheel)
            or args.cuda_wheel and not args.plugin_cycle):
        parser.error("--plugin-cycle requires --pypi or both --wheel and --cuda-wheel")
    if args.backend == "cuda" and (args.pypi or args.wheel) and not args.plugin_cycle:
        parser.error("CUDA wheel validation requires --plugin-cycle")
    if args.gpu_layers is None:
        args.gpu_layers = 99 if args.backend == "cuda" else 0
    if (args.backend == "cpu" and (args.pci or args.gpu_layers != 0)
            or args.backend == "cuda" and args.gpu_layers < 1):
        parser.error("CPU requires zero GPU layers; CUDA requires positive GPU layers")
    if not (16 <= args.prompt_tokens < args.context <= 32768
            and 0 < args.prefix_tokens < args.prompt_tokens
            and 0 < args.chunk_tokens < args.prompt_tokens
            and (args.cold_chunk_tokens is None or 0 < args.cold_chunk_tokens <= args.prompt_tokens)
            and 0 < args.decode_tokens <= min(32, args.context - args.prompt_tokens)
            and min(args.threads, args.timeout) > 0):
        parser.error("invalid context, prompt/prefix/chunk, decode, thread, or timeout limits")
    if any(not math.isfinite(v) or v < 0 for v in (args.logit_atol, args.logprob_atol)):
        parser.error("tolerances must be finite and nonnegative")
    if args.z02_matrix:
        if not args.matrix_kv:
            args.matrix_kv = ["f16", "q8_0", "q4_0"]
        if args.prompts == ["observatory_needle"]:
            args.prompts = list(PROMPT_TEMPLATES.keys())
        if not args.matrix_contexts:
            args.matrix_contexts = [128, 512, 2048]
        if not args.matrix_ubatches:
            args.matrix_ubatches = [1, 17, 64, 128]
        args.check_task_quality = True
    z02_enabled = bool(args.z02_matrix or args.matrix_kv or args.matrix_contexts or len(args.prompts) > 1 or args.check_task_quality)
    if args.teacher_token_ids is not None and (
        not args.model or len(args.teacher_token_ids) != args.decode_tokens - 1
        or any(not 0 <= value < 2**31 for value in args.teacher_token_ids)
    ):
        parser.error("teacher token IDs require a model and exactly --decode-tokens minus one IDs")
    max_matrix_prompt = max([args.prompt_tokens, *args.matrix_contexts])
    if args.matrix_ubatches and (not args.model
                                 or len(args.matrix_ubatches) != len(set(args.matrix_ubatches))
                                 or any(not 1 <= n <= max_matrix_prompt for n in args.matrix_ubatches)):
        parser.error("the matrix requires a model and unique microbatch limits within the prompt")
    if args.matrix_contexts and (not args.model
                                 or any(not 32 <= n < 32768 for n in args.matrix_contexts)):
        parser.error("--matrix-contexts requires a model and lengths in [32, 32767]")
    if args.kv_probe_bin and not args.model:
        parser.error("--kv-probe-bin requires --model")
    if args.benchmark_bin and not (args.library and args.model and args.backend == "cpu" and args.flash_attn):
        parser.error("--benchmark-bin requires a source CPU model run with flash attention")
    if args.benchmark_bin and not (
        1 <= args.benchmark_repeats <= 20
        and 2 <= args.benchmark_decode_tokens <= 128
        and all(1 <= length <= 32768 for length in args.benchmark_prompts)
        and len(set(args.benchmark_prompts)) == len(args.benchmark_prompts)
    ):
        parser.error("invalid benchmark repetitions, decode length or prompt lengths")
    for key in ("library", "wheel", "cuda_wheel", "model", "source_root", "benchmark_bin", "kv_probe_bin"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, str(path.resolve()))
    path = args.out
    spec = vars(args).copy()
    spec["z02_enabled"] = z02_enabled
    del spec["out"]
    try:
        report = run(spec)
    except (OSError, ValueError, KeyError, IndexError, StopIteration) as exc:
        report = {"schema_version": 1, "config": spec, "tests": {}}
        record(report, "runner", "INFRASTRUCTURE_ERROR", detail=str(exc))
    for case in MODEL_CASES:
        report["tests"].setdefault(case, {"outcome": "NOT_TESTED"})
    outcomes = {test["outcome"] for test in report["tests"].values()}
    report["outcome"] = next((value for value in ("INFRASTRUCTURE_ERROR", "FAIL", "SKIP") if value in outcomes), "PASS")
    report["exit_code"] = EXIT_CODES[report["outcome"]]
    write_report(path, report)
    print(f'{report["outcome"]}: {path}')
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
