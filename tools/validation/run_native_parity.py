#!/usr/bin/env python3
"""Cross-platform native engine parity runner (Linux & Windows, stdlib-only).

Runs deterministic greedy generation via `zwaan.native.NativeEngine` (`ctypes`)
and `zwaan_context_get_logits_view` over a SHA256-pinned GGUF model, emitting
a structured JSON report (and optional raw step-0 float32 logits dump) for
exact cross-OS CPU-vs-CPU or CUDA-vs-golden comparison.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from zwaan.native import NativeEngine, SamplingParams, ZWAAN_ENGINE_ABI_VERSION  # noqa: E402

DEFAULT_PROMPT = "Explain in one clear sentence why memory bandwidth limits LLM token generation:"


class _LogitsView(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
    ]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", required=True, help="Path to libzwaan_native_engine.so or zwaan_native_engine.dll")
    ap.add_argument("--model", required=True, type=Path, help="Path to GGUF model file")
    ap.add_argument("--expected-sha256", default=None, help="Fail if model SHA256 differs")
    ap.add_argument("--expected-bytes", type=int, default=None, help="Fail if model byte size differs")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--ngl", type=int, default=0)
    ap.add_argument("--n-ctx", type=int, default=512)
    ap.add_argument("--n-ubatch", type=int, default=256)
    ap.add_argument("--n-threads", type=int, default=4)
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--kv-type", default="f16")
    ap.add_argument("--kv-offload", choices=("true", "false"), default="false")
    ap.add_argument("--flash-attn", choices=("true", "false"), default="true")
    ap.add_argument("--git-sha", default="unknown")
    ap.add_argument("--dump-logits", type=Path, default=None, help="Optional path to write raw step-0 float32 logits")
    ap.add_argument("--dump-step-logits-dir", type=Path, default=None, help="Optional dir to write raw step-N float32 logits")
    ap.add_argument("--compare-manifest", type=Path, default=None, help="Optional golden JSON manifest to compare against")
    ap.add_argument("--compare-variant", default=None, help="Variant key (e.g. q4_0) when comparing against g3 manifest")
    ap.add_argument("--compare-logits", type=Path, default=None, help="Optional reference raw step-0 float32 logits")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"model file not found: {model_path}")
    file_bytes = model_path.stat().st_size
    if args.expected_bytes is not None and file_bytes != args.expected_bytes:
        raise ValueError(f"model byte size mismatch: {file_bytes} != {args.expected_bytes}")
    model_sha = sha256_file(model_path)
    if args.expected_sha256 and model_sha.lower() != args.expected_sha256.lower():
        raise ValueError(f"model sha256 mismatch: {model_sha} != {args.expected_sha256}")

    kv_offload = args.kv_offload == "true"
    flash_attn = args.flash_attn == "true"

    eng = NativeEngine(library_path=args.lib)
    try:
        caps = eng.capabilities()
        devs = eng.devices()

        # Bind zwaan_context_get_logits_view directly on the loaded library handle.
        lib = eng._lib
        get_logits_fn = lib.zwaan_context_get_logits_view
        get_logits_fn.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(_LogitsView)]
        get_logits_fn.restype = ctypes.c_int32

        t0 = time.perf_counter()
        with eng.load_model(str(model_path), n_gpu_layers=args.ngl) as model:
            load_ms = (time.perf_counter() - t0) * 1000.0
            prompt_ids = model.tokenize(args.prompt, add_special=False, parse_special=False)
            if not prompt_ids:
                raise RuntimeError("prompt tokenized to empty sequence")

            with model.create_context(
                n_ctx=args.n_ctx,
                n_ubatch=args.n_ubatch,
                n_threads=args.n_threads,
                kv_type=args.kv_type,
                kv_offload=kv_offload,
                flash_attn=flash_attn,
            ) as ctx:
                tp0 = time.perf_counter()
                ctx.prefill(prompt_ids, pos_start=0, compute_last_logits=True)
                prefill_ms = (time.perf_counter() - tp0) * 1000.0

                lv = _LogitsView(
                    struct_size=ctypes.sizeof(_LogitsView),
                    abi_version=ZWAAN_ENGINE_ABI_VERSION,
                )
                rc = int(get_logits_fn(ctx._handle, -1, ctypes.byref(lv)))
                if rc != 0:
                    raise RuntimeError(f"zwaan_context_get_logits_view failed with status {rc}")
                logits_bytes_len = int(lv.vocab_size) * 4
                logits_raw = ctypes.string_at(lv.data, logits_bytes_len)
                logits_sha = hashlib.sha256(logits_raw).hexdigest()
                if args.dump_logits is not None:
                    args.dump_logits.parent.mkdir(parents=True, exist_ok=True)
                    args.dump_logits.write_bytes(logits_raw)

                greedy_params = SamplingParams(temperature=0.0)
                gen_ids: list[int] = []
                step_logits_sha256: list[str] = [logits_sha]
                if args.dump_step_logits_dir is not None:
                    args.dump_step_logits_dir.mkdir(parents=True, exist_ok=True)
                    (args.dump_step_logits_dir / "step_00.bin").write_bytes(logits_raw)
                td0 = time.perf_counter()
                pos = len(prompt_ids)
                for step in range(args.decode_steps):
                    tok = ctx.sample_next(greedy_params, recent_tokens=prompt_ids + gen_ids)
                    gen_ids.append(tok)
                    if step + 1 < args.decode_steps:
                        ctx.decode(tok, pos=pos, compute_logits=True)
                        pos += 1
                        lv_s = _LogitsView(
                            struct_size=ctypes.sizeof(_LogitsView),
                            abi_version=ZWAAN_ENGINE_ABI_VERSION,
                        )
                        rc_s = int(get_logits_fn(ctx._handle, -1, ctypes.byref(lv_s)))
                        if rc_s != 0:
                            raise RuntimeError(f"zwaan_context_get_logits_view step={step + 1} failed: {rc_s}")
                        raw_s = ctypes.string_at(lv_s.data, int(lv_s.vocab_size) * 4)
                        step_logits_sha256.append(hashlib.sha256(raw_s).hexdigest())
                        if args.dump_step_logits_dir is not None:
                            (args.dump_step_logits_dir / f"step_{step + 1:02d}.bin").write_bytes(raw_s)
                decode_ms = (time.perf_counter() - td0) * 1000.0
                gen_text = model.detokenize(gen_ids)
    finally:
        eng.close()

    report: dict[str, object] = {
        "schema": "zwaan_native_parity_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": args.git_sha,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "engine": {
            "library_path": str(Path(args.lib)),
            "implementation_name": caps.implementation_name,
            "backend_name": caps.backend_name,
            "capability_flags": caps.capability_flags,
            "devices": [
                {
                    "name": d.name,
                    "device_kind": d.device_kind,
                    "backend_kind": d.backend_kind,
                    "pci_bus_id": d.pci_bus_id,
                    "total_vram_bytes": d.total_vram_bytes,
                }
                for d in devs
            ],
        },
        "model": {
            "filename": model_path.name,
            "file_bytes": file_bytes,
            "sha256": model_sha,
        },
        "config": {
            "prompt": args.prompt,
            "ngl": args.ngl,
            "n_ctx": args.n_ctx,
            "n_ubatch": args.n_ubatch,
            "n_threads": args.n_threads,
            "decode_steps": args.decode_steps,
            "kv_type": args.kv_type,
            "kv_offload": kv_offload,
            "flash_attn": flash_attn,
            "add_special": False,
        },
        "results": {
            "prompt_token_ids": prompt_ids,
            "greedy_token_ids": gen_ids,
            "greedy_text": gen_text,
            "logits_step0_bytes": len(logits_raw),
            "logits_step0_sha256": logits_sha,
            "step_logits_sha256": step_logits_sha256,
        },
        "timings_ms": {
            "load_ms": round(load_ms, 2),
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
        },
    }

    if args.compare_manifest is not None:
        ref = json.loads(args.compare_manifest.read_text(encoding="utf-8"))
        if ref.get("schema") == "argus_g3_golden_manifest_v1":
            var_key = args.compare_variant or "q4_0"
            v = ref["variants"][var_key]
            ref_sha = v["sha256"]
            ref_prompt = v["prompt_token_ids"]
            ref_gen = v["greedy_token_ids"]
            ref_logits_sha = v["logits_step0_sha256"]
        else:
            ref_sha = ref["model"]["sha256"]
            ref_prompt = ref["results"]["prompt_token_ids"]
            ref_gen = ref["results"]["greedy_token_ids"]
            ref_logits_sha = ref["results"]["logits_step0_sha256"]

        cmp_obj: dict[str, object] = {
            "reference_manifest": str(args.compare_manifest),
            "model_sha256_match": model_sha.lower() == ref_sha.lower(),
            "prompt_tokens_match": prompt_ids == ref_prompt,
            "greedy_tokens_match": gen_ids == ref_gen,
            "greedy_tokens_matched": sum(1 for a, b in zip(gen_ids, ref_gen) if a == b),
            "greedy_tokens_total": len(ref_gen),
            "logits_step0_sha256_match": logits_sha.lower() == ref_logits_sha.lower(),
        }
        if args.compare_logits is not None and args.compare_logits.is_file():
            ref_raw = args.compare_logits.read_bytes()
            if len(ref_raw) == len(logits_raw):
                n_f = len(logits_raw) // 4
                a = struct.unpack(f"<{n_f}f", logits_raw)
                b = struct.unpack(f"<{n_f}f", ref_raw)
                max_abs = 0.0
                for x, y in zip(a, b):
                    d = abs(x - y)
                    if d > max_abs:
                        max_abs = d
                cmp_obj["logits_step0_max_abs_diff"] = max_abs
        report["comparison"] = cmp_obj

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_json} backend={caps.backend_name} logits_sha256={logits_sha} gen[:6]={gen_ids[:6]}")
    if "comparison" in report:
        print("COMPARISON:", json.dumps(report["comparison"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
