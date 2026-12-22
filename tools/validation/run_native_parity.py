#!/usr/bin/env python3
"""Cross-platform native engine parity runner (Linux, macOS & Windows, stdlib-only).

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


def top2_summary(raw_logits: bytes) -> dict[str, object]:
    """Return top-1 token, top-2 token, logits, and top-1 minus top-2 margin."""
    n_f = len(raw_logits) // 4
    if n_f < 2:
        raise ValueError(f"expected at least 2 logits, got {n_f}")
    vals = struct.unpack(f"<{n_f}f", raw_logits)
    top1_id = 0
    top1_val = vals[0]
    top2_id = 1
    top2_val = vals[1]
    if top2_val > top1_val:
        top1_id, top2_id = top2_id, top1_id
        top1_val, top2_val = top2_val, top1_val
    for idx in range(2, n_f):
        v = vals[idx]
        if v > top1_val:
            top2_id, top2_val = top1_id, top1_val
            top1_id, top1_val = idx, v
        elif v > top2_val:
            top2_id, top2_val = idx, v
    return {
        "top1_id": top1_id,
        "top1_logit": round(top1_val, 6),
        "top2_id": top2_id,
        "top2_logit": round(top2_val, 6),
        "margin": round(top1_val - top2_val, 6),
    }


def compare_logits_bytes(cand_raw: bytes, ref_raw: bytes) -> dict[str, object]:
    """Compare two float32 logit buffers of identical length and token history."""
    if len(cand_raw) != len(ref_raw):
        raise ValueError(f"logits length mismatch: {len(cand_raw)} != {len(ref_raw)}")
    n_f = len(cand_raw) // 4
    a = struct.unpack(f"<{n_f}f", cand_raw)
    b = struct.unpack(f"<{n_f}f", ref_raw)
    max_abs = 0.0
    sum_abs = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        sum_abs += d
        if d > max_abs:
            max_abs = d
    cand_top = top2_summary(cand_raw)
    ref_top = top2_summary(ref_raw)
    return {
        "argmax_match": cand_top["top1_id"] == ref_top["top1_id"],
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(sum_abs / n_f, 6) if n_f else 0.0,
        "cand": cand_top,
        "ref": ref_top,
    }


def _extract_reference(ref: dict[str, object], compare_variant: str | None) -> tuple[str, list[int], list[int], str]:
    if ref.get("schema") == "argus_g3_golden_manifest_v1":
        var_key = compare_variant or "q4_0"
        v = ref["variants"][var_key]  # type: ignore[index]
        return v["sha256"], list(v["prompt_token_ids"]), list(v["greedy_token_ids"]), v["logits_step0_sha256"]
    return (
        ref["model"]["sha256"],  # type: ignore[index]
        list(ref["results"]["prompt_token_ids"]),  # type: ignore[index]
        list(ref["results"]["greedy_token_ids"]),  # type: ignore[index]
        ref["results"]["logits_step0_sha256"],  # type: ignore[index]
    )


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
    ap.add_argument("--compare-steps-dir", type=Path, default=None, help="Optional reference dir with step_XX.bin float32 logits")
    ap.add_argument(
        "--teacher-forced",
        action="store_true",
        help="Feed reference greedy_token_ids from --compare-manifest after each step so all steps share identical history",
    )
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    ref_data: dict[str, object] | None = None
    ref_sha: str | None = None
    ref_prompt: list[int] | None = None
    ref_gen: list[int] | None = None
    ref_logits_sha: str | None = None
    if args.compare_manifest is not None:
        ref_data = json.loads(args.compare_manifest.read_text(encoding="utf-8"))
        ref_sha, ref_prompt, ref_gen, ref_logits_sha = _extract_reference(ref_data, args.compare_variant)
    if args.teacher_forced and ref_gen is None:
        ap.error("--teacher-forced requires --compare-manifest with greedy_token_ids")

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
                fed_ids: list[int] = []
                step_logits_sha256: list[str] = [logits_sha]
                step_margins: list[dict[str, object]] = [top2_summary(logits_raw)]
                step_raw_list: list[bytes] = [logits_raw] if args.compare_steps_dir is not None else []
                if args.dump_step_logits_dir is not None:
                    args.dump_step_logits_dir.mkdir(parents=True, exist_ok=True)
                    (args.dump_step_logits_dir / "step_00.bin").write_bytes(logits_raw)
                td0 = time.perf_counter()
                pos = len(prompt_ids)
                for step in range(args.decode_steps):
                    tok = ctx.sample_next(greedy_params, recent_tokens=prompt_ids + fed_ids)
                    gen_ids.append(tok)
                    next_tok = ref_gen[step] if (args.teacher_forced and ref_gen is not None and step < len(ref_gen)) else tok
                    fed_ids.append(next_tok)
                    if step + 1 < args.decode_steps:
                        ctx.decode(next_tok, pos=pos, compute_logits=True)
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
                        step_margins.append(top2_summary(raw_s))
                        if args.compare_steps_dir is not None:
                            step_raw_list.append(raw_s)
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
            "teacher_forced": args.teacher_forced,
        },
        "results": {
            "prompt_token_ids": prompt_ids,
            "greedy_token_ids": gen_ids,
            "fed_token_ids": fed_ids,
            "greedy_text": gen_text,
            "logits_step0_bytes": len(logits_raw),
            "logits_step0_sha256": logits_sha,
            "step_logits_sha256": step_logits_sha256,
            "step_top2_margins": step_margins,
        },
        "timings_ms": {
            "load_ms": round(load_ms, 2),
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
        },
    }

    if ref_data is not None and ref_sha is not None and ref_prompt is not None and ref_gen is not None and ref_logits_sha is not None:
        cmp_obj: dict[str, object] = {
            "reference_manifest": str(args.compare_manifest),
            "teacher_forced": args.teacher_forced,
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
                s0 = compare_logits_bytes(logits_raw, ref_raw)
                cmp_obj["logits_step0_max_abs_diff"] = s0["max_abs_diff"]
                cmp_obj["logits_step0_mean_abs_diff"] = s0["mean_abs_diff"]
        if args.compare_steps_dir is not None and args.compare_steps_dir.is_dir():
            step_cmps: list[dict[str, object]] = []
            peak_matched_max_abs = 0.0
            first_div_step: int | None = None
            first_div_margin: float | None = None
            for s, cand_raw in enumerate(step_raw_list):
                ref_step_path = args.compare_steps_dir / f"step_{s:02d}.bin"
                if not ref_step_path.is_file():
                    continue
                matched_history = (s == 0) or (fed_ids[:s] == ref_gen[:s])
                if not matched_history:
                    step_cmps.append({"step": s, "matched_history": False, "skipped_reason": "divergent_history"})
                    continue
                sc = compare_logits_bytes(cand_raw, ref_step_path.read_bytes())
                sc["step"] = s
                sc["matched_history"] = True
                peak_matched_max_abs = max(peak_matched_max_abs, float(sc["max_abs_diff"]))
                if first_div_step is None and not sc["argmax_match"]:
                    first_div_step = s
                    first_div_margin = float(sc["ref"]["margin"])  # type: ignore[index]
                step_cmps.append(sc)
            cmp_obj["peak_identical_history_max_abs_diff"] = round(peak_matched_max_abs, 6)
            cmp_obj["first_divergent_step"] = first_div_step
            cmp_obj["first_divergent_ref_margin"] = first_div_margin
            cmp_obj["parity_mode"] = (
                "exact"
                if peak_matched_max_abs == 0.0 and gen_ids == ref_gen
                else "tolerance"
            )
            cmp_obj["step_comparisons"] = step_cmps
        report["comparison"] = cmp_obj

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_json} backend={caps.backend_name} logits_sha256={logits_sha} gen[:6]={gen_ids[:6]}")
    if "comparison" in report:
        print("COMPARISON:", json.dumps(report["comparison"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
