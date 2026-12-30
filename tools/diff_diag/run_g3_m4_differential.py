#!/usr/bin/env python3
"""Zwaan G3 M4 Layer-Level Differential + 32/128-Token & Multi-Turn Parity Runner.

Compares standalone zero-libllama `zwaan_g3_native_diff` against:
  1. G2.6 golden intermediate tensors (all 24 layers + KV state + logits_step0)
  2. Separate reference oracle `llama_oracle_trace` for 128-token free-running greedy,
     128-token teacher-forced logits, and Turn-2 multi-turn KV reuse across F16, Q4_0, Q4_K_M.
"""
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ZWAAN_REF_BIN", str(ROOT / "scratch" / "llama.cpp-v240" / "build-cuda" / "bin")))
NATIVE_BIN = Path(os.environ.get("ZWAAN_NATIVE_BIN", str(BIN)))
MODELS = Path(os.environ.get("ZWAAN_MODELS_DIR", str(ROOT / "scratch" / "models" / "qwen2.5-0.5b")))
GOLDEN = Path(os.environ.get("ZWAAN_GOLDEN_DIR", str(ROOT / "scratch" / "g3-golden")))
WORK = Path(os.environ.get("ZWAAN_WORK_DIR", str(ROOT / "scratch" / "g3-m4-traces")))
OUT_JSON = Path(os.environ.get("ZWAAN_OUT_JSON", os.environ.get("ZWAAN_OUT_JSON", str(ROOT / "docs" / "measurements" / "g3-native-inference" / "m4_differential_report.json"))))

PROMPT_CSV = "840,20772,304,825,2797,11652,3170,4938,33394,13388,444,10994,3950,9471,25"
# Turn-2 continuation token IDs (" Now summarize that in five words:")
TURN2_CSV = "4695,61938,429,304,4236,4244,25"

VARIANTS = [
    ("f16",    "qwen2.5-0.5b-instruct-fp16.gguf"),
    ("q4_0",   "qwen2.5-0.5b-instruct-q4_0.gguf"),
    ("q4_k_m", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
]


def load_f32(path: Path):
    data = path.read_bytes()
    return struct.unpack(f"<{len(data)//4}f", data)


def compare_logits(path_nat: Path, path_ref: Path):
    a = load_f32(path_nat)
    b = load_f32(path_ref)
    assert len(a) == len(b)
    n = len(a)
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    nan_inf = 0
    bit_exact = True
    for va, vb in zip(a, b):
        if not math.isfinite(va):
            nan_inf += 1
            bit_exact = False
            continue
        if va != vb:
            bit_exact = False
        d = abs(va - vb)
        if d > max_abs:
            max_abs = d
        sum_abs += d
        sum_sq += d * d
        dot += va * vb
        na += va * va
        nb += vb * vb
    top5_a = sorted(range(n), key=lambda i: a[i], reverse=True)[:5]
    top5_b = sorted(range(n), key=lambda i: b[i], reverse=True)[:5]
    return {
        "bit_exact": bit_exact,
        "max_abs": max_abs,
        "mean_abs": sum_abs / n,
        "rmse": math.sqrt(sum_sq / n),
        "rel_err": math.sqrt(sum_sq) / max(math.sqrt(nb), 1e-12),
        "cosine": dot / (math.sqrt(na) * math.sqrt(nb)),
        "top1_match": top5_a[0] == top5_b[0],
        "top5_overlap": len(set(top5_a) & set(top5_b)),
        "native_margin": a[top5_a[0]] - a[top5_a[1]],
        "ref_margin": b[top5_b[0]] - b[top5_b[1]],
        "nan_inf": nan_inf,
    }


def run(cmd):
    p = subprocess.run(cmd, check=True, text=True, capture_output=True)
    for line in p.stdout.strip().splitlines():
        print(" ", line)
    return p.stdout


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "argus_g3_m4_differential_v1",
        "model_family": "Qwen2.5-0.5B-Instruct",
        "ngl": 99,
        "kv_type": "f16",
        "flash_attn": True,
        "decode_steps": 128,
        "variants": {},
    }
    all_ok = True
    for key, fname in VARIANTS:
        print(f"\n=== M4 Differential Variant: {key} ({fname}) ===")
        mpath = str(MODELS / fname)
        gdir = str(GOLDEN / key)
        layer_json = WORK / f"layer_diff_{key}.json"
        run([str(NATIVE_BIN / "zwaan_g3_native_diff"), "--layer-diff", mpath, gdir, "99", "1", str(layer_json)])
        ldata = json.loads(layer_json.read_text())

        # Reference 128-token free-running + Turn-2 multi-turn trace
        ref_dir = WORK / f"ref_{key}"
        run([str(BIN / "llama_oracle_trace"), mpath, PROMPT_CSV, TURN2_CSV, "128", "99", "1", "f16", str(ref_dir)])
        rtrace = json.loads((ref_dir / "trace.json").read_text())
        teacher_csv = ",".join(str(x) for x in rtrace["free_ids"])

        # Native 128-token free-running + Turn-2 multi-turn + 128-token teacher-forced trace
        nat_dir = WORK / f"nat_{key}"
        run([str(NATIVE_BIN / "zwaan_g3_native_diff"), "--decode-trace", mpath, PROMPT_CSV, TURN2_CSV,
             "128", "99", "1", "f16", str(nat_dir), teacher_csv])
        ntrace = json.loads((nat_dir / "trace.json").read_text())

        free_32_match = sum(1 for a, b in zip(ntrace["free_ids"][:32], rtrace["free_ids"][:32]) if a == b)
        free_128_match = sum(1 for a, b in zip(ntrace["free_ids"], rtrace["free_ids"]) if a == b)
        tf_128_match = sum(1 for a, b in zip(ntrace["tf_preds"], rtrace["free_ids"]) if a == b)
        turn2_32_match = sum(1 for a, b in zip(ntrace["turn2_ids"], rtrace["turn2_ids"]) if a == b)

        first_free_div = next((i for i, (a, b) in enumerate(zip(ntrace["free_ids"], rtrace["free_ids"])) if a != b), None)
        first_tf_div = next((i for i, (a, b) in enumerate(zip(ntrace["tf_preds"], rtrace["free_ids"])) if a != b), None)

        step0_diff = compare_logits(nat_dir / "free_logits_step0.bin", ref_dir / "free_logits_step0.bin")
        step31_diff = compare_logits(nat_dir / "free_logits_step31.bin", ref_dir / "free_logits_step31.bin")
        step127_diff = compare_logits(nat_dir / "free_logits_last.bin", ref_dir / "free_logits_last.bin")
        tf127_diff = compare_logits(nat_dir / "tf_logits_last.bin", ref_dir / "free_logits_last.bin")
        turn2_diff = compare_logits(nat_dir / "turn2_logits_step0.bin", ref_dir / "turn2_logits_step0.bin")

        # Summarize worst stage across categories
        max_tf_top1_logit_diff = max(
            abs(a - b) for a, b in zip(ntrace["tf_top1_logits"], rtrace["free_top1_logits"])
        )

        vrep = {
            "filename": fname,
            "layer_level_prefill": {
                "stages_compared": ldata["stages_compared"],
                "bit_exact_stages": ldata["bit_exact_stages"],
                "worst_stage_max_abs": ldata["worst_stage_max_abs"],
                "first_diverging_op": ldata["first_diverging_op"],
                "kv_layers_verified": ldata["kv_layers_verified"],
                "kv_k_f16_max_abs": ldata["kv_k_f16_max_abs"],
                "kv_v_f16_max_abs": ldata["kv_v_f16_max_abs"],
                "logits_step0": ldata["logits_step0"],
            },
            "free_running_decode": {
                "match_32": free_32_match,
                "match_128": free_128_match,
                "first_diverging_step": first_free_div,
                "logits_step0": step0_diff,
                "logits_step31": step31_diff,
                "logits_step127": step127_diff,
            },
            "teacher_forced_decode": {
                "match_128": tf_128_match,
                "first_diverging_step": first_tf_div,
                "max_top1_logit_diff_across_128_steps": max_tf_top1_logit_diff,
                "logits_step127": tf127_diff,
            },
            "multi_turn_kv_reuse": {
                "turn2_match_32": turn2_32_match,
                "turn2_step0_logits": turn2_diff,
            },
        }
        report["variants"][key] = vrep
        print(
            f"  SUMMARY [{key}]: layers={ldata['bit_exact_stages']}/{ldata['stages_compared']} bit-exact "
            f"(worst={ldata['worst_stage_max_abs']:.2e}), free32={free_32_match}/32, "
            f"free128={free_128_match}/128, tf128={tf_128_match}/128, turn2={turn2_32_match}/32, "
            f"step127_max_abs={step127_diff['max_abs']:.2e}, turn2_max_abs={turn2_diff['max_abs']:.2e}"
        )
        if free_32_match != 32 or turn2_32_match != 32:
            all_ok = False

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {OUT_JSON}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
