#!/usr/bin/env python3
"""Zwaan G3 M7 Matrix Verification: Quantized Weights (Q4_0, Q4_K_M), Quantized KV (Q8_0, Q4_0),
Attention Dispatch (FlashAttn vs Standard), Backend Dispatch (CUDA vs CPU), and Graph Reuse."""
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
WORK = Path(os.environ.get("ZWAAN_WORK_DIR", str(ROOT / "scratch" / "g3-m7-matrix")))
OUT_JSON = Path(os.environ.get("ZWAAN_OUT_JSON", os.environ.get("ZWAAN_OUT_JSON", str(ROOT / "docs" / "measurements" / "g3-native-inference" / "m7_quant_kv_dispatch.json"))))

PROMPT_CSV = "840,20772,304,825,2797,11652,3170,4938,33394,13388,444,10994,3950,9471,25"
TURN2_CSV = "4695,61938,429,304,4236,4244,25"

MATRIX = [
    # (case_id, model_file, ngl, use_fa, kv_type, n_steps, disable_rot)
    ("cuda_f16_kv_f16_fa",         "qwen2.5-0.5b-instruct-fp16.gguf",   99, 1, "f16",  64, False),
    ("cuda_q4_0_kv_f16_fa",        "qwen2.5-0.5b-instruct-q4_0.gguf",   99, 1, "f16",  64, False),
    ("cuda_q4_k_m_kv_f16_fa",      "qwen2.5-0.5b-instruct-q4_k_m.gguf", 99, 1, "f16",  64, False),
    ("cuda_q4_k_m_kv_q8_fa_rot",   "qwen2.5-0.5b-instruct-q4_k_m.gguf", 99, 1, "q8_0", 64, False),
    ("cuda_q4_k_m_kv_q4_fa_rot",   "qwen2.5-0.5b-instruct-q4_k_m.gguf", 99, 1, "q4_0", 64, False),
    ("cuda_q4_k_m_kv_q8_fa_unrot", "qwen2.5-0.5b-instruct-q4_k_m.gguf", 99, 1, "q8_0", 64, True),
    ("cuda_q4_k_m_kv_q4_fa_unrot", "qwen2.5-0.5b-instruct-q4_k_m.gguf", 99, 1, "q4_0", 64, True),
    ("cuda_q4_k_m_kv_f16_std",     "qwen2.5-0.5b-instruct-q4_k_m.gguf", 99, 0, "f16",  32, False),
    ("cpu_q4_k_m_kv_f16_fa",       "qwen2.5-0.5b-instruct-q4_k_m.gguf",  0, 1, "f16",  16, False),
    ("cpu_q4_k_m_kv_f16_std",      "qwen2.5-0.5b-instruct-q4_k_m.gguf",  0, 0, "f16",  16, False),
]


def load_f32(p: Path):
    b = p.read_bytes()
    return struct.unpack(f"<{len(b)//4}f", b)


def diff_logits(p_nat: Path, p_ref: Path):
    a, b = load_f32(p_nat), load_f32(p_ref)
    n = len(a)
    max_abs = 0.0
    sum_sq = 0.0
    dot = na = nb = 0.0
    for va, vb in zip(a, b):
        d = abs(va - vb)
        if d > max_abs:
            max_abs = d
        sum_sq += d * d
        dot += va * vb
        na += va * va
        nb += vb * vb
    return {
        "bit_exact": max_abs == 0.0,
        "max_abs": max_abs,
        "rmse": math.sqrt(sum_sq / n),
        "cosine": dot / (math.sqrt(na) * math.sqrt(nb)),
    }


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    results = []
    all_ok = True

    for cid, mfile, ngl, fa, kv, steps, disable_rot in MATRIX:
        mpath = str(MODELS / mfile)
        rdir = WORK / f"ref_{cid}"
        ndir = WORK / f"nat_{cid}"
        # Match Hadamard KV rotation policy symmetrically between reference and native (P8 default ON).
        ref_env = os.environ.copy()
        nat_env = os.environ.copy()
        if disable_rot and kv in ("q8_0", "q4_0"):
            ref_env["LLAMA_ATTN_ROT_DISABLE"] = "1"
            nat_env["ZWAAN_KV_ROT_DISABLE"] = "1"
        subprocess.run(
            [str(BIN / "llama_oracle_trace"), mpath, PROMPT_CSV, TURN2_CSV, str(steps), str(ngl), str(fa), kv, str(rdir)],
            check=True, env=ref_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [str(NATIVE_BIN / "zwaan_g3_native_diff"), "--decode-trace", mpath, PROMPT_CSV, TURN2_CSV, str(steps), str(ngl), str(fa), kv, str(ndir)],
            check=True, env=nat_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        rt = json.loads((rdir / "trace.json").read_text())
        nt = json.loads((ndir / "trace.json").read_text())
        matches = sum(1 for a, b in zip(nt["free_ids"], rt["free_ids"]) if a == b)
        t2_matches = sum(1 for a, b in zip(nt["turn2_ids"], rt["turn2_ids"]) if a == b)
        l0 = diff_logits(ndir / "free_logits_step0.bin", rdir / "free_logits_step0.bin")
        ll = diff_logits(ndir / "free_logits_last.bin", rdir / "free_logits_last.bin")
        row = {
            "case": cid,
            "model": mfile,
            "backend": "cuda" if ngl > 0 else "cpu",
            "flash_attn": bool(fa),
            "kv_type": kv,
            "steps": steps,
            "greedy_matches": matches,
            "turn2_matches": t2_matches,
            "step0_logits": l0,
            "last_logits": ll,
        }
        results.append(row)
        print(
            f"  [M7 {cid:22s}] greedy={matches}/{steps} turn2={t2_matches}/32 "
            f"step0_max={l0['max_abs']:.2e} last_max={ll['max_abs']:.2e} cos={ll['cosine']:.8f}"
        )
        if matches < steps:
            all_ok = False

    # Also verify unsupported combination rejection: Q4_0 KV + Standard attention (fa=0) MUST fail cleanly!
    bad = subprocess.run(
        [str(NATIVE_BIN / "zwaan_g3_native_diff"), "--decode-trace",
         str(MODELS / "qwen2.5-0.5b-instruct-q4_k_m.gguf"), PROMPT_CSV, "", "4", "99", "0", "q4_0", str(WORK / "bad_q4_std")],
        text=True, capture_output=True,
    )
    rejected_bad_kv = (bad.returncode != 0)
    print(f"  [M7 REJECT q4_0+std_attn] rejected={rejected_bad_kv} msg={bad.stderr.strip()}")
    if not rejected_bad_kv:
        all_ok = False

    out = {
        "schema": "argus_g3_m7_matrix_v1",
        "unsupported_q4_std_attn_rejected": rejected_bad_kv,
        "cases": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nM7 MATRIX: {'ALL PASS' if all_ok else 'CHECK DIFFERENCES'} -> {OUT_JSON}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
