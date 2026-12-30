#!/usr/bin/env python3
"""Compare two `llama_oracle_diff_diag` dump directories at logit, state, and layer-tensor granularity.

Usage:
    python3 tools/diff_diag/compare_dumps.py <dir_a> <dir_b> [--layers 40]
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np


def load_tensor(path: Path):
    raw = path.read_bytes()
    dtype, ne0, ne1, ne2, ne3 = struct.unpack("<5q", raw[:40])
    payload = raw[40:]
    if dtype == 0:  # F32
        arr = np.frombuffer(payload, dtype=np.float32)
    elif dtype == 1:  # F16
        arr = np.frombuffer(payload, dtype=np.float16).astype(np.float32)
    elif dtype == 26:  # I32
        arr = np.frombuffer(payload, dtype=np.int32).astype(np.float64)
    else:
        arr = np.frombuffer(payload, dtype=np.uint8).astype(np.float64)
    return dtype, (ne0, ne1, ne2, ne3), arr


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum())


def compare_logits(dir_a: Path, dir_b: Path) -> bool:
    p1 = dir_a / "logits_step0.bin"
    p2 = dir_b / "logits_step0.bin"
    if not p1.exists() or not p2.exists():
        print(f"[MISSING logits: {p1} vs {p2}]")
        return False
    l1 = np.frombuffer(p1.read_bytes(), dtype=np.float32).astype(np.float64)
    l2 = np.frombuffer(p2.read_bytes(), dtype=np.float32).astype(np.float64)
    diff = np.abs(l1 - l2)
    max_d = float(diff.max())
    max_i = int(diff.argmax())
    l2_d = float(np.linalg.norm(l1 - l2))
    cos = float(np.dot(l1, l2) / (np.linalg.norm(l1) * np.linalg.norm(l2) + 1e-30))

    lp1, lp2 = log_softmax(l1), log_softmax(l2)
    pr1, pr2 = np.exp(lp1), np.exp(lp2)
    top1_1, top1_2 = int(l1.argmax()), int(l2.argmax())
    top10_1 = list(np.argsort(-l1)[:10])
    top10_2 = list(np.argsort(-l2)[:10])
    common10 = set(top10_1) & set(top10_2)

    pdiff_all = np.abs(pr1 - pr2)
    lpdiff_all = np.abs(lp1 - lp2)
    worst_p_i = int(pdiff_all.argmax())
    pdiff_top10 = max(abs(pr1[i] - pr2[i]) for i in common10) if common10 else float("nan")
    lpdiff_top10 = max(abs(lp1[i] - lp2[i]) for i in common10) if common10 else float("nan")

    ids1 = (dir_a / "gen_ids.txt").read_text().splitlines()[0].split(",")
    ids2 = (dir_b / "gen_ids.txt").read_text().splitlines()[0].split(",")
    n_match = 0
    for a, b in zip(ids1, ids2):
        if a == b:
            n_match += 1
        else:
            break

    print(f"=== LOGITS & DECODE: {dir_a.name} vs {dir_b.name} ===")
    print(f"  step0: max_abs_logit_diff={max_d:.6e} (tok {max_i}), L2={l2_d:.6e}, cos={cos:.9f}")
    print(f"  step0: top1={top1_1} vs {top1_2} (match={top1_1 == top1_2}), top10_overlap={len(common10)}/10")
    print(
        f"  step0: max_prob_diff(all)={float(pdiff_all[worst_p_i]):.6e}, "
        f"max_prob_diff(top10)={pdiff_top10:.6e}, max_logprob_diff(top10)={lpdiff_top10:.6e}, "
        f"max_logprob_diff(all)={float(lpdiff_all.max()):.6e}"
    )
    print(f"  multi-step greedy prefix match: {n_match}/{min(len(ids1), len(ids2))}")
    return top1_1 == top1_2


def compare_state(dir_a: Path, dir_b: Path) -> None:
    p1 = dir_a / "state_post_prefill.bin"
    p2 = dir_b / "state_post_prefill.bin"
    if not p1.exists() or not p2.exists():
        return
    b1, b2 = p1.read_bytes(), p2.read_bytes()
    n = min(len(b1), len(b2))
    a1 = np.frombuffer(b1[:n], dtype=np.uint8)
    a2 = np.frombuffer(b2[:n], dtype=np.uint8)
    diff_bytes = int(np.count_nonzero(a1 != a2))
    print(
        f"  state_post_prefill: len={len(b1)} vs {len(b2)}, byte_exact={b1 == b2}, "
        f"diff_bytes={diff_bytes}/{n} ({100.0 * diff_bytes / max(n, 1):.4f}%)"
    )


def compare_layers(dir_a: Path, dir_b: Path, max_layer: int) -> None:
    t1, t2 = dir_a / "tensors", dir_b / "tensors"
    if not t1.exists() or not t2.exists():
        return
    print(f"--- LAYER-BY-LAYER TENSORS (0..{max_layer - 1}) ---")
    common = sorted(p.name for p in t1.glob("*.bin") if (t2 / p.name).exists())
    shown = 0
    for name in common:
        _, s1, a1 = load_tensor(t1 / name)
        _, s2, a2 = load_tensor(t2 / name)
        if s1 != s2 or a1.shape != a2.shape:
            print(f"  {name:30s}: SHAPE MISMATCH {s1} vs {s2}")
            shown += 1
            continue
        diff = np.abs(a1 - a2)
        mx = float(diff.max()) if diff.size else 0.0
        rel = float(np.linalg.norm(a1 - a2) / (np.linalg.norm(a1) + 1e-30))
        if mx > 0.0 or name.startswith(("result_norm", "l_out-0", "l_last-0")):
            print(f"  {name:30s} shape={s1} max_abs={mx:.6e} rel_L2={rel:.6e}")
            shown += 1
            if shown >= max_layer * 3:
                break
    if shown == 0:
        print("  all captured tensors are bit-exact (max_abs=0.0)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Differential comparison of two llama_oracle_diff_diag dumps.")
    ap.add_argument("dir_a", type=Path)
    ap.add_argument("dir_b", type=Path)
    ap.add_argument("--layers", type=int, default=40)
    args = ap.parse_args()
    ok = compare_logits(args.dir_a, args.dir_b)
    compare_state(args.dir_a, args.dir_b)
    if args.layers > 0:
        compare_layers(args.dir_a, args.dir_b, args.layers)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
