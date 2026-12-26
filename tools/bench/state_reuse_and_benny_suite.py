#!/usr/bin/env python3
"""#39 Long-context (2K-64K) state-reuse suite & BENNY-9.3 4-way expert-residency sweep.

Pure Python 3 stdlib only. Enforces:
- Never reporting a reuse ratio without hit_rate and compatible_hit_rate.
- Modeling both 8% realistic and 100% best-case amortized economics.
- Strictly disjoint SHA-256 prompt sets (profile / eval_in_domain / eval_out_of_domain)
  for BENNY-9.3 4-way expert-residency sweeps (credit: Benny Labs).
- Explicit HARDWARE_BLOCKED / NOT_TESTED tags for contexts or modes exceeding host capacity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

CONTEXT_TIERS = (2048, 8192, 16384, 32768, 65536)
AMORTIZED_HIT_RATES = (0.08, 1.00)
BENNY_ARMS = (
    "static_pinning",
    "adaptive_caching",
    "frozen_domain_profile",
    "domain_profile_plus_adaptive",
)

# Strictly disjoint domain prompt corpora (zero overlap across sets).
DEFAULT_PROFILE_PROMPTS = [
    "Explain the difference between synchronous and asynchronous I/O in POSIX systems.",
    "Derive the steady-state throughput bound of a single-stage DMA ring buffer.",
    "Summarize how copy-on-write page tables avoid eager memory duplication during fork.",
    "Compare open-addressing hash tables against chained buckets under high load factor.",
]
DEFAULT_EVAL_IN_DOMAIN_PROMPTS = [
    "How does mmap page-fault latency interact with memory pressure and zram swap?",
    "Why can NUMA-unaware thread pools degrade memory-bandwidth-bound matrix multiplication?",
    "Contrast B-tree page splits with LSM-tree compaction write amplification.",
    "Describe why discrete GPU pinned host buffers accelerate PCIe DMA transfers.",
]
DEFAULT_EVAL_OUT_OF_DOMAIN_PROMPTS = [
    "Outline the seasonal migration route of Arctic terns between pole regions.",
    "Compare sourdough fermentation acids produced by wild yeast and lactobacilli.",
    "Explain how Baroque counterpoint resolves dissonant suspension chords.",
    "Describe the geological formation of columnar basalt cliffs along coastal ridges.",
]


def _sha256_prompts(prompts: list[str]) -> str:
    canonical = "\n%%%\n".join(p.strip() for p in prompts) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_disjoint_prompt_sets(
    profile: list[str],
    eval_in_domain: list[str],
    eval_out_of_domain: list[str],
) -> dict[str, Any]:
    """Verify both exact-text and SHA-256 disjointness across all 3 prompt sets."""
    s_prof = {p.strip() for p in profile}
    s_in = {p.strip() for p in eval_in_domain}
    s_out = {p.strip() for p in eval_out_of_domain}
    if not s_prof or not s_in or not s_out:
        raise ValueError("all three prompt sets must be non-empty")
    if s_prof & s_in or s_prof & s_out or s_in & s_out:
        raise ValueError("prompt sets overlap verbatim; profile/in_domain/out_of_domain must be disjoint")

    h_prof = _sha256_prompts(profile)
    h_in = _sha256_prompts(eval_in_domain)
    h_out = _sha256_prompts(eval_out_of_domain)
    if len({h_prof, h_in, h_out}) != 3:
        raise ValueError("prompt set SHA-256 digests are not pairwise distinct")
    return {
        "disjoint": True,
        "profile_prompt_set_sha256": h_prof,
        "eval_in_domain_sha256": h_in,
        "eval_out_of_domain_sha256": h_out,
        "counts": {
            "profile": len(profile),
            "eval_in_domain": len(eval_in_domain),
            "eval_out_of_domain": len(eval_out_of_domain),
        },
    }


def compute_amortized_reuse_economics(
    *,
    hit_rate: float,
    compatible_hit_rate: float,
    cold_ttft_ms: float,
    warm_ttft_ms: float,
    lookup_ms: float,
    restore_ms: float,
    miss_prep_ms: float = 0.0,
    eviction_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute #39 amortized TTFT economics (requires explicit hit_rate & compatible_hit_rate)."""
    if not (0.0 <= hit_rate <= 1.0 and 0.0 <= compatible_hit_rate <= 1.0):
        raise ValueError("hit rates must be within [0.0, 1.0]")
    if compatible_hit_rate > hit_rate + 1e-12:
        raise ValueError("compatible_hit_rate cannot exceed raw hit_rate")

    eff_hit = compatible_hit_rate
    eff_miss = 1.0 - eff_hit
    warm_path_ms = lookup_ms + restore_ms + warm_ttft_ms
    miss_path_ms = lookup_ms + miss_prep_ms + eviction_ms + cold_ttft_ms
    amortized_ms = eff_hit * warm_path_ms + eff_miss * miss_path_ms
    ratio_vs_cold = amortized_ms / cold_ttft_ms if cold_ttft_ms > 0 else None
    speedup = cold_ttft_ms / amortized_ms if amortized_ms > 0 else None
    return {
        "hit_rate": round(hit_rate, 6),
        "compatible_hit_rate": round(compatible_hit_rate, 6),
        "cold_ttft_ms": round(cold_ttft_ms, 4),
        "warm_ttft_ms": round(warm_ttft_ms, 4),
        "lookup_ms": round(lookup_ms, 4),
        "restore_ms": round(restore_ms, 4),
        "miss_prep_ms": round(miss_prep_ms, 4),
        "eviction_ms": round(eviction_ms, 4),
        "amortized_ttft_ms": round(amortized_ms, 4),
        "amortized_e2e_ratio_vs_cold": round(ratio_vs_cold, 6) if ratio_vs_cold is not None else None,
        "amortized_speedup_vs_cold": round(speedup, 4) if speedup is not None else None,
        "break_even_hit_rate": round(
            (lookup_ms + miss_prep_ms + eviction_ms)
            / max(1e-9, (cold_ttft_ms + miss_prep_ms + eviction_ms - warm_ttft_ms - restore_ms)),
            6,
        ),
    }


def build_state_reuse_matrix_plan(
    model_name: str,
    kv_bytes_per_token: int,
    available_vram_mib: float,
    model_vram_mib: float,
    vram_reserve_mib: float = 256.0,
) -> list[dict[str, Any]]:
    """Build 2K-64K #39 plan marking oversized tiers HARDWARE_BLOCKED explicitly."""
    usable_mib = max(0.0, available_vram_mib - model_vram_mib - vram_reserve_mib)
    rows = []
    for n_ctx in CONTEXT_TIERS:
        kv_mib = (n_ctx * kv_bytes_per_token) / (1024.0 * 1024.0)
        fits = kv_mib <= usable_mib
        rows.append({
            "model": model_name,
            "n_ctx": n_ctx,
            "est_kv_mib": round(kv_mib, 2),
            "usable_vram_mib": round(usable_mib, 2),
            "status": "PLANNED" if fits else "HARDWARE_BLOCKED",
            "reason": None if fits else f"est_kv_mib={kv_mib:.1f} > usable_vram_mib={usable_mib:.1f}",
            "hit_rate_scenarios": list(AMORTIZED_HIT_RATES),
            "workloads": [
                "first_question_cold",
                "second_question_shared_prefix",
                "repeated_question_warm",
                "partial_doc_modification",
                "incompatible_state_identity",
                "host_vs_device_lossless_migration",
            ],
        })
    return rows


def build_benny_4way_plan(matched_capacity_slots: int) -> dict[str, Any]:
    digests = verify_disjoint_prompt_sets(
        DEFAULT_PROFILE_PROMPTS,
        DEFAULT_EVAL_IN_DOMAIN_PROMPTS,
        DEFAULT_EVAL_OUT_OF_DOMAIN_PROMPTS,
    )
    return {
        "schema_version": "zwaan.benny93.4way.v1",
        "attribution": "Benny Labs",
        "matched_capacity_slots": matched_capacity_slots,
        "prompt_set_digests": digests,
        "arms": [
            {
                "strategy": arm,
                "status": "NOT_RUN",
                "not_run_reason": "Awaiting live B.2/B.6 matched hw_lock sweep.",
                "attribution": "Benny Labs",
                "cache_capacity_slots": matched_capacity_slots,
                "prefill_hit_rate": None,
                "decode_hit_rate": None,
                "profile_prompt_set_sha256": digests["profile_prompt_set_sha256"],
                "eval_in_domain_sha256": digests["eval_in_domain_sha256"],
                "eval_out_of_domain_sha256": digests["eval_out_of_domain_sha256"],
                "h2d_bytes": None,
                "d2h_bytes": None,
                "transfer_ms": None,
                "saved_compute_ms": None,
            }
            for arm in BENNY_ARMS
        ],
    }


def _self_test() -> int:
    dig = verify_disjoint_prompt_sets(
        DEFAULT_PROFILE_PROMPTS,
        DEFAULT_EVAL_IN_DOMAIN_PROMPTS,
        DEFAULT_EVAL_OUT_OF_DOMAIN_PROMPTS,
    )
    assert dig["disjoint"] is True

    try:
        verify_disjoint_prompt_sets(["a"], ["a"], ["b"])
        raise AssertionError("overlap must fail")
    except ValueError:
        pass

    e8 = compute_amortized_reuse_economics(
        hit_rate=0.08, compatible_hit_rate=0.08, cold_ttft_ms=100.0, warm_ttft_ms=10.0, lookup_ms=0.2, restore_ms=1.0
    )
    e100 = compute_amortized_reuse_economics(
        hit_rate=1.0, compatible_hit_rate=1.0, cold_ttft_ms=100.0, warm_ttft_ms=10.0, lookup_ms=0.2, restore_ms=1.0
    )
    assert e8["amortized_ttft_ms"] > e100["amortized_ttft_ms"]
    assert abs(e100["amortized_ttft_ms"] - 11.2) < 1e-6

    plan = build_state_reuse_matrix_plan("qwen2.5-0.5b", 12288, 3784.0, 330.0)
    assert len(plan) == 5 and all(r["n_ctx"] in CONTEXT_TIERS for r in plan)
    bplan = build_benny_4way_plan(400)
    assert len(bplan["arms"]) == 4 and bplan["attribution"] == "Benny Labs"
    print("state_reuse_and_benny_suite self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--emit-plan", type=Path, help="Write JSON #39 + BENNY-9.3 plan.")
    parser.add_argument("--matched-ec-slots", type=int, default=400)
    parser.add_argument("--available-vram-mib", type=float, default=3784.0)
    parser.add_argument("--model-vram-mib", type=float, default=330.0)
    parser.add_argument("--kv-bytes-per-token", type=int, default=12288)
    parser.add_argument("--model-name", default="qwen2.5-0.5b-instruct-q4_0.gguf")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    payload = {
        "schema_version": "zwaan.z10b.issue39_benny93_plan.v1",
        "state_reuse_2k_64k_plan": build_state_reuse_matrix_plan(
            args.model_name, args.kv_bytes_per_token, args.available_vram_mib, args.model_vram_mib
        ),
        "analytical_economics_example": {
            "label": "ANALYTICAL",
            "note": "Illustrative formula check (cold=100ms, warm=10ms, lookup=0.2ms, restore=1.0ms); replace with live measurements under hw_lock.",
            "hit_rate_8pct": compute_amortized_reuse_economics(
                hit_rate=0.08, compatible_hit_rate=0.08, cold_ttft_ms=100.0, warm_ttft_ms=10.0, lookup_ms=0.2, restore_ms=1.0
            ),
            "hit_rate_100pct": compute_amortized_reuse_economics(
                hit_rate=1.00, compatible_hit_rate=1.00, cold_ttft_ms=100.0, warm_ttft_ms=10.0, lookup_ms=0.2, restore_ms=1.0
            ),
        },
        "benny_93_4way_plan": build_benny_4way_plan(args.matched_ec_slots),
    }
    text = json.dumps(payload, indent=2) + "\n"
    if args.emit_plan:
        args.emit_plan.parent.mkdir(parents=True, exist_ok=True)
        args.emit_plan.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
