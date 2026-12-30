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
import os
import struct
import subprocess
import sys
import tempfile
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


def evaluate_state_compatibility_matrix() -> list[dict[str, Any]]:
    """Explicit #39 compatibility boundary matrix: lossless migration allowed, byte-changing rejected."""
    return [
        {"transition": "gpu_to_host_same_layout_checksum_verified", "expected": "COMPATIBLE", "reason": "lossless byte-copy migration"},
        {"transition": "host_to_gpu_same_layout_checksum_verified", "expected": "COMPATIBLE", "reason": "lossless byte-copy migration"},
        {"transition": "kv_precision_change_f16_to_q8_0", "expected": "REJECTED", "reason": "byte-changing precision transition"},
        {"transition": "kv_layout_change_contiguous_to_paged", "expected": "REJECTED", "reason": "byte-changing layout transition"},
        {"transition": "model_quant_change_q4_0_to_q4_k_m", "expected": "REJECTED", "reason": "byte-changing quantization transition"},
        {"transition": "cross_tenant_default_policy", "expected": "REJECTED", "reason": "isolation_domain mismatch"},
    ]


def build_state_reuse_matrix_plan(
    model_name: str,
    kv_bytes_per_token: int,
    available_vram_mib: float,
    model_vram_mib: float,
    vram_reserve_mib: float = 256.0,
    architecture: str = "dense",
    recurrent_state_mib: float = 0.0,
) -> list[dict[str, Any]]:
    """Build 2K-64K #39 plan marking oversized tiers HARDWARE_BLOCKED explicitly."""
    if architecture not in ("dense", "hybrid"):
        raise ValueError(f"unsupported architecture {architecture!r}; expected 'dense' or 'hybrid'")
    if recurrent_state_mib < 0.0:
        raise ValueError("recurrent_state_mib must be >= 0.0")
    usable_mib = max(0.0, available_vram_mib - model_vram_mib - vram_reserve_mib)
    workloads = [
        "first_question_cold",
        "second_question_shared_prefix",
        "repeated_question_warm",
        "partial_doc_modification",
        "incompatible_state_identity",
        "host_vs_device_lossless_migration",
    ]
    if architecture == "hybrid":
        workloads.extend([
            "hybrid_recurrent_checkpoint_restore",
            "hybrid_partial_doc_recurrent_replay",
        ])
    rows = []
    for n_ctx in CONTEXT_TIERS:
        kv_mib = (n_ctx * kv_bytes_per_token) / (1024.0 * 1024.0)
        state_mib = kv_mib + (recurrent_state_mib if architecture == "hybrid" else 0.0)
        fits = state_mib <= usable_mib
        rows.append({
            "model": model_name,
            "architecture": architecture,
            "n_ctx": n_ctx,
            "est_kv_mib": round(kv_mib, 2),
            "est_recurrent_state_mib": round(recurrent_state_mib if architecture == "hybrid" else 0.0, 2),
            "est_total_state_mib": round(state_mib, 2),
            "usable_vram_mib": round(usable_mib, 2),
            "status": "PLANNED" if fits else "HARDWARE_BLOCKED",
            "reason": None if fits else f"est_total_state_mib={state_mib:.1f} > usable_vram_mib={usable_mib:.1f}",
            "hit_rate_scenarios": list(AMORTIZED_HIT_RATES),
            "workloads": list(workloads),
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
    hplan = build_state_reuse_matrix_plan("hybrid-moe", 4096, 3784.0, 2000.0, architecture="hybrid", recurrent_state_mib=128.0)
    assert len(hplan) == 5 and all(r["architecture"] == "hybrid" and r["est_recurrent_state_mib"] == 128.0 for r in hplan)
    assert all("hybrid_recurrent_checkpoint_restore" in r["workloads"] for r in hplan)
    compat = evaluate_state_compatibility_matrix()
    assert sum(1 for c in compat if c["expected"] == "COMPATIBLE") == 2
    assert sum(1 for c in compat if c["expected"] == "REJECTED") == 4
    bplan = build_benny_4way_plan(400)
    assert len(bplan["arms"]) == 4 and bplan["attribution"] == "Benny Labs"
    # Verify exact ARGETRC v1 128B header / 140B record round-trip in _write_uniform_argetrc.
    with tempfile.TemporaryDirectory() as td:
        hdr_fmt = "<8sIIIIIIIIQ64s16s"
        rec_fmt = "<IHBBHBB32i"
        assert struct.calcsize(hdr_fmt) == 128 and struct.calcsize(rec_fmt) == 140
        ref_p = Path(td) / "ref.argetrc"
        uni_p = Path(td) / "uni.argetrc"
        ref_p.write_bytes(struct.pack(hdr_fmt, b"ARGETRC\x00", 1, 0x01020304, 128, 140, 2, 4, 2, 0, 1700000000, b"fp" + b"\x00" * 62, b"\x00" * 16))
        _write_uniform_argetrc(uni_p, ref_p)
        data = uni_p.read_bytes()
        assert len(data) == 128 + 4 * 140
        _, _, _, _, _, nl, ne, mk, _, _, _, _ = struct.unpack(hdr_fmt, data[:128])
        assert (nl, ne, mk) == (2, 4, 2)
    print("state_reuse_and_benny_suite self-test PASS")
    return 0


def _write_uniform_argetrc(dst: Path, ref_profile: Path) -> None:
    """Create a deterministic uniform-count ARGETRC v1 profile matching ref_profile's model dims.

    Exact layout from engine/include_internal/zwaan_routing_trace.h:
    - RoutingTraceFileHeader (128B): <8sIIIIIIIIQ64s16s
    - RoutingRingEntry       (140B): <IHBBHBB32i (phase=2 for kRoutingPhaseDecode)
    """
    hdr_fmt = "<8sIIIIIIIIQ64s16s"
    rec_fmt = "<IHBBHBB32i"
    hdr_sz = struct.calcsize(hdr_fmt)
    rec_sz = struct.calcsize(rec_fmt)
    assert hdr_sz == 128 and rec_sz == 140
    raw = ref_profile.read_bytes()
    if len(raw) < hdr_sz:
        raise ValueError(f"ARGETRC v1 header truncated: {len(raw)} < {hdr_sz}")
    magic, ver, endian, hbytes, rbytes, n_layers, n_experts, max_k, flags, created_s, fp, reserved = struct.unpack(hdr_fmt, raw[:hdr_sz])
    if magic != b"ARGETRC\x00" or ver != 1 or endian != 0x01020304 or hbytes != 128 or rbytes != 140 or n_layers == 0 or n_experts == 0:
        raise ValueError(f"invalid reference ARGETRC v1 file: {ref_profile}")
    # One synthetic decode record per (layer, expert-group) with equal count -> deterministic layer-order pin.
    k_eff = max(1, min(max_k, 32))
    recs = bytearray()
    step = 0
    for il in range(n_layers):
        for eid in range(0, n_experts, k_eff):
            ids = [min(eid + j, n_experts - 1) for j in range(k_eff)]
            ids += [-1] * (32 - len(ids))
            recs.extend(struct.pack(rec_fmt, step, il, k_eff, 2, 1, 0, 0, *ids))
            step += 1
    out_hdr = struct.pack(hdr_fmt, magic, ver, endian, 128, 140, n_layers, n_experts, max_k, flags, created_s, fp, reserved)
    dst.write_bytes(out_hdr + bytes(recs))


def run_benny_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Execute live BENNY-9.3 4-way sweep + optional B.2 Fair-RR/Meta-Ctrl ablations."""
    digests = verify_disjoint_prompt_sets(
        DEFAULT_PROFILE_PROMPTS, DEFAULT_EVAL_IN_DOMAIN_PROMPTS, DEFAULT_EVAL_OUT_OF_DOMAIN_PROMPTS
    )
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{args.lib_dir}:{args.ggml_dir}" + (f":{prev_ld}" if prev_ld else "")
    env["ZWAAN_BACKEND_DIR"] = str(args.ggml_dir)
    if args.repack_env:
        env["ZWAAN_CPU_REPACK"] = args.repack_env

    def _run(tag: str, prompt_file: Path, extra_args: list[str]) -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(prefix=f"benny_{tag}_", suffix=".jsonl", delete=False) as tf:
            jout = Path(tf.name)
        cmd = [
            str(args.binary), "--model", str(args.model), "--mode", "moe-cpu",
            "--tag", tag, "--ngl", str(args.ngl), "--ctx", str(args.ctx),
            "--pp", str(args.ctx), "--gen", str(args.gen), "--kv", "f16",
            "--threads", str(args.threads), "--threads-batch", str(args.threads_batch),
            "--trials", "1", "--prompt-file", str(prompt_file), "--json-out", str(jout),
            *extra_args,
        ]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600, check=False)
        raw: dict[str, Any] = {}
        if jout.is_file():
            lines = [ln.strip() for ln in jout.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                raw = json.loads(lines[-1])
            jout.unlink(missing_ok=True)
        toks = raw.get("gen_tokens")
        tok_sha = hashlib.sha256(json.dumps(toks).encode("utf-8")).hexdigest()[:16] if toks is not None else None
        return {
            "tag": tag, "exit_code": p.returncode, "status": "OK" if (p.returncode == 0 and raw) else "FAILED",
            "decode_tok_s": raw.get("decode_tok_s"), "prefill_tok_s": raw.get("prefill_tok_s"),
            "ttft_ms": raw.get("ttft_ms"), "load_ms": raw.get("load_ms"),
            "ec_mode": raw.get("ec_mode"), "ec_cap": raw.get("ec_cap"), "ec_res": raw.get("ec_res"),
            "ec_hit_rate": raw.get("ec_hit_rate"), "ec_hits": raw.get("ec_hits"), "ec_misses": raw.get("ec_misses"),
            "ec_promos_done": raw.get("ec_promos_done"), "ec_evictions": raw.get("ec_evictions"),
            "ec_promo_dma_ms": raw.get("ec_promo_dma_ms"), "ec_fair_rr": raw.get("ec_fair_rr"),
            "ec_meta_ctrl": raw.get("ec_meta_ctrl"), "rss_mib": raw.get("rss_mib"),
            "swap_delta_mib": raw.get("swap_delta_mib"), "gen_tokens_sha256_16": tok_sha,
            "gen_tokens_count": len(toks) if toks else 0, "stderr_tail": (p.stderr or "").strip()[-240:],
        }

    with tempfile.TemporaryDirectory(prefix="zwaan_benny_") as td:
        td_p = Path(td)
        p_prof = td_p / "profile.txt"
        p_in = td_p / "eval_in.txt"
        p_out = td_p / "eval_out.txt"
        p_prof.write_text("\n%%%\n".join(DEFAULT_PROFILE_PROMPTS) + "\n", encoding="utf-8")
        p_in.write_text("\n%%%\n".join(DEFAULT_EVAL_IN_DOMAIN_PROMPTS) + "\n", encoding="utf-8")
        p_out.write_text("\n%%%\n".join(DEFAULT_EVAL_OUT_OF_DOMAIN_PROMPTS) + "\n", encoding="utf-8")
        prof_bin = out_dir / "benny_profile.argetrc"
        unif_bin = out_dir / "benny_uniform.argetrc"
        prof_rec = _run("profile_trace", p_prof, ["--routing-ring", "--ring-cap", "8192", "--export-trace", str(prof_bin)])
        if prof_rec["status"] != "OK" or not prof_bin.is_file():
            return {"schema_version": "zwaan.benny93.4way.v1", "status": "FAILED", "profile_run": prof_rec}
        _write_uniform_argetrc(unif_bin, prof_bin)

        slots = str(args.matched_ec_slots)
        arm_specs: list[tuple[str, list[str]]] = [
            ("static_pinning", ["--expert-cache", "static", "--expert-profile", str(unif_bin), "--expert-cache-slots", slots]),
            ("adaptive_caching", ["--expert-cache", "lfu", "--expert-cache-slots", slots, "--expert-cache-cold"]),
            ("frozen_domain_profile", ["--expert-cache", "static", "--expert-profile", str(prof_bin), "--expert-cache-slots", slots]),
            ("domain_profile_plus_adaptive", ["--expert-cache", "lfu", "--expert-profile", str(prof_bin), "--expert-cache-slots", slots]),
        ]
        if args.include_b2_ablations:
            arm_specs.extend([
                ("adaptive_fair_rr_off", ["--expert-cache", "lfu", "--expert-cache-slots", slots, "--expert-cache-cold", "--fair-rr", "0"]),
                ("adaptive_fair_rr_on", ["--expert-cache", "lfu", "--expert-cache-slots", slots, "--expert-cache-cold", "--fair-rr", "1"]),
                ("adaptive_meta_ctrl_on", ["--expert-cache", "lfu", "--expert-cache-slots", slots, "--expert-cache-cold", "--fair-rr", "1", "--meta-ctrl", "1"]),
            ])

        results = []
        for arm_name, aflags in arm_specs:
            r_in = _run(f"{arm_name}_in", p_in, aflags)
            r_out = _run(f"{arm_name}_out", p_out, aflags)
            results.append({"strategy": arm_name, "eval_in_domain": r_in, "eval_out_of_domain": r_out})

    payload = {
        "schema_version": "zwaan.benny93.4way.v1",
        "attribution": "Benny Labs",
        "matched_capacity_slots": args.matched_ec_slots,
        "repack_env": args.repack_env or "default",
        "prompt_set_digests": digests,
        "profile_run": prof_rec,
        "arms": results,
    }
    (out_dir / "benny93_live_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--run-benny", action="store_true", help="Execute live BENNY-9.3 4-way sweep.")
    parser.add_argument("--include-b2-ablations", action="store_true")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--lib-dir", type=Path)
    parser.add_argument("--ggml-dir", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("benny93-out"))
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--gen", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--threads-batch", type=int, default=8)
    parser.add_argument("--repack-env", default="")
    parser.add_argument("--emit-plan", type=Path, help="Write JSON #39 + BENNY-9.3 plan.")
    parser.add_argument("--matched-ec-slots", type=int, default=400)
    parser.add_argument("--available-vram-mib", type=float, default=3784.0)
    parser.add_argument("--model-vram-mib", type=float, default=330.0)
    parser.add_argument("--kv-bytes-per-token", type=int, default=12288)
    parser.add_argument("--architecture", choices=("dense", "hybrid"), default="dense")
    parser.add_argument("--recurrent-state-mib", type=float, default=0.0)
    parser.add_argument("--model-name", default="qwen2.5-0.5b-instruct-q4_0.gguf")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()
    if args.run_benny:
        res = run_benny_sweep(args)
        print(json.dumps(res, indent=2))
        return 0 if all(
            a["eval_in_domain"]["status"] == "OK" and a["eval_out_of_domain"]["status"] == "OK"
            for a in res.get("arms", [])
        ) and bool(res.get("arms")) else 1

    payload = {
        "schema_version": "zwaan.z10b.issue39_benny93_plan.v1",
        "state_reuse_2k_64k_plan": build_state_reuse_matrix_plan(
            args.model_name,
            args.kv_bytes_per_token,
            args.available_vram_mib,
            args.model_vram_mib,
            architecture=args.architecture,
            recurrent_state_mib=args.recurrent_state_mib,
        ),
        "state_compatibility_matrix": evaluate_state_compatibility_matrix(),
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
