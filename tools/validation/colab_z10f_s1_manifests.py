#!/usr/bin/env python3
"""Immutable manifests, budgets, eval checks, and schema validators for Phase S1 Colab SM75.

All measurements produced by S1 harnesses are strictly classified as
COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`, `zero_competitor_claims: true`).
`100 tok/s` is a research target only.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from colab_z10f_phase_d_bench import PHASE_D_WORKLOADS
from colab_z10f_qwen4_t4 import QWEN4_SHARDS

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

S1_MODES: tuple[str, ...] = (
    "ablation_parity",
    "ud35_matched",
    "companions_real",
    "adaptive_matrix",
    "muse_glimmer",
    "sched_lifecycle",
    "gemma4_26b",
    "sanitizer_gate",
    "s2_diag",
    "release_gpu_tests",
)

TOTAL_CLOSURE_CU_CEILING = 1000.00
DEFAULT_PRIOR_CU_SPENT = 2.61
DEFAULT_MAX_CU_SESSION = 15.00
HARD_MAX_CU_SESSION = 50.00
DEFAULT_MAX_WAIT_S = 1800
HARD_MAX_WAIT_S = 7200

COLAB_ENV_META: dict[str, Any] = {
    "environment": "COLAB_INDEPENDENT_HW",
    "is_rtx_3050_ti": False,
    "zero_competitor_claims": True,
    "research_target_note": "100 tok/s is a research target only",
}

BUILD_FP_REQUIRED_KEYS: frozenset[str] = frozenset({
    "source_sha", "engine_tree_sha", "compiler", "cuda_version", "sm_arch", "cmake_config",
})

# Exact shard pins from S0-C (`docs/architecture/z10f-unsloth-ud35-and-companion-audit.md`).
_ENGRAM_S2_IQ4_NL = 11_520_258_240
_QWEN4_S2_SHA256 = QWEN4_SHARDS[1]["sha256"]
_QWEN4_S1_OLD_SHA256 = QWEN4_SHARDS[0]["sha256"]

QWEN4_UD35_VARIANTS: dict[str, dict[str, Any]] = {
    "ud_q4_k_m_3260a77d": {
        "key": "ud_q4_k_m_3260a77d",
        "quant_label": "UD-Q4_K_M",
        "is_immutable_baseline": True,
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        "shards": (
            {"path": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "size_bytes": 23_664_328_800, "expected_sha256": _QWEN4_S1_OLD_SHA256},
            {"path": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", "size_bytes": _ENGRAM_S2_IQ4_NL, "expected_sha256": _QWEN4_S2_SHA256},
        ),
    },
    "ud_iq3_xxs_e1bd2361": {
        "key": "ud_iq3_xxs_e1bd2361",
        "quant_label": "UD-IQ3_XXS",
        "is_immutable_baseline": False,
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
        "shards": (
            {"path": "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "size_bytes": 17_301_864_544, "expected_sha256": None},
            {"path": "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "size_bytes": _ENGRAM_S2_IQ4_NL, "expected_sha256": _QWEN4_S2_SHA256},
        ),
    },
    "ud_q4_k_xl_e1bd2361": {
        "key": "ud_q4_k_xl_e1bd2361",
        "quant_label": "UD-Q4_K_XL",
        "is_immutable_baseline": False,
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
        "shards": (
            {"path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "size_bytes": 25_096_552_544, "expected_sha256": None},
            {"path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "size_bytes": _ENGRAM_S2_IQ4_NL, "expected_sha256": _QWEN4_S2_SHA256},
        ),
    },
    "ud_q3_k_xl_e1bd2361": {
        "key": "ud_q3_k_xl_e1bd2361",
        "quant_label": "UD-Q3_K_XL",
        "is_immutable_baseline": False,
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
        "shards": (
            {"path": "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", "size_bytes": 19_360_743_520, "expected_sha256": None},
            {"path": "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf", "size_bytes": _ENGRAM_S2_IQ4_NL, "expected_sha256": _QWEN4_S2_SHA256},
        ),
    },
    "ud_iq3_s_e1bd2361": {
        "key": "ud_iq3_s_e1bd2361",
        "quant_label": "UD-IQ3_S",
        "is_immutable_baseline": False,
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
        "shards": (
            {"path": "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf", "size_bytes": 18_365_120_608, "expected_sha256": None},
            {"path": "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf", "filename": "Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf", "size_bytes": _ENGRAM_S2_IQ4_NL, "expected_sha256": _QWEN4_S2_SHA256},
        ),
    },
}

DEFAULT_UD35_KEYS: tuple[str, ...] = ("ud_q4_k_m_3260a77d", "ud_iq3_xxs_e1bd2361", "ud_q4_k_xl_e1bd2361")

S1_COMPANION_PAIRS: dict[str, dict[str, Any]] = {
    "lfm3_dflash2": {
        "key": "lfm3_dflash2",
        "method": "dflash2",
        "target": {"repo": "LiquidAI/LFM3-1.7B-GGUF", "rev": "cd0c74c575b5c416f3011b5b4c298077f26ca8c2", "path": "LFM3-1.7B-Q4_K_M.gguf", "filename": "LFM3-1.7B-Q4_K_M.gguf", "size_bytes": 1_099_627_808, "expected_sha256": None},
        "draft": {"repo": "LiquidAI/LFM3-1.7B-DFlash2-GGUF", "rev": "d061c25fbbc1c516a1e0ff077e0195bf860d2277", "path": "LFM3-1.7B-DFlash2-Q4_K_M.gguf", "filename": "LFM3-1.7B-DFlash2-Q4_K_M.gguf", "size_bytes": 206_208_736, "expected_sha256": None},
        "cpu_vs_gpu_draft_ab": True,
    },
    "qwen3_8b_eagle3": {
        "key": "qwen3_8b_eagle3",
        "method": "eagle3",
        "target": {"repo": "Qwen/Qwen3-8B-GGUF", "rev": "7c41481f57cb95916b40956ab2f0b139b296d974", "path": "Qwen3-8B-Q4_K_M.gguf", "filename": "Qwen3-8B-Q4_K_M.gguf", "size_bytes": 5_027_783_488, "expected_sha256": None},
        "draft": {"repo": "williamliao/Qwen3-8B-EAGLE3-Speculator-GGUF", "rev": "44480ff4ea6330788818f7f5fc9a69b326dc4c06", "path": "Qwen3-8B-speculator.eagle3-F16.gguf", "filename": "Qwen3-8B-speculator.eagle3-F16.gguf", "size_bytes": 2_049_930_400, "expected_sha256": None},
        "cpu_vs_gpu_draft_ab": True,
    },
    "gemma4_e2b_assistant": {
        "key": "gemma4_e2b_assistant",
        "method": "gemma4_assistant",
        "target": {"repo": "unsloth/gemma-4-E2B-it-GGUF", "rev": "0314792d7f1f7e229411f620751375812bb9faf2", "path": "gemma-4-E2B-it-Q4_K_M.gguf", "filename": "gemma-4-E2B-it-Q4_K_M.gguf", "size_bytes": 3_106_738_272, "expected_sha256": None},
        "draft": {"repo": "AtomicChat/gemma-4-E2B-it-assistant-GGUF", "rev": "c540008a0f33650558acdc87c823f7d1591191e3", "path": "gemma-4-E2B-it-assistant.Q4_K_M.gguf", "filename": "gemma-4-E2B-it-assistant.Q4_K_M.gguf", "size_bytes": 76_788_832, "expected_sha256": None},
        "cpu_vs_gpu_draft_ab": True,
    },
    "qwen4_dflash2": {
        "key": "qwen4_dflash2",
        "method": "dflash2",
        "target_variant": "ud_q4_k_m_3260a77d",
        "draft": {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "rev": "b068eeccbecff93347583944ec4d42bca763b8ce", "path": "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "filename": "dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "size_bytes": 240_357_440, "expected_sha256": "6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca"},
        "cpu_vs_gpu_draft_ab": True,
    },
}

MUSE_GLIMMER_PIN: dict[str, Any] = {
    "key": "muse_glimmer_ud_iq3_xxs",
    "gguf_arch": "muse-glimmer",
    "target": {"repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF", "rev": "3fd47b689ebdc2e160b537717cae869a85e1811a", "path": "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf", "filename": "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf", "size_bytes": 13_124_419_872, "expected_sha256": None},
    "optional_draft": {"repo": "ggml-org/Muse-Glimmer-1.5-30B-GGUF", "rev": "4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa", "path": "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "filename": "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "size_bytes": 1_573_620_736, "expected_sha256": None},
}

# Verified unauthenticated public HF pin matching local scratch/models/gemma-4-26B_q4_0-it.gguf (2026-12-29).
GEMMA4_26B_PIN: dict[str, Any] = {
    "key": "gemma4_26b_qat_q4_0",
    "gguf_arch": "gemma4",
    "target": {
        "repo": "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
        "rev": "d1c082be9cf3c8a514acf63b8761f4b41935842e",
        "path": "gemma-4-26B_q4_0-it.gguf",
        "filename": "gemma-4-26B_q4_0-it.gguf",
        "size_bytes": 14_439_363_584,
        "expected_sha256": "3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d",
    },
}

S1_WORKLOADS: dict[str, str] = dict(PHASE_D_WORKLOADS)

# Grouped by env vars (ec, split, repack, oo, d2d, ngl) to reuse zwaan_model_load; canonical CPU oracle saves prompt/tok0/bt/L1.
ABLATION_S1_GROUPS: tuple[dict[str, Any], ...] = (
    {"grp": "cpu_oracle_rp0", "ngl": 0, "ec_mode": "off", "ec_slots": "0", "hybrid_split": "0", "repack": "0", "oo": "0", "d2d": "1", "subs": ("cpu_rp0:0:8:1,4,5:1",)},
    {"grp": "cpu_oracle_rp1", "ngl": 0, "ec_mode": "off", "ec_slots": "0", "hybrid_split": "0", "repack": "native", "oo": "0", "d2d": "1", "subs": ("cpu_rp1:0:8:1,4,5:0",)},
    {"grp": "gpu_mono_rp0_fa01", "ngl": 99, "ec_mode": "off", "ec_slots": "0", "hybrid_split": "0", "repack": "0", "oo": "auto", "d2d": "1", "subs": ("mono_rp0_fa1:1:8:1,4,5:0", "mono_rp0_fa0:0:8:1,4,5:0")},
    {"grp": "gpu_mono_rp1_fa01", "ngl": 99, "ec_mode": "off", "ec_slots": "0", "hybrid_split": "0", "repack": "native", "oo": "auto", "d2d": "1", "subs": ("mono_rp1_fa1:1:8:1,2,3,4,5,6:0", "mono_rp1_fa0:0:8:1,4,5:0")},
    {"grp": "gpu_mono_rp1_oo0", "ngl": 99, "ec_mode": "off", "ec_slots": "0", "hybrid_split": "0", "repack": "native", "oo": "0", "d2d": "1", "subs": ("mono_oo0:1:8:1,4,5:0",)},
    {"grp": "gpu_ec_split1_rp1_fa01", "ngl": 99, "ec_mode": "lfu", "ec_slots": "2048", "hybrid_split": "1", "repack": "native", "oo": "auto", "d2d": "1", "subs": ("ec_split1_fa1:1:8:1,4,5:0", "ec_split1_fa0:0:8:1,4,5:0")},
    {"grp": "gpu_ec_split1_rp0_fa1", "ngl": 99, "ec_mode": "lfu", "ec_slots": "2048", "hybrid_split": "1", "repack": "0", "oo": "auto", "d2d": "1", "subs": ("ec_split1_rp0:1:8:1,4,5:0",)},
    {"grp": "gpu_ec_split1_d2d0", "ngl": 99, "ec_mode": "lfu", "ec_slots": "2048", "hybrid_split": "1", "repack": "native", "oo": "auto", "d2d": "0", "subs": ("ec_split1_d2d0:1:8:1,4,5:0",)},
)

DETERMINISTIC_EVAL_PROMPTS: dict[str, str] = {
    "code": "def add(a: int, b: int) -> int:\n    return ",
    "json": 'Return only JSON with integer key "sum" equal to 19 + 23: ',
    "math": "Compute 17 * 6 and reply with the integer answer only: ",
}


def check_deterministic_eval(kind: str, text: str) -> dict[str, Any]:
    """Pure offline evaluator for UD3.5 matched task-correctness checks (no exec/eval)."""
    s = (text or "").strip()
    if kind == "code":
        candidate = DETERMINISTIC_EVAL_PROMPTS["code"] + s.splitlines()[0] if s else ""
        try:
            tree = ast.parse(candidate)
            ok = bool(tree.body and isinstance(tree.body[0], ast.FunctionDef) and "a" in candidate and "b" in candidate and "+" in candidate)
        except SyntaxError:
            ok = False
        return {"kind": kind, "passed": ok}
    if kind == "json":
        m = re.search(r"\{[^{}]*\}", s)
        try:
            obj = json.loads(m.group(0)) if m else None
            ok = isinstance(obj, dict) and obj.get("sum") == 42
        except Exception:
            ok = False
        return {"kind": kind, "passed": ok}
    if kind == "math":
        m = re.search(r"\b102\b", s)
        return {"kind": kind, "passed": m is not None}
    raise ValueError(f"unknown eval kind: {kind}")


def validate_budget(prior_cu: float, max_cu_session: float, max_wait_s: int,
                    ceiling: float = TOTAL_CLOSURE_CU_CEILING) -> dict[str, float | int]:
    if prior_cu < 0.0:
        raise ValueError(f"prior_cu must be >= 0 (got {prior_cu})")
    if ceiling <= 0.0 or ceiling > TOTAL_CLOSURE_CU_CEILING:
        raise ValueError(f"ceiling must be in (0, {TOTAL_CLOSURE_CU_CEILING}] (got {ceiling})")
    if max_cu_session <= 0.0 or max_cu_session > HARD_MAX_CU_SESSION:
        raise ValueError(f"max_cu_session must be in (0, {HARD_MAX_CU_SESSION}] (got {max_cu_session})")
    if prior_cu + max_cu_session > ceiling + 1e-9:
        raise ValueError(f"budget exceeded: prior_cu={prior_cu:.2f} + max_cu_session={max_cu_session:.2f} > ceiling={ceiling:.2f}")
    if max_wait_s <= 0 or max_wait_s > HARD_MAX_WAIT_S:
        raise ValueError(f"max_wait_s must be in (0, {HARD_MAX_WAIT_S}] (got {max_wait_s})")
    return {"prior_cu": round(prior_cu, 4), "max_cu_session": round(max_cu_session, 4),
            "remaining_after_cap": round(ceiling - prior_cu - max_cu_session, 4), "max_wait_s": max_wait_s}


def validate_result_record(rec: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if rec.get("environment") != "COLAB_INDEPENDENT_HW":
        errs.append("environment must be COLAB_INDEPENDENT_HW")
    if rec.get("is_rtx_3050_ti") is not False:
        errs.append("is_rtx_3050_ti must be False")
    if rec.get("zero_competitor_claims") is not True:
        errs.append("zero_competitor_claims must be True")
    if rec.get("mode") not in S1_MODES:
        errs.append(f"invalid mode: {rec.get('mode')}")
    for sha_key in ("cand_sha", "engine_tree_sha", "model_rev"):
        val = rec.get(sha_key)
        if val is not None and not HEX40_RE.match(str(val)):
            errs.append(f"{sha_key} must be 40-char lowercase hex")
    bfp = rec.get("build_fingerprint")
    if bfp is not None:
        missing = sorted(BUILD_FP_REQUIRED_KEYS - set(bfp.keys())) if isinstance(bfp, dict) else sorted(BUILD_FP_REQUIRED_KEYS)
        if missing:
            errs.append(f"build_fingerprint missing keys: {missing}")
    for nm in ("native_metrics", "speculative_metrics"):
        if nm in rec and rec[nm] is not None and not isinstance(rec[nm], dict):
            errs.append(f"{nm} must be dict or None")
    if rec.get("native_metrics") and rec.get("speculative_metrics"):
        if set(rec["native_metrics"].keys()) & {"draft_proposals", "draft_accepted", "acceptance_rate"}:
            errs.append("native_metrics must stay strictly separate from speculative counters")
    return errs
