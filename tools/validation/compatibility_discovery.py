#!/usr/bin/env python3
"""Read-only upstream compatibility discovery report generator (#60 Phase B).

Pure Python 3 stdlib only. Compares Zwaan's documented architecture/capability
matrices against upstream llama.cpp model files and ggml_type enums (metadata
only — zero weight downloads, zero automatic PRs or commits).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UPSTREAM_MODELS_API = "https://api.github.com/repos/ggml-org/llama.cpp/contents/src/models"
UPSTREAM_GGML_H_URL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/include/ggml.h"

TRACKED_PRIMITIVE_ISSUES: dict[str, str] = {
    "mla": "#51 (MLA compressed latent KV cache)",
    "deepseek": "#51 / #54 (MLA + DeepSeek tokenizer)",
    "kimi": "#51 (MLA compressed latent KV)",
    "glm": "#51 / #54 (GLM tokenizer/MLA)",
    "gemma4": "#26 / #52 / #54 (Gemma 4 MoE, shared-KV, tokenizer)",
    "qwen3": "#26 / #55 (Qwen3/3.5/4 hybrid & hyper-conn)",
    "mxfp4": "#53 (MXFP4/attention sinks/SwiGLU-OAI)",
    "bitnet": "#37 (Ternary/BitNet research)",
    "tq": "#37 (TQ1_0/TQ2_0 ternary)",
    "nvfp4": "#53 (NVFP4 fail-closed tracking)",
    "mamba": "#27 (Hybrid/recurrent state compatibility)",
    "rwkv": "#27 (Recurrent state compatibility)",
}


def extract_local_matrix_tokens(matrix_paths: list[Path]) -> set[str]:
    """Extract normalized architecture/quant identifiers referenced in local matrix docs."""
    tokens: set[str] = set()
    for p in matrix_paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace").lower()
        for tok in re.findall(r"\b[a-z][a-z0-9_]{2,}\b", text):
            tokens.add(tok)
    return tokens


def parse_ggml_type_enum(header_text: str) -> list[str]:
    """Parse GGML_TYPE_* enum names from ggml.h text."""
    m = re.search(r"enum\s+ggml_type\s*\{([^}]+)\}", header_text, re.DOTALL)
    if not m:
        return []
    out: list[str] = []
    for raw in re.findall(r"\b(GGML_TYPE_[A-Z0-9_]+)\b", m.group(1)):
        if raw != "GGML_TYPE_COUNT" and raw not in out:
            out.append(raw)
    return out


def _http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "zwaan-compatibility-discovery/1",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


STATUS_RANK: tuple[str, ...] = (
    "VERIFIED_REAL_MODEL",
    "PARTIAL",
    "VERIFIED_SYNTHETIC",
    "IMPLEMENTED_UNVERIFIED",
    "HARDWARE_BLOCKED",
    "ACCESS_BLOCKED",
    "UNSUPPORTED",
)


def _format_status_set(statuses: set[str]) -> str:
    rank = {s: i for i, s in enumerate(STATUS_RANK)}
    return "|".join(sorted(statuses, key=lambda s: (rank.get(s, len(rank)), s)))


def extract_canonical_registry(
    registry_path: Path,
) -> tuple[dict[str, str], dict[str, dict[str, str]], list[str]]:
    """Load exact gguf_arch & ggml_type statuses from docs/architecture/compatibility-registry.json."""
    if not registry_path.is_file():
        return {}, {}, []
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        if not isinstance(reg, dict):
            return {}, {}, [f"registry_load_failed: {registry_path.name} root must be a JSON object"]
    except (OSError, json.JSONDecodeError) as exc:
        return {}, {}, [f"registry_load_failed: {exc}"]
    id_map: dict[str, str] = {}
    gguf_sets: dict[str, set[str]] = {}
    for a in reg.get("architectures", []):
        if isinstance(a, dict):
            st = str(a.get("status", ""))
            aid = str(a.get("id", "")).lower()
            if aid and st:
                id_map[aid] = st
            gg = a.get("gguf_arch")
            if isinstance(gg, str) and gg and st:
                gguf_sets.setdefault(gg.lower(), set()).add(st)
                gguf_sets.setdefault(gg.lower().replace("-", "_"), set()).add(st)
    arch_map: dict[str, str] = {k: _format_status_set(v) for k, v in gguf_sets.items()}
    # Exact id entries take precedence unless a shared gguf_arch key explicitly aggregates multiple entries.
    for aid, st in id_map.items():
        if aid not in arch_map:
            arch_map[aid] = st
    quant_map: dict[str, dict[str, str]] = {}
    for g in reg.get("ggml_types", []):
        if isinstance(g, dict):
            ename = str(g.get("enum_name", "")).lower().removeprefix("ggml_type_")
            if ename:
                quant_map[ename] = {
                    "cpu": str(g.get("cpu_status", "")),
                    "cuda_sm86": str(g.get("cuda_sm86_status", "")),
                }
    return arch_map, quant_map, []


def classify_candidate(
    name: str,
    local_tokens: set[str],
    registry_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    key = name.lower().removesuffix(".cpp").removeprefix("ggml_type_")
    norm_key = key.replace("-", "_")
    reg_hit = None
    if registry_status is not None:
        reg_hit = registry_status.get(key) or registry_status.get(norm_key)
    present = (key in local_tokens) or (norm_key in local_tokens) or (reg_hit is not None)
    dedup_refs = [ref for pat, ref in TRACKED_PRIMITIVE_ISSUES.items() if pat in key]
    return {
        "name": name,
        "key": key,
        "present_in_local_matrices": present,
        "in_canonical_registry": reg_hit is not None,
        "registry_status": reg_hit,
        "dedup_refs": dedup_refs,
        "status": "TRACKED_LOCAL" if present else ("DEDUP_OPEN_ISSUE" if dedup_refs else "NEW_CANDIDATE"),
    }


CANONICAL_BACKENDS: tuple[str, ...] = (
    "cpu_x86_64",
    "cuda_sm75",
    "cuda_sm86",
    "metal",
    "rocm",
    "vulkan",
)


def audit_registry_coverage(registry_path: Path) -> dict[str, Any]:
    """Audit SafeTensors model_type, tokenizer, and backend matrix coverage (#60)."""
    empty: dict[str, Any] = {
        "total_architectures": 0,
        "safetensors": {
            "covered": 0,
            "missing_ids": [],
            "duplicate_model_types": {},
        },
        "tokenizer": {
            "with_pre": 0,
            "missing_pre_count": 0,
            "by_status": {},
        },
        "backends": {
            "expected_keys": list(CANONICAL_BACKENDS),
            "missing_keys_by_arch": {},
            "status_counts": {k: {} for k in CANONICAL_BACKENDS},
        },
    }
    if not registry_path.is_file():
        return empty
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        if not isinstance(reg, dict):
            return empty
    except (OSError, json.JSONDecodeError):
        return empty

    archs = [a for a in reg.get("architectures", []) if isinstance(a, dict)]
    st_missing: list[str] = []
    st_owners: dict[str, list[str]] = {}
    tok_with_pre = 0
    tok_missing_pre = 0
    tok_statuses: dict[str, int] = {}
    be_missing: dict[str, list[str]] = {}
    be_counts: dict[str, dict[str, int]] = {k: {} for k in CANONICAL_BACKENDS}

    for a in archs:
        aid = str(a.get("id", ""))
        st_types = a.get("safetensors_model_types")
        if isinstance(st_types, list) and any(isinstance(t, str) and t.strip() for t in st_types):
            for raw_t in st_types:
                if isinstance(raw_t, str) and raw_t.strip():
                    st_owners.setdefault(raw_t.strip().lower(), []).append(aid)
        else:
            st_missing.append(aid)

        tok = a.get("tokenizer")
        if isinstance(tok, dict):
            if isinstance(tok.get("pre"), str) and tok["pre"].strip():
                tok_with_pre += 1
            else:
                tok_missing_pre += 1
            tst = str(tok.get("status") or "UNKNOWN")
            tok_statuses[tst] = tok_statuses.get(tst, 0) + 1
        else:
            tok_missing_pre += 1
            tok_statuses["MISSING"] = tok_statuses.get("MISSING", 0) + 1

        backends = a.get("backends") if isinstance(a.get("backends"), dict) else {}
        missing_for_arch = [k for k in CANONICAL_BACKENDS if k not in backends]
        if missing_for_arch:
            be_missing[aid] = missing_for_arch
        for k in CANONICAL_BACKENDS:
            if k in backends:
                bst = str(backends[k])
                be_counts[k][bst] = be_counts[k].get(bst, 0) + 1

    duplicates = {
        mt: sorted(set(owners))
        for mt, owners in sorted(st_owners.items())
        if len(set(owners)) > 1
    }
    return {
        "total_architectures": len(archs),
        "safetensors": {
            "covered": len(archs) - len(st_missing),
            "missing_ids": sorted(st_missing),
            "duplicate_model_types": duplicates,
        },
        "tokenizer": {
            "with_pre": tok_with_pre,
            "missing_pre_count": tok_missing_pre,
            "by_status": dict(sorted(tok_statuses.items())),
        },
        "backends": {
            "expected_keys": list(CANONICAL_BACKENDS),
            "missing_keys_by_arch": dict(sorted(be_missing.items())),
            "status_counts": {k: dict(sorted(v.items())) for k, v in be_counts.items()},
        },
    }


def build_report(
    repo_root: Path,
    *,
    offline: bool = False,
    upstream_models: list[str] | None = None,
    upstream_ggml_types: list[str] | None = None,
) -> dict[str, Any]:
    matrices = [
        repo_root / "docs/architecture/z4-architecture-matrix.md",
        repo_root / "docs/architecture/z8-capability-matrix.md",
    ]
    registry_path = repo_root / "docs/architecture/compatibility-registry.json"
    local_tokens = extract_local_matrix_tokens(matrices)
    arch_reg, quant_reg, reg_errors = extract_canonical_registry(registry_path)
    errors: list[str] = list(reg_errors)
    registry_checked = (
        str(registry_path.relative_to(repo_root))
        if registry_path.is_file() and not reg_errors
        else None
    )
    models = list(upstream_models) if upstream_models is not None else []
    gtypes = list(upstream_ggml_types) if upstream_ggml_types is not None else []

    if not offline and upstream_models is None:
        try:
            payload = json.loads(_http_get_text(UPSTREAM_MODELS_API))
            if isinstance(payload, list):
                models = sorted(
                    str(item["name"])
                    for item in payload
                    if isinstance(item, dict) and str(item.get("name", "")).endswith(".cpp")
                )
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            errors.append(f"models_fetch_failed: {exc}")

    if not offline and upstream_ggml_types is None:
        try:
            gtypes = parse_ggml_type_enum(_http_get_text(UPSTREAM_GGML_H_URL))
        except (urllib.error.URLError, OSError) as exc:
            errors.append(f"ggml_h_fetch_failed: {exc}")

    model_rows = [classify_candidate(m, local_tokens, arch_reg) for m in models]
    quant_rows = [classify_candidate(q, local_tokens, quant_reg) for q in gtypes]
    coverage = audit_registry_coverage(registry_path) if registry_checked else None
    return {
        "schema_version": "zwaan.compatibility_discovery.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "offline" if offline else "online_readonly",
        "matrices_checked": [str(p.relative_to(repo_root)) for p in matrices if p.is_file()],
        "registry_checked": registry_checked,
        "registry_coverage": coverage,
        "upstream_models_count": len(models),
        "upstream_ggml_types_count": len(gtypes),
        "new_model_candidates": [r for r in model_rows if r["status"] == "NEW_CANDIDATE"],
        "new_quant_candidates": [r for r in quant_rows if r["status"] == "NEW_CANDIDATE"],
        "dedup_model_items": [r for r in model_rows if r["status"] == "DEDUP_OPEN_ISSUE"],
        "dedup_quant_items": [r for r in quant_rows if r["status"] == "DEDUP_OPEN_ISSUE"],
        "errors": errors,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Weekly Compatibility Discovery Report (`#60`)",
        "",
        f"- Generated: `{report['generated_at_utc']}`",
        f"- Mode: `{report['mode']}` (read-only metadata only; zero model weights downloaded)",
        f"- Matrices checked: {', '.join(f'`{m}`' for m in report['matrices_checked'])}",
        f"- Registry checked: `{report.get('registry_checked') or 'none'}`",
        f"- Upstream models scanned: `{report['upstream_models_count']}`",
        f"- Upstream `ggml_type` enums scanned: `{report['upstream_ggml_types_count']}`",
        f"- New model candidates: `{len(report['new_model_candidates'])}`",
        f"- New quant candidates: `{len(report['new_quant_candidates'])}`",
        "",
    ]
    if report["errors"]:
        lines.append("## Fetch Warnings")
        for err in report["errors"]:
            lines.append(f"- `{err}`")
        lines.append("")
    if report["new_model_candidates"]:
        lines.append("## New Model Architecture Candidates")
        for r in report["new_model_candidates"]:
            lines.append(f"- `{r['name']}`")
        lines.append("")
    if report["new_quant_candidates"]:
        lines.append("## New Quantization Type Candidates")
        for r in report["new_quant_candidates"]:
            lines.append(f"- `{r['name']}`")
        lines.append("")
    cov = report.get("registry_coverage")
    if isinstance(cov, dict):
        st = cov["safetensors"]
        tok = cov["tokenizer"]
        be = cov["backends"]
        lines.append("## Registry Coverage Audit (SafeTensors, Tokenizer, Backends)")
        lines.append(
            f"- SafeTensors `model_type` covered: `{st['covered']}/{cov['total_architectures']}` "
            f"(missing: `{len(st['missing_ids'])}`, collisions: `{len(st['duplicate_model_types'])}`)"
        )
        lines.append(
            f"- Tokenizer `pre` populated: `{tok['with_pre']}/{cov['total_architectures']}` "
            f"(statuses: `{tok['by_status']}`)"
        )
        lines.append(
            f"- Backend matrix missing keys: `{len(be['missing_keys_by_arch'])}` architectures "
            f"(expected: `{', '.join(be['expected_keys'])}`)"
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def _self_test() -> int:
    hdr = "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_Q4_0 = 2, GGML_TYPE_NVFP4 = 40, GGML_TYPE_FOO99 = 99, GGML_TYPE_COUNT };"
    parsed = parse_ggml_type_enum(hdr)
    assert parsed == ["GGML_TYPE_F32", "GGML_TYPE_Q4_0", "GGML_TYPE_NVFP4", "GGML_TYPE_FOO99"]
    repo_root = Path(__file__).resolve().parents[2]
    rep = build_report(
        repo_root,
        offline=True,
        upstream_models=["qwen2.cpp", "gemma4.cpp", "brandnewarch.cpp"],
        upstream_ggml_types=parsed,
    )
    assert rep["upstream_models_count"] == 3
    assert any(r["name"] == "brandnewarch.cpp" for r in rep["new_model_candidates"])
    assert any(r["name"] == "GGML_TYPE_FOO99" for r in rep["new_quant_candidates"])
    assert rep["registry_coverage"]["total_architectures"] > 0
    md = render_markdown(rep)
    assert "brandnewarch.cpp" in md and "GGML_TYPE_FOO99" in md
    assert "Registry Coverage Audit" in md
    print("compatibility_discovery self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out-dir", type=Path, default=Path("compatibility-discovery-out"))
    args = parser.parse_args()
    if args.self_test:
        return _self_test()
    rep = build_report(args.repo_root, offline=args.offline)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "compatibility_discovery_report.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "compatibility_discovery_report.md").write_text(render_markdown(rep), encoding="utf-8")
    print(json.dumps({"new_models": len(rep["new_model_candidates"]), "new_quants": len(rep["new_quant_candidates"]), "errors": rep["errors"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
