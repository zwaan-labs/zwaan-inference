#!/usr/bin/env python3
"""Deterministic compatibility matrix renderer & drift validator (pure Python 3 stdlib).

Reads docs/architecture/compatibility-registry.json, validates it strictly against
compatibility-registry.schema.json + honesty/integrity invariants, and renders
canonical Markdown tables either standalone or between:
  <!-- GENERATED:COMPAT_TABLE_START -->
  <!-- GENERATED:COMPAT_TABLE_END -->
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = REPO_ROOT / "docs/architecture/compatibility-registry.json"
DEFAULT_SCHEMA = REPO_ROOT / "docs/architecture/compatibility-registry.schema.json"

MARKER_START = "<!-- GENERATED:COMPAT_TABLE_START -->"
MARKER_END = "<!-- GENERATED:COMPAT_TABLE_END -->"

EXACT_STATUSES = (
    "VERIFIED_REAL_MODEL",
    "VERIFIED_SYNTHETIC",
    "IMPLEMENTED_UNVERIFIED",
    "PARTIAL",
    "HARDWARE_BLOCKED",
    "ACCESS_BLOCKED",
    "UNSUPPORTED",
)
VALID_OWNER_TRACKS = ("existing", "arch-dense", "arch-hybrid", "abi-escalation", "deferred")
VALID_PRIORITIES = ("P0", "P1", "P2", "P3")
VALID_MODALITIES = ("text", "vision", "audio", "video", "embedding", "reranking", "ocr", "speech")
BACKEND_KEYS = ("cpu_x86_64", "cuda_sm86", "cuda_sm75", "metal", "vulkan", "rocm")


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: root must be a JSON object")
    return data


def _require_keys(obj: dict[str, Any], required: tuple[str, ...], ctx: str, errs: list[str]) -> None:
    missing = [k for k in required if k not in obj]
    extra = [k for k in obj if k not in required]
    if missing:
        errs.append(f"{ctx}: missing keys {missing}")
    if extra:
        errs.append(f"{ctx}: unexpected keys {extra}")


def _check_str_list(val: Any, ctx: str, errs: list[str], *, non_empty: bool = False) -> None:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        errs.append(f"{ctx}: must be a list of strings")
        return
    if non_empty and not val:
        errs.append(f"{ctx}: must be non-empty")


def validate_registry(registry: dict[str, Any], schema: dict[str, Any] | None = None) -> list[str]:
    """Validate registry structure, schema enums, uniqueness, cross-refs, and honesty invariants."""
    errs: list[str] = []
    req_top = (
        "schema_version", "registry_revision", "baseline_commit", "pinned_upstream_ggml_ref",
        "c_abi_version", "c_abi_symbol_count", "status_taxonomy", "primitives",
        "ggml_types", "summary_counts", "architectures",
    )
    _require_keys(registry, req_top, "root", errs)
    if errs:
        return errs

    if schema is not None:
        schema_statuses = tuple(schema.get("$defs", {}).get("status", {}).get("enum", ()))
        if schema_statuses != EXACT_STATUSES:
            errs.append(f"schema status enum mismatch: {schema_statuses} != {EXACT_STATUSES}")

    if registry["schema_version"] != "zwaan.compat_registry.v1":
        errs.append(f"unexpected schema_version: {registry['schema_version']!r}")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(registry["registry_revision"])):
        errs.append(f"invalid registry_revision: {registry['registry_revision']!r}")
    for sha_key in ("baseline_commit", "pinned_upstream_ggml_ref"):
        if not re.fullmatch(r"[0-9a-f]{40}", str(registry[sha_key])):
            errs.append(f"invalid 40-char SHA for {sha_key}: {registry[sha_key]!r}")
    if registry["c_abi_version"] != 1 or registry["c_abi_symbol_count"] != 47:
        errs.append("ABI baseline must remain version=1, symbol_count=47")

    tax = registry["status_taxonomy"]
    if not isinstance(tax, dict) or tuple(tax.keys()) != EXACT_STATUSES:
        errs.append(f"status_taxonomy keys must equal {list(EXACT_STATUSES)}")

    # Primitives
    prim_ids: set[str] = set()
    for i, prim in enumerate(registry["primitives"]):
        ctx = f"primitives[{i}]"
        if not isinstance(prim, dict):
            errs.append(f"{ctx}: must be object")
            continue
        pid = prim.get("id")
        if not isinstance(pid, str) or not re.fullmatch(r"[a-z0-9_]+", pid):
            errs.append(f"{ctx}: invalid id {pid!r}")
            continue
        if pid in prim_ids:
            errs.append(f"{ctx}: duplicate primitive id {pid!r}")
        prim_ids.add(pid)
        if prim.get("zwaan_status") not in EXACT_STATUSES:
            errs.append(f"{ctx}: invalid zwaan_status {prim.get('zwaan_status')!r}")
        if prim.get("owner_track") not in VALID_OWNER_TRACKS:
            errs.append(f"{ctx}: invalid owner_track {prim.get('owner_track')!r}")

    # ggml_types
    gt_ids: set[int] = set()
    gt_names: set[str] = set()
    for i, gt in enumerate(registry["ggml_types"]):
        ctx = f"ggml_types[{i}]"
        _require_keys(
            gt,
            ("id", "enum_name", "name", "family", "block_size", "type_size", "removed", "cpu_status", "cuda_sm86_status", "notes"),
            ctx,
            errs,
        )
        tid = gt.get("id")
        ename = gt.get("enum_name")
        if not isinstance(tid, int) or tid < 0 or tid in gt_ids:
            errs.append(f"{ctx}: invalid or duplicate id {tid!r}")
        else:
            gt_ids.add(tid)
        if not isinstance(ename, str) or not ename.startswith("GGML_TYPE_") or ename in gt_names:
            errs.append(f"{ctx}: invalid or duplicate enum_name {ename!r}")
        else:
            gt_names.add(ename)
        for sk in ("cpu_status", "cuda_sm86_status"):
            if gt.get(sk) not in EXACT_STATUSES:
                errs.append(f"{ctx}.{sk}: invalid status {gt.get(sk)!r}")
        if gt.get("removed") and (gt.get("cpu_status") != "UNSUPPORTED" or gt.get("cuda_sm86_status") != "UNSUPPORTED"):
            errs.append(f"{ctx}: removed ggml_type must be UNSUPPORTED on all backends")

    # Architectures
    req_arch = (
        "id", "display_name", "family", "family_aliases", "gguf_arch", "upstream_ref",
        "safetensors_model_types", "hf_arch_classes", "primitives", "formats", "quantizations",
        "backends", "modalities", "tokenizer", "chat_template", "tested_checkpoints",
        "capabilities", "limitations", "hardware_requirements", "status", "owner_track",
        "priority", "issue_refs", "evidence_refs",
    )
    arch_ids: set[str] = set()
    status_counts: Counter[str] = Counter()
    track_counts: Counter[str] = Counter()
    for i, a in enumerate(registry["architectures"]):
        ctx = f"architectures[{i}]"
        if not isinstance(a, dict):
            errs.append(f"{ctx}: must be object")
            continue
        _require_keys(a, req_arch, ctx, errs)
        aid = a.get("id")
        if not isinstance(aid, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", aid):
            errs.append(f"{ctx}: invalid id {aid!r}")
            continue
        ctx = f"arch:{aid}"
        if aid in arch_ids:
            errs.append(f"{ctx}: duplicate architecture id")
        arch_ids.add(aid)

        st = a.get("status")
        if st not in EXACT_STATUSES:
            errs.append(f"{ctx}: invalid status {st!r}")
        else:
            status_counts[st] += 1
        ot = a.get("owner_track")
        if ot not in VALID_OWNER_TRACKS:
            errs.append(f"{ctx}: invalid owner_track {ot!r}")
        else:
            track_counts[ot] += 1
        if a.get("priority") not in VALID_PRIORITIES:
            errs.append(f"{ctx}: invalid priority {a.get('priority')!r}")
        if a.get("gguf_arch") is not None and not isinstance(a.get("gguf_arch"), str):
            errs.append(f"{ctx}: gguf_arch must be string or null")

        _check_str_list(a.get("family_aliases"), f"{ctx}.family_aliases", errs)
        _check_str_list(a.get("safetensors_model_types"), f"{ctx}.safetensors_model_types", errs)
        _check_str_list(a.get("hf_arch_classes"), f"{ctx}.hf_arch_classes", errs)
        _check_str_list(a.get("primitives"), f"{ctx}.primitives", errs, non_empty=True)
        for p in a.get("primitives", ()):
            if p not in prim_ids:
                errs.append(f"{ctx}: unknown primitive ref {p!r}")
        _check_str_list(a.get("formats"), f"{ctx}.formats", errs, non_empty=True)
        _check_str_list(a.get("capabilities"), f"{ctx}.capabilities", errs)
        _check_str_list(a.get("limitations"), f"{ctx}.limitations", errs)
        _check_str_list(a.get("issue_refs"), f"{ctx}.issue_refs", errs)
        _check_str_list(a.get("evidence_refs"), f"{ctx}.evidence_refs", errs, non_empty=True)

        mods = a.get("modalities")
        if not isinstance(mods, list) or not mods or not all(m in VALID_MODALITIES for m in mods):
            errs.append(f"{ctx}.modalities: invalid list {mods!r}")

        quants = a.get("quantizations")
        if isinstance(quants, dict):
            _require_keys(quants, ("verified_real", "verified_synthetic", "blocked_or_unsupported"), f"{ctx}.quantizations", errs)
            for qk in ("verified_real", "verified_synthetic", "blocked_or_unsupported"):
                _check_str_list(quants.get(qk), f"{ctx}.quantizations.{qk}", errs)
        else:
            errs.append(f"{ctx}.quantizations: must be object")

        backends = a.get("backends")
        if isinstance(backends, dict):
            _require_keys(backends, BACKEND_KEYS, f"{ctx}.backends", errs)
            for bk in BACKEND_KEYS:
                if backends.get(bk) not in EXACT_STATUSES:
                    errs.append(f"{ctx}.backends.{bk}: invalid status {backends.get(bk)!r}")
            # Honesty invariants:
            if st == "VERIFIED_REAL_MODEL":
                if not a.get("tested_checkpoints"):
                    errs.append(f"{ctx}: VERIFIED_REAL_MODEL requires non-empty tested_checkpoints")
                if not any(backends.get(bk) == "VERIFIED_REAL_MODEL" for bk in BACKEND_KEYS):
                    errs.append(f"{ctx}: VERIFIED_REAL_MODEL requires at least one VERIFIED_REAL_MODEL backend")
            if st == "VERIFIED_SYNTHETIC" and any(backends.get(bk) == "VERIFIED_REAL_MODEL" for bk in BACKEND_KEYS):
                errs.append(f"{ctx}: VERIFIED_SYNTHETIC cannot claim VERIFIED_REAL_MODEL backend")
            if st == "UNSUPPORTED" and any(backends.get(bk) != "UNSUPPORTED" for bk in BACKEND_KEYS):
                errs.append(f"{ctx}: UNSUPPORTED arch must be UNSUPPORTED across all backends")
        else:
            errs.append(f"{ctx}.backends: must be object")

        for tk_key, req_tk in (("tokenizer", ("gguf_model", "pre", "status", "notes")), ("chat_template", ("family", "status", "notes"))):
            tk = a.get(tk_key)
            if not isinstance(tk, dict):
                errs.append(f"{ctx}.{tk_key}: must be object")
            else:
                _require_keys(tk, req_tk, f"{ctx}.{tk_key}", errs)
                if tk.get("status") not in EXACT_STATUSES:
                    errs.append(f"{ctx}.{tk_key}.status: invalid status {tk.get('status')!r}")

        for j, cp in enumerate(a.get("tested_checkpoints", ())):
            if not isinstance(cp, dict):
                errs.append(f"{ctx}.tested_checkpoints[{j}]: must be object")
                continue
            _require_keys(cp, ("name", "revision_or_sha", "quant", "scope"), f"{ctx}.tested_checkpoints[{j}]", errs)

        hw = a.get("hardware_requirements")
        if isinstance(hw, dict):
            _require_keys(hw, ("min_ram_gib_estimate", "min_vram_gib_note", "notes"), f"{ctx}.hardware_requirements", errs)
        else:
            errs.append(f"{ctx}.hardware_requirements: must be object")

    sc = registry["summary_counts"]
    _require_keys(sc, ("total_architectures", "by_status", "by_owner_track", "total_ggml_types", "total_primitives"), "summary_counts", errs)
    if sc.get("total_architectures") != len(registry["architectures"]):
        errs.append(f"summary_counts.total_architectures={sc.get('total_architectures')} != {len(registry['architectures'])}")
    if sc.get("total_ggml_types") != len(registry["ggml_types"]):
        errs.append(f"summary_counts.total_ggml_types={sc.get('total_ggml_types')} != {len(registry['ggml_types'])}")
    if sc.get("total_primitives") != len(registry["primitives"]):
        errs.append(f"summary_counts.total_primitives={sc.get('total_primitives')} != {len(registry['primitives'])}")
    expected_status = {k: status_counts.get(k, 0) for k in EXACT_STATUSES}
    if sc.get("by_status") != expected_status:
        errs.append(f"summary_counts.by_status={sc.get('by_status')} != {expected_status}")
    expected_tracks = {k: track_counts.get(k, 0) for k in VALID_OWNER_TRACKS}
    if sc.get("by_owner_track") != expected_tracks:
        errs.append(f"summary_counts.by_owner_track={sc.get('by_owner_track')} != {expected_tracks}")
    return errs


def _esc(val: str) -> str:
    return val.replace("|", "\\|").replace("\n", " ")


def render_markdown(registry: dict[str, Any], *, mode: str = "full") -> str:
    """Render deterministic Markdown tables from the canonical registry."""
    archs = sorted(registry["architectures"], key=lambda a: (EXACT_STATUSES.index(a["status"]), a["family"], a["id"]))
    sc = registry["summary_counts"]
    lines: list[str] = []

    if mode == "readme":
        lines.extend([
            f"<!-- Generated from docs/architecture/compatibility-registry.json (rev {registry['registry_revision']}, baseline {registry['baseline_commit'][:7]}) -->",
            "",
            "| Status | Count | Representative Architectures (`general.architecture`) |",
            "| --- | ---: | --- |",
        ])
        shared_gguf = {
            k for k, v in Counter(a["gguf_arch"] for a in archs if a["gguf_arch"]).items() if v > 1
        }
        for st in EXACT_STATUSES:
            matched = [a for a in archs if a["status"] == st]
            if not matched:
                continue
            sample = ", ".join(
                f"`{a['id']}`" if (not a["gguf_arch"] or a["gguf_arch"] in shared_gguf) else f"`{a['gguf_arch']}`"
                for a in matched[:10]
            )
            if len(matched) > 10:
                sample += f", *(+{len(matched) - 10} more)*"
            lines.append(f"| `{st}` | {len(matched)} | {sample} |")
        lines.extend([
            "",
            f"*Total tracked canonical entries: **{sc['total_architectures']}** ({sc['total_primitives']} reusable primitives, {sc['total_ggml_types']} `ggml_type` enums from pinned GGML `{registry['pinned_upstream_ggml_ref'][:7]}`). "
            "Full matrix: [`docs/architecture/compatibility-registry.json`](docs/architecture/compatibility-registry.json).*",
        ])
        return "\n".join(lines) + "\n"

    lines.extend([
        "# Zwaan Inference — Generated Canonical Compatibility Matrix",
        "",
        f"> **Generated deterministically from:** `docs/architecture/compatibility-registry.json` (`{registry['schema_version']}`, rev `{registry['registry_revision']}`)",
        f"> **Baseline:** `{registry['baseline_commit'][:12]}` · **Pinned Upstream Ref:** `llama.cpp` / GGML `{registry['pinned_upstream_ggml_ref'][:12]}` · **C ABI:** `v{registry['c_abi_version']}` (`{registry['c_abi_symbol_count']}` symbols)",
        "",
        "## 1. Status Summary",
        "",
        "| Status | Count | Definition |",
        "| --- | ---: | --- |",
    ])
    for st in EXACT_STATUSES:
        lines.append(f"| `{st}` | {sc['by_status'][st]} | {_esc(registry['status_taxonomy'][st])} |")

    lines.extend(["", "## 2. Canonical Architecture Table", "",
                  "| ID | Family | `gguf_arch` | SafeTensors `model_type` | Status | CPU / SM86 / SM75 | Primitives | Owner | Notes / Key Limits |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
    for a in archs:
        gg = f"`{a['gguf_arch']}`" if a["gguf_arch"] else "*(none in 1579b02)*"
        st_types = ", ".join(f"`{t}`" for t in a["safetensors_model_types"][:3]) or "—"
        if len(a["safetensors_model_types"]) > 3:
            st_types += f" (+{len(a['safetensors_model_types']) - 3})"
        be = a["backends"]
        bstr = f"`{be['cpu_x86_64']}` / `{be['cuda_sm86']}` / `{be['cuda_sm75']}`"
        prims = ", ".join(f"`{p}`" for p in a["primitives"][:4])
        if len(a["primitives"]) > 4:
            prims += f" (+{len(a['primitives']) - 4})"
        note = _esc(a["limitations"][0]) if a["limitations"] else (_esc(a["capabilities"][0]) if a["capabilities"] else "—")
        lines.append(
            f"| `{a['id']}` | {_esc(a['family'])} | {gg} | {st_types} | `{a['status']}` | {bstr} | {prims} | `{a['owner_track']}` | {note} |"
        )

    lines.extend(["", "## 3. Reusable Architectural Primitives", "",
                  "| Primitive | Category | Status | Owner | Description |",
                  "| --- | --- | --- | --- | --- |"])
    for p in sorted(registry["primitives"], key=lambda x: (x["category"], x["id"])):
        lines.append(
            f"| `{p['id']}` | {_esc(p['category'])} | `{p['zwaan_status']}` | `{p['owner_track']}` | {_esc(p['description'])} |"
        )

    lines.extend(["", "## 4. Quantization Types (`ggml_type` Enum)", "",
                  "| ID | Enum | Block / Bytes | Family | CPU | CUDA SM86 | Notes |",
                  "| ---: | --- | --- | --- | --- | --- | --- |"])
    for g in sorted(registry["ggml_types"], key=lambda x: x["id"]):
        lines.append(
            f"| {g['id']} | `{g['enum_name']}` | `{g['block_size']} / {g['type_size']}` | {_esc(g['family'])} | `{g['cpu_status']}` | `{g['cuda_sm86_status']}` | {_esc(g['notes'])} |"
        )
    return "\n".join(lines) + "\n"


def apply_markers(doc_text: str, rendered_block: str) -> str:
    """Replace content between MARKER_START and MARKER_END deterministically."""
    if MARKER_START not in doc_text or MARKER_END not in doc_text:
        raise ValueError(f"missing {MARKER_START} / {MARKER_END} markers")
    i0 = doc_text.index(MARKER_START) + len(MARKER_START)
    i1 = doc_text.index(MARKER_END)
    if i1 < i0:
        raise ValueError("marker END appears before START")
    return doc_text[:i0] + "\n" + rendered_block.rstrip("\n") + "\n" + doc_text[i1:]


def _print_diff(expected: str, actual: str, label: str) -> None:
    diff = difflib.unified_diff(
        actual.splitlines(keepends=True),
        expected.splitlines(keepends=True),
        fromfile=f"{label} (current)",
        tofile=f"{label} (generated)",
        n=2,
    )
    sys.stderr.writelines(list(diff)[:80])


def _self_test() -> int:
    reg = load_json(DEFAULT_REGISTRY)
    sch = load_json(DEFAULT_SCHEMA)
    errs = validate_registry(reg, sch)
    assert not errs, f"registry validation failed: {errs}"
    md_full_1 = render_markdown(reg, mode="full")
    md_full_2 = render_markdown(reg, mode="full")
    assert md_full_1 == md_full_2, "full markdown render is non-deterministic"
    md_readme = render_markdown(reg, mode="readme")
    assert "VERIFIED_REAL_MODEL" in md_readme and "VERIFIED_SYNTHETIC" in md_readme
    for st in {a["status"] for a in reg["architectures"]}:
        assert st in md_readme, f"non-zero status {st} missing from readme render"
    # Verify marker injection & drift check
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sample.md"
        base = f"# Header\n{MARKER_START}\nstale\n{MARKER_END}\nFooter\n"
        updated = apply_markers(base, md_readme)
        assert updated == apply_markers(updated, md_readme), "marker update not idempotent"
        assert "stale" not in updated and "Footer" in updated
        p.write_text(updated, encoding="utf-8")
        assert apply_markers(p.read_text(encoding="utf-8"), md_readme) == updated
    # Negative test: fake status and duplicate ID must fail validation
    bad = json.loads(json.dumps(reg))
    bad["architectures"][0]["status"] = "FAKE_STATUS"
    assert validate_registry(bad, sch), "expected validation failure for FAKE_STATUS"
    bad2 = json.loads(json.dumps(reg))
    bad2["architectures"].append(json.loads(json.dumps(bad2["architectures"][0])))
    assert any("duplicate" in e for e in validate_registry(bad2, sch)), "expected duplicate id error"
    print(f"generate_compat_docs self-test PASS ({len(reg['architectures'])} archs, {len(reg['primitives'])} primitives, {len(reg['ggml_types'])} ggml_types)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--mode", choices=("full", "readme"), default="full")
    parser.add_argument("--out-markdown", type=Path)
    parser.add_argument("--target", type=Path, help="Update/check block between GENERATED:COMPAT_TABLE markers")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if target/output drifts from registry")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    reg = load_json(args.registry)
    sch = load_json(args.schema) if args.schema.is_file() else None
    errs = validate_registry(reg, sch)
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if args.validate_only:
        print(f"OK: {len(reg['architectures'])} architectures, {len(reg['primitives'])} primitives, {len(reg['ggml_types'])} ggml_types")
        return 0

    rendered = render_markdown(reg, mode=args.mode)
    if args.target is not None:
        cur = args.target.read_text(encoding="utf-8")
        expected = apply_markers(cur, rendered)
        if args.check:
            if cur != expected:
                _print_diff(expected, cur, str(args.target))
                return 1
            print(f"OK: {args.target} matches registry")
            return 0
        if args.dry_run:
            sys.stdout.write(expected)
            return 0
        args.target.write_text(expected, encoding="utf-8")
        print(f"UPDATED: {args.target}")
        return 0

    if args.out_markdown is not None:
        if args.check:
            if not args.out_markdown.is_file():
                print(f"ERROR: missing {args.out_markdown}", file=sys.stderr)
                return 1
            cur = args.out_markdown.read_text(encoding="utf-8")
            if cur != rendered:
                _print_diff(rendered, cur, str(args.out_markdown))
                return 1
            print(f"OK: {args.out_markdown} matches registry")
            return 0
        if args.dry_run:
            sys.stdout.write(rendered)
            return 0
        args.out_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.out_markdown.write_text(rendered, encoding="utf-8")
        print(f"WROTE: {args.out_markdown}")
        return 0

    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
