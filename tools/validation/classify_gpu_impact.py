#!/usr/bin/env python3
"""Conservative GPU-impact classifier for Zwaan Inference changes (Z4.4).

Classifies a list of changed file paths (or a git diff range) as GPU-impacting
(`gpu_validation_required: true`) or GPU-independent.

Policy:
- Documentation-only and demonstrably GPU-independent changes do not require
  repeating the full physical GPU validation suite.
- Unknown, ambiguous, or unclassifiable paths MUST fail closed as GPU-impacting.
- Stdlib-only.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
import sys
from pathlib import Path
from typing import Iterable

# Ordered rules: GPU-impacting always wins over non-GPU patterns.
GPU_IMPACT_RULES: tuple[tuple[str, str], ...] = (
    ("engine/cmake/*", "Engine/GGML/CUDA CMake build configuration"),
    ("engine/src/*cuda*", "CUDA execution path"),
    ("engine/src/*moe*", "MoE streaming / expert placement"),
    ("engine/src/*paged_kv*", "Paged KV cache GPU path"),
    ("engine/src/*kv_cache*", "KV cache allocation / layout"),
    ("engine/src/*qwen2*", "Model graph execution / layer-major runner"),
    ("engine/src/*arch_ops*", "Architecture compute ops"),
    ("engine/src/*hybrid_ops*", "Hybrid DeltaNet/recurrent compute ops"),
    ("engine/src/*qsa_ops*", "QSA sparse attention ops"),
    ("engine/src/*recurrent*", "Recurrent state & checkpoint GPU path"),
    ("engine/src/*buffer_pool*", "GPU/host buffer pool & memory ownership"),
    ("engine/src/*residency*", "Memory residency & placement policy"),
    ("engine/src/*weight_loader*", "Tensor loading & placement"),
    ("engine/src/*sampling*", "Sampling / numerical behavior"),
    ("engine/src/*native_abi*", "Native C ABI execution boundary"),
    ("engine/src/*gguf_loader*", "GGUF loader / Win32 positional I/O & UTF-8 path handling"),
    ("engine/src/*", "Native engine C/C++ source"),
    ("engine/include_internal/*", "Native engine internal headers / platform abstraction"),
    ("engine/CMakeLists.txt", "Engine compiler flags, linkage, or DLL exports"),
    ("include/*", "Public C ABI headers"),
    ("zwaan/native.py", "Python native engine / CUDA plugin loader"),
    ("zwaan/_native_loader.py", "Python native engine / sibling core loader"),
    ("zwaan/_native_abi.py", "Python native C ABI bindings"),
    ("zwaan/_cli.py", "CLI wrapper CUDA runtime search path"),
    ("pyproject.toml", "Python packaging and toolchain configuration"),
    ("MANIFEST.in", "Python sdist packaging configuration"),
    ("tools/packaging/*", "Packaging, build, and cache scripts"),
    ("tools/validation/classify_gpu_impact.py", "Change classifier implementation"),
    ("scripts/*", "Build and runtime scripts"),
    (".github/workflows/*", "CI/CD workflow definition"),
    ("rust/Cargo.toml", "Rust workspace dependencies and toolchain config"),
    ("rust/Cargo.lock", "Rust dependency lockfile"),
    ("rust/.cargo/*", "Rust toolchain/linker config"),
    ("rust/crates/*/Cargo.toml", "Rust crate manifest"),
    ("rust/crates/*/build.rs", "Rust native build script"),
    ("rust/crates/zwaan-engine-core/*", "Canonical Rust engine core staticlib"),
    ("rust/crates/zwaan-core/src/engine/*", "Rust FFI execution bindings"),
    ("rust/crates/zwaan-core/src/planner/*", "Resource & VRAM admission planner"),
    ("rust/crates/zwaan-core/src/vram_planner.rs", "VRAM admission planner"),
    ("rust/crates/zwaan-core/src/hw_discovery/*", "Hardware & GPU discovery"),
    ("rust/crates/zwaan-core/src/telemetry.rs", "GPU/RAM telemetry"),
    ("rust/crates/zwaan-core/src/command/*", "Backend discovery & CUDA runtime env"),
    ("integrations/llama.cpp/*", "Reference backend / CUDA patch"),
    ("argus_cache/csrc/*", "Legacy reference CUDA sources"),
)

DOCS_ONLY_PATTERNS: tuple[str, ...] = (
    "docs/*",
    "README*.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "AI_POLICY.md",
    "CODE_OF_CONDUCT.md",
    "GOVERNANCE.md",
    "SECURITY.md",
    "SUPPORT.md",
    "LICENSE",
    "THIRD_PARTY_LICENSES.txt",
    "AGENTS.md",
    ".github/ISSUE_TEMPLATE/*",
    ".github/DISCUSSION_TEMPLATE/*",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/labeler.yml",
    ".github/release-drafter.yml",
    "assets/*",
)

DOCS_ALLOWED_SUFFIXES: tuple[str, ...] = (
    ".md",
    ".txt",
    ".rst",
    ".png",
    ".jpg",
    ".jpeg",
    ".svg",
    ".webp",
    ".gif",
    ".pdf",
    ".json",
    ".jsonl",
    ".csv",
)

DOCS_GITHUB_YAML_PREFIXES: tuple[str, ...] = (
    ".github/ISSUE_TEMPLATE/",
    ".github/DISCUSSION_TEMPLATE/",
    ".github/labeler.yml",
    ".github/release-drafter.yml",
)

NON_GPU_PATTERNS: tuple[str, ...] = (
    *DOCS_ONLY_PATTERNS,
    "tests/test_pr_policy.py",
    "tests/test_ci_workflows.py",
    "tests/test_python_client.py",
    "tests/test_import_hygiene.py",
    "tests/test_gpu_impact.py",
    "tools/validation/validate-windows-gpu.ps1",
    "tools/github/*",
)


def _norm(path: str) -> str:
    p = path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def _is_docs_only_path(path: str) -> bool:
    low = path.lower()
    if low.endswith(".md"):
        return True
    if not any(fnmatch.fnmatch(path, pat) for pat in DOCS_ONLY_PATTERNS):
        return False
    basename = path.rsplit("/", 1)[-1]
    if basename in ("LICENSE",):
        return True
    if low.endswith(DOCS_ALLOWED_SUFFIXES):
        return True
    if low.endswith((".yml", ".yaml")) and any(path.startswith(pref) for pref in DOCS_GITHUB_YAML_PREFIXES):
        return True
    return False


def classify_paths(paths: Iterable[str]) -> dict[str, object]:
    cleaned = sorted({_norm(p) for p in paths if _norm(p)})
    if not cleaned:
        return {
            "gpu_validation_required": True,
            "docs_only": False,
            "reason": "empty change set (conservative fail-closed)",
            "impacting_files": [],
            "non_gpu_files": [],
            "unknown_files": [],
            "recommended_profile": "quick",
        }

    impacting: list[dict[str, str]] = []
    non_gpu: list[str] = []
    unknown: list[str] = []
    docs_only = True

    for p in cleaned:
        if _is_docs_only_path(p):
            non_gpu.append(p)
            continue
        matched_reason = None
        for pattern, reason in GPU_IMPACT_RULES:
            if fnmatch.fnmatch(p, pattern):
                matched_reason = reason
                break
        if matched_reason is not None:
            impacting.append({"path": p, "reason": matched_reason})
            docs_only = False
            continue
        if any(fnmatch.fnmatch(p, pat) for pat in NON_GPU_PATTERNS):
            non_gpu.append(p)
            docs_only = False
        else:
            unknown.append(p)
            docs_only = False

    required = bool(impacting or unknown)
    if required:
        docs_only = False
    if impacting and unknown:
        reason = "GPU-impacting and unclassifiable files changed"
    elif impacting:
        reason = "GPU-impacting files changed"
    elif unknown:
        reason = "unclassifiable files changed (conservative fail-closed)"
    elif docs_only:
        reason = "all changed files are strictly documentation or metadata"
    else:
        reason = "all changed files are demonstrably GPU-independent"

    return {
        "gpu_validation_required": required,
        "docs_only": docs_only,
        "reason": reason,
        "impacting_files": impacting,
        "non_gpu_files": non_gpu,
        "unknown_files": unknown,
        "recommended_profile": "full" if impacting else ("quick" if unknown else "none"),
    }


def _is_zero_sha(sha: str | None) -> bool:
    if not sha:
        return True
    s = sha.strip()
    return not s or set(s) == {"0"}


def _verify_commit_exists(ref: str) -> None:
    subprocess.check_call(
        ["git", "cat-file", "-e", f"{ref}^{{commit}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _git_changed_files(base_ref: str, head_ref: str, *, two_dot: bool = False) -> list[str]:
    _verify_commit_exists(base_ref)
    _verify_commit_exists(head_ref)
    sep = ".." if two_dot else "..."
    # --no-renames ensures both old and new paths of any rename/deletion are classified.
    out = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", f"{base_ref}{sep}{head_ref}"],
        stderr=subprocess.PIPE,
    )
    return [tok.decode("utf-8", errors="surrogateescape") for tok in out.split(b"\0") if tok]


def _fail_closed_report(reason: str) -> dict[str, object]:
    return {
        "gpu_validation_required": True,
        "docs_only": False,
        "reason": reason,
        "impacting_files": [],
        "non_gpu_files": [],
        "unknown_files": [],
        "recommended_profile": "full",
    }


def main(argv: list[str] | None = None) -> int:
    import os

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--event", default=None, help="GitHub event name (e.g. pull_request, push)")
    ap.add_argument("--ref", default=None, help="Git ref (e.g. refs/heads/main)")
    ap.add_argument("--base", default=None, help="PR base git ref (e.g. origin/main)")
    ap.add_argument("--head", default="HEAD", help="PR head git ref")
    ap.add_argument("--before", default=None, help="Push event before commit SHA")
    ap.add_argument("--after", default=None, help="Push event after commit SHA")
    ap.add_argument("--paths", nargs="*", default=None, help="Explicit changed paths")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--github-output", action="store_true", help="Write classifier outputs to $GITHUB_OUTPUT")
    ap.add_argument("--fail-if-required", action="store_true", help="Exit 2 when GPU validation is required")
    args = ap.parse_args(argv)

    try:
        if args.paths is not None:
            report = classify_paths(args.paths)
        elif args.event is not None:
            if args.event == "pull_request":
                if _is_zero_sha(args.base) or _is_zero_sha(args.head):
                    report = _fail_closed_report("missing or zero PR base/head SHA (conservative fail-closed)")
                else:
                    report = classify_paths(_git_changed_files(args.base, args.head, two_dot=False))
            elif args.event == "push" and args.ref == "refs/heads/main":
                if _is_zero_sha(args.before) or _is_zero_sha(args.after):
                    report = _fail_closed_report("missing or zero push before/after SHA (conservative fail-closed)")
                else:
                    report = classify_paths(_git_changed_files(args.before, args.after, two_dot=True))
            else:
                report = _fail_closed_report(
                    f"event={args.event} ref={args.ref or ''} requires full validation (conservative fail-closed)"
                )
        elif args.base:
            report = classify_paths(_git_changed_files(args.base, args.head, two_dot=False))
        else:
            out = subprocess.check_output(["git", "status", "--porcelain", "-z", "--no-renames"])
            paths = [tok[3:].decode("utf-8", errors="surrogateescape") for tok in out.split(b"\0") if len(tok) > 3]
            report = classify_paths(paths)
    except Exception as exc:
        report = _fail_closed_report(f"classifier error (conservative fail-closed): {exc}")

    if args.github_output:
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            safe_reason = str(report["reason"]).replace("\r", " ").replace("\n", " ")
            with Path(gh_out).open("a", encoding="utf-8") as f:
                f.write(f"gpu_validation_required={'true' if report['gpu_validation_required'] else 'false'}\n")
                f.write(f"docs_only={'true' if report['docs_only'] else 'false'}\n")
                f.write(f"reason={safe_reason}\n")

    rendered = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if args.fail_if_required and report["gpu_validation_required"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
