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
    ("engine/cmake/ggml_substrate/*", "GGML/CUDA substrate build configuration"),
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
    ("engine/include_internal/*", "Native engine internal headers / platform abstraction"),
    ("engine/CMakeLists.txt", "Engine compiler flags, linkage, or DLL exports"),
    ("include/zwaan_engine.h", "Public C ABI contract"),
    ("zwaan/native.py", "Python native engine / CUDA plugin loader"),
    ("zwaan/_cli.py", "CLI wrapper CUDA runtime search path"),
    ("tools/packaging/cuda_substrate_cache.py", "CUDA substrate cache identity"),
    ("tools/packaging/windows_cuda_cache.py", "Windows CUDA substrate cache identity"),
    ("tools/packaging/windows_cuda_build_config.json", "Authoritative Windows CUDA build configuration"),
    ("tools/packaging/build_windows_cuda.cmd", "Authoritative Windows CUDA/native build & ABI script"),
    ("tools/packaging/build_native_wheel.py", "Native/CUDA wheel packaging"),
    ("tools/packaging/build_windows_zip.py", "Windows CPU/CUDA ZIP packaging"),
    (".github/workflows/publish-pypi.yml", "Release packaging / CUDA wheel build"),
    (".github/workflows/cuda-substrate-cache.yml", "CUDA substrate cache workflow"),
    (".github/workflows/windows-ci.yml", "Windows CI build & validation workflow"),
    (".github/workflows/release-windows.yml", "Windows CPU/CUDA release packaging workflow"),
    ("rust/crates/zwaan-core/src/engine/*", "Rust FFI execution bindings"),
    ("rust/crates/zwaan-core/src/planner/*", "Resource & VRAM admission planner"),
    ("rust/crates/zwaan-core/src/vram_planner.rs", "VRAM admission planner"),
    ("rust/crates/zwaan-core/src/hw_discovery/*", "Hardware & GPU discovery"),
    ("rust/crates/zwaan-core/src/telemetry.rs", "GPU/RAM telemetry"),
    ("rust/crates/zwaan-core/src/command/*", "Backend discovery & CUDA runtime env"),
    ("integrations/llama.cpp/*", "Reference backend / CUDA patch"),
    ("argus_cache/csrc/*", "Legacy reference CUDA sources"),
)

NON_GPU_PATTERNS: tuple[str, ...] = (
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
    "tests/test_pr_policy.py",
    "tests/test_ci_workflows.py",
    "tests/test_python_client.py",
    "tests/test_import_hygiene.py",
    "tests/test_gpu_impact.py",
    "tools/validation/classify_gpu_impact.py",
    "tools/validation/validate-windows-gpu.ps1",
    "tools/github/*",
)


def _norm(path: str) -> str:
    p = path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def classify_paths(paths: Iterable[str]) -> dict[str, object]:
    cleaned = sorted({_norm(p) for p in paths if _norm(p)})
    if not cleaned:
        return {
            "gpu_validation_required": True,
            "reason": "empty change set (conservative fail-closed)",
            "impacting_files": [],
            "non_gpu_files": [],
            "unknown_files": [],
            "recommended_profile": "quick",
        }

    impacting: list[dict[str, str]] = []
    non_gpu: list[str] = []
    unknown: list[str] = []

    for p in cleaned:
        matched_reason = None
        for pattern, reason in GPU_IMPACT_RULES:
            if fnmatch.fnmatch(p, pattern):
                matched_reason = reason
                break
        if matched_reason is not None:
            impacting.append({"path": p, "reason": matched_reason})
            continue
        if any(fnmatch.fnmatch(p, pat) for pat in NON_GPU_PATTERNS):
            non_gpu.append(p)
        else:
            unknown.append(p)

    required = bool(impacting or unknown)
    if impacting and unknown:
        reason = "GPU-impacting and unclassifiable files changed"
    elif impacting:
        reason = "GPU-impacting files changed"
    elif unknown:
        reason = "unclassifiable files changed (conservative fail-closed)"
    else:
        reason = "all changed files are demonstrably GPU-independent"

    return {
        "gpu_validation_required": required,
        "reason": reason,
        "impacting_files": impacting,
        "non_gpu_files": non_gpu,
        "unknown_files": unknown,
        "recommended_profile": "full" if impacting else ("quick" if unknown else "none"),
    }


def _git_changed_files(base_ref: str, head_ref: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "diff", "--name-only", f"{base_ref}...{head_ref}"],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=None, help="Base git ref (e.g. origin/main)")
    ap.add_argument("--head", default="HEAD", help="Head git ref")
    ap.add_argument("--paths", nargs="*", default=None, help="Explicit changed paths")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--fail-if-required", action="store_true", help="Exit 2 when GPU validation is required")
    args = ap.parse_args(argv)

    if args.paths is not None:
        paths = args.paths
    elif args.base:
        paths = _git_changed_files(args.base, args.head)
    else:
        out = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        paths = [ln[3:].strip() for ln in out.splitlines() if len(ln) > 3]

    report = classify_paths(paths)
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
