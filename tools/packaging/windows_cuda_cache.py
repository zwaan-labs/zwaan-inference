#!/usr/bin/env python3
"""Content-addressed cache identity, manifest, and fail-closed verifier for Windows ggml-cuda.dll.

Mirrors the principles of Linux Layer 1 caching (#48) with a strictly separate
Windows schema (`win-v1`) so Linux and Windows binary caches can never collide.
Stdlib-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CACHE_SCHEMA = "win-v1"
ARTIFACT_NAME = "ggml-cuda.dll"
OS_ARCH = "windows-x86_64"
REQUIRED_PROVENANCE_KEYS = ("source_sha", "run_id", "workflow")
REQUIRED_CUDA_DLL_EXPORTS = ("ggml_backend_init", "ggml_backend_cuda_init", "ggml_backend_cuda_reg")
SUPPORTED_TARGET_OS = ("linux", "windows", "macos")


def _is_clean_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip()) and val == val.strip() and all(ch.isprintable() for ch in val)


def _validate_provenance(
    manifest: dict[str, Any],
    *,
    require_provenance: bool,
    expected_source_ref: str | None = None,
    expected_source_sha: str | None = None,
    expected_run_id: str | None = None,
    expected_workflow: str | None = None,
) -> list[str]:
    errs: list[str] = []
    source_ref = manifest.get("source_ref")
    if require_provenance or expected_source_ref is not None:
        if not _is_clean_str(source_ref):
            errs.append(f"corrupted or missing manifest source_ref: {source_ref!r}")
        elif expected_source_ref is not None and source_ref != expected_source_ref:
            errs.append(f"provenance source_ref mismatch: {source_ref!r} != {expected_source_ref!r}")

    if "provenance" not in manifest:
        if require_provenance or any(v is not None for v in (expected_source_sha, expected_run_id, expected_workflow)):
            errs.append("missing required manifest provenance metadata")
        return errs
    prov = manifest.get("provenance")
    if not isinstance(prov, dict) or not prov or not all(_is_clean_str(k) and _is_clean_str(v) for k, v in prov.items()):
        return errs + ["malformed manifest provenance metadata"]
    if require_provenance:
        missing = [k for k in REQUIRED_PROVENANCE_KEYS if k not in prov]
        if missing:
            errs.append(f"missing required manifest provenance fields: {missing}")
    if "source_sha" in prov and not re.fullmatch(r"[0-9a-f]{40}", prov["source_sha"]):
        errs.append(f"corrupted manifest provenance source_sha: {prov['source_sha']!r}")
    if "run_id" in prov and not re.fullmatch(r"[1-9][0-9]*", prov["run_id"]):
        errs.append(f"corrupted manifest provenance run_id: {prov['run_id']!r}")
    for field, expected in (
        ("source_sha", expected_source_sha),
        ("run_id", expected_run_id),
        ("workflow", expected_workflow),
    ):
        if expected is not None and prov.get(field) != expected:
            errs.append(f"provenance {field} mismatch: {prov.get(field)!r} != {expected!r}")
    return errs


def verify_dll_exports(dll_path: Path) -> list[str]:
    """Verify ggml-cuda.dll exports required backend entrypoints via dumpbin (Windows)."""
    import subprocess

    dumpbin_bin = shutil.which("dumpbin")
    if not dumpbin_bin:
        return ["dumpbin executable not found in PATH"]
    try:
        out = subprocess.check_output([dumpbin_bin, "/exports", str(dll_path)], text=True, errors="replace")
    except Exception as exc:
        return [f"dumpbin export inspection failed: {exc}"]
    found = set(re.findall(r"^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(ggml_backend_[a-z0-9_]+)\s*$", out, re.M))
    missing = [s for s in REQUIRED_CUDA_DLL_EXPORTS if s not in found]
    return [f"missing required DLL exports: {missing}"] if missing else []


def _is_excluded_for_target_os(rel_posix: str, target_os: str | None) -> bool:
    """Exclude only explicitly scoped `platform/<other_os>` files; hash everything else fail-closed."""
    if target_os is None:
        return False
    if target_os not in SUPPORTED_TARGET_OS:
        raise ValueError(f"unsupported target_os {target_os!r}; expected one of {SUPPORTED_TARGET_OS}")
    parts = rel_posix.split("/")
    if len(parts) < 2 or parts[0] != "platform":
        return False
    entry = parts[1]
    for other in SUPPORTED_TARGET_OS:
        if other == target_os:
            continue
        if entry == f"{other}.cmake" or entry == other:
            return True
    return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical_text_file(path: Path) -> str:
    """Hash text inputs identically across LF/CRLF/CR checkouts; hash raw bytes if NUL is present."""
    raw = path.read_bytes()
    if b"\x00" not in raw:
        raw = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def hash_directory(root: Path, *, target_os: str | None = "windows") -> str:
    if not root.is_dir():
        raise FileNotFoundError(f"substrate source directory not found: {root}")
    h = hashlib.sha256()
    entries = sorted(root.rglob("*"))
    hashed_count = 0
    for p in entries:
        if p.is_symlink():
            raise ValueError(f"symlink not allowed in substrate source directory: {p}")
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if _is_excluded_for_target_os(rel, target_os):
            continue
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_canonical_text_file(p).encode("ascii"))
        h.update(b"\n")
        hashed_count += 1
    if hashed_count == 0:
        raise ValueError(f"substrate source directory has no effective inputs for target_os={target_os!r}: {root}")
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_identity(
    *,
    upstream_rev: str,
    substrate_src_dir: Path,
    msvc_toolset: str,
    cuda_toolkit_version: str,
    cuda_architectures: str,
    cmake_flags: list[str],
    runtime_linkage: str = "dynamic-MD",
    patch_sha256: str = "",
    build_script_path: Path | None = None,
    build_script_sha256: str = "",
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", upstream_rev):
        raise ValueError(f"upstream_rev must be a 40-char git SHA, got {upstream_rev!r}")
    if not msvc_toolset.strip():
        raise ValueError("msvc_toolset must be non-empty")
    if not cuda_toolkit_version.strip():
        raise ValueError("cuda_toolkit_version must be non-empty")
    if not cuda_architectures.strip():
        raise ValueError("cuda_architectures must be non-empty")
    if not runtime_linkage.strip():
        raise ValueError("runtime_linkage must be non-empty")
    if patch_sha256 and not re.fullmatch(r"[0-9a-f]{64}", patch_sha256):
        raise ValueError(f"patch_sha256 must be empty or 64-char hex, got {patch_sha256!r}")
    resolved_script_sha = build_script_sha256
    if build_script_path is not None:
        if not build_script_path.is_file():
            raise FileNotFoundError(f"build script not found: {build_script_path}")
        resolved_script_sha = sha256_canonical_text_file(build_script_path)
    if resolved_script_sha and not re.fullmatch(r"[0-9a-f]{64}", resolved_script_sha):
        raise ValueError(
            f"build_script_sha256 must be empty or 64-char hex, got {resolved_script_sha!r}"
        )

    return {
        "schema": CACHE_SCHEMA,
        "os_arch": OS_ARCH,
        "upstream_rev": upstream_rev,
        "substrate_src_sha256": hash_directory(substrate_src_dir),
        "build_script_sha256": resolved_script_sha,
        "patch_sha256": patch_sha256,
        "msvc_toolset": msvc_toolset.strip(),
        "cuda_toolkit_version": cuda_toolkit_version.strip(),
        "cuda_architectures": cuda_architectures.strip(),
        "cmake_flags": sorted(f.strip() for f in cmake_flags if f.strip()),
        "runtime_linkage": runtime_linkage.strip(),
    }


def compute_cache_key(identity: dict[str, Any]) -> str:
    digest = hashlib.sha256(canonical_json_bytes(identity)).hexdigest()
    return f"ggml-cuda-{CACHE_SCHEMA}-{OS_ARCH}-{digest[:24]}"


def create_manifest(
    *,
    identity: dict[str, Any],
    dll_path: Path,
    source_ref: str,
    source_sha: str | None = None,
    run_id: str | None = None,
    workflow: str | None = None,
) -> dict[str, Any]:
    if dll_path.is_symlink() or not dll_path.is_file():
        raise FileNotFoundError(f"artifact must be a regular file: {dll_path}")
    manifest: dict[str, Any] = {
        "schema": CACHE_SCHEMA,
        "os_arch": OS_ARCH,
        "cache_key": compute_cache_key(identity),
        "identity": identity,
        "artifact_name": ARTIFACT_NAME,
        "artifact_sha256": sha256_file(dll_path),
        "artifact_size_bytes": dll_path.stat().st_size,
        "source_ref": source_ref,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    prov = {k: v for k, v in (("source_sha", source_sha), ("run_id", run_id), ("workflow", workflow)) if v}
    if prov:
        manifest["provenance"] = prov
    return manifest


def verify_cached_artifact(
    *,
    identity: dict[str, Any],
    dll_path: Path,
    manifest_path: Path,
    require_provenance: bool = False,
    expected_source_ref: str | None = None,
    expected_source_sha: str | None = None,
    expected_run_id: str | None = None,
    expected_workflow: str | None = None,
    verify_exports: bool = False,
) -> list[str]:
    errs: list[str] = []
    if dll_path.is_symlink() or not dll_path.is_file():
        return [f"missing or non-regular cached artifact: {dll_path}"]
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return [f"missing or non-regular cached manifest: {manifest_path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"corrupt manifest JSON: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest root must be a JSON object"]

    expected_key = compute_cache_key(identity)
    if manifest.get("schema") != CACHE_SCHEMA:
        errs.append(f"schema mismatch: {manifest.get('schema')!r} != {CACHE_SCHEMA!r}")
    if manifest.get("os_arch") != OS_ARCH:
        errs.append(f"os_arch mismatch: {manifest.get('os_arch')!r} != {OS_ARCH!r}")
    if manifest.get("cache_key") != expected_key:
        errs.append(f"cache_key mismatch: {manifest.get('cache_key')!r} != {expected_key!r}")
    if manifest.get("identity") != identity:
        errs.append("identity mismatch against expected Windows build inputs")
    if manifest.get("artifact_name") != ARTIFACT_NAME:
        errs.append(f"unexpected artifact_name: {manifest.get('artifact_name')!r}")
    errs.extend(
        _validate_provenance(
            manifest,
            require_provenance=require_provenance,
            expected_source_ref=expected_source_ref,
            expected_source_sha=expected_source_sha,
            expected_run_id=expected_run_id,
            expected_workflow=expected_workflow,
        )
    )
    actual_size = dll_path.stat().st_size
    if actual_size <= 0 or actual_size != manifest.get("artifact_size_bytes"):
        errs.append(f"artifact size mismatch: {actual_size} != {manifest.get('artifact_size_bytes')}")
    actual_sha = sha256_file(dll_path)
    if actual_sha != manifest.get("artifact_sha256"):
        errs.append(f"artifact sha256 mismatch: {actual_sha} != {manifest.get('artifact_sha256')}")
    if verify_exports:
        errs.extend(verify_dll_exports(dll_path))
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("key")
    pk.add_argument("--config", type=Path, default=None, help="Authoritative JSON build config (windows_cuda_build_config.json)")
    pk.add_argument("--upstream-rev", default=None)
    pk.add_argument("--substrate-src-dir", type=Path, default=None)
    pk.add_argument("--msvc-toolset", required=True)
    pk.add_argument("--cuda-toolkit-version", default=None)
    pk.add_argument("--cuda-architectures", default=None)
    pk.add_argument("--cmake-flag", action="append", default=[])
    pk.add_argument("--runtime-linkage", default=None)
    pk.add_argument("--build-script", type=Path, default=None, help="Shared Windows CUDA build script to hash into cache identity")
    pk.add_argument("--patch-sha256", default="")
    pk.add_argument("--out-identity", type=Path, required=True)

    pm = sub.add_parser("manifest")
    pm.add_argument("--identity", type=Path, required=True)
    pm.add_argument("--dll-path", type=Path, required=True)
    pm.add_argument("--source-ref", required=True)
    pm.add_argument("--source-sha", default=None)
    pm.add_argument("--run-id", default=None)
    pm.add_argument("--workflow", default=None)
    pm.add_argument("--out-manifest", type=Path, required=True)

    pv = sub.add_parser("verify")
    pv.add_argument("--identity", type=Path, required=True)
    pv.add_argument("--dll-path", type=Path, required=True)
    pv.add_argument("--manifest", type=Path, required=True)
    pv.add_argument("--require-provenance", action="store_true")
    pv.add_argument("--expected-source-ref", default=None)
    pv.add_argument("--expected-source-sha", default=None)
    pv.add_argument("--expected-run-id", default=None)
    pv.add_argument("--expected-workflow", default=None)
    pv.add_argument("--verify-exports", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "key":
        cfg: dict[str, Any] = {}
        if args.config is not None:
            cfg = json.loads(args.config.read_text(encoding="utf-8"))
        upstream_rev = args.upstream_rev or cfg.get("upstream_rev")
        sub_dir = args.substrate_src_dir or (Path(cfg["substrate_src_dir"]) if cfg.get("substrate_src_dir") else None)
        cuda_ver = args.cuda_toolkit_version or cfg.get("cuda_toolkit_version")
        cuda_archs = args.cuda_architectures or cfg.get("cuda_architectures")
        cmake_flags = args.cmake_flag if args.cmake_flag else list(cfg.get("cmake_flags") or [])
        runtime_linkage = args.runtime_linkage or cfg.get("runtime_linkage") or "dynamic-MD"
        build_script = args.build_script or (Path(cfg["build_script"]) if cfg.get("build_script") else None)
        if not upstream_rev or sub_dir is None or not cuda_ver or not cuda_archs:
            ap.error("key requires --config or all of --upstream-rev, --substrate-src-dir, --cuda-toolkit-version, --cuda-architectures")
        ident = build_identity(
            upstream_rev=upstream_rev,
            substrate_src_dir=sub_dir,
            msvc_toolset=args.msvc_toolset,
            cuda_toolkit_version=cuda_ver,
            cuda_architectures=cuda_archs,
            cmake_flags=cmake_flags,
            runtime_linkage=runtime_linkage,
            patch_sha256=args.patch_sha256,
            build_script_path=build_script,
        )
        args.out_identity.parent.mkdir(parents=True, exist_ok=True)
        args.out_identity.write_text(json.dumps(ident, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(compute_cache_key(ident))
        return 0
    if args.cmd == "manifest":
        ident = json.loads(args.identity.read_text(encoding="utf-8"))
        man = create_manifest(
            identity=ident,
            dll_path=args.dll_path,
            source_ref=args.source_ref,
            source_sha=args.source_sha,
            run_id=args.run_id,
            workflow=args.workflow,
        )
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE manifest {args.out_manifest} key={man['cache_key']} sha256={man['artifact_sha256']}")
        return 0
    if args.cmd == "verify":
        ident = json.loads(args.identity.read_text(encoding="utf-8"))
        errs = verify_cached_artifact(
            identity=ident,
            dll_path=args.dll_path,
            manifest_path=args.manifest,
            require_provenance=args.require_provenance,
            expected_source_ref=args.expected_source_ref,
            expected_source_sha=args.expected_source_sha,
            expected_run_id=args.expected_run_id,
            expected_workflow=args.expected_workflow,
            verify_exports=args.verify_exports,
        )
        if errs:
            for e in errs:
                print(f"CACHE_REJECT: {e}", file=sys.stderr)
            return 1
        print(f"CACHE_OK: {compute_cache_key(ident)} ({args.dll_path})")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
