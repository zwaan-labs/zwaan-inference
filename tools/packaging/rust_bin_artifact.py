#!/usr/bin/env python3
"""Manifest and fail-closed verifier for cross-job Rust binary artifact reuse.

Ensures compiled CLI/daemon executables (`zwaan.exe`/`zwaand.exe` or POSIX
counterparts) are reused only across jobs with identical provenance, target,
compiler (`rustc` + optional MSVC toolset), Cargo.lock, profile, features,
and C ABI version. Stdlib-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "rust-bin-v1"
EXPECTED_BINS_WINDOWS = ("zwaan.exe", "zwaand.exe")
EXPECTED_BINS_POSIX = ("zwaan", "zwaand")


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


def read_abi_version(header_path: Path) -> str:
    txt = header_path.read_text(encoding="utf-8")
    m = re.search(r"#define\s+ZWAAN_ENGINE_ABI_VERSION\s+([0-9]+u?)", txt)
    if not m:
        raise ValueError(f"ZWAAN_ENGINE_ABI_VERSION not found in {header_path}")
    return m.group(1)


def _bin_names(target: str) -> tuple[str, ...]:
    return EXPECTED_BINS_WINDOWS if "windows" in target.lower() else EXPECTED_BINS_POSIX


def _clean(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip()) and val == val.strip() and all(ch.isprintable() for ch in val)


def create_manifest(
    *,
    bin_dir: Path,
    target: str,
    rustc_version: str,
    msvc_toolset: str,
    profile: str,
    features: str,
    cargo_lock_path: Path,
    abi_version: str,
    git_sha: str,
    run_id: str,
    workflow: str,
    source_ref: str,
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", git_sha):
        raise ValueError(f"git_sha must be 40-char hex, got {git_sha!r}")
    if not re.fullmatch(r"[1-9][0-9]*", run_id):
        raise ValueError(f"run_id must be positive decimal string, got {run_id!r}")
    for k, v in (
        ("target", target),
        ("rustc_version", rustc_version),
        ("profile", profile),
        ("features", features),
        ("abi_version", abi_version),
        ("workflow", workflow),
        ("source_ref", source_ref),
    ):
        if not _clean(v):
            raise ValueError(f"{k} must be a non-empty clean string, got {v!r}")
    if "windows" in target.lower() and not _clean(msvc_toolset):
        raise ValueError("msvc_toolset is required for Windows targets")
    if cargo_lock_path.is_symlink() or not cargo_lock_path.is_file():
        raise FileNotFoundError(f"Cargo.lock must be a regular file: {cargo_lock_path}")

    files: list[dict[str, Any]] = []
    for name in _bin_names(target):
        p = bin_dir / name
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"required binary must be a regular file: {p}")
        files.append({"name": name, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)})

    return {
        "schema": SCHEMA,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "git_sha": git_sha,
            "run_id": run_id,
            "workflow": workflow,
            "source_ref": source_ref,
        },
        "build": {
            "target": target,
            "rustc_version": rustc_version,
            "msvc_toolset": msvc_toolset,
            "profile": profile,
            "features": features,
            "cargo_lock_sha256": sha256_canonical_text_file(cargo_lock_path),
            "abi_version": abi_version,
        },
        "files": files,
    }


def verify_manifest(
    *,
    manifest_path: Path,
    bin_dir: Path,
    expected_target: str,
    expected_rustc_version: str | None,
    expected_msvc_toolset: str,
    expected_profile: str,
    expected_features: str,
    cargo_lock_path: Path,
    expected_abi_version: str,
    expected_git_sha: str,
    expected_run_id: str,
    expected_workflow: str,
    expected_source_ref: str,
) -> list[str]:
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return [f"missing or non-regular manifest: {manifest_path}"]
    try:
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"corrupt manifest JSON: {exc}"]
    if not isinstance(man, dict):
        return ["manifest root must be a JSON object"]

    errs: list[str] = []
    if man.get("schema") != SCHEMA:
        errs.append(f"schema mismatch: {man.get('schema')!r} != {SCHEMA!r}")

    prov = man.get("provenance")
    if not isinstance(prov, dict):
        errs.append("missing provenance object")
    else:
        for k, exp in (
            ("git_sha", expected_git_sha),
            ("run_id", expected_run_id),
            ("workflow", expected_workflow),
            ("source_ref", expected_source_ref),
        ):
            if prov.get(k) != exp:
                errs.append(f"provenance {k} mismatch: {prov.get(k)!r} != {exp!r}")

    bld = man.get("build")
    if not isinstance(bld, dict):
        errs.append("missing build metadata object")
    else:
        if cargo_lock_path.is_symlink() or not cargo_lock_path.is_file():
            errs.append(f"missing Cargo.lock: {cargo_lock_path}")
            exp_lock = ""
        else:
            exp_lock = sha256_canonical_text_file(cargo_lock_path)
        if not _clean(bld.get("rustc_version")):
            errs.append(f"corrupted or missing build rustc_version: {bld.get('rustc_version')!r}")
        for k, exp in (
            ("target", expected_target),
            ("msvc_toolset", expected_msvc_toolset),
            ("profile", expected_profile),
            ("features", expected_features),
            ("cargo_lock_sha256", exp_lock),
            ("abi_version", expected_abi_version),
        ):
            if bld.get(k) != exp:
                errs.append(f"build {k} mismatch: {bld.get(k)!r} != {exp!r}")
        if expected_rustc_version is not None and bld.get("rustc_version") != expected_rustc_version:
            errs.append(f"build rustc_version mismatch: {bld.get('rustc_version')!r} != {expected_rustc_version!r}")

    expected_names = set(_bin_names(expected_target))
    raw_files = man.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        return errs + ["missing or empty files list"]

    seen: set[str] = set()
    for entry in raw_files:
        if not isinstance(entry, dict) or not _clean(entry.get("name")):
            errs.append(f"malformed file entry: {entry!r}")
            continue
        name = str(entry["name"])
        if "/" in name or "\\" in name or name not in expected_names:
            errs.append(f"unexpected binary entry: {name!r}")
            continue
        seen.add(name)
        p = bin_dir / name
        if p.is_symlink() or not p.is_file():
            errs.append(f"missing or non-regular binary: {p}")
            continue
        actual_size = p.stat().st_size
        if actual_size <= 0 or actual_size != entry.get("size_bytes"):
            errs.append(f"size mismatch for {name}: {actual_size} != {entry.get('size_bytes')}")
        actual_sha = sha256_file(p)
        if actual_sha != entry.get("sha256"):
            errs.append(f"sha256 mismatch for {name}: {actual_sha} != {entry.get('sha256')}")

    missing = sorted(expected_names - seen)
    if missing:
        errs.append(f"manifest missing required binaries: {missing}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("manifest", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--bin-dir", type=Path, required=True)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--target", required=True)
        p.add_argument("--rustc-version", required=name == "manifest", default=None)
        p.add_argument("--msvc-toolset", default="")
        p.add_argument("--profile", default="release")
        p.add_argument("--features", default="default")
        p.add_argument("--cargo-lock", type=Path, required=True)
        p.add_argument("--abi-header", type=Path, default=None)
        p.add_argument("--abi-version", default=None)
        p.add_argument("--git-sha", required=True)
        p.add_argument("--run-id", required=True)
        p.add_argument("--workflow", required=True)
        p.add_argument("--source-ref", required=True)

    args = ap.parse_args(argv)
    abi_ver = args.abi_version or (read_abi_version(args.abi_header) if args.abi_header else "")
    if not abi_ver:
        ap.error("specify --abi-version or --abi-header")

    if args.cmd == "manifest":
        man = create_manifest(
            bin_dir=args.bin_dir,
            target=args.target,
            rustc_version=args.rustc_version,
            msvc_toolset=args.msvc_toolset,
            profile=args.profile,
            features=args.features,
            cargo_lock_path=args.cargo_lock,
            abi_version=abi_ver,
            git_sha=args.git_sha,
            run_id=args.run_id,
            workflow=args.workflow,
            source_ref=args.source_ref,
        )
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE {args.manifest} ({len(man['files'])} binaries)")
        return 0

    errs = verify_manifest(
        manifest_path=args.manifest,
        bin_dir=args.bin_dir,
        expected_target=args.target,
        expected_rustc_version=args.rustc_version,
        expected_msvc_toolset=args.msvc_toolset,
        expected_profile=args.profile,
        expected_features=args.features,
        cargo_lock_path=args.cargo_lock,
        expected_abi_version=abi_ver,
        expected_git_sha=args.git_sha,
        expected_run_id=args.run_id,
        expected_workflow=args.workflow,
        expected_source_ref=args.source_ref,
    )
    if errs:
        for e in errs:
            print(f"RUST_BIN_REJECT: {e}", file=sys.stderr)
        return 1
    print(f"RUST_BIN_OK: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
