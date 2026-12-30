#!/usr/bin/env python3
"""Verify REUSE/SPDX coverage, MANIFEST.in completeness, SECURITY.md version sync,
deny.toml policy parity, Docker base digest pins, and zero secrets/telemetry.

Stdlib-only; safe for PR CI and offline local audits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
REMOVED_PR33386_REL = "engine/patches/ggml-cpu-q40-repack-pr33386.patch"

REQUIRED_MANIFEST_FILES = (
    "LICENSE",
    "NOTICE",
    "REUSE.toml",
    "SECURITY.md",
    "deny.toml",
    "THIRD_PARTY_LICENSES.txt",
    "LICENSES/Apache-2.0.txt",
    "LICENSES/MIT.txt",
    ".reuse/LICENSES/Apache-2.0.txt",
    ".reuse/LICENSES/MIT.txt",
    "include/zwaan_engine.h",
    "include/zwaan_encode.h",
    "include/zwaan_encdec.h",
    "include/zwaan_mm.h",
    "include/zwaan_spec.h",
    "include/zwaan_diffusion.h",
    "tools/packaging/generate_sbom.py",
    "tools/packaging/verify_provenance.py",
    "tools/packaging/build_native_wheel.py",
    "tools/packaging/build_windows_zip.py",
    "tools/packaging/build_macos_tarball.py",
    "tools/packaging/build_windows_cuda.cmd",
    "tools/packaging/windows_cuda_build_config.json",
    "tools/packaging/cuda_substrate_cache.py",
    "tools/packaging/windows_cuda_cache.py",
    "tools/packaging/rust_bin_artifact.py",
)

REQUIRED_MANIFEST_EXCLUDES = (
    "argus_cache",
    "integrations",
    "engine/src/llama_ref_exec.cpp",
    "engine/src/llama_ref_lifecycle.cpp",
    "engine/src/llama_ref_internal.h",
    "tests/test_native_libargus.py",
)

REQUIRED_NOTICE_TOKENS = (
    "Apache License, Version 2.0",
    "The ggml authors",
    "nootxlm",
    "Benny Labs",
    "project-zero",
)

DISALLOWED_LICENSE_MARKERS = ("GPL", "LGPL", "AGPL", "SSPL", "BSL-1.1", "CC-BY-NC")

# Split literals avoid triggering self-scans on this module.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_access_key", re.compile(r"AK" + r"IA[0-9A-Z]{16}")),
    ("github_pat_classic", re.compile(r"gh" + r"p_[A-Za-z0-9]{36}")),
    ("github_pat_fine", re.compile(r"github_" + r"pat_[A-Za-z0-9_]{22,}")),
    ("api_sk_token", re.compile(r"(?<![A-Za-z0-9_-])sk" + r"-[A-Za-z0-9]{20,}")),
    ("pypi_token", re.compile(r"py" + r"pi-[A-Za-z0-9_-]{20,}")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?" + r"PRIVATE KEY-----")),
)

TELEMETRY_PATTERN = re.compile(
    r"\b(" + "|".join(("post" + "hog", "sentry_" + "sdk", "segment\\.io", "mix" + "panel", "google-analytics", "opentelem" + "etry", "ampli" + "tude")) + r")\b"
    + r"|gt" + r"ag\(",
    re.IGNORECASE,
)

CODE_DIRS_PREFIXES = ("engine/", "include/", "rust/", "zwaan/", "tools/")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    p = pattern.replace("\\", "/").lstrip("./")
    out: list[str] = ["^"]
    i = 0
    while i < len(p):
        if p.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif p.startswith("**", i):
            out.append(".*")
            i += 2
        elif p[i] == "*":
            out.append("[^/]*")
            i += 1
        elif p[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(p[i]))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def _list_repo_files(repo_root: Path) -> list[str]:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout:
        return sorted(
            tok.decode("utf-8", errors="surrogateescape").replace("\\", "/")
            for tok in res.stdout.split(b"\0")
            if tok
        )
    skip_dirs = {".git", "scratch", "build", "dist", "__pycache__", ".pytest_cache"}
    files: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if any(part in skip_dirs for part in path.relative_to(repo_root).parts):
            continue
        files.append(rel)
    return files


def _spdx_tokens(expr: str) -> list[str]:
    raw = re.sub(r"[()]", " ", expr)
    parts = re.split(r"\s+(?:AND|OR|WITH)\s+|\s+", raw.strip())
    return [tok for tok in parts if tok and tok not in ("LLVM-exception",)]


def check_reuse(repo_root: Path, files: list[str]) -> list[str]:
    errors: list[str] = []
    reuse_path = repo_root / "REUSE.toml"
    if not reuse_path.is_file():
        return ["Missing REUSE.toml"]
    data = tomllib.loads(reuse_path.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        errors.append(f"REUSE.toml version must be 1, got {data.get('version')!r}")
    annotations = data.get("annotations", [])
    if not annotations:
        return ["REUSE.toml contains no [[annotations]] entries"]

    compiled: list[tuple[re.Pattern[str], dict[str, Any]]] = []
    license_ids: set[str] = set()
    for ann in annotations:
        paths = ann.get("path")
        path_list = [paths] if isinstance(paths, str) else list(paths or [])
        lic = str(ann.get("SPDX-License-Identifier", "")).strip()
        if not path_list or not lic:
            errors.append(f"Invalid REUSE.toml annotation missing path/license: {ann!r}")
            continue
        if not ann.get("SPDX-FileCopyrightText"):
            errors.append(f"REUSE.toml annotation missing SPDX-FileCopyrightText: {path_list}")
        for pat in path_list:
            compiled.append((_glob_to_regex(pat), ann))
        license_ids.update(_spdx_tokens(lic))

    uncovered = [f for f in files if not any(rx.match(f) for rx, _ in compiled)]
    if uncovered:
        errors.append(f"REUSE.toml uncovered files ({len(uncovered)}): {uncovered[:10]}")

    for lic_id in sorted(license_ids):
        bundled = repo_root / ".reuse" / "LICENSES" / f"{lic_id}.txt"
        alt = repo_root / "LICENSES" / f"{lic_id}.txt"
        if not bundled.is_file() and not alt.is_file():
            errors.append(f"Missing license text file for SPDX ID {lic_id!r} (checked .reuse/LICENSES/ and LICENSES/)")
    return errors


def check_notice_and_licenses(repo_root: Path) -> list[str]:
    errors: list[str] = []
    for req in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.txt"):
        if not (repo_root / req).is_file():
            errors.append(f"Missing required legal file: {req}")
    if (repo_root / "LICENSE").is_file():
        lic_txt = (repo_root / "LICENSE").read_text(encoding="utf-8")
        if "Apache License" not in lic_txt or "Version 2.0" not in lic_txt:
            errors.append("LICENSE does not appear to be Apache License Version 2.0")
    if (repo_root / "NOTICE").is_file():
        notice_txt = (repo_root / "NOTICE").read_text(encoding="utf-8")
        for tok in REQUIRED_NOTICE_TOKENS:
            if tok not in notice_txt:
                errors.append(f"NOTICE missing required attribution token: {tok!r}")
    if (repo_root / REMOVED_PR33386_REL).exists():
        errors.append(f"Removed interim patch must not exist: {REMOVED_PR33386_REL}")
    for retired_rel in (
        "argus_cache",
        "integrations/llama.cpp/argus.patch",
        "engine/src/llama_ref_exec.cpp",
        "engine/src/llama_ref_lifecycle.cpp",
        "engine/src/llama_ref_internal.h",
        "scripts/build_backend.sh",
        "tests/test_native_libargus.py",
    ):
        if (repo_root / retired_rel).exists():
            errors.append(f"Retired legacy surface must not exist (L2): {retired_rel}")
    wf_dir = repo_root / ".github" / "workflows"
    if wf_dir.is_dir():
        for wf in sorted(wf_dir.glob("*.yml")):
            if "ggml-cpu-q40-repack-pr33386.patch" in wf.read_text(encoding="utf-8"):
                errors.append(f"Workflow still references removed patch {REMOVED_PR33386_REL}: {wf.name}")
    return errors


def _manifest_includes(lines: list[str], rel_path: str) -> bool:
    included = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        args = parts[1:]
        if cmd == "include":
            if any(_glob_to_regex(pat).match(rel_path) for pat in args):
                included = True
        elif cmd == "recursive-include" and len(args) >= 2:
            prefix = args[0].rstrip("/") + "/"
            if rel_path.startswith(prefix):
                base = rel_path.rsplit("/", 1)[-1]
                if any(_glob_to_regex(pat).match(base) for pat in args[1:]):
                    included = True
        elif cmd == "exclude":
            if any(_glob_to_regex(pat).match(rel_path) for pat in args):
                included = False
        elif cmd == "prune":
            if any(rel_path == d.rstrip("/") or rel_path.startswith(d.rstrip("/") + "/") for d in args):
                included = False
        elif cmd == "global-exclude":
            base = rel_path.rsplit("/", 1)[-1]
            if any(_glob_to_regex(pat).match(base) for pat in args):
                included = False
    return included


def check_manifest(repo_root: Path) -> list[str]:
    errors: list[str] = []
    manifest_path = repo_root / "MANIFEST.in"
    if not manifest_path.is_file():
        return ["Missing MANIFEST.in"]
    lines = manifest_path.read_text(encoding="utf-8").splitlines()

    for rel in REQUIRED_MANIFEST_FILES:
        if not (repo_root / rel).is_file():
            errors.append(f"Required MANIFEST.in target missing on disk: {rel}")
        if not _manifest_includes(lines, rel):
            errors.append(f"MANIFEST.in does not include required provenance file: {rel}")

    for exc in REQUIRED_MANIFEST_EXCLUDES:
        probe = exc if "." in exc.rsplit("/", 1)[-1] else f"{exc.rstrip('/')}/sentinel.cpp"
        if _manifest_includes(lines, probe):
            errors.append(f"MANIFEST.in failed to exclude legacy reference surface: {exc}")
    return errors


def check_security_version_sync(repo_root: Path) -> list[str]:
    errors: list[str] = []
    sec_path = repo_root / "SECURITY.md"
    if not sec_path.is_file():
        return ["Missing SECURITY.md"]
    sec_txt = sec_path.read_text(encoding="utf-8")
    if "targeting `v3.0.0`" in sec_txt or "targeting v3.0.0" in sec_txt:
        errors.append("SECURITY.md still contains stale v3.0.0 supported-version drift")

    py_ver = str(tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"])
    cargo_ver = str(
        tomllib.loads((repo_root / "rust" / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
    )
    if cargo_ver not in sec_txt:
        errors.append(f"SECURITY.md missing current SemVer version {cargo_ver!r}")
    if py_ver not in sec_txt:
        errors.append(f"SECURITY.md missing current Python version {py_ver!r}")

    hdr = repo_root / "include" / "zwaan_engine.h"
    if hdr.is_file():
        m = re.search(r'#define\s+ZWAAN_PRODUCT_VERSION\s+"([^"]+)"', hdr.read_text(encoding="utf-8"))
        if not m or m.group(1) != cargo_ver:
            errors.append(f"include/zwaan_engine.h version mismatch vs Cargo.toml ({cargo_ver!r})")
    cmake = repo_root / "engine" / "CMakeLists.txt"
    if cmake.is_file():
        m = re.search(r'set\(ZWAAN_PRODUCT_VERSION\s+"([^"]+)"\)', cmake.read_text(encoding="utf-8"))
        if not m or m.group(1) != cargo_ver:
            errors.append(f"engine/CMakeLists.txt version mismatch vs Cargo.toml ({cargo_ver!r})")
    return errors


def check_deny_policies(repo_root: Path) -> list[str]:
    errors: list[str] = []
    policies: dict[str, dict[str, Any]] = {}
    for rel in ("deny.toml", "rust/deny.toml"):
        p = repo_root / rel
        if not p.is_file():
            errors.append(f"Missing cargo-deny policy: {rel}")
            continue
        data = tomllib.loads(p.read_text(encoding="utf-8"))
        policies[rel] = data
        if data.get("bans", {}).get("wildcards") != "deny":
            errors.append(f"{rel}: bans.wildcards must be 'deny'")
        if data.get("sources", {}).get("unknown-registry") != "deny":
            errors.append(f"{rel}: sources.unknown-registry must be 'deny'")
        if data.get("sources", {}).get("unknown-git") != "deny":
            errors.append(f"{rel}: sources.unknown-git must be 'deny'")
        if data.get("advisories", {}).get("ignore", None) != []:
            errors.append(f"{rel}: advisories.ignore must stay empty unless maintainer-approved")
        for lic in data.get("licenses", {}).get("allow", []):
            if any(bad in str(lic) for bad in DISALLOWED_LICENSE_MARKERS):
                errors.append(f"{rel}: disallowed copyleft/non-permissive license {lic!r} in allowlist")
    if len(policies) == 2:
        a = set(policies["deny.toml"].get("licenses", {}).get("allow", []))
        b = set(policies["rust/deny.toml"].get("licenses", {}).get("allow", []))
        if a != b:
            errors.append(f"deny.toml and rust/deny.toml license allowlists diverged: {sorted(a ^ b)}")
    return errors


def check_docker_digests(repo_root: Path) -> list[str]:
    errors: list[str] = []
    docker_dir = repo_root / "docker"
    if not docker_dir.is_dir():
        return errors
    for df in sorted(docker_dir.glob("Dockerfile.*")):
        for lineno, line in enumerate(df.read_text(encoding="utf-8").splitlines(), start=1):
            if re.match(r"^\s*FROM\s+", line, re.IGNORECASE):
                if not re.search(r"@sha256:[0-9a-f]{64}\b", line):
                    errors.append(f"{df.relative_to(repo_root)}:{lineno}: unpinned FROM base image: {line.strip()}")
    return errors


def check_secrets_and_telemetry(repo_root: Path, files: list[str]) -> list[str]:
    errors: list[str] = []
    binary_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".pdf", ".ico", ".so", ".dll", ".dylib", ".gguf", ".zst", ".zip"}
    for rel in files:
        p = repo_root / rel
        if not p.is_file() or p.suffix.lower() in binary_suffixes:
            continue
        if rel == "tools/packaging/verify_provenance.py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, rx in SECRET_PATTERNS:
            if rx.search(text):
                errors.append(f"Potential secret ({label}) detected in {rel}")
        if rel.startswith(CODE_DIRS_PREFIXES):
            if TELEMETRY_PATTERN.search(text):
                errors.append(f"Potential telemetry/analytics SDK reference detected in {rel}")
    return errors


def verify_all(repo_root: Path) -> dict[str, Any]:
    files = _list_repo_files(repo_root)
    checks = {
        "reuse_spdx": check_reuse(repo_root, files),
        "notice_and_licenses": check_notice_and_licenses(repo_root),
        "manifest_in": check_manifest(repo_root),
        "security_version_sync": check_security_version_sync(repo_root),
        "deny_policies": check_deny_policies(repo_root),
        "docker_digests": check_docker_digests(repo_root),
        "secrets_and_telemetry": check_secrets_and_telemetry(repo_root, files),
    }
    all_errors = [err for errs in checks.values() for err in errs]
    return {
        "ok": len(all_errors) == 0,
        "files_checked": len(files),
        "checks": {k: {"ok": len(v) == 0, "errors": v} for k, v in checks.items()},
        "error_count": len(all_errors),
    }


def run_self_test(repo_root: Path) -> int:
    live = verify_all(repo_root)
    assert live["ok"], f"Live provenance check failed: {live}"

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "REUSE.toml").write_text(
            'version = 1\n[[annotations]]\npath = "only.txt"\nSPDX-FileCopyrightText = "x"\nSPDX-License-Identifier = "Apache-2.0"\n',
            encoding="utf-8",
        )
        (td / "only.txt").write_text("ok", encoding="utf-8")
        (td / "uncovered.py").write_text("x = 1", encoding="utf-8")
        assert check_reuse(td, ["REUSE.toml", "only.txt", "uncovered.py"]), "Failed to catch uncovered file"

        (td / "SECURITY.md").write_text("active line targeting `v3.0.0`", encoding="utf-8")
        (td / "pyproject.toml").write_text('[project]\nversion = "0.1.0b5"\n', encoding="utf-8")
        (td / "rust").mkdir()
        (td / "rust" / "Cargo.toml").write_text('[workspace.package]\nversion = "0.1.0-beta.5"\n', encoding="utf-8")
        assert check_security_version_sync(td), "Failed to catch v3.0.0 drift"

        (td / "docker").mkdir()
        (td / "docker" / "Dockerfile.cpu").write_text("FROM ubuntu:24.04\n", encoding="utf-8")
        assert check_docker_digests(td), "Failed to catch unpinned Docker FROM"

        (td / "deny.toml").write_text(
            '[advisories]\nignore = []\n[licenses]\nallow = ["GPL-3.0-only"]\n[bans]\nwildcards = "deny"\n[sources]\nunknown-registry = "deny"\nunknown-git = "deny"\n',
            encoding="utf-8",
        )
        (td / "rust" / "deny.toml").write_text((td / "deny.toml").read_text(encoding="utf-8"), encoding="utf-8")
        assert check_deny_policies(td), "Failed to catch GPL license in deny.toml"

        (td / "engine").mkdir()
        (td / "engine" / "bad.py").write_text("import " + "post" + "hog\ntok = '" + "gh" + "p_" + "a" * 36 + "'\n", encoding="utf-8")
        errs = check_secrets_and_telemetry(td, ["engine/bad.py"])
        assert len(errs) == 2, f"Expected secret + telemetry findings, got {errs}"

        (td / "MANIFEST.in").write_text("include LICENSE\n", encoding="utf-8")
        assert check_manifest(td), "Failed to catch incomplete MANIFEST.in"

        bad_patch = td / REMOVED_PR33386_REL
        bad_patch.parent.mkdir(parents=True, exist_ok=True)
        bad_patch.write_text("stale patch\n", encoding="utf-8")
        assert check_notice_and_licenses(td), "Failed to catch resurrected pr33386 patch"

    print(f"PASS: verify_provenance.py self-test (live files_checked={live['files_checked']}, negative_cases=7)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--self-test", action="store_true", help="Run live + negative self-tests")
    args = ap.parse_args(argv)

    repo_root = args.repo_root.resolve()
    if args.self_test:
        return run_self_test(repo_root)

    report = verify_all(repo_root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for name, info in report["checks"].items():
            status = "PASS" if info["ok"] else "FAIL"
            print(f"{status}: {name}")
            for err in info["errors"]:
                print(f"  - {err}")
        print(f"SUMMARY: ok={report['ok']} files_checked={report['files_checked']} errors={report['error_count']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
