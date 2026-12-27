#!/usr/bin/env python3
"""Generate deterministic CycloneDX 1.5 and SPDX 2.3 JSON SBOMs for Zwaan Inference.

Covers:
  - Root package metadata (`pyproject.toml`, `rust/Cargo.toml`)
  - Python runtime dependencies (`dependencies = []`) and optional/dev extras
  - Locked Rust workspace and crates.io packages (`rust/Cargo.lock`)
  - Isolated GGML compute substrate pin (`LLAMA_CPP_REV` from `.github/workflows/ci.yml`)
  - Interim CPU patch provenance (`engine/patches/ggml-cpu-q40-repack-pr33386.patch` SHA-256)
  - Excluded reference/oracle patch metadata (`integrations/llama.cpp/argus.patch` SHA-256)

Stdlib-only; deterministic output when SOURCE_DATE_EPOCH or git HEAD timestamp is fixed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
PR33386_REL = "engine/patches/ggml-cpu-q40-repack-pr33386.patch"
PR33386_UPSTREAM = "https://github.com/ggml-org/llama.cpp/pull/33386"
ARGUS_PATCH_REL = "integrations/llama.cpp/argus.patch"
GGML_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"
DEFAULT_EPOCH_ISO = "1970-01-01T00:00:00Z"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_timestamp(repo_root: Path) -> str:
    raw = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if raw:
        dt = datetime.fromtimestamp(int(raw), tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    res = subprocess.run(
        ["git", "-C", str(repo_root), "log", "-1", "--format=%ct"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip().isdigit():
        dt = datetime.fromtimestamp(int(res.stdout.strip()), tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return DEFAULT_EPOCH_ISO


def parse_llama_cpp_rev(repo_root: Path) -> str:
    ci_path = repo_root / ".github" / "workflows" / "ci.yml"
    text = ci_path.read_text(encoding="utf-8")
    m = re.search(r"LLAMA_CPP_REV:\s*([0-9a-f]{40})", text)
    if not m:
        raise ValueError(f"LLAMA_CPP_REV 40-char SHA not found in {ci_path}")
    return m.group(1)


def collect_inventory(repo_root: Path) -> dict[str, Any]:
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproject["project"]
    cargo_toml = tomllib.loads((repo_root / "rust" / "Cargo.toml").read_text(encoding="utf-8"))
    ws_pkg = cargo_toml["workspace"]["package"]
    cargo_lock = tomllib.loads((repo_root / "rust" / "Cargo.lock").read_text(encoding="utf-8"))

    packages = sorted(
        cargo_lock.get("package", []),
        key=lambda p: (str(p.get("name", "")), str(p.get("version", "")), str(p.get("source", ""))),
    )
    rust_pkgs: list[dict[str, Any]] = []
    for pkg in packages:
        rust_pkgs.append(
            {
                "name": str(pkg["name"]),
                "version": str(pkg["version"]),
                "source": str(pkg.get("source", "")),
                "checksum": str(pkg.get("checksum", "")),
                "workspace_member": "source" not in pkg,
            }
        )

    ggml_rev = parse_llama_cpp_rev(repo_root)
    pr33386_path = repo_root / PR33386_REL
    pr33386_sha = sha256_file(pr33386_path) if pr33386_path.is_file() else ""
    argus_path = repo_root / ARGUS_PATCH_REL
    argus_sha = sha256_file(argus_path) if argus_path.is_file() else ""

    return {
        "name": str(proj["name"]),
        "python_version": str(proj["version"]),
        "semver_version": str(ws_pkg["version"]),
        "license": str(ws_pkg.get("license", proj.get("license", "Apache-2.0"))),
        "repository": str(ws_pkg.get("repository", "")),
        "authors": list(ws_pkg.get("authors", [])),
        "python_runtime_deps": list(proj.get("dependencies", [])),
        "python_optional_deps": {
            str(k): list(v) for k, v in sorted(proj.get("optional-dependencies", {}).items())
        },
        "rust_packages": rust_pkgs,
        "ggml_rev": ggml_rev,
        "pr33386_sha256": pr33386_sha,
        "argus_patch_sha256": argus_sha,
        "timestamp": resolve_timestamp(repo_root),
    }


def _serial_uuid(seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return f"urn:uuid:{digest[0:8]}-{digest[8:12]}-4{digest[13:16]}-a{digest[17:20]}-{digest[20:32]}"


def _spdx_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]", "-", value)


def build_cyclonedx(inv: dict[str, Any]) -> dict[str, Any]:
    components: list[dict[str, Any]] = []
    deps: list[dict[str, Any]] = []
    root_ref = f"pkg:pypi/{inv['name']}@{inv['python_version']}"
    root_depends_on: list[str] = []

    for pkg in inv["rust_packages"]:
        is_ws = pkg["workspace_member"]
        ref = (
            f"pkg:cargo/{pkg['name']}@{pkg['version']}?local=true"
            if is_ws
            else f"pkg:cargo/{pkg['name']}@{pkg['version']}"
        )
        comp: dict[str, Any] = {
            "type": "library",
            "bom-ref": ref,
            "name": pkg["name"],
            "version": pkg["version"],
            "purl": f"pkg:cargo/{pkg['name']}@{pkg['version']}",
            "scope": "required",
            "properties": [
                {"name": "zwaan:ecosystem", "value": "rust"},
                {"name": "zwaan:workspace_member", "value": str(is_ws).lower()},
            ],
        }
        if pkg["checksum"]:
            comp["hashes"] = [{"alg": "SHA-256", "content": pkg["checksum"]}]
        if is_ws:
            comp["licenses"] = [{"license": {"id": inv["license"]}}]
        else:
            comp["properties"].append({"name": "zwaan:source", "value": pkg["source"]})
            comp["properties"].append({"name": "zwaan:license_policy", "value": "deny.toml-allowlist"})
        components.append(comp)
        root_depends_on.append(ref)

    for dep_spec in inv["python_runtime_deps"]:
        ref = f"pkg:pypi/{dep_spec}"
        components.append(
            {
                "type": "library",
                "bom-ref": ref,
                "name": dep_spec,
                "scope": "required",
                "properties": [{"name": "zwaan:ecosystem", "value": "python"}],
            }
        )
        root_depends_on.append(ref)

    for group, specs in inv["python_optional_deps"].items():
        for spec in specs:
            pkg_name = re.split(r"[<>=!; ]", spec, maxsplit=1)[0]
            ref = f"pkg:pypi/{pkg_name}?extra={group}"
            components.append(
                {
                    "type": "library",
                    "bom-ref": ref,
                    "name": pkg_name,
                    "scope": "excluded" if group == "dev" else "optional",
                    "properties": [
                        {"name": "zwaan:ecosystem", "value": "python"},
                        {"name": "zwaan:optional_group", "value": group},
                        {"name": "zwaan:specifier", "value": spec},
                    ],
                }
            )

    ggml_ref = f"pkg:github/ggml-org/llama.cpp@{inv['ggml_rev']}#ggml"
    components.append(
        {
            "type": "library",
            "bom-ref": ggml_ref,
            "name": "ggml-compute-substrate",
            "version": inv["ggml_rev"],
            "purl": f"pkg:github/ggml-org/llama.cpp@{inv['ggml_rev']}",
            "licenses": [{"license": {"id": "MIT"}}],
            "scope": "required",
            "externalReferences": [{"type": "vcs", "url": GGML_REPO_URL}],
            "properties": [
                {"name": "zwaan:ecosystem", "value": "cpp"},
                {"name": "zwaan:isolation", "value": "ggml-only-zero-libllama"},
            ],
        }
    )
    root_depends_on.append(ggml_ref)

    if inv["pr33386_sha256"]:
        patch_ref = f"patch:ggml-cpu-q40-repack-pr33386@{inv['pr33386_sha256'][:16]}"
        components.append(
            {
                "type": "file",
                "bom-ref": patch_ref,
                "name": PR33386_REL,
                "version": inv["pr33386_sha256"][:16],
                "hashes": [{"alg": "SHA-256", "content": inv["pr33386_sha256"]}],
                "licenses": [{"license": {"id": "MIT"}}],
                "scope": "optional",
                "externalReferences": [{"type": "advisories", "url": PR33386_UPSTREAM}],
                "properties": [
                    {"name": "zwaan:ecosystem", "value": "cpp-patch"},
                    {"name": "zwaan:author", "value": "MrDiyaRoy"},
                    {"name": "zwaan:status", "value": "interim-active-cpu-ci-release-only"},
                ],
            }
        )

    if inv["argus_patch_sha256"]:
        components.append(
            {
                "type": "file",
                "bom-ref": f"patch:argus-oracle@{inv['argus_patch_sha256'][:16]}",
                "name": ARGUS_PATCH_REL,
                "version": inv["argus_patch_sha256"][:16],
                "hashes": [{"alg": "SHA-256", "content": inv["argus_patch_sha256"]}],
                "licenses": [{"expression": "Apache-2.0 AND MIT"}],
                "scope": "excluded",
                "properties": [
                    {"name": "zwaan:ecosystem", "value": "cpp-patch"},
                    {"name": "zwaan:status", "value": "reference-oracle-only-not-shipped"},
                ],
            }
        )

    deps.append({"ref": root_ref, "dependsOn": sorted(root_depends_on)})

    rust_digest = hashlib.sha256(
        "\n".join(f"{p['name']}@{p['version']}:{p['checksum']}" for p in inv["rust_packages"]).encode("utf-8")
    ).hexdigest()
    seed = f"cyclonedx|{inv['name']}|{inv['semver_version']}|{inv['ggml_rev']}|{inv['pr33386_sha256']}|{rust_digest}"
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": _serial_uuid(seed),
        "version": 1,
        "metadata": {
            "timestamp": inv["timestamp"],
            "tools": [{"vendor": "Zwaan Labs", "name": "generate_sbom.py", "version": "1.0.0"}],
            "component": {
                "type": "application",
                "bom-ref": root_ref,
                "name": inv["name"],
                "version": inv["semver_version"],
                "purl": root_ref,
                "licenses": [{"license": {"id": inv["license"]}}],
                "supplier": {"name": ", ".join(inv["authors"]) or "Zwaan Inference"},
                "properties": [
                    {"name": "zwaan:python_version", "value": inv["python_version"]},
                    {"name": "zwaan:python_runtime_deps_count", "value": str(len(inv["python_runtime_deps"]))},
                    {"name": "zwaan:ggml_substrate_rev", "value": inv["ggml_rev"]},
                ],
            },
        },
        "components": components,
        "dependencies": deps,
    }


def build_spdx(inv: dict[str, Any]) -> dict[str, Any]:
    root_id = f"SPDXRef-Package-{_spdx_id(inv['name'])}"
    packages: list[dict[str, Any]] = [
        {
            "SPDXID": root_id,
            "name": inv["name"],
            "versionInfo": inv["semver_version"],
            "downloadLocation": inv["repository"] or "NOASSERTION",
            "filesAnalyzed": False,
            "licenseConcluded": inv["license"],
            "licenseDeclared": inv["license"],
            "supplier": f"Person: {inv['authors'][0]}" if inv["authors"] else "NOASSERTION",
            "externalRefs": [
                {
                    "referenceCategory": "PACKAGE-MANAGER",
                    "referenceType": "purl",
                    "referenceLocator": f"pkg:pypi/{inv['name']}@{inv['python_version']}",
                }
            ],
        }
    ]
    relationships: list[dict[str, str]] = [
        {"spdxElementId": "SPDXRef-DOCUMENT", "relationshipType": "DESCRIBES", "relatedSpdxElement": root_id}
    ]

    for idx, pkg in enumerate(inv["rust_packages"]):
        sid = f"SPDXRef-Cargo-{idx}-{_spdx_id(pkg['name'])}-{_spdx_id(pkg['version'])}"
        entry: dict[str, Any] = {
            "SPDXID": sid,
            "name": pkg["name"],
            "versionInfo": pkg["version"],
            "downloadLocation": pkg["source"] if pkg["source"] else "NONE",
            "filesAnalyzed": False,
            "licenseConcluded": inv["license"] if pkg["workspace_member"] else "NOASSERTION",
            "licenseDeclared": inv["license"] if pkg["workspace_member"] else "NOASSERTION",
            "comment": (
                "Zwaan workspace member"
                if pkg["workspace_member"]
                else "crates.io package governed by deny.toml permissive license allowlist"
            ),
            "externalRefs": [
                {
                    "referenceCategory": "PACKAGE-MANAGER",
                    "referenceType": "purl",
                    "referenceLocator": f"pkg:cargo/{pkg['name']}@{pkg['version']}",
                }
            ],
        }
        if pkg["checksum"]:
            entry["checksums"] = [{"algorithm": "SHA256", "checksumValue": pkg["checksum"]}]
        packages.append(entry)
        relationships.append(
            {
                "spdxElementId": root_id,
                "relationshipType": "CONTAINS" if pkg["workspace_member"] else "DEPENDS_ON",
                "relatedSpdxElement": sid,
            }
        )

    ggml_id = "SPDXRef-GGML-Substrate"
    packages.append(
        {
            "SPDXID": ggml_id,
            "name": "ggml-compute-substrate",
            "versionInfo": inv["ggml_rev"],
            "downloadLocation": f"{GGML_REPO_URL}@{inv['ggml_rev']}",
            "filesAnalyzed": False,
            "licenseConcluded": "MIT",
            "licenseDeclared": "MIT",
            "comment": "Isolated ggml/ compute substrate only; zero libllama.",
            "externalRefs": [
                {
                    "referenceCategory": "PACKAGE-MANAGER",
                    "referenceType": "purl",
                    "referenceLocator": f"pkg:github/ggml-org/llama.cpp@{inv['ggml_rev']}",
                }
            ],
        }
    )
    relationships.append(
        {"spdxElementId": root_id, "relationshipType": "DEPENDS_ON", "relatedSpdxElement": ggml_id}
    )

    files: list[dict[str, Any]] = []
    if inv["pr33386_sha256"]:
        fid = "SPDXRef-Patch-PR33386"
        files.append(
            {
                "SPDXID": fid,
                "fileName": PR33386_REL,
                "checksums": [{"algorithm": "SHA256", "checksumValue": inv["pr33386_sha256"]}],
                "licenseConcluded": "MIT",
                "licenseInfoInFiles": ["MIT"],
                "copyrightText": "MrDiyaRoy (ggml-org/llama.cpp PR #33386); local 1579b02 compatibility fixes",
                "comment": "Interim CPU-only patch applied in CPU CI/release workflows and scripts/build_backend.sh.",
            }
        )
        relationships.append(
            {"spdxElementId": ggml_id, "relationshipType": "PATCH_APPLIED", "relatedSpdxElement": fid}
        )

    if inv["argus_patch_sha256"]:
        fid = "SPDXRef-Patch-Argus-Oracle"
        files.append(
            {
                "SPDXID": fid,
                "fileName": ARGUS_PATCH_REL,
                "checksums": [{"algorithm": "SHA256", "checksumValue": inv["argus_patch_sha256"]}],
                "licenseConcluded": "Apache-2.0 AND MIT",
                "licenseInfoInFiles": ["Apache-2.0", "MIT"],
                "copyrightText": "2023-2026 The ggml authors; 2026 Muhammed Emin Çelik",
                "comment": "Temporary reference/oracle patch only; excluded from all shipped distributions.",
            }
        )

    ns_hash = hashlib.sha256(f"{inv['name']}|{inv['semver_version']}|{inv['ggml_rev']}".encode("utf-8")).hexdigest()[:16]
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"{inv['name']}-{inv['semver_version']}",
        "documentNamespace": f"https://github.com/zwaan-labs/zwaan-inference/spdx/{inv['semver_version']}-{ns_hash}",
        "creationInfo": {
            "created": inv["timestamp"],
            "creators": ["Tool: zwaan-generate_sbom.py-1.0.0"],
        },
        "packages": packages,
        "files": files,
        "relationships": relationships,
    }


def _render_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def run_self_test(repo_root: Path) -> int:
    inv1 = collect_inventory(repo_root)
    inv2 = collect_inventory(repo_root)
    cdx1 = _render_json(build_cyclonedx(inv1))
    cdx2 = _render_json(build_cyclonedx(inv2))
    spdx1 = _render_json(build_spdx(inv1))
    spdx2 = _render_json(build_spdx(inv2))
    assert cdx1 == cdx2, "CycloneDX output is non-deterministic"
    assert spdx1 == spdx2, "SPDX output is non-deterministic"

    cdx = json.loads(cdx1)
    spdx = json.loads(spdx1)
    assert cdx["bomFormat"] == "CycloneDX" and cdx["specVersion"] == "1.5"
    assert spdx["spdxVersion"] == "SPDX-2.3" and spdx["dataLicense"] == "CC0-1.0"
    assert inv1["python_runtime_deps"] == [], f"Unexpected Python runtime deps: {inv1['python_runtime_deps']}"
    assert len(inv1["rust_packages"]) >= 140, f"Unexpected Cargo.lock package count: {len(inv1['rust_packages'])}"
    assert inv1["ggml_rev"] == "1579b02545274244eb159d204218d8dfab37baf0"
    assert len(inv1["pr33386_sha256"]) == 64

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        (out_dir / "sbom.cdx.json").write_text(cdx1, encoding="utf-8")
        (out_dir / "sbom.spdx.json").write_text(spdx1, encoding="utf-8")
        assert sha256_file(out_dir / "sbom.cdx.json") == hashlib.sha256(cdx2.encode("utf-8")).hexdigest()
        assert sha256_file(out_dir / "sbom.spdx.json") == hashlib.sha256(spdx2.encode("utf-8")).hexdigest()

    prev_epoch = os.environ.get("SOURCE_DATE_EPOCH")
    try:
        os.environ["SOURCE_DATE_EPOCH"] = "1700000000"
        ep_a1 = collect_inventory(repo_root)
        ep_a2 = collect_inventory(repo_root)
        assert ep_a1["timestamp"] == "2023-11-14T22:13:20Z"
        assert _render_json(build_cyclonedx(ep_a1)) == _render_json(build_cyclonedx(ep_a2))
        assert _render_json(build_spdx(ep_a1)) == _render_json(build_spdx(ep_a2))
        os.environ["SOURCE_DATE_EPOCH"] = "1700000001"
        ep_b = collect_inventory(repo_root)
        assert ep_b["timestamp"] == "2023-11-14T22:13:21Z"
        assert build_cyclonedx(ep_a1)["serialNumber"] == build_cyclonedx(ep_b)["serialNumber"]
    finally:
        if prev_epoch is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = prev_epoch

    print(
        f"PASS: generate_sbom.py self-test "
        f"(rust_pkgs={len(inv1['rust_packages'])}, py_runtime_deps=0, "
        f"ggml_rev={inv1['ggml_rev'][:12]}, pr33386_sha256={inv1['pr33386_sha256'][:12]}, "
        f"cdx_sha256={hashlib.sha256(cdx1.encode('utf-8')).hexdigest()[:12]}, "
        f"spdx_sha256={hashlib.sha256(spdx1.encode('utf-8')).hexdigest()[:12]})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    ap.add_argument("--format", choices=("cyclonedx", "spdx", "both"), default="both")
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory to write sbom.cdx.json / sbom.spdx.json")
    ap.add_argument("--check", action="store_true", help="Verify existing files in --out-dir match freshly generated SBOMs")
    ap.add_argument("--self-test", action="store_true", help="Run determinism and schema assertions")
    args = ap.parse_args(argv)

    repo_root = args.repo_root.resolve()
    if args.self_test:
        return run_self_test(repo_root)

    inv = collect_inventory(repo_root)
    outputs: dict[str, str] = {}
    if args.format in ("cyclonedx", "both"):
        outputs["sbom.cdx.json"] = _render_json(build_cyclonedx(inv))
    if args.format in ("spdx", "both"):
        outputs["sbom.spdx.json"] = _render_json(build_spdx(inv))

    if args.out_dir is None:
        if args.check:
            print("ERROR: --check requires --out-dir", file=sys.stderr)
            return 2
        if len(outputs) == 1:
            sys.stdout.write(next(iter(outputs.values())))
        else:
            sys.stdout.write(_render_json({"cyclonedx": json.loads(outputs["sbom.cdx.json"]), "spdx": json.loads(outputs["sbom.spdx.json"])}))
        return 0

    out_dir = args.out_dir.resolve()
    if args.check:
        mismatches: list[str] = []
        for fname, content in outputs.items():
            target = out_dir / fname
            if not target.is_file() or target.read_text(encoding="utf-8") != content:
                mismatches.append(fname)
        if mismatches:
            print(f"FAIL: SBOM mismatch for {mismatches}", file=sys.stderr)
            return 1
        print(f"PASS: SBOM reproducible match for {sorted(outputs)}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in outputs.items():
        target = out_dir / fname
        target.write_text(content, encoding="utf-8")
        print(f"WROTE {target} (sha256={hashlib.sha256(content.encode('utf-8')).hexdigest()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
