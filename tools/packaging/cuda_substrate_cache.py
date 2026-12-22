#!/usr/bin/env python3
"""Content-addressed cache identity, manifest, and fail-closed verifier for libggml-cuda.so.

Layer 1 optimization (#48): reuse an unchanged, verified GGML CUDA substrate across Zwaan
releases without changing GPU architectures, ABI compatibility, wheel validation, or
Trusted Publishing security boundaries. Stdlib-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CACHE_SCHEMA = "v1"
ARTIFACT_NAME = "libggml-cuda.so"
SUPPORTED_TARGET_OS = ("linux", "windows", "macos")
FORBIDDEN_NEEDED_SUBSTRS = ("libllama", "libargus", "libgomp")
FORBIDDEN_CPU_BASE_NEEDED_SUBSTRS = ("libllama", "libargus", "libgomp", "cuda", "cublas")
REQUIRED_NEEDED_SONAME = "libggml-base.so.1"
REQUIRED_RUNPATH_TOKENS = ("$ORIGIN", "$ORIGIN/../../zwaan/_lib")
CANONICAL_CPU_BASE_RPATH = "$ORIGIN"
REQUIRED_EXPORTED_SYMBOLS = ("ggml_backend_init", "ggml_backend_cuda_init", "ggml_backend_cuda_reg")
REQUIRED_PROVENANCE_KEYS = ("source_sha", "run_id", "workflow", "event_name")
MAX_FUTURE_SKEW_SECONDS = 300.0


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
    expected_event_name: str | None = None,
    max_provenance_age_days: float | None = None,
) -> list[str]:
    errs: list[str] = []
    source_ref = manifest.get("source_ref")
    if require_provenance or expected_source_ref is not None or "source_ref" in manifest:
        if not _is_clean_str(source_ref):
            errs.append(f"corrupted or missing manifest source_ref: {source_ref!r}")
        elif expected_source_ref is not None and source_ref != expected_source_ref:
            errs.append(f"provenance source_ref mismatch: {source_ref!r} != {expected_source_ref!r}")

    built_at = manifest.get("built_at_utc")
    if require_provenance or max_provenance_age_days is not None or "built_at_utc" in manifest:
        if not _is_clean_str(built_at):
            errs.append(f"corrupted or missing manifest built_at_utc: {built_at!r}")
        else:
            try:
                ts = datetime.fromisoformat(built_at.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    raise ValueError("timestamp must include timezone")
                ts_utc = ts.astimezone(timezone.utc)
                now = datetime.now(timezone.utc)
                age_s = (now - ts_utc).total_seconds()
                if age_s < -MAX_FUTURE_SKEW_SECONDS:
                    errs.append(f"corrupted manifest built_at_utc in future: {built_at!r}")
                elif max_provenance_age_days is not None:
                    if max_provenance_age_days <= 0 or age_s > max_provenance_age_days * 86400.0:
                        errs.append(
                            f"stale manifest provenance: built_at_utc={built_at!r} exceeds {max_provenance_age_days} days"
                        )
            except Exception as exc:
                errs.append(f"corrupted manifest built_at_utc timestamp {built_at!r}: {exc}")

    if "provenance" not in manifest:
        if require_provenance or any(
            v is not None for v in (expected_source_sha, expected_run_id, expected_workflow, expected_event_name)
        ):
            errs.append("missing required manifest provenance metadata")
        return errs

    prov = manifest.get("provenance")
    if not isinstance(prov, dict) or not prov or not all(
        _is_clean_str(k) and _is_clean_str(v) for k, v in prov.items()
    ):
        errs.append("malformed manifest provenance metadata")
        return errs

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
        ("event_name", expected_event_name),
    ):
        if expected is not None and prov.get(field) != expected:
            errs.append(f"provenance {field} mismatch: {prov.get(field)!r} != {expected!r}")
    return errs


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


def hash_directory(root: Path, *, target_os: str | None = "linux") -> str:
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


def strip_and_patch_elf(
    src: Path,
    dst: Path,
    *,
    is_shared: bool,
    enforce_origin: bool,
    rpath: str = CANONICAL_CPU_BASE_RPATH,
    require_tools: bool = False,
) -> None:
    """Single shared ELF strip + RUNPATH normalization step for wheel packaging and cache keys."""
    if src.is_symlink() or not src.is_file():
        raise FileNotFoundError(f"ELF input must be a regular file: {src}")
    shutil.copy2(src, dst)
    os.chmod(dst, 0o755)
    strip_bin = shutil.which("strip")
    if not strip_bin:
        if require_tools:
            raise RuntimeError("missing required executable for canonical ELF normalization: strip")
    else:
        flag = "--strip-unneeded" if is_shared else "--strip-all"
        subprocess.run([strip_bin, flag, str(dst)], check=require_tools)
    if is_shared and enforce_origin:
        patchelf = shutil.which("patchelf")
        if not patchelf:
            if require_tools:
                raise RuntimeError("missing required executable for canonical ELF normalization: patchelf")
        else:
            subprocess.run([patchelf, "--set-rpath", rpath, str(dst)], check=True)


def verify_cpu_base_elf(so_path: Path, *, expected_rpath: str = CANONICAL_CPU_BASE_RPATH) -> list[str]:
    """Validate canonical libggml-base.so.1 SONAME, RPATH/RUNPATH, and forbidden DT_NEEDED."""
    errs: list[str] = []
    dyn = subprocess.check_output(["readelf", "-d", str(so_path)], text=True, env=_c_env())
    m_soname = re.search(r"\(SONAME\)\s+Library soname:\s+\[([^\]]+)\]", dyn)
    soname = m_soname.group(1) if m_soname else None
    if soname != REQUIRED_NEEDED_SONAME:
        errs.append(f"CPU base SONAME mismatch: {soname!r} != {REQUIRED_NEEDED_SONAME!r}")
    needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", dyn)
    for lib in needed:
        low = lib.lower()
        for bad in FORBIDDEN_CPU_BASE_NEEDED_SUBSTRS:
            if bad in low:
                errs.append(f"forbidden CPU base DT_NEEDED {lib!r} (matched {bad!r})")
    runpaths: list[str] = []
    for m in re.finditer(r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s+\[([^\]]+)\]", dyn):
        for entry in m.group(1).split(":"):
            if entry and entry not in runpaths:
                runpaths.append(entry)
    if runpaths != [expected_rpath]:
        errs.append(f"CPU base RUNPATH/RPATH mismatch: {runpaths!r} != [{expected_rpath!r}]")
    return errs


def canonical_cpu_base_sha256(base_so: Path, *, rpath: str = CANONICAL_CPU_BASE_RPATH) -> str:
    """Hash a non-destructive strip+patchelf normalized copy of libggml-base.so.1 (fail-closed).

    CMake emits `libggml-base.so.1` as a SONAME symlink to `libggml-base.so.<ver>`.
    Resolve it to a regular ELF target first (matching build_native_wheel.py), then
    verify SONAME, DT_NEEDED, and RUNPATH/RPATH on the normalized copy.
    """
    try:
        real = base_so.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"libggml-base.so.1 input not found or broken symlink: {base_so}") from exc
    if not real.is_file():
        raise FileNotFoundError(f"libggml-base.so.1 input must resolve to a regular file: {base_so}")
    if not shutil.which("readelf"):
        raise RuntimeError("missing required executable for canonical ELF verification: readelf")
    with tempfile.TemporaryDirectory(prefix="zwaan-cpu-base-fp-") as td:
        norm = Path(td) / REQUIRED_NEEDED_SONAME
        strip_and_patch_elf(
            real,
            norm,
            is_shared=True,
            enforce_origin=True,
            rpath=rpath,
            require_tools=True,
        )
        errs = verify_cpu_base_elf(norm, expected_rpath=rpath)
        if errs:
            raise ValueError("invalid canonical CPU base substrate: " + "; ".join(errs))
        return sha256_file(norm)


def extract_cpu_base_sha256(wheel_path: Path, *, verify_elf: bool = False) -> str:
    """Hash zwaan/_lib/libggml-base.so.1 directly from the built CPU wheel."""
    with zipfile.ZipFile(wheel_path, "r") as zf:
        matches = [n for n in zf.namelist() if n.endswith("zwaan/_lib/libggml-base.so.1")]
        if len(matches) != 1:
            raise ValueError(f"expected exactly 1 libggml-base.so.1 in {wheel_path}, got {matches}")
        with zf.open(matches[0], "r") as f:
            if not verify_elf:
                h = hashlib.sha256()
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
                return h.hexdigest()
            with tempfile.TemporaryDirectory(prefix="zwaan-cpu-whl-fp-") as td:
                so = Path(td) / REQUIRED_NEEDED_SONAME
                with so.open("wb") as out:
                    shutil.copyfileobj(f, out, length=1024 * 1024)
                errs = verify_cpu_base_elf(so, expected_rpath=CANONICAL_CPU_BASE_RPATH)
                if errs:
                    raise ValueError("invalid wheel CPU base substrate: " + "; ".join(errs))
                return sha256_file(so)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def parse_expected_archs(cuda_architectures: str) -> tuple[set[str], set[str]]:
    """Convert CMake CMAKE_CUDA_ARCHITECTURES string into expected ELF (sm_*) and PTX (compute_*) sets."""
    elf: set[str] = set()
    ptx: set[str] = set()
    for raw in cuda_architectures.split(";"):
        tok = raw.strip()
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)(?:-(real|virtual))?", tok)
        if not m:
            raise ValueError(f"unsupported CMAKE_CUDA_ARCHITECTURES entry: {tok!r}")
        arch, kind = m.group(1), m.group(2)
        if kind == "real":
            elf.add(f"sm_{arch}")
        elif kind == "virtual":
            ptx.add(f"sm_{arch}")
        else:
            elf.add(f"sm_{arch}")
            ptx.add(f"sm_{arch}")
    return elf, ptx


def build_identity(
    *,
    upstream_rev: str,
    substrate_src_dir: Path,
    cpu_substrate_sha256: str,
    cuda_architectures: str,
    cmake_flags: list[str],
    container_digest: str,
    nvcc_version: str,
    host_cxx_version: str,
    cuda_rpm_nevras: list[str],
    target_os: str = "linux",
    patch_sha256: str = "",
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", upstream_rev):
        raise ValueError(f"upstream_rev must be a 40-char git SHA, got {upstream_rev!r}")
    if not re.fullmatch(r"[0-9a-f]{64}", cpu_substrate_sha256):
        raise ValueError(f"cpu_substrate_sha256 must be 64-char hex, got {cpu_substrate_sha256!r}")
    if patch_sha256 and not re.fullmatch(r"[0-9a-f]{64}", patch_sha256):
        raise ValueError(f"patch_sha256 must be empty or 64-char hex, got {patch_sha256!r}")
    if "@sha256:" not in container_digest or not re.search(r"@sha256:[0-9a-f]{64}$", container_digest):
        raise ValueError(f"container_digest must be pinned with @sha256:<64-hex>, got {container_digest!r}")
    parse_expected_archs(cuda_architectures)
    if not nvcc_version.strip():
        raise ValueError("nvcc_version must be non-empty")
    if not host_cxx_version.strip():
        raise ValueError("host_cxx_version must be non-empty")
    if not cuda_rpm_nevras:
        raise ValueError("cuda_rpm_nevras must be non-empty")

    ident: dict[str, Any] = {
        "schema": CACHE_SCHEMA,
        "upstream_rev": upstream_rev,
        "substrate_src_sha256": hash_directory(substrate_src_dir, target_os=target_os),
        "cpu_substrate_sha256": cpu_substrate_sha256,
        "cuda_architectures": cuda_architectures.strip(),
        "cmake_flags": sorted(f.strip() for f in cmake_flags if f.strip()),
        "container_digest": container_digest.strip(),
        "toolchain": {
            "nvcc_version": nvcc_version.strip(),
            "host_cxx_version": host_cxx_version.strip(),
            "cuda_rpm_nevras": sorted(r.strip() for r in cuda_rpm_nevras if r.strip()),
        },
    }
    if patch_sha256:
        ident["patch_sha256"] = patch_sha256
    return ident


def compute_cache_key(identity: dict[str, Any]) -> str:
    digest = hashlib.sha256(canonical_json_bytes(identity)).hexdigest()
    return f"ggml-cuda-{CACHE_SCHEMA}-{digest[:32]}"


def _c_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    return env


def inspect_elf(so_path: Path) -> tuple[list[str], list[str], list[str]]:
    """Return (needed, runpath_tokens, exported_symbols) via binutils readelf/nm."""
    dyn = subprocess.check_output(["readelf", "-d", str(so_path)], text=True, env=_c_env())
    needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", dyn)
    runpaths: list[str] = []
    for m in re.finditer(r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s+\[([^\]]+)\]", dyn):
        for entry in m.group(1).split(":"):
            if entry and entry not in runpaths:
                runpaths.append(entry)

    syms_out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True, env=_c_env())
    exported = sorted({parts[2] for line in syms_out.splitlines() if len(parts := line.split()) >= 3})
    return sorted(needed), runpaths, exported


def inspect_cuda_archs(so_path: Path) -> tuple[list[str], list[str]]:
    """Extract embedded ELF (sm_*) and PTX (sm_*.ptx) arch tags via cuobjdump."""
    elf_out = subprocess.check_output(["cuobjdump", "--list-elf", str(so_path)], text=True, env=_c_env())
    ptx_out = subprocess.check_output(["cuobjdump", "--list-ptx", str(so_path)], text=True, env=_c_env())
    elf = sorted(set(re.findall(r"\bsm_\d+[a-z]?\b", elf_out)))
    ptx = sorted(set(re.findall(r"\bsm_\d+[a-z]?\b", ptx_out)))
    return elf, ptx


def verify_elf_contract(needed: list[str], runpaths: list[str], exported: list[str]) -> list[str]:
    errs: list[str] = []
    if REQUIRED_NEEDED_SONAME not in needed:
        errs.append(f"missing NEEDED {REQUIRED_NEEDED_SONAME} (got {needed})")
    for lib in needed:
        low = lib.lower()
        for bad in FORBIDDEN_NEEDED_SUBSTRS:
            if bad in low:
                errs.append(f"forbidden NEEDED dependency {lib!r} (matched {bad!r})")
    for tok in REQUIRED_RUNPATH_TOKENS:
        if tok not in runpaths:
            errs.append(f"missing RUNPATH/RPATH token {tok!r} (got {runpaths})")
    exported_set = set(exported)
    for sym in REQUIRED_EXPORTED_SYMBOLS:
        if sym not in exported_set:
            errs.append(f"missing required exported symbol {sym!r}")
    return errs


def verify_arch_coverage(cuda_architectures: str, arch_elf: list[str], arch_ptx: list[str]) -> list[str]:
    exp_elf, exp_ptx = parse_expected_archs(cuda_architectures)
    errs: list[str] = []
    missing_elf = sorted(exp_elf - set(arch_elf))
    missing_ptx = sorted(exp_ptx - set(arch_ptx))
    if missing_elf:
        errs.append(f"missing embedded SASS/ELF architectures: {missing_elf} (found {arch_elf})")
    if missing_ptx:
        errs.append(f"missing embedded PTX architectures: {missing_ptx} (found {arch_ptx})")
    return errs


def create_manifest(
    *,
    identity: dict[str, Any],
    so_path: Path,
    source_ref: str,
    elf_needed: list[str],
    elf_runpath: list[str],
    exported_symbols: list[str],
    arch_elf: list[str],
    arch_ptx: list[str],
    source_sha: str | None = None,
    run_id: str | None = None,
    workflow: str | None = None,
    event_name: str | None = None,
) -> dict[str, Any]:
    if so_path.is_symlink() or not so_path.is_file():
        raise FileNotFoundError(f"artifact must be a regular file: {so_path}")
    errors = verify_elf_contract(elf_needed, elf_runpath, exported_symbols)
    errors.extend(verify_arch_coverage(identity["cuda_architectures"], arch_elf, arch_ptx))
    if errors:
        raise ValueError("refusing to write manifest for invalid artifact: " + "; ".join(errors))

    manifest: dict[str, Any] = {
        "schema": CACHE_SCHEMA,
        "cache_key": compute_cache_key(identity),
        "identity": identity,
        "artifact_name": ARTIFACT_NAME,
        "artifact_sha256": sha256_file(so_path),
        "artifact_size_bytes": so_path.stat().st_size,
        "cpu_substrate_sha256": identity["cpu_substrate_sha256"],
        "elf_needed": elf_needed,
        "elf_runpath": elf_runpath,
        "exported_symbols": [s for s in REQUIRED_EXPORTED_SYMBOLS if s in set(exported_symbols)],
        "arch_elf": arch_elf,
        "arch_ptx": arch_ptx,
        "source_ref": source_ref,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    provenance = {
        k: v.strip()
        for k, v in (
            ("source_sha", source_sha),
            ("run_id", run_id),
            ("workflow", workflow),
            ("event_name", event_name),
        )
        if v and v.strip()
    }
    if provenance:
        manifest["provenance"] = provenance
    return manifest


def verify_cached_artifact(
    *,
    identity: dict[str, Any],
    so_path: Path,
    manifest_path: Path,
    live_inspect: bool = True,
    require_provenance: bool = False,
    expected_source_ref: str | None = None,
    expected_source_sha: str | None = None,
    expected_run_id: str | None = None,
    expected_workflow: str | None = None,
    expected_event_name: str | None = None,
    max_provenance_age_days: float | None = None,
) -> list[str]:
    errs: list[str] = []
    if so_path.is_symlink():
        return [f"cached artifact must not be a symlink: {so_path}"]
    if not so_path.is_file():
        return [f"missing cached artifact: {so_path}"]
    if manifest_path.is_symlink():
        return [f"cached manifest must not be a symlink: {manifest_path}"]
    if not manifest_path.is_file():
        return [f"missing cached manifest: {manifest_path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"corrupt manifest JSON: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest root must be a JSON object"]

    expected_key = compute_cache_key(identity)
    if manifest.get("schema") != CACHE_SCHEMA:
        errs.append(f"schema mismatch: {manifest.get('schema')!r} != {CACHE_SCHEMA!r}")
    if manifest.get("cache_key") != expected_key:
        errs.append(f"cache_key mismatch: {manifest.get('cache_key')!r} != {expected_key!r}")
    if manifest.get("identity") != identity:
        errs.append("identity mismatch against expected build inputs")
    if manifest.get("cpu_substrate_sha256") != identity["cpu_substrate_sha256"]:
        errs.append("cpu_substrate_sha256 mismatch (incompatible CPU GGML substrate)")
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
            expected_event_name=expected_event_name,
            max_provenance_age_days=max_provenance_age_days,
        )
    )

    actual_size = so_path.stat().st_size
    if actual_size <= 0 or actual_size != manifest.get("artifact_size_bytes"):
        errs.append(f"artifact size mismatch: {actual_size} != {manifest.get('artifact_size_bytes')}")
    actual_sha = sha256_file(so_path)
    if actual_sha != manifest.get("artifact_sha256"):
        errs.append(f"artifact sha256 mismatch: {actual_sha} != {manifest.get('artifact_sha256')}")

    if live_inspect:
        try:
            needed, runpaths, exported = inspect_elf(so_path)
            errs.extend(verify_elf_contract(needed, runpaths, exported))
        except Exception as exc:
            errs.append(f"ELF inspection failed: {exc}")
        try:
            arch_elf, arch_ptx = inspect_cuda_archs(so_path)
            errs.extend(verify_arch_coverage(identity["cuda_architectures"], arch_elf, arch_ptx))
        except Exception as exc:
            errs.append(f"cuobjdump architecture inspection failed: {exc}")
    else:
        errs.extend(
            verify_elf_contract(
                list(manifest.get("elf_needed", [])),
                list(manifest.get("elf_runpath", [])),
                list(manifest.get("exported_symbols", [])),
            )
        )
        errs.extend(
            verify_arch_coverage(
                identity["cuda_architectures"],
                list(manifest.get("arch_elf", [])),
                list(manifest.get("arch_ptx", [])),
            )
        )
    return errs


def run_preflight(
    *,
    required_bins: tuple[str, ...] = (
        "nvcc",
        "g++",
        "cmake",
        "make",
        "readelf",
        "nm",
        "strip",
        "patchelf",
        "cuobjdump",
        "python3",
        "rpm",
        "diff",
    ),
    require_packaging: bool = False,
    packaging_script: Path | None = None,
    smoke_so: Path | None = None,
) -> list[str]:
    """Fail-fast toolchain and manifest/verify smoke check before expensive CUDA compilation."""
    errs: list[str] = []
    versions: dict[str, str] = {}
    for tool in required_bins:
        resolved = shutil.which(tool)
        if not resolved:
            errs.append(f"missing required executable: {tool}")
            continue
        try:
            out = subprocess.check_output(
                [resolved, "--version"],
                text=True,
                stderr=subprocess.STDOUT,
                env=_c_env(),
            )
            first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
            versions[tool] = first
        except Exception as exc:
            errs.append(f"failed to run '{tool} --version': {exc}")

    if require_packaging:
        script = packaging_script or (Path(__file__).resolve().parent / "build_native_wheel.py")
        if not script.is_file():
            errs.append(f"missing packaging script: {script}")
        else:
            try:
                subprocess.check_output(
                    [sys.executable, str(script), "--help"],
                    text=True,
                    stderr=subprocess.STDOUT,
                    env=_c_env(),
                )
            except Exception as exc:
                errs.append(f"packaging script preflight failed ({script}): {exc}")

    if smoke_so is not None:
        if not smoke_so.is_file():
            errs.append(f"smoke artifact not found: {smoke_so}")
        else:
            try:
                inspect_elf(smoke_so)
                inspect_cuda_archs(smoke_so)
            except Exception as exc:
                errs.append(f"live ELF/CUDA smoke inspection failed on {smoke_so}: {exc}")

    # Lightweight manifest/verify roundtrip smoke check (catches serialization/schema regressions pre-build).
    if not errs:
        with tempfile.TemporaryDirectory(prefix="zwaan-cuda-preflight-") as td:
            tmp = Path(td)
            src = tmp / "src"
            src.mkdir()
            (src / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.18)\n", encoding="utf-8")
            dummy_so = tmp / ARTIFACT_NAME
            dummy_so.write_bytes(b"\x7fELFpreflight")
            dummy_man = tmp / "manifest.json"
            ident = build_identity(
                upstream_rev="0" * 40,
                substrate_src_dir=src,
                cpu_substrate_sha256="0" * 64,
                cuda_architectures="75-virtual;80-virtual;86-real;89-real",
                cmake_flags=["-DGGML_CUDA=ON"],
                container_digest="preflight@sha256:" + "0" * 64,
                nvcc_version=versions.get("nvcc", "preflight"),
                host_cxx_version=versions.get("g++", "preflight"),
                cuda_rpm_nevras=["preflight-0-1.x86_64"],
            )
            man = create_manifest(
                identity=ident,
                so_path=dummy_so,
                source_ref="preflight",
                elf_needed=[REQUIRED_NEEDED_SONAME],
                elf_runpath=list(REQUIRED_RUNPATH_TOKENS),
                exported_symbols=list(REQUIRED_EXPORTED_SYMBOLS),
                arch_elf=["sm_86", "sm_89"],
                arch_ptx=["sm_75", "sm_80"],
                source_sha="0" * 40,
                run_id="1",
                workflow="preflight",
                event_name="preflight",
            )
            dummy_man.write_text(json.dumps(man), encoding="utf-8")
            rt_errs = verify_cached_artifact(
                identity=ident,
                so_path=dummy_so,
                manifest_path=dummy_man,
                live_inspect=False,
                require_provenance=True,
                expected_source_ref="preflight",
                expected_source_sha="0" * 40,
                expected_run_id="1",
                expected_workflow="preflight",
                expected_event_name="preflight",
            )
            if rt_errs:
                errs.extend(f"preflight manifest/verify roundtrip failed: {e}" for e in rt_errs)

    if not errs:
        for tool in required_bins:
            print(f"PREFLIGHT_OK {tool}: {versions.get(tool, '')}")
    return errs


def _load_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cpu = sub.add_parser("extract-cpu-hash")
    p_cpu.add_argument("--cpu-wheel", type=Path, required=True)
    p_cpu.add_argument("--verify-elf", action="store_true")

    p_canon = sub.add_parser("canonical-cpu-hash")
    p_canon.add_argument("--base-so", type=Path, required=True)
    p_canon.add_argument("--rpath", default=CANONICAL_CPU_BASE_RPATH)

    p_key = sub.add_parser("key")
    p_key.add_argument("--upstream-rev", required=True)
    p_key.add_argument("--substrate-src-dir", type=Path, required=True)
    p_key.add_argument("--cpu-substrate-sha256", required=True)
    p_key.add_argument("--cuda-architectures", required=True)
    p_key.add_argument("--cmake-flag", action="append", default=[])
    p_key.add_argument("--container-digest", required=True)
    p_key.add_argument("--nvcc-version", required=True)
    p_key.add_argument("--host-cxx-version", required=True)
    p_key.add_argument("--cuda-rpm-file", type=Path, required=True)
    p_key.add_argument("--target-os", choices=SUPPORTED_TARGET_OS, default="linux")
    p_key.add_argument("--patch-sha256", default="")
    p_key.add_argument("--out-identity", type=Path, required=True)

    p_man = sub.add_parser("manifest")
    p_man.add_argument("--identity", type=Path, required=True)
    p_man.add_argument("--so-path", type=Path, required=True)
    p_man.add_argument("--source-ref", required=True)
    p_man.add_argument("--source-sha", default=None)
    p_man.add_argument("--run-id", default=None)
    p_man.add_argument("--workflow", default=None)
    p_man.add_argument("--event-name", default=None)
    p_man.add_argument("--out-manifest", type=Path, required=True)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--identity", type=Path, required=True)
    p_ver.add_argument("--so-path", type=Path, required=True)
    p_ver.add_argument("--manifest", type=Path, required=True)
    p_ver.add_argument("--require-provenance", action="store_true")
    p_ver.add_argument("--expected-source-ref", default=None)
    p_ver.add_argument("--expected-source-sha", default=None)
    p_ver.add_argument("--expected-run-id", default=None)
    p_ver.add_argument("--expected-workflow", default=None)
    p_ver.add_argument("--expected-event-name", default=None)
    p_ver.add_argument("--max-provenance-age-days", type=float, default=None)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--require-packaging", action="store_true")
    p_pre.add_argument("--packaging-script", type=Path, default=None)
    p_pre.add_argument("--smoke-so", type=Path, default=None)
    p_pre.add_argument("--bin", action="append", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "extract-cpu-hash":
        print(extract_cpu_base_sha256(args.cpu_wheel, verify_elf=args.verify_elf))
        return 0

    if args.cmd == "canonical-cpu-hash":
        print(canonical_cpu_base_sha256(args.base_so, rpath=args.rpath))
        return 0

    if args.cmd == "key":
        ident = build_identity(
            upstream_rev=args.upstream_rev,
            substrate_src_dir=args.substrate_src_dir,
            cpu_substrate_sha256=args.cpu_substrate_sha256,
            cuda_architectures=args.cuda_architectures,
            cmake_flags=args.cmake_flag,
            container_digest=args.container_digest,
            nvcc_version=args.nvcc_version,
            host_cxx_version=args.host_cxx_version,
            cuda_rpm_nevras=_load_lines(args.cuda_rpm_file),
            target_os=args.target_os,
            patch_sha256=args.patch_sha256,
        )
        args.out_identity.parent.mkdir(parents=True, exist_ok=True)
        args.out_identity.write_text(json.dumps(ident, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(compute_cache_key(ident))
        return 0

    if args.cmd == "manifest":
        ident = json.loads(args.identity.read_text(encoding="utf-8"))
        needed, runpaths, exported = inspect_elf(args.so_path)
        arch_elf, arch_ptx = inspect_cuda_archs(args.so_path)
        man = create_manifest(
            identity=ident,
            so_path=args.so_path,
            source_ref=args.source_ref,
            elf_needed=needed,
            elf_runpath=runpaths,
            exported_symbols=exported,
            arch_elf=arch_elf,
            arch_ptx=arch_ptx,
            source_sha=args.source_sha,
            run_id=args.run_id,
            workflow=args.workflow,
            event_name=args.event_name,
        )
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE manifest {args.out_manifest} key={man['cache_key']} sha256={man['artifact_sha256']}")
        return 0

    if args.cmd == "verify":
        ident = json.loads(args.identity.read_text(encoding="utf-8"))
        errs = verify_cached_artifact(
            identity=ident,
            so_path=args.so_path,
            manifest_path=args.manifest,
            live_inspect=True,
            require_provenance=args.require_provenance,
            expected_source_ref=args.expected_source_ref,
            expected_source_sha=args.expected_source_sha,
            expected_run_id=args.expected_run_id,
            expected_workflow=args.expected_workflow,
            expected_event_name=args.expected_event_name,
            max_provenance_age_days=args.max_provenance_age_days,
        )
        if errs:
            for e in errs:
                print(f"CACHE_REJECT: {e}", file=sys.stderr)
            return 1
        print(f"CACHE_OK: {compute_cache_key(ident)} ({args.so_path})")
        return 0

    if args.cmd == "preflight":
        kwargs: dict[str, Any] = {
            "require_packaging": args.require_packaging,
            "packaging_script": args.packaging_script,
            "smoke_so": args.smoke_so,
        }
        if args.bin:
            kwargs["required_bins"] = tuple(args.bin)
        errs = run_preflight(**kwargs)
        if errs:
            for e in errs:
                print(f"PREFLIGHT_FAIL: {e}", file=sys.stderr)
            return 1
        print("PREFLIGHT_PASS: toolchain and manifest/verify smoke checks OK")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
