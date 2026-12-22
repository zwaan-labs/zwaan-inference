"""Tests for content-addressed CUDA substrate cache helper (#48 Layer 1)."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "packaging"))
import cuda_substrate_cache as csc  # noqa: E402

REV = "1579b02545274244eb159d204218d8dfab37baf0"
CPU_SHA = hashlib.sha256(b"fake-libggml-base-so-1").hexdigest()
ARCHS = "75-virtual;80-virtual;86-real;89-real"
CONTAINER = "quay.io/pypa/manylinux_2_28_x86_64@sha256:70ef1f19865cfe172f19bc340a8937d119f29a00822803ae3f1880a6e5ae4de7"
CMAKE_FLAGS = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=ON",
    "-DGGML_OPENMP=OFF",
    "-DGGML_BACKEND_DL=ON",
    "-DGGML_CUDA=ON",
    "-DGGML_CUDA_COMPRESSION_MODE=size",
]
RPMS = [
    "cuda-cudart-devel-12-8-12.8.90-1.x86_64",
    "cuda-driver-devel-12-8-12.8.90-1.x86_64",
    "cuda-nvcc-12-8-12.8.93-1.x86_64",
    "cuda-nvml-devel-12-8-12.8.90-1.x86_64",
    "libcublas-devel-12-8-12.8.4.1-1.x86_64",
]
VALID_NEEDED = ["libggml-base.so.1", "libcudart.so.12", "libcublas.so.12", "libcuda.so.1"]
VALID_RUNPATH = ["$ORIGIN", "$ORIGIN/../../zwaan/_lib"]
VALID_SYMS = ["ggml_backend_init", "ggml_backend_cuda_init", "ggml_backend_cuda_reg"]
VALID_ELF = ["sm_86", "sm_89"]
VALID_PTX = ["sm_75", "sm_80"]


def _make_src_dir(tmp_path: Path, text: str = "cmake_minimum_required(VERSION 3.18)\n") -> Path:
    d = tmp_path / "substrate_src"
    d.mkdir(parents=True, exist_ok=True)
    (d / "CMakeLists.txt").write_text(text, encoding="utf-8")
    return d


def _base_identity(tmp_path: Path, **overrides) -> dict:
    src = overrides.pop("substrate_src_dir", _make_src_dir(tmp_path))
    kwargs = {
        "upstream_rev": REV,
        "substrate_src_dir": src,
        "cpu_substrate_sha256": CPU_SHA,
        "cuda_architectures": ARCHS,
        "cmake_flags": list(CMAKE_FLAGS),
        "container_digest": CONTAINER,
        "nvcc_version": "12.8.93",
        "host_cxx_version": "g++ (GCC) 14.2.1",
        "cuda_rpm_nevras": list(RPMS),
    }
    kwargs.update(overrides)
    return csc.build_identity(**kwargs)


def _write_artifact(tmp_path: Path, ident: dict) -> tuple[Path, Path]:
    so = tmp_path / "libggml-cuda.so"
    so.write_bytes(b"\x7fELFfake-cuda-substrate-payload-0123456789")
    man = csc.create_manifest(
        identity=ident,
        so_path=so,
        source_ref="refs/tags/v0.1.0-alpha.5",
        elf_needed=VALID_NEEDED,
        elf_runpath=VALID_RUNPATH,
        exported_symbols=VALID_SYMS,
        arch_elf=VALID_ELF,
        arch_ptx=VALID_PTX,
    )
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return so, man_path


def test_cold_build_and_warm_cache_hit(tmp_path: Path):
    ident = _base_identity(tmp_path)
    so = tmp_path / "libggml-cuda.so"
    man_path = tmp_path / "manifest.json"

    # Cold miss before artifact exists
    miss_errs = csc.verify_cached_artifact(identity=ident, so_path=so, manifest_path=man_path, live_inspect=False)
    assert miss_errs and "missing cached artifact" in miss_errs[0]

    # Cold build produces artifact + manifest -> warm hit passes
    so, man_path = _write_artifact(tmp_path, ident)
    assert csc.verify_cached_artifact(identity=ident, so_path=so, manifest_path=man_path, live_inspect=False) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("upstream_rev", "a" * 40),
        ("cpu_substrate_sha256", "b" * 64),
        ("cuda_architectures", "75-virtual;80-virtual;86-real"),
        ("cmake_flags", [*CMAKE_FLAGS, "-DGGML_CUDA_FA_ALL_QUANTS=ON"]),
        ("container_digest", "quay.io/pypa/manylinux_2_28_x86_64@sha256:" + "c" * 64),
        ("nvcc_version", "12.8.94"),
        ("host_cxx_version", "g++ (GCC) 14.3.0"),
        ("cuda_rpm_nevras", [*RPMS[:-1], "libcublas-devel-12-8-12.8.4.2-1.x86_64"]),
    ],
)
def test_changed_key_invalidates_cache(tmp_path: Path, field: str, value):
    ident_a = _base_identity(tmp_path)
    so, man_path = _write_artifact(tmp_path, ident_a)
    ident_b = _base_identity(tmp_path, **{field: value})

    assert csc.compute_cache_key(ident_a) != csc.compute_cache_key(ident_b)
    errs = csc.verify_cached_artifact(identity=ident_b, so_path=so, manifest_path=man_path, live_inspect=False)
    assert any("cache_key mismatch" in e for e in errs)


def test_substrate_source_hash_change_invalidates_cache(tmp_path: Path):
    src_a = _make_src_dir(tmp_path / "a", "project(a)\n")
    src_b = _make_src_dir(tmp_path / "b", "project(b)\n")
    ident_a = _base_identity(tmp_path, substrate_src_dir=src_a)
    ident_b = _base_identity(tmp_path, substrate_src_dir=src_b)
    assert csc.compute_cache_key(ident_a) != csc.compute_cache_key(ident_b)


def test_corrupted_artifact_and_manifest_rejected(tmp_path: Path):
    ident = _base_identity(tmp_path)
    so, man_path = _write_artifact(tmp_path, ident)

    # Flip 1 byte in artifact
    raw = bytearray(so.read_bytes())
    raw[-1] ^= 0x01
    so.write_bytes(bytes(raw))
    errs = csc.verify_cached_artifact(identity=ident, so_path=so, manifest_path=man_path, live_inspect=False)
    assert any("sha256 mismatch" in e for e in errs)

    # Corrupt manifest JSON
    man_path.write_text("{not-json", encoding="utf-8")
    errs = csc.verify_cached_artifact(identity=ident, so_path=so, manifest_path=man_path, live_inspect=False)
    assert any("corrupt manifest JSON" in e for e in errs)


def test_incompatible_cpu_substrate_elf_symbols_and_archs_rejected(tmp_path: Path):
    ident = _base_identity(tmp_path)
    so = tmp_path / "libggml-cuda.so"
    so.write_bytes(b"\x7fELFfake")

    with pytest.raises(ValueError, match="forbidden NEEDED dependency"):
        csc.create_manifest(
            identity=ident,
            so_path=so,
            source_ref="main",
            elf_needed=[*VALID_NEEDED, "libllama.so.0"],
            elf_runpath=VALID_RUNPATH,
            exported_symbols=VALID_SYMS,
            arch_elf=VALID_ELF,
            arch_ptx=VALID_PTX,
        )
    with pytest.raises(ValueError, match="missing NEEDED libggml-base.so.1"):
        csc.create_manifest(
            identity=ident,
            so_path=so,
            source_ref="main",
            elf_needed=["libcudart.so.12"],
            elf_runpath=VALID_RUNPATH,
            exported_symbols=VALID_SYMS,
            arch_elf=VALID_ELF,
            arch_ptx=VALID_PTX,
        )
    with pytest.raises(ValueError, match="missing required exported symbol"):
        csc.create_manifest(
            identity=ident,
            so_path=so,
            source_ref="main",
            elf_needed=VALID_NEEDED,
            elf_runpath=VALID_RUNPATH,
            exported_symbols=["ggml_backend_cuda_init"],
            arch_elf=VALID_ELF,
            arch_ptx=VALID_PTX,
        )
    with pytest.raises(ValueError, match="missing embedded SASS/ELF architectures"):
        csc.create_manifest(
            identity=ident,
            so_path=so,
            source_ref="main",
            elf_needed=VALID_NEEDED,
            elf_runpath=VALID_RUNPATH,
            exported_symbols=VALID_SYMS,
            arch_elf=["sm_86"],
            arch_ptx=VALID_PTX,
        )
    with pytest.raises(ValueError, match="missing embedded PTX architectures"):
        csc.create_manifest(
            identity=ident,
            so_path=so,
            source_ref="main",
            elf_needed=VALID_NEEDED,
            elf_runpath=VALID_RUNPATH,
            exported_symbols=VALID_SYMS,
            arch_elf=VALID_ELF,
            arch_ptx=["sm_80"],
        )

    # Manifest forged with wrong cpu_substrate_sha256 is rejected
    so, man_path = _write_artifact(tmp_path, ident)
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["cpu_substrate_sha256"] = "d" * 64
    man_path.write_text(json.dumps(man), encoding="utf-8")
    errs = csc.verify_cached_artifact(identity=ident, so_path=so, manifest_path=man_path, live_inspect=False)
    assert any("cpu_substrate_sha256 mismatch" in e for e in errs)


def test_symlinks_rejected_and_provenance_recorded(tmp_path: Path):
    ident = _base_identity(tmp_path)
    so, man_path = _write_artifact(tmp_path, ident)

    so_link = tmp_path / "libggml-cuda-link.so"
    so_link.symlink_to(so)
    errs = csc.verify_cached_artifact(identity=ident, so_path=so_link, manifest_path=man_path, live_inspect=False)
    assert any("must not be a symlink" in e for e in errs)

    man_link = tmp_path / "manifest-link.json"
    man_link.symlink_to(man_path)
    errs = csc.verify_cached_artifact(identity=ident, so_path=so, manifest_path=man_link, live_inspect=False)
    assert any("must not be a symlink" in e for e in errs)

    with pytest.raises(FileNotFoundError, match="regular file"):
        csc.create_manifest(
            identity=ident,
            so_path=so_link,
            source_ref="refs/heads/main",
            elf_needed=VALID_NEEDED,
            elf_runpath=VALID_RUNPATH,
            exported_symbols=VALID_SYMS,
            arch_elf=VALID_ELF,
            arch_ptx=VALID_PTX,
        )

    man = csc.create_manifest(
        identity=ident,
        so_path=so,
        source_ref="refs/heads/main",
        elf_needed=VALID_NEEDED,
        elf_runpath=VALID_RUNPATH,
        exported_symbols=VALID_SYMS,
        arch_elf=VALID_ELF,
        arch_ptx=VALID_PTX,
        source_sha="1" * 40,
        run_id="123456",
        workflow="publish-pypi",
        event_name="release",
    )
    assert man["provenance"] == {
        "source_sha": "1" * 40,
        "run_id": "123456",
        "workflow": "publish-pypi",
        "event_name": "release",
    }


def test_extract_cpu_base_sha256_from_wheel(tmp_path: Path):
    whl = tmp_path / "zwaan_inference-0.1.0a5-py3-none-manylinux_2_28_x86_64.whl"
    payload = b"real-base-bytes"
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr("zwaan/_lib/libggml-base.so.1", payload)
    assert csc.extract_cpu_base_sha256(whl) == hashlib.sha256(payload).hexdigest()


def test_container_digest_must_be_pinned(tmp_path: Path):
    with pytest.raises(ValueError, match="pinned with @sha256"):
        _base_identity(tmp_path, container_digest="quay.io/pypa/manylinux_2_28_x86_64:latest")


def test_preflight_passes_and_catches_missing_executable():
    # Minimal stdlib/host tools that exist in every test environment.
    errs = csc.run_preflight(required_bins=("python3", "diff"), require_packaging=False)
    assert errs == []

    missing_errs = csc.run_preflight(required_bins=("definitely-nonexistent-zwaan-bin",), require_packaging=False)
    assert any("missing required executable" in e for e in missing_errs)


def test_platform_specific_substrate_edits_are_isolated(tmp_path: Path):
    import windows_cuda_cache as wcc

    src = _make_src_dir(tmp_path / "src", "if(APPLE)\n    include(platform/macos.cmake)\nendif()\n")
    (src / "platform").mkdir()
    mac = src / "platform" / "macos.cmake"
    win = src / "platform" / "windows.cmake"
    lin = src / "platform" / "linux.cmake"
    mac.write_text("# macOS v1\n", encoding="utf-8")
    win.write_text("# windows v1\n", encoding="utf-8")
    lin.write_text("# linux v1\n", encoding="utf-8")

    lin_key_1 = csc.compute_cache_key(_base_identity(tmp_path, substrate_src_dir=src, target_os="linux"))
    win_key_1 = wcc.compute_cache_key(
        wcc.build_identity(
            upstream_rev=REV,
            substrate_src_dir=src,
            msvc_toolset="14.44.35207",
            cuda_toolkit_version="12.8.0",
            cuda_architectures=ARCHS,
            cmake_flags=list(CMAKE_FLAGS),
        )
    )

    # Editing macOS-only or Windows-only files MUST NOT invalidate Linux CUDA cache key.
    mac.write_text("# macOS v2 with extra RPATH rules\n", encoding="utf-8")
    win.write_text("# windows v2\n", encoding="utf-8")
    lin_key_2 = csc.compute_cache_key(_base_identity(tmp_path, substrate_src_dir=src, target_os="linux"))
    assert lin_key_1 == lin_key_2
    win_key_2 = wcc.compute_cache_key(
        wcc.build_identity(
            upstream_rev=REV,
            substrate_src_dir=src,
            msvc_toolset="14.44.35207",
            cuda_toolkit_version="12.8.0",
            cuda_architectures=ARCHS,
            cmake_flags=list(CMAKE_FLAGS),
        )
    )
    assert win_key_2 != win_key_1

    # Editing Linux-only file leaves Windows key unchanged while invalidating Linux key.
    lin.write_text("# linux v2\n", encoding="utf-8")
    win_key_3 = wcc.compute_cache_key(
        wcc.build_identity(
            upstream_rev=REV,
            substrate_src_dir=src,
            msvc_toolset="14.44.35207",
            cuda_toolkit_version="12.8.0",
            cuda_architectures=ARCHS,
            cmake_flags=list(CMAKE_FLAGS),
        )
    )
    assert win_key_3 == win_key_2

    # Editing target-OS or shared CMakeLists.txt MUST invalidate Linux CUDA cache key.
    lin_key_3 = csc.compute_cache_key(_base_identity(tmp_path, substrate_src_dir=src, target_os="linux"))
    assert lin_key_3 != lin_key_1
    (src / "CMakeLists.txt").write_text("# shared edit\n", encoding="utf-8")
    lin_key_4 = csc.compute_cache_key(_base_identity(tmp_path, substrate_src_dir=src, target_os="linux"))
    assert lin_key_4 != lin_key_3

    # Unknown file under platform/ stays hashed fail-closed.
    (src / "platform" / "shared.cmake").write_text("# shared\n", encoding="utf-8")
    lin_key_5 = csc.compute_cache_key(_base_identity(tmp_path, substrate_src_dir=src, target_os="linux"))
    assert lin_key_5 != lin_key_4


def test_patch_hash_symlink_and_provenance_fail_closed(tmp_path: Path):
    src = _make_src_dir(tmp_path / "src")
    ident_unpatched = _base_identity(tmp_path, substrate_src_dir=src)
    ident_patched = _base_identity(tmp_path, substrate_src_dir=src, patch_sha256="e" * 64)
    assert csc.compute_cache_key(ident_unpatched) != csc.compute_cache_key(ident_patched)

    # Symlinks inside substrate source tree must fail closed.
    target = tmp_path / "outside.cmake"
    target.write_text("# outside\n", encoding="utf-8")
    (src / "link.cmake").symlink_to(target)
    with pytest.raises(ValueError, match="symlink not allowed"):
        csc.hash_directory(src, target_os="linux")

    # Malformed provenance and missing required provenance must fail closed.
    so, man_path = _write_artifact(tmp_path, ident_unpatched)
    errs_req = csc.verify_cached_artifact(
        identity=ident_unpatched, so_path=so, manifest_path=man_path, live_inspect=False, require_provenance=True
    )
    assert any("missing required manifest provenance" in e for e in errs_req)

    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["provenance"] = {"run_id": ""}
    man_path.write_text(json.dumps(man), encoding="utf-8")
    errs_bad = csc.verify_cached_artifact(
        identity=ident_unpatched, so_path=so, manifest_path=man_path, live_inspect=False
    )
    assert any("malformed manifest provenance" in e for e in errs_bad)


def test_provenance_missing_stale_mismatched_and_corrupted_rejected(tmp_path: Path):
    from datetime import datetime, timedelta, timezone

    ident = _base_identity(tmp_path)
    so = tmp_path / "libggml-cuda.so"
    so.write_bytes(b"\x7fELFfake-cuda-provenance-payload-0123456789")
    man = csc.create_manifest(
        identity=ident,
        so_path=so,
        source_ref="refs/heads/main",
        elf_needed=VALID_NEEDED,
        elf_runpath=VALID_RUNPATH,
        exported_symbols=VALID_SYMS,
        arch_elf=VALID_ELF,
        arch_ptx=VALID_PTX,
        source_sha="a" * 40,
        run_id="42",
        workflow="cuda-substrate-cache",
        event_name="push",
    )
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(man), encoding="utf-8")

    # Happy path with strict exact-match provenance + freshness passes.
    assert (
        csc.verify_cached_artifact(
            identity=ident,
            so_path=so,
            manifest_path=man_path,
            live_inspect=False,
            require_provenance=True,
            expected_source_ref="refs/heads/main",
            expected_source_sha="a" * 40,
            expected_run_id="42",
            expected_workflow="cuda-substrate-cache",
            expected_event_name="push",
            max_provenance_age_days=30,
        )
        == []
    )

    # Missing required provenance subfields rejected.
    partial = dict(man)
    partial["provenance"] = {"source_sha": "a" * 40}
    man_path.write_text(json.dumps(partial), encoding="utf-8")
    errs_missing = csc.verify_cached_artifact(
        identity=ident, so_path=so, manifest_path=man_path, live_inspect=False, require_provenance=True
    )
    assert any("missing required manifest provenance fields" in e for e in errs_missing)

    # Stale built_at_utc rejected when max_provenance_age_days is enforced.
    stale = dict(man)
    stale["built_at_utc"] = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    man_path.write_text(json.dumps(stale), encoding="utf-8")
    errs_stale = csc.verify_cached_artifact(
        identity=ident,
        so_path=so,
        manifest_path=man_path,
        live_inspect=False,
        require_provenance=True,
        max_provenance_age_days=30,
    )
    assert any("stale manifest provenance" in e for e in errs_stale)

    # Mismatched provenance fields rejected.
    man_path.write_text(json.dumps(man), encoding="utf-8")
    errs_mm = csc.verify_cached_artifact(
        identity=ident,
        so_path=so,
        manifest_path=man_path,
        live_inspect=False,
        require_provenance=True,
        expected_source_ref="refs/tags/v0.1.0-beta.4",
        expected_source_sha="b" * 40,
        expected_run_id="99",
        expected_workflow="publish-pypi",
        expected_event_name="release",
    )
    for field in ("source_ref", "source_sha", "run_id", "workflow", "event_name"):
        assert any(f"provenance {field} mismatch" in e for e in errs_mm), errs_mm

    # Corrupted source_sha, run_id, future timestamp, and control chars rejected.
    corrupt = dict(man)
    corrupt["provenance"] = {
        "source_sha": "not-a-sha",
        "run_id": "0",
        "workflow": "cuda\nforged",
        "event_name": "push",
    }
    corrupt["built_at_utc"] = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    man_path.write_text(json.dumps(corrupt), encoding="utf-8")
    errs_cor = csc.verify_cached_artifact(
        identity=ident, so_path=so, manifest_path=man_path, live_inspect=False, require_provenance=True
    )
    assert any("built_at_utc in future" in e for e in errs_cor), errs_cor
    assert any("malformed manifest provenance" in e for e in errs_cor), errs_cor

    corrupt_fields = dict(man)
    corrupt_fields["provenance"] = {
        "source_sha": "xyz",
        "run_id": "0abc",
        "workflow": "cuda-substrate-cache",
        "event_name": "push",
    }
    corrupt_fields["built_at_utc"] = "not-an-iso-timestamp"
    man_path.write_text(json.dumps(corrupt_fields), encoding="utf-8")
    errs_cf = csc.verify_cached_artifact(
        identity=ident, so_path=so, manifest_path=man_path, live_inspect=False, require_provenance=True
    )
    assert any("corrupted manifest provenance source_sha" in e for e in errs_cf), errs_cf
    assert any("corrupted manifest provenance run_id" in e for e in errs_cf), errs_cf
    assert any("corrupted manifest built_at_utc timestamp" in e for e in errs_cf), errs_cf


def _install_fake_elf_tools(
    bin_dir: Path,
    *,
    soname: str = "libggml-base.so.1",
    needed: tuple[str, ...] = ("libc.so.6", "libm.so.6"),
    bad_strip: bool = False,
) -> None:
    """Create deterministic strip/patchelf/readelf shims for cross-OS canonical hash tests."""
    import stat

    bin_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    if bad_strip:
        strip_body = "#!/bin/sh\nexit 2\n"
    else:
        strip_body = (
            "#!/bin/sh\n"
            f'"{py}" -c \'import pathlib,sys; p=pathlib.Path(sys.argv[2]); '
            "b=p.read_bytes(); p.write_bytes(b.replace(b\"DEBUGSYM\", b\"\"))\' \"$@\"\n"
        )
    strip_p = bin_dir / "strip"
    strip_p.write_text(strip_body, encoding="utf-8")
    strip_p.chmod(strip_p.stat().st_mode | stat.S_IXUSR)

    patchelf_p = bin_dir / "patchelf"
    patchelf_p.write_text(
        "#!/bin/sh\n"
        f'"{py}" -c \'import pathlib,re,sys; rp=sys.argv[2]; p=pathlib.Path(sys.argv[3]); '
        "b=p.read_bytes(); p.write_bytes(re.sub(rb\"RPATH=[^;]*;\", b\"RPATH=\"+rp.encode()+b\";\", b))\' \"$@\"\n",
        encoding="utf-8",
    )
    patchelf_p.chmod(patchelf_p.stat().st_mode | stat.S_IXUSR)

    needed_lines = "".join(f" 0x1 (NEEDED) Shared library: [{n}]\\n" for n in needed)
    readelf_p = bin_dir / "readelf"
    readelf_p.write_text(
        "#!/bin/sh\n"
        f'"{py}" -c \''
        "import pathlib,re,sys; b=pathlib.Path(sys.argv[2]).read_bytes(); "
        "m=re.search(rb\"RPATH=([^;]*);\", b); rp=m.group(1).decode() if m else \"\"; "
        f"print(\" 0x1 (SONAME) Library soname: [{soname}]\\n{needed_lines} 0x1 (RUNPATH) Library runpath: [\"+rp+\"]\")"
        "' \"$@\"\n",
        encoding="utf-8",
    )
    readelf_p.chmod(readelf_p.stat().st_mode | stat.S_IXUSR)


def test_canonical_cpu_hash_matches_wheel_producer_and_consumer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import build_native_wheel as bnw

    fake_bin = tmp_path / "fake_bin"
    _install_fake_elf_tools(fake_bin)
    monkeypatch.setenv("PATH", str(fake_bin))

    raw_so = tmp_path / "raw_libggml-base.so.1"
    raw_so.write_bytes(b"\x7fELFDEBUGSYM;RPATH=/tmp/ggml-build/bin;PAYLOAD")
    raw_sha = csc.sha256_file(raw_so)

    prod_sha = csc.canonical_cpu_base_sha256(raw_so)
    assert prod_sha != raw_sha, "canonical hash must reflect strip+patchelf normalization"
    assert csc.sha256_file(raw_so) == raw_sha, "canonical_cpu_base_sha256 must not mutate input"

    staged = tmp_path / "staged_libggml-base.so.1"
    bnw._strip_and_patch_elf(raw_so, staged, is_shared=True, enforce_origin=True, rpath="$ORIGIN")
    whl = tmp_path / "zwaan_inference-0.1.0b4-py3-none-manylinux_2_28_x86_64.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        zf.write(staged, "zwaan/_lib/libggml-base.so.1")

    cons_sha = csc.extract_cpu_base_sha256(whl, verify_elf=True)
    assert prod_sha == cons_sha

    k_prod = csc.compute_cache_key(_base_identity(tmp_path, cpu_substrate_sha256=prod_sha))
    k_cons = csc.compute_cache_key(_base_identity(tmp_path, cpu_substrate_sha256=cons_sha))
    k_raw = csc.compute_cache_key(_base_identity(tmp_path, cpu_substrate_sha256=raw_sha))
    assert k_prod == k_cons
    assert k_prod != k_raw


def test_canonical_cpu_hash_fails_closed_on_missing_tools_symlink_or_bad_elf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw_so = tmp_path / "libggml-base.so.0.9.5"
    raw_so.write_bytes(b"\x7fELFDEBUGSYM;RPATH=/build;PAYLOAD")

    # CMake emits libggml-base.so.1 as a SONAME symlink; canonical hashing must resolve it,
    # while low-level strip_and_patch_elf still rejects symlinks directly.
    soname_link = tmp_path / "libggml-base.so.1"
    soname_link.symlink_to(raw_so.name)
    with pytest.raises(FileNotFoundError, match="regular file"):
        csc.strip_and_patch_elf(soname_link, tmp_path / "dst.so", is_shared=True, enforce_origin=True)

    dangling = tmp_path / "dangling.so"
    dangling.symlink_to(tmp_path / "does-not-exist.so")
    with pytest.raises(FileNotFoundError, match="broken symlink"):
        csc.canonical_cpu_base_sha256(dangling)

    dir_link = tmp_path / "dir_link.so"
    dir_link.symlink_to(tmp_path)
    with pytest.raises(FileNotFoundError, match="regular file"):
        csc.canonical_cpu_base_sha256(dir_link)

    ok_symlink_bin = tmp_path / "ok_symlink_bin"
    _install_fake_elf_tools(ok_symlink_bin)
    monkeypatch.setenv("PATH", str(ok_symlink_bin))
    assert csc.canonical_cpu_base_sha256(soname_link) == csc.canonical_cpu_base_sha256(raw_so)

    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))
    with pytest.raises(RuntimeError, match="missing required executable"):
        csc.canonical_cpu_base_sha256(raw_so)

    bad_strip_bin = tmp_path / "bad_strip_bin"
    _install_fake_elf_tools(bad_strip_bin, bad_strip=True)
    monkeypatch.setenv("PATH", str(bad_strip_bin))
    with pytest.raises(Exception):
        csc.canonical_cpu_base_sha256(raw_so)

    for idx, (kw, msg) in enumerate(
        (
            ({"needed": ("libllama.so.0",)}, "forbidden CPU base DT_NEEDED"),
            ({"needed": ("libgomp.so.1",)}, "forbidden CPU base DT_NEEDED"),
            ({"needed": ("libcudart.so.12",)}, "forbidden CPU base DT_NEEDED"),
            ({"soname": "libwrong.so.1"}, "CPU base SONAME mismatch"),
        )
    ):
        bad_bin = tmp_path / f"bad_elf_{idx}"
        _install_fake_elf_tools(bad_bin, **kw)
        monkeypatch.setenv("PATH", str(bad_bin))
        with pytest.raises(ValueError, match=msg):
            csc.canonical_cpu_base_sha256(raw_so)

    ok_bin = tmp_path / "ok_bin"
    _install_fake_elf_tools(ok_bin)
    monkeypatch.setenv("PATH", str(ok_bin))
    bad_whl = tmp_path / "bad.whl"
    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr("zwaan/_lib/libggml-base.so.1", b"\x7fELF;RPATH=/tmp/dirty;")
    with pytest.raises(ValueError, match="CPU base RUNPATH/RPATH mismatch"):
        csc.extract_cpu_base_sha256(bad_whl, verify_elf=True)


def test_hash_directory_canonicalizes_line_endings_and_preserves_binary(tmp_path: Path):
    lf_dir = tmp_path / "lf"
    crlf_dir = tmp_path / "crlf"
    cr_dir = tmp_path / "cr"
    for d in (lf_dir, crlf_dir, cr_dir):
        d.mkdir()
    (lf_dir / "CMakeLists.txt").write_bytes(b"cmake_minimum_required(VERSION 3.18)\nproject(x)\n")
    (crlf_dir / "CMakeLists.txt").write_bytes(b"cmake_minimum_required(VERSION 3.18)\r\nproject(x)\r\n")
    (cr_dir / "CMakeLists.txt").write_bytes(b"cmake_minimum_required(VERSION 3.18)\rproject(x)\r")

    h_lf = csc.hash_directory(lf_dir, target_os="linux")
    assert h_lf == csc.hash_directory(crlf_dir, target_os="linux")
    assert h_lf == csc.hash_directory(cr_dir, target_os="linux")

    (crlf_dir / "CMakeLists.txt").write_bytes(b"cmake_minimum_required(VERSION 3.20)\r\nproject(x)\r\n")
    assert csc.hash_directory(crlf_dir, target_os="linux") != h_lf

    bin_lf = tmp_path / "bin_lf.dat"
    bin_crlf = tmp_path / "bin_crlf.dat"
    bin_lf.write_bytes(b"\x00header\nbody")
    bin_crlf.write_bytes(b"\x00header\r\nbody")
    assert csc.sha256_canonical_text_file(bin_lf) != csc.sha256_canonical_text_file(bin_crlf)
