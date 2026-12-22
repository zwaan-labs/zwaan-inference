"""Tests for fail-closed cross-job Rust binary artifact reuse verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "packaging"))
import rust_bin_artifact as rba  # noqa: E402


def _setup(tmp_path: Path):
    bin_dir = tmp_path / "bins"
    bin_dir.mkdir()
    (bin_dir / "zwaan.exe").write_bytes(b"MZ-zwaan-bin")
    (bin_dir / "zwaand.exe").write_bytes(b"MZ-zwaand-bin")
    lock = tmp_path / "Cargo.lock"
    lock.write_text("version = 4\n", encoding="utf-8")
    man_path = tmp_path / "rust-bin-manifest.json"
    return bin_dir, lock, man_path


def _common_kwargs(bin_dir: Path, lock: Path):
    return {
        "bin_dir": bin_dir,
        "target": "x86_64-pc-windows-msvc",
        "rustc_version": "rustc 1.91.0 (abcd 2026-10-01)",
        "msvc_toolset": "14.44.35207",
        "profile": "release",
        "features": "default",
        "cargo_lock_path": lock,
        "abi_version": "1u",
        "git_sha": "a" * 40,
        "run_id": "12345",
        "workflow": "windows-ci",
        "source_ref": "refs/heads/main",
    }


def test_rust_bin_artifact_roundtrip_and_mismatch_rejections(tmp_path: Path):
    bin_dir, lock, man_path = _setup(tmp_path)
    kw = _common_kwargs(bin_dir, lock)
    man = rba.create_manifest(**kw)
    man_path.write_text(json.dumps(man), encoding="utf-8")

    verify_kw = {
        "manifest_path": man_path,
        "bin_dir": bin_dir,
        "expected_target": kw["target"],
        "expected_rustc_version": kw["rustc_version"],
        "expected_msvc_toolset": kw["msvc_toolset"],
        "expected_profile": kw["profile"],
        "expected_features": kw["features"],
        "cargo_lock_path": lock,
        "expected_abi_version": kw["abi_version"],
        "expected_git_sha": kw["git_sha"],
        "expected_run_id": kw["run_id"],
        "expected_workflow": kw["workflow"],
        "expected_source_ref": kw["source_ref"],
    }
    assert rba.verify_manifest(**verify_kw) == []

    # Optional expected_rustc_version=None still passes when manifest records clean rustc_version.
    assert rba.verify_manifest(**{**verify_kw, "expected_rustc_version": None}) == []

    # Each compatibility axis MUST fail closed on mismatch.
    for field, bad_val in (
        ("expected_target", "aarch64-pc-windows-msvc"),
        ("expected_rustc_version", "rustc 1.90.0"),
        ("expected_msvc_toolset", "14.43.00000"),
        ("expected_profile", "debug"),
        ("expected_features", "cuda"),
        ("expected_abi_version", "2u"),
        ("expected_git_sha", "b" * 40),
        ("expected_run_id", "99999"),
        ("expected_workflow", "other-wf"),
        ("expected_source_ref", "refs/heads/feature"),
    ):
        errs = rba.verify_manifest(**{**verify_kw, field: bad_val})
        assert errs, f"Expected failure for {field}={bad_val!r}"

    # Modified Cargo.lock fails closed.
    lock.write_text("version = 4\n# changed\n", encoding="utf-8")
    assert any("cargo_lock_sha256 mismatch" in e for e in rba.verify_manifest(**verify_kw))
    lock.write_text("version = 4\n", encoding="utf-8")

    # Tampered executable fails closed.
    (bin_dir / "zwaan.exe").write_bytes(b"MZ-tampered!")
    assert any("sha256 mismatch for zwaan.exe" in e for e in rba.verify_manifest(**verify_kw))

    # Symlink rejected.
    orig = bin_dir / "zwaan.exe"
    real = tmp_path / "real.exe"
    orig.replace(real)
    orig.symlink_to(real)
    assert any("non-regular binary" in e for e in rba.verify_manifest(**verify_kw))


def test_windows_requires_msvc_toolset(tmp_path: Path):
    bin_dir, lock, _ = _setup(tmp_path)
    kw = _common_kwargs(bin_dir, lock)
    kw["msvc_toolset"] = ""
    with pytest.raises(ValueError, match="msvc_toolset is required"):
        rba.create_manifest(**kw)


def test_read_abi_version_from_repo_header():
    hdr = Path(__file__).resolve().parent.parent / "include" / "zwaan_engine.h"
    assert rba.read_abi_version(hdr) == "1u"
