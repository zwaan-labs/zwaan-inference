"""Tests for conservative GPU-impact classifier and Windows ZIP packager (Z4.4)."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "validation"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "packaging"))

import build_windows_zip  # noqa: E402
import classify_gpu_impact  # noqa: E402
import windows_cuda_cache  # noqa: E402


def test_docs_only_does_not_require_gpu_validation() -> None:
    report = classify_gpu_impact.classify_paths(
        ["docs/installation/windows.md", "README.md", "AGENTS.md"]
    )
    assert report["gpu_validation_required"] is False
    assert report["recommended_profile"] == "none"


def test_cuda_and_engine_paths_require_gpu_validation() -> None:
    for path in (
        "engine/cmake/ggml_substrate/CMakeLists.txt",
        "engine/src/zwaan_moe_streamer.cpp",
        "engine/src/zwaan_qwen2_eval.cpp",
        "engine/CMakeLists.txt",
        "include/zwaan_engine.h",
        "zwaan/native.py",
        "tools/packaging/cuda_substrate_cache.py",
    ):
        report = classify_gpu_impact.classify_paths([path])
        assert report["gpu_validation_required"] is True, f"Expected GPU impact for {path}"
        assert report["recommended_profile"] == "full"


def test_unknown_path_fails_closed() -> None:
    report = classify_gpu_impact.classify_paths(["some/new_subsystem/foo.rs"])
    assert report["gpu_validation_required"] is True
    assert report["unknown_files"] == ["some/new_subsystem/foo.rs"]


def test_empty_change_set_fails_closed() -> None:
    report = classify_gpu_impact.classify_paths([])
    assert report["gpu_validation_required"] is True


def test_build_windows_zip_cpu_and_cuda_isolation(tmp_path: Path) -> None:
    rust_bin = tmp_path / "rust"
    eng_lib = tmp_path / "eng"
    ggml_lib = tmp_path / "ggml"
    out = tmp_path / "out"
    for d in (rust_bin, eng_lib, ggml_lib):
        d.mkdir()
    (rust_bin / "zwaan.exe").write_bytes(b"MZ-zwaan")
    (rust_bin / "zwaand.exe").write_bytes(b"MZ-zwaand")
    (eng_lib / "zwaan_native_core.dll").write_bytes(b"MZ-core")
    (eng_lib / "zwaan_native_runtime.dll").write_bytes(b"MZ-rt")
    (eng_lib / "zwaan_native_engine.dll").write_bytes(b"MZ-eng")
    (eng_lib / "zwaan_native_ext.dll").write_bytes(b"MZ-ext")
    (ggml_lib / "ggml-base.dll").write_bytes(b"MZ-base")
    (ggml_lib / "ggml-cpu.dll").write_bytes(b"MZ-cpu")
    (ggml_lib / "ggml-cuda.dll").write_bytes(b"MZ-cuda")

    cpu_zip = build_windows_zip.build_zip(
        repo_root=REPO_ROOT,
        version="0.1.0-beta.2",
        variant="cpu",
        rust_bin_dir=rust_bin,
        engine_lib_dir=eng_lib,
        ggml_lib_dir=ggml_lib,
        out_dir=out,
        git_sha="deadbeef",
    )
    assert cpu_zip.name == "zwaan-inference-0.1.0-beta.2-windows-x86_64-cpu.zip"
    assert (out / f"{cpu_zip.name}.sha256").is_file()
    with zipfile.ZipFile(cpu_zip) as zf:
        names = zf.namelist()
        assert not any("ggml-cuda.dll" in n for n in names)
        assert "zwaan-inference-0.1.0-beta.2-windows-x86_64-cpu/zwaan_native_ext.dll" in names
        for hdr in ("zwaan_encode.h", "zwaan_encdec.h", "zwaan_mm.h", "zwaan_spec.h", "zwaan_diffusion.h"):
            assert f"zwaan-inference-0.1.0-beta.2-windows-x86_64-cpu/include/{hdr}" in names
        assert "zwaan-inference-0.1.0-beta.2-windows-x86_64-cpu/start-zwaan.ps1" in names
        assert "zwaan-inference-0.1.0-beta.2-windows-x86_64-cpu/start-zwaan.cmd" in names
        prov = json.loads(zf.read("zwaan-inference-0.1.0-beta.2-windows-x86_64-cpu/BUILD_PROVENANCE.json"))
        assert prov["variant"] == "cpu"

    cuda_zip = build_windows_zip.build_zip(
        repo_root=REPO_ROOT,
        version="0.1.0-beta.2",
        variant="cuda",
        rust_bin_dir=rust_bin,
        engine_lib_dir=eng_lib,
        ggml_lib_dir=ggml_lib,
        out_dir=out,
        git_sha="deadbeef",
        cuda_toolkit="12.8",
        cuda_archs="75-virtual;80-virtual;86-real;89-real",
    )
    assert cuda_zip.name == "zwaan-inference-0.1.0-beta.2-windows-x86_64-cuda.zip"
    with zipfile.ZipFile(cuda_zip) as zf:
        names = zf.namelist()
        assert any("ggml-cuda.dll" in n for n in names)
        ps1 = zf.read("zwaan-inference-0.1.0-beta.2-windows-x86_64-cuda/start-zwaan.ps1").decode("utf-8")
        cmd = zf.read("zwaan-inference-0.1.0-beta.2-windows-x86_64-cuda/start-zwaan.cmd").decode("utf-8")
        qs = zf.read("zwaan-inference-0.1.0-beta.2-windows-x86_64-cuda/QUICKSTART.txt").decode("utf-8")
        assert "cublas64_12.dll" in ps1
        assert "cublas64_12.dll" in cmd
        assert "Visual C++ Redistributable" in qs
        assert "NOT fully standalone" in qs


def test_build_windows_zip_rejects_forbidden_binaries(tmp_path: Path) -> None:
    rust_bin = tmp_path / "rust"
    eng_lib = tmp_path / "eng"
    ggml_lib = tmp_path / "ggml"
    out = tmp_path / "out"
    for d in (rust_bin, eng_lib, ggml_lib):
        d.mkdir()
    (rust_bin / "zwaan.exe").write_bytes(b"MZ")
    (rust_bin / "zwaand.exe").write_bytes(b"MZ")
    (eng_lib / "zwaan_native_engine.dll").write_bytes(b"MZ")
    (ggml_lib / "ggml-base.dll").write_bytes(b"MZ")
    (ggml_lib / "cudart64_12.dll").write_bytes(b"MZ-forbidden")

    with pytest.raises(ValueError, match="forbidden"):
        build_windows_zip.build_zip(
            repo_root=REPO_ROOT,
            version="0.1.0-beta.2",
            variant="cpu",
            rust_bin_dir=rust_bin,
            engine_lib_dir=eng_lib,
            ggml_lib_dir=ggml_lib,
            out_dir=out,
        )


def test_windows_cuda_cache_roundtrip_and_tamper_rejection(tmp_path: Path) -> None:
    sub_src = tmp_path / "substrate"
    sub_src.mkdir()
    (sub_src / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.18)\n", encoding="utf-8")
    dll = tmp_path / "ggml-cuda.dll"
    dll.write_bytes(b"MZ-cuda-payload")
    man_path = tmp_path / "manifest.json"

    ident = windows_cuda_cache.build_identity(
        upstream_rev="1579b02545274244eb159d204218d8dfab37baf0",
        substrate_src_dir=sub_src,
        msvc_toolset="14.52.37025",
        cuda_toolkit_version="12.8.0",
        cuda_architectures="75-virtual;80-virtual;86-real;89-real",
        cmake_flags=["-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release"],
    )
    key = windows_cuda_cache.compute_cache_key(ident)
    assert key.startswith("ggml-cuda-win-v1-windows-x86_64-")

    man = windows_cuda_cache.create_manifest(identity=ident, dll_path=dll, source_ref="refs/heads/main")
    man_path.write_text(json.dumps(man), encoding="utf-8")
    assert windows_cuda_cache.verify_cached_artifact(identity=ident, dll_path=dll, manifest_path=man_path) == []

    # Different MSVC toolset MUST invalidate cache key
    ident_other = windows_cuda_cache.build_identity(
        upstream_rev="1579b02545274244eb159d204218d8dfab37baf0",
        substrate_src_dir=sub_src,
        msvc_toolset="14.44.35207",
        cuda_toolkit_version="12.8.0",
        cuda_architectures="75-virtual;80-virtual;86-real;89-real",
        cmake_flags=["-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release"],
    )
    assert windows_cuda_cache.verify_cached_artifact(identity=ident_other, dll_path=dll, manifest_path=man_path)

    # Tampered DLL MUST fail closed
    dll.write_bytes(b"MZ-tampered!!")
    errs = windows_cuda_cache.verify_cached_artifact(identity=ident, dll_path=dll, manifest_path=man_path)
    assert any("sha256" in e for e in errs)


def test_classifier_preserves_dot_github_prefix() -> None:
    report = classify_gpu_impact.classify_paths(
        [".github/workflows/windows-ci.yml", ".github/workflows/release-windows.yml", "tools/packaging/windows_cuda_cache.py", "tools/packaging/windows_cuda_build_config.json"]
    )
    assert report["gpu_validation_required"] is True
    assert report["unknown_files"] == []
    assert len(report["impacting_files"]) == 4

    non_gpu = classify_gpu_impact.classify_paths([".github/ISSUE_TEMPLATE/bug.yml", "./docs/installation/windows.md"])
    assert non_gpu["gpu_validation_required"] is False
    assert non_gpu["unknown_files"] == []


def test_python_cuda12_selection_coexistence_and_numeric_sort(tmp_path: Path) -> None:
    import os
    if os.name != "nt":
        pytest.skip("Windows CUDA 12 DLL selection test")
    from zwaan import native as zwaan_native

    root = tmp_path / "CUDA"
    v13 = root / "v13.0" / "bin"
    v13.mkdir(parents=True)
    (v13 / "cublas64_13.dll").write_bytes(b"MZ")
    (v13 / "cudart64_13.dll").write_bytes(b"MZ")

    v12_9_partial = root / "v12.9" / "bin"
    v12_9_partial.mkdir(parents=True)
    (v12_9_partial / "cudart64_12.dll").write_bytes(b"MZ")

    v12_8 = root / "v12.8" / "bin"
    v12_8.mkdir(parents=True)
    for dll in zwaan_native._REQUIRED_CUDA12_DLLS:
        (v12_8 / dll).write_bytes(b"MZ")

    # Even when CUDA_PATH and PATH point to CUDA 13.0, only CUDA 12.8 is returned.
    dirs = zwaan_native._discover_cuda_runtime_dirs(
        cuda_root=root,
        cuda_path_env=str(root / "v13.0"),
        path_env=str(v13),
    )
    assert dirs == [v12_8]

    # Numeric sort: v12.10 must beat v12.8.
    v12_10 = root / "v12.10" / "bin"
    v12_10.mkdir(parents=True)
    for dll in zwaan_native._REQUIRED_CUDA12_DLLS:
        (v12_10 / dll).write_bytes(b"MZ")
    dirs2 = zwaan_native._discover_cuda_runtime_dirs(
        cuda_root=root,
        cuda_path_env=str(root / "v13.0"),
        path_env="",
    )
    assert dirs2[0] == v12_10 and dirs2[1] == v12_8
    assert v13 not in dirs2 and v12_9_partial not in dirs2

    # Unicode path + invalid path handling.
    uni = tmp_path / "Türkçe CUDA Yol" / "v12.8" / "bin"
    uni.mkdir(parents=True)
    for dll in zwaan_native._REQUIRED_CUDA12_DLLS:
        (uni / dll).write_bytes(b"MZ")
    dirs3 = zwaan_native._discover_cuda_runtime_dirs(
        cuda_root=tmp_path / "missing",
        cuda_path_env=str(tmp_path / "Türkçe CUDA Yol" / "v12.8"),
        path_env=str(tmp_path / "invalid"),
    )
    assert dirs3 == [uni]


def test_shared_windows_cuda_build_config_key() -> None:
    cfg_path = REPO_ROOT / "tools" / "packaging" / "windows_cuda_build_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    script_path = REPO_ROOT / cfg["build_script"]
    assert script_path.is_file()
    ident = windows_cuda_cache.build_identity(
        upstream_rev=cfg["upstream_rev"],
        substrate_src_dir=REPO_ROOT / cfg["substrate_src_dir"],
        msvc_toolset="14.44.35207",
        cuda_toolkit_version=cfg["cuda_toolkit_version"],
        cuda_architectures=cfg["cuda_architectures"],
        cmake_flags=cfg["cmake_flags"],
        runtime_linkage=cfg["runtime_linkage"],
        build_script_path=script_path,
    )
    key = windows_cuda_cache.compute_cache_key(ident)
    assert key.startswith("ggml-cuda-win-v1-windows-x86_64-")
    assert ident["build_script_sha256"]
    assert cfg["cuda_toolkit_version"] == "12.8.0"

    # Modifying build_windows_cuda.cmd hash MUST invalidate the cache key.
    ident_changed = windows_cuda_cache.build_identity(
        upstream_rev=cfg["upstream_rev"],
        substrate_src_dir=REPO_ROOT / cfg["substrate_src_dir"],
        msvc_toolset="14.44.35207",
        cuda_toolkit_version=cfg["cuda_toolkit_version"],
        cuda_architectures=cfg["cuda_architectures"],
        cmake_flags=cfg["cmake_flags"],
        runtime_linkage=cfg["runtime_linkage"],
        build_script_sha256="0" * 64,
    )
    assert windows_cuda_cache.compute_cache_key(ident_changed) != key


def test_quickstart_is_ascii_and_cuda_launchers_check_all_three_dlls() -> None:
    qs = build_windows_zip._quick_start_text("0.1.0-beta.2", "cuda")
    qs.encode("ascii")
    ps1 = build_windows_zip._launcher_ps1("cuda")
    cmd = build_windows_zip._launcher_cmd("cuda")
    for dll in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
        assert dll in ps1
        assert dll in cmd


def test_parity_top2_margin_and_logits_comparison() -> None:
    import struct
    sys.path.insert(0, str(REPO_ROOT / "tools" / "validation"))
    import run_native_parity  # noqa: E402

    ref = struct.pack("<4f", 1.0, 19.118595, 19.096155, -2.0)
    cand = struct.pack("<4f", 1.0, 19.104872, 19.161524, -2.0)
    m_ref = run_native_parity.top2_summary(ref)
    assert m_ref["top1_id"] == 1
    assert m_ref["top2_id"] == 2
    assert abs(float(m_ref["margin"]) - 0.02244) < 1e-5

    cmp_res = run_native_parity.compare_logits_bytes(cand, ref)
    assert cmp_res["argmax_match"] is False
    assert abs(float(cmp_res["max_abs_diff"]) - 0.065369) < 1e-5
    assert cmp_res["cand"]["top1_id"] == 2
    assert cmp_res["ref"]["top1_id"] == 1

    same = run_native_parity.compare_logits_bytes(ref, ref)
    assert same["argmax_match"] is True
    assert same["max_abs_diff"] == 0.0


def test_classifier_conservative_rules_mixed_docs_code_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    # Sensitive build, toolchain, FFI, packaging, script, header, and workflow paths must trigger full validation.
    for path in (
        "engine/src/other_helper.cpp",
        "include/other.h",
        "rust/Cargo.toml",
        "rust/Cargo.lock",
        "rust/crates/zwaan-core/build.rs",
        "pyproject.toml",
        "MANIFEST.in",
        "scripts/build_backend.sh",
        ".github/workflows/ci.yml",
        "tools/validation/classify_gpu_impact.py",
    ):
        rep = classify_gpu_impact.classify_paths([path])
        assert rep["gpu_validation_required"] is True, path
        assert rep["docs_only"] is False, path

    # Docs-only allows strictly non-executable docs/templates; executable under docs/ is rejected.
    ok_docs = classify_gpu_impact.classify_paths(
        ["docs/roadmap/plan.md", "docs/measurements/run.jsonl", ".github/ISSUE_TEMPLATE/bug.yml", "README.md"]
    )
    assert ok_docs["gpu_validation_required"] is False
    assert ok_docs["docs_only"] is True

    bad_docs = classify_gpu_impact.classify_paths(["docs/helper_script.py"])
    assert bad_docs["docs_only"] is False

    mixed = classify_gpu_impact.classify_paths(["docs/readme.md", "engine/src/zwaan_arch_desc.cpp"])
    assert mixed["gpu_validation_required"] is True
    assert mixed["docs_only"] is False

    # Test real git rename (code -> docs) and deletion (header deleted) using --no-renames -z.
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *args: subprocess.check_call(["git", "-C", str(repo), *args], stdout=subprocess.DEVNULL)
    git("init", "-q")
    git("config", "user.email", "ci@example.com")
    git("config", "user.name", "CI")
    git("config", "commit.gpgsign", "false")
    (repo / "engine" / "src").mkdir(parents=True)
    (repo / "include").mkdir()
    (repo / "docs").mkdir()
    (repo / "engine" / "src" / "kernel.cpp").write_text("int f() { return 1; }\n", encoding="utf-8")
    (repo / "include" / "api.h").write_text("int f(void);\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    # Rename engine/src/kernel.cpp -> docs/moved.md: old path MUST still be detected.
    git("mv", "engine/src/kernel.cpp", "docs/moved.md")
    git("commit", "-q", "-m", "rename")
    head_rename = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.chdir(repo)
    rep_ren = classify_gpu_impact.classify_paths(classify_gpu_impact._git_changed_files(base_sha, head_rename))
    assert rep_ren["gpu_validation_required"] is True
    assert rep_ren["docs_only"] is False

    # Deletion of include/api.h MUST trigger full validation.
    git("rm", "-q", "include/api.h")
    git("commit", "-q", "-m", "delete")
    head_del = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    rep_del = classify_gpu_impact.classify_paths(classify_gpu_impact._git_changed_files(head_rename, head_del))
    assert rep_del["gpu_validation_required"] is True
    assert rep_del["docs_only"] is False

    # Classifier git error MUST fail closed to gpu_validation_required=true, docs_only=false.
    gh_out = tmp_path / "gh_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    rc = classify_gpu_impact.main(["--base", "deadbeef0000", "--head", "HEAD", "--github-output"])
    assert rc == 0
    out_txt = gh_out.read_text(encoding="utf-8")
    assert "gpu_validation_required=true" in out_txt
    assert "docs_only=false" in out_txt


def test_windows_cuda_cache_provenance_and_exports_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import stat

    def _write_dumpbin_shim(bin_dir: Path, exports: tuple[str, ...]) -> None:
        bin_dir.mkdir()
        lines = [f"  {i}   {i - 1} 0000{i}000 {name}" for i, name in enumerate(exports, start=1)]
        if os.name == "nt":
            shim = bin_dir / "dumpbin.cmd"
            shim.write_text(
                "@echo off\r\n" + "\r\n".join(f"echo {ln}" for ln in lines) + "\r\n",
                encoding="utf-8",
                newline="",
            )
        else:
            shim = bin_dir / "dumpbin"
            shim.write_text("#!/bin/sh\nprintf '" + "\\n".join(lines) + "\\n'\n", encoding="utf-8")
            shim.chmod(shim.stat().st_mode | stat.S_IXUSR)

    sub_src = tmp_path / "substrate"
    sub_src.mkdir()
    (sub_src / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.18)\n", encoding="utf-8")
    dll = tmp_path / "ggml-cuda.dll"
    dll.write_bytes(b"MZ-cuda-payload")
    man_path = tmp_path / "manifest.json"
    ident = windows_cuda_cache.build_identity(
        upstream_rev="1579b02545274244eb159d204218d8dfab37baf0",
        substrate_src_dir=sub_src,
        msvc_toolset="14.44.35207",
        cuda_toolkit_version="12.8.0",
        cuda_architectures="75-virtual;80-virtual;86-real;89-real",
        cmake_flags=["-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release"],
    )

    man = windows_cuda_cache.create_manifest(
        identity=ident,
        dll_path=dll,
        source_ref="refs/heads/main",
        source_sha="a" * 40,
        run_id="1234",
        workflow="windows-ci",
    )
    man_path.write_text(json.dumps(man), encoding="utf-8")

    # Fake dumpbin shim with all required exports.
    ok_bin = tmp_path / "ok_bin"
    _write_dumpbin_shim(
        ok_bin,
        ("ggml_backend_init", "ggml_backend_cuda_init", "ggml_backend_cuda_reg"),
    )
    monkeypatch.setenv("PATH", str(ok_bin))

    assert (
        windows_cuda_cache.verify_cached_artifact(
            identity=ident,
            dll_path=dll,
            manifest_path=man_path,
            require_provenance=True,
            expected_source_ref="refs/heads/main",
            expected_source_sha="a" * 40,
            expected_run_id="1234",
            expected_workflow="windows-ci",
            verify_exports=True,
        )
        == []
    )

    # Missing export rejected.
    bad_bin = tmp_path / "bad_bin"
    _write_dumpbin_shim(bad_bin, ("ggml_backend_init",))
    monkeypatch.setenv("PATH", str(bad_bin))
    errs_exp = windows_cuda_cache.verify_cached_artifact(
        identity=ident, dll_path=dll, manifest_path=man_path, verify_exports=True
    )
    assert any("missing required DLL exports" in e for e in errs_exp)

    # Missing dumpbin binary rejected fail-closed.
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    errs_missing_db = windows_cuda_cache.verify_cached_artifact(
        identity=ident, dll_path=dll, manifest_path=man_path, verify_exports=True
    )
    assert any("dumpbin executable not found" in e for e in errs_missing_db)

    # Mismatched provenance rejected.
    errs_mm = windows_cuda_cache.verify_cached_artifact(
        identity=ident,
        dll_path=dll,
        manifest_path=man_path,
        require_provenance=True,
        expected_source_sha="b" * 40,
    )
    assert any("provenance source_sha mismatch" in e for e in errs_mm)

    # Missing provenance rejected when require_provenance=True.
    man_no_prov = dict(man)
    man_no_prov.pop("provenance", None)
    man_path.write_text(json.dumps(man_no_prov), encoding="utf-8")
    errs_np = windows_cuda_cache.verify_cached_artifact(
        identity=ident, dll_path=dll, manifest_path=man_path, require_provenance=True
    )
    assert any("missing required manifest provenance" in e for e in errs_np)


def test_windows_cuda_cache_and_rust_manifest_canonicalize_lf_crlf(tmp_path: Path) -> None:
    import rust_bin_artifact

    lf_src = tmp_path / "sub_lf"
    crlf_src = tmp_path / "sub_crlf"
    lf_src.mkdir()
    crlf_src.mkdir()
    (lf_src / "CMakeLists.txt").write_bytes(b"cmake_minimum_required(VERSION 3.18)\nset(FOO 1)\n")
    (crlf_src / "CMakeLists.txt").write_bytes(b"cmake_minimum_required(VERSION 3.18)\r\nset(FOO 1)\r\n")
    cmd_lf = tmp_path / "build_lf.cmd"
    cmd_crlf = tmp_path / "build_crlf.cmd"
    cmd_lf.write_bytes(b"@echo off\nexit /b 0\n")
    cmd_crlf.write_bytes(b"@echo off\r\nexit /b 0\r\n")

    id_lf = windows_cuda_cache.build_identity(
        upstream_rev="1579b02545274244eb159d204218d8dfab37baf0",
        substrate_src_dir=lf_src,
        msvc_toolset="14.44.35207",
        cuda_toolkit_version="12.8.0",
        cuda_architectures="75-virtual;80-virtual;86-real;89-real",
        cmake_flags=["-DGGML_CUDA=ON"],
        build_script_path=cmd_lf,
    )
    id_crlf = windows_cuda_cache.build_identity(
        upstream_rev="1579b02545274244eb159d204218d8dfab37baf0",
        substrate_src_dir=crlf_src,
        msvc_toolset="14.44.35207",
        cuda_toolkit_version="12.8.0",
        cuda_architectures="75-virtual;80-virtual;86-real;89-real",
        cmake_flags=["-DGGML_CUDA=ON"],
        build_script_path=cmd_crlf,
    )
    assert id_lf == id_crlf
    assert windows_cuda_cache.compute_cache_key(id_lf) == windows_cuda_cache.compute_cache_key(id_crlf)

    # Content change still invalidates build script hash.
    cmd_crlf.write_bytes(b"@echo off\r\nexit /b 1\r\n")
    id_changed = windows_cuda_cache.build_identity(
        upstream_rev="1579b02545274244eb159d204218d8dfab37baf0",
        substrate_src_dir=crlf_src,
        msvc_toolset="14.44.35207",
        cuda_toolkit_version="12.8.0",
        cuda_architectures="75-virtual;80-virtual;86-real;89-real",
        cmake_flags=["-DGGML_CUDA=ON"],
        build_script_path=cmd_crlf,
    )
    assert windows_cuda_cache.compute_cache_key(id_changed) != windows_cuda_cache.compute_cache_key(id_lf)

    # Windows producer (CRLF Cargo.lock) must verify on Linux consumer (LF Cargo.lock).
    bin_dir = tmp_path / "bins"
    bin_dir.mkdir()
    (bin_dir / "zwaan.exe").write_bytes(b"MZ-cli")
    (bin_dir / "zwaand.exe").write_bytes(b"MZ-daemon")
    lock_crlf = tmp_path / "Cargo.crlf.lock"
    lock_lf = tmp_path / "Cargo.lf.lock"
    lock_crlf.write_bytes(b"version = 4\r\n[[package]]\r\nname = \"zwaan\"\r\n")
    lock_lf.write_bytes(b"version = 4\n[[package]]\nname = \"zwaan\"\n")
    man = rust_bin_artifact.create_manifest(
        bin_dir=bin_dir,
        target="x86_64-pc-windows-msvc",
        rustc_version="rustc 1.100.1",
        msvc_toolset="14.44.35207",
        profile="release",
        features="default",
        cargo_lock_path=lock_crlf,
        abi_version="1u",
        git_sha="a" * 40,
        run_id="42",
        workflow="windows-ci",
        source_ref="refs/heads/main",
    )
    man_path = tmp_path / "rust-bin-manifest.json"
    man_path.write_text(json.dumps(man), encoding="utf-8")
    assert (
        rust_bin_artifact.verify_manifest(
            manifest_path=man_path,
            bin_dir=bin_dir,
            expected_target="x86_64-pc-windows-msvc",
            expected_rustc_version=None,
            expected_msvc_toolset="14.44.35207",
            expected_profile="release",
            expected_features="default",
            cargo_lock_path=lock_lf,
            expected_abi_version="1u",
            expected_git_sha="a" * 40,
            expected_run_id="42",
            expected_workflow="windows-ci",
            expected_source_ref="refs/heads/main",
        )
        == []
    )
    lock_lf.write_bytes(b"version = 4\n[[package]]\nname = \"zwaan-changed\"\n")
    errs = rust_bin_artifact.verify_manifest(
        manifest_path=man_path,
        bin_dir=bin_dir,
        expected_target="x86_64-pc-windows-msvc",
        expected_rustc_version=None,
        expected_msvc_toolset="14.44.35207",
        expected_profile="release",
        expected_features="default",
        cargo_lock_path=lock_lf,
        expected_abi_version="1u",
        expected_git_sha="a" * 40,
        expected_run_id="42",
        expected_workflow="windows-ci",
        expected_source_ref="refs/heads/main",
    )
    assert any("cargo_lock_sha256 mismatch" in e for e in errs)


def test_classifier_matrix_docs_engine_rust_workflow_and_mixed() -> None:
    # Markdown-only files anywhere (including component READMEs) are docs_only=True.
    for path in (
        "README.md",
        "docs/guides/cli-python-http-reference.md",
        "engine/README.md",
        "rust/README.md",
        "zwaan/README.md",
        "org-profile-zwaan-labs/profile/README.md",
    ):
        r = classify_gpu_impact.classify_paths([path])
        assert r["docs_only"] is True, path
        assert r["gpu_validation_required"] is False, path

    # Engine-only, Rust-only, workflow-only, and mixed changes must NOT be docs_only.
    for paths in (
        ["engine/src/zwaan_qwen2_eval.cpp"],
        ["rust/crates/zwaan-engine-core/src/sampling.rs"],
        ["rust/crates/zwaan-core/src/policy/mod.rs"],
        ["zwaan/_native_loader.py"],
        ["zwaan/_native_abi.py"],
        [".github/workflows/ci.yml"],
        ["engine/README.md", "engine/src/zwaan_sampling.cpp"],
        ["docs/guides/a.md", "rust/Cargo.toml"],
    ):
        r = classify_gpu_impact.classify_paths(paths)
        assert r["docs_only"] is False, paths
        assert r["gpu_validation_required"] is True, paths


def test_classifier_event_aware_git_diff_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *args: subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    git("init", "-b", "main")
    git("config", "user.email", "ci@example.invalid")
    git("config", "user.name", "CI Test")

    (repo / "engine").mkdir()
    (repo / "engine" / "README.md").write_text("# Engine\n", encoding="utf-8")
    (repo / "engine" / "foo.cpp").write_text("int x = 1;\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "base")
    c_base = git("rev-parse", "HEAD")

    (repo / "engine" / "README.md").write_text("# Engine updated\n", encoding="utf-8")
    git("add", "engine/README.md")
    git("commit", "-m", "docs only")
    c_docs = git("rev-parse", "HEAD")

    (repo / "engine" / "foo.cpp").write_text("int x = 2;\n", encoding="utf-8")
    git("add", "engine/foo.cpp")
    git("commit", "-m", "code change")
    c_code = git("rev-parse", "HEAD")

    monkeypatch.chdir(repo)

    def run_cli(*argv: str) -> dict[str, object]:
        out_json = tmp_path / "out.json"
        rc = classify_gpu_impact.main([*argv, "--out", str(out_json)])
        assert rc == 0
        return json.loads(out_json.read_text(encoding="utf-8"))

    # PR docs-only (3-dot)
    pr_docs = run_cli("--event", "pull_request", "--ref", "refs/pull/1/merge", "--base", c_base, "--head", c_docs)
    assert pr_docs["docs_only"] is True and pr_docs["gpu_validation_required"] is False

    # PR mixed/code (3-dot)
    pr_code = run_cli("--event", "pull_request", "--ref", "refs/pull/2/merge", "--base", c_base, "--head", c_code)
    assert pr_code["docs_only"] is False and pr_code["gpu_validation_required"] is True

    # main push docs-only (2-dot)
    push_docs = run_cli("--event", "push", "--ref", "refs/heads/main", "--before", c_base, "--after", c_docs)
    assert push_docs["docs_only"] is True and push_docs["gpu_validation_required"] is False

    # main push code (2-dot)
    push_code = run_cli("--event", "push", "--ref", "refs/heads/main", "--before", c_docs, "--after", c_code)
    assert push_code["docs_only"] is False and push_code["gpu_validation_required"] is True

    # Zero before SHA, tag push, workflow_dispatch, and unresolvable SHA MUST fail closed.
    for bad_args in (
        ("--event", "push", "--ref", "refs/heads/main", "--before", "0" * 40, "--after", c_docs),
        ("--event", "push", "--ref", "refs/tags/v0.1.1", "--before", c_base, "--after", c_docs),
        ("--event", "workflow_dispatch", "--ref", "refs/heads/main", "--before", c_base, "--after", c_docs),
        ("--event", "push", "--ref", "refs/heads/main", "--before", "deadbeef" * 5, "--after", c_docs),
        ("--event", "pull_request", "--ref", "refs/pull/3/merge", "--base", "", "--head", c_docs),
    ):
        res = run_cli(*bad_args)
        assert res["docs_only"] is False, bad_args
        assert res["gpu_validation_required"] is True, bad_args
