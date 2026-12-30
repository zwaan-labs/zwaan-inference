"""Packaging and import hygiene invariants for Zwaan Inference (`zwaan`)."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_no_second_copy_at_the_repository_root():
    """Legacy duplicate directories must not return at repo root."""
    for name in ("core", "models"):
        assert not (REPO / name).exists(), (
            f"{name}/ is back at the repository root, where it can diverge from "
            "zwaan and be installed as a top-level package"
        )


def test_only_zwaan_package_is_packaged():
    """Only `zwaan` may be packaged as a Python distribution module."""
    from setuptools import find_packages

    top_level = {
        name.split(".")[0]
        for name in find_packages(where=str(REPO), include=["zwaan*"])
    }
    assert top_level == {"zwaan"}, (
        f"packaging would install {sorted(top_level)}; expected only zwaan"
    )
    all_found = {name.split(".")[0] for name in find_packages(where=str(REPO))}
    assert all_found == {"zwaan"}, (
        f"unexpected stray Python packages found at repo root: {sorted(all_found - {'zwaan'})}"
    )
    assert not (REPO / "argus_cache").exists(), (
        "retired legacy argus_cache/ directory must stay removed (L2)"
    )
    assert not (REPO / "integrations" / "llama.cpp" / "argus.patch").exists(), (
        "retired legacy integrations/llama.cpp/argus.patch must stay removed (L2)"
    )
    assert not (REPO / "engine" / "src" / "llama_ref_exec.cpp").exists(), (
        "retired legacy engine/src/llama_ref_exec.cpp must stay removed (L2)"
    )
    assert not (REPO / "engine" / "src" / "llama_ref_lifecycle.cpp").exists(), (
        "retired legacy engine/src/llama_ref_lifecycle.cpp must stay removed (L2)"
    )
    assert not (REPO / "include" / "argus_engine.h").exists(), (
        "deprecated include/argus_engine.h must stay retired (R5a)"
    )
    assert not (REPO / "engine" / "src" / "argus_abi_compat.cpp").exists(), (
        "deprecated engine/src/argus_abi_compat.cpp must stay retired (R5a)"
    )


def test_python_version_matches_pyproject():
    """Keep Python, Rust, CMake, C product version, and [cuda] extra aligned (ABI v1 stays decoupled)."""
    import zwaan

    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "zwaan-inference"
    assert pyproject["project"]["dependencies"] == []
    py_ver = pyproject["project"]["version"]
    assert zwaan.__version__ == py_ver
    m = re.fullmatch(r"(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?", py_ver)
    assert m, f"Unexpected PEP 440 version: {py_ver!r}"
    base, pre, num = m.groups()
    semver_map = {"a": "alpha", "b": "beta", "rc": "rc"}
    expected_semver = f"{base}-{semver_map[pre]}.{num}" if pre else base

    cuda_extra = pyproject["project"]["optional-dependencies"]["cuda"]
    assert any(
        req.startswith(f"zwaan-inference-cuda=={py_ver}")
        and "sys_platform == 'linux'" in req
        and "platform_machine == 'x86_64'" in req
        for req in cuda_extra
    ), f"cuda extra must pin disjoint zwaan-inference-cuda=={py_ver} on Linux x86_64: {cuda_extra}"

    cargo_toml = tomllib.loads((REPO / "rust" / "Cargo.toml").read_text(encoding="utf-8"))
    assert cargo_toml["workspace"]["package"]["version"] == expected_semver
    header = (REPO / "include" / "zwaan_engine.h").read_text(encoding="utf-8")
    assert f'#define ZWAAN_PRODUCT_VERSION "{expected_semver}"' in header
    assert "#define ZWAAN_ENGINE_ABI_VERSION 1u" in header
    cmake = (REPO / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert f'set(ZWAAN_PRODUCT_VERSION "{expected_semver}")' in cmake
    assert 'set(ZWAAN_ABI_SO_VERSION "1.0.0")' in cmake


def test_pypi_readme_uses_absolute_urls_and_discloses_platform_scope():
    """PyPI description must have zero relative links/images and state platform & license scope clearly."""
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    readme_rel = pyproject["project"]["readme"]
    readme_path = REPO / readme_rel
    assert readme_path.is_file(), f"Missing PyPI readme: {readme_rel}"
    text = readme_path.read_text(encoding="utf-8")

    rel_md = [
        m.group(1)
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)#\s]+)", text)
        if not m.group(1).startswith(("http://", "https://", "mailto:", "#"))
    ]
    rel_img = [
        m.group(1)
        for m in re.finditer(r'<img[^>]+src="([^"]+)"', text)
        if not m.group(1).startswith(("http://", "https://"))
    ]
    assert not rel_md, f"Relative markdown links break on PyPI: {rel_md}"
    assert not rel_img, f"Relative <img> src breaks on PyPI: {rel_img}"
    low = text.lower()
    assert "manylinux_2_28_x86_64" in low and "zwaand" in low
    assert "unsupported" in low and "macos" in low and "windows" in low
    assert "zero" in low and "libllama" in low


def test_scratch_is_excluded_from_test_collection():
    config = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "norecursedirs" in config
    assert "scratch" in config
    assert "experiments" in config


def test_scratch_is_gitignored_and_not_tracked():
    assert not (REPO / "scratch" / "README.md").exists(), "scratch/README.md was retired in Wave 4B"
    gitignore = (REPO / ".gitignore").read_text(encoding="utf-8")
    assert "scratch/" in gitignore
    assert "!scratch/README.md" not in gitignore


def test_package_import_needs_no_torch():
    """`zwaan` is strictly a thin stdlib SDK with zero third-party runtime dependencies."""
    code = "\n".join(
        [
            "import sys",
            "import zwaan",
            "from zwaan import SseEvent, ZwaanClient, ZwaanClientError",
            "banned = {'torch', 'numpy', 'httpx', 'fastapi', 'uvicorn', 'pydantic'}",
            "assert not banned.intersection(sys.modules)",
        ]
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert not (REPO / "argus_cache" / "adapters").exists(), "legacy argus_cache/adapters/ must stay removed"
    assert not (REPO / "argus_cache" / "voc.py").exists(), "legacy argus_cache/voc.py must stay removed"


def test_ci_llama_cpp_rev_synced_across_workflows():
    """Keep LLAMA_CPP_REV pinned identically across all workflows that fetch unmodified GGML/llama.cpp."""
    wf_dir = REPO / ".github" / "workflows"
    revs: dict[str, str] = {}
    for wf_path in sorted(wf_dir.glob("*.yml")):
        m = re.search(r"LLAMA_CPP_REV:\s*([0-9a-f]{40})", wf_path.read_text(encoding="utf-8"))
        if m:
            revs[wf_path.name] = m.group(1)
    assert "ci.yml" in revs, "ci.yml must pin a 40-char LLAMA_CPP_REV"
    assert len(set(revs.values())) == 1, f"LLAMA_CPP_REV drifted across workflows: {revs}"


def test_native_engine_load_model_and_create_context_use_imported_os():
    """Regression test: NativeEngine.load_model() and create_context(n_threads=None) must not hit NameError on `os`."""
    import ctypes
    from types import SimpleNamespace

    from zwaan import PagedKvParams as RootPagedKvParams
    from zwaan.native import NativeEngine, NativeModel, PagedKvParams

    assert RootPagedKvParams is PagedKvParams

    captured = {}

    class _FakeModelParams(ctypes.Structure):
        _fields_ = [("n_gpu_layers", ctypes.c_int32), ("pci_bus_id", ctypes.c_char_p)]

    class _FakeCtxParams(ctypes.Structure):
        _fields_ = [
            ("n_ctx", ctypes.c_uint32),
            ("n_batch", ctypes.c_uint32),
            ("n_ubatch", ctypes.c_uint32),
            ("n_seq_max", ctypes.c_uint32),
            ("n_threads", ctypes.c_int32),
            ("n_threads_batch", ctypes.c_int32),
            ("kv_offload", ctypes.c_bool),
            ("flash_attn", ctypes.c_bool),
            ("kv_type_k", ctypes.c_int32),
            ("kv_type_v", ctypes.c_int32),
        ]

    def _fake_load(_h, path_b, _params_ref, _out_ref):
        captured["path_b"] = path_b
        return 0

    def _fake_ctx(_h, params_ref, _out_ref):
        p = params_ref._obj
        captured["n_threads"] = p.n_threads
        return 0

    eng = object.__new__(NativeEngine)
    eng._handle = ctypes.c_void_p(1)
    eng._lib = SimpleNamespace(
        zwaan_model_default_params=lambda: _FakeModelParams(),
        zwaan_model_load=_fake_load,
        zwaan_context_default_params=lambda: _FakeCtxParams(),
        zwaan_context_create=_fake_ctx,
    )
    eng.devices = lambda: []
    model = eng.load_model("/tmp/fake-model.gguf", n_gpu_layers=0)
    assert captured["path_b"] == b"/tmp/fake-model.gguf"
    assert isinstance(model, NativeModel)
    ctx = model.create_context(n_ctx=128, n_threads=None)
    assert captured["n_threads"] >= 1
    model._handle = ctypes.c_void_p()
    ctx._handle = ctypes.c_void_p()
    eng._handle = ctypes.c_void_p()


def test_release_build_isolates_test_hooks():
    """ZWAAN_ENABLE_TEST_HOOKS must stay OFF by default and absent from release shared libs."""
    import os
    import shutil

    cmake = (REPO / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "ZWAAN_ENABLE_TEST_HOOKS" not in cmake, (
        "engine/CMakeLists.txt must not enable ZWAAN_ENABLE_TEST_HOOKS in release builds"
    )

    for rel in (
        "engine/include_internal/zwaan_recurrent_state.h",
        "engine/src/zwaan_recurrent_checkpoint.cpp",
    ):
        lines = (REPO / rel).read_text(encoding="utf-8").splitlines()
        hits = [i for i, ln in enumerate(lines) if "corrupt_seq_byte_for_test" in ln]
        assert hits, f"Expected corrupt_seq_byte_for_test declaration/definition in {rel}"
        for idx in hits:
            window = "\n".join(lines[max(0, idx - 3) : idx])
            assert "#ifdef ZWAAN_ENABLE_TEST_HOOKS" in window, (
                f"{rel}:{idx + 1} corrupt_seq_byte_for_test must be guarded by #ifdef ZWAAN_ENABLE_TEST_HOOKS"
            )

    lib_dir = os.environ.get("ZWAAN_VERIFY_LIB_DIR")
    if lib_dir:
        nm_bin = shutil.which("nm")
        assert nm_bin, "nm is required when ZWAAN_VERIFY_LIB_DIR is set"
        so_files = sorted(Path(lib_dir).glob("libzwaan_native_*.so"))
        assert so_files, f"No libzwaan_native_*.so found in {lib_dir}"
        pattern = re.compile(r"for_test|corrupt_seq_byte_for_test|ZWAAN_ENABLE_TEST_HOOKS")
        for so in so_files:
            for flag in ("-D", "-C"):
                res = subprocess.run(
                    [nm_bin, flag, "--defined-only", str(so)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                bad = [ln for ln in res.stdout.splitlines() if pattern.search(ln)]
                assert not bad, f"Test hook symbol leaked in {so.name} ({flag}): {bad[:5]}"
