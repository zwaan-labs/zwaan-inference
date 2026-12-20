"""Tests for verified Colab GGML/CUDA substrate reuse (#48 reuse, zero duplicate cache code)."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS / "packaging"))
sys.path.insert(0, str(TOOLS / "validation"))

import colab_substrate as cs  # noqa: E402
import cuda_substrate_cache as csc  # noqa: E402

REV = "1579b02545274244eb159d204218d8dfab37baf0"
CPU_SHA = hashlib.sha256(b"libggml-base-so-1-test").hexdigest()
ARCHS = "75-virtual;80-virtual;86-real;89-real"
CONTAINER = "quay.io/pypa/manylinux_2_28_x86_64@sha256:" + "1" * 64


def _make_ident(tmp_path: Path, **overrides) -> dict:
    src = tmp_path / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.18)\n", encoding="utf-8")
    kw = {
        "upstream_rev": REV,
        "substrate_src_dir": src,
        "cpu_substrate_sha256": CPU_SHA,
        "cuda_architectures": ARCHS,
        "cmake_flags": ["-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release"],
        "container_digest": CONTAINER,
        "nvcc_version": "12.8.93",
        "host_cxx_version": "g++ 14.2.1",
        "cuda_rpm_nevras": ["cuda-runtime-12.8"],
    }
    kw.update(overrides)
    return csc.build_identity(**kw)


def _write_manifest(ident: dict, so_path: Path, man_path: Path) -> None:
    man = csc.create_manifest(
        identity=ident,
        so_path=so_path,
        source_ref="v0.1.0-alpha.5",
        elf_needed=[csc.REQUIRED_NEEDED_SONAME],
        elf_runpath=list(csc.REQUIRED_RUNPATH_TOKENS),
        exported_symbols=list(csc.REQUIRED_EXPORTED_SYMBOLS),
        arch_elf=["sm_86", "sm_89"],
        arch_ptx=["sm_75", "sm_80"],
    )
    man_path.write_text(json.dumps(man), encoding="utf-8")


def _make_cuda_wheel(path: Path, payload: bytes = b"\x7fELFgood-cuda-substrate") -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("zwaan_cuda/_lib/libggml-cuda.so", payload)
        zf.writestr("zwaan/_lib/libzwaan_native_engine.so", b"OLD_RELEASE_ENGINE_MUST_NOT_EXTRACT")
        zf.writestr("zwaan/_lib/libzwaan_native_runtime.so", b"OLD_RELEASE_RUNTIME_MUST_NOT_EXTRACT")
    return path


def test_tier1_release_wheel_substrate_only_hit(tmp_path: Path):
    ident = _make_ident(tmp_path)
    whl = _make_cuda_wheel(tmp_path / "zwaan_inference_cuda-0.1.0a5.whl")
    stage_so = tmp_path / "libggml-cuda.so"
    stage_so.write_bytes(b"\x7fELFgood-cuda-substrate")
    rel_man = tmp_path / "release_manifest.json"
    _write_manifest(ident, stage_so, rel_man)

    dest = tmp_path / "out"
    so, tel = cs.resolve_substrate(
        identity=ident,
        dest_dir=dest,
        release_cuda_wheel=whl,
        release_manifest_path=rel_man,
        live_inspect=False,
    )
    assert so.is_file()
    assert tel.source == "release_wheel"
    assert tel.cache_hit is True
    assert tel.cache_key == csc.compute_cache_key(ident)
    # Released engine binaries must NEVER be extracted into validation output.
    assert not list(dest.rglob("libzwaan_*"))


def test_tier2_persistent_cache_hit_and_tamper_fallback_to_compile(tmp_path: Path):
    ident = _make_ident(tmp_path)
    cache = tmp_path / "persist_cache"
    key = csc.compute_cache_key(ident)
    entry = cache / key
    entry.mkdir(parents=True)
    cached_so = entry / csc.ARTIFACT_NAME
    cached_so.write_bytes(b"\x7fELFcached-ok")
    _write_manifest(ident, cached_so, entry / "manifest.json")

    compiled = []

    def fake_compile(dest_dir: Path) -> Path:
        compiled.append(dest_dir)
        p = dest_dir / "compiled.so"
        p.write_bytes(b"\x7fELFrebuilt")
        return p

    # Valid cache hit: never compiles
    _, tel_hit = cs.resolve_substrate(
        identity=ident,
        dest_dir=tmp_path / "run_hit",
        persistent_cache_dir=cache,
        compile_fn=fake_compile,
        live_inspect=False,
    )
    assert tel_hit.source == "persistent_cache"
    assert tel_hit.cache_hit is True
    assert compiled == []

    # Flip 1 byte in cached artifact -> fails closed & falls back to source_build
    raw = bytearray(cached_so.read_bytes())
    raw[-1] ^= 0xFF
    cached_so.write_bytes(bytes(raw))
    _, tel_miss = cs.resolve_substrate(
        identity=ident,
        dest_dir=tmp_path / "run_miss",
        persistent_cache_dir=cache,
        compile_fn=fake_compile,
        live_inspect=False,
    )
    assert tel_miss.source == "source_build"
    assert tel_miss.cache_hit is False
    assert len(compiled) == 1
    assert any("sha256 mismatch" in r for r in tel_miss.fallback_reasons)


def test_incompatible_gpu_arch_fails_smoke_before_compile(tmp_path: Path):
    assert cs.verify_gpu_arch_compat("7.5", "75-virtual;86-real") == []
    assert cs.verify_gpu_arch_compat("8.6", "75-virtual") == []  # PTX forward-compat
    errs = cs.verify_gpu_arch_compat("7.0", "75-virtual;86-real")
    assert errs and "sm_70" in errs[0]

    ident = _make_ident(tmp_path, cuda_architectures="86-real")
    called = False

    def should_not_run(_d: Path) -> Path:
        nonlocal called
        called = True
        return _d / "x.so"

    with pytest.raises(RuntimeError, match="pre-compile compatibility smoke failed"):
        cs.resolve_substrate(
            identity=ident,
            dest_dir=tmp_path / "out",
            compile_fn=should_not_run,
            live_inspect=False,
            runtime_compute_cap="7.5",
        )
    assert not called


def test_parse_compute_units_and_auto_stop_helper():
    assert cs.parse_compute_units("Current balance: 3825.30 compute units\nUsage rate: 0.00/hr\n") == 3825.30
    assert cs.parse_compute_units("no balance") is None

    calls = []

    def fake_invoke(timeout, *args):
        calls.append(args)
        if args[0] == "sessions":
            return "[colab] No active sessions found on server.\n"
        return "stopped"

    assert cs.stop_and_verify_session("z41b-t4", fake_invoke) is True
    assert calls[0] == ("stop", "-s", "z41b-t4")
    assert calls[1] == ("sessions",)

    def failing_sessions_invoke(timeout, *args):
        if args[0] == "sessions":
            raise RuntimeError("network timeout")
        return "stopped"

    assert cs.stop_and_verify_session("z41b-t4", failing_sessions_invoke) is False


def test_build_worker_source_executes_release_wheel_substrate_reuse(tmp_path: Path):
    import colab  # noqa: E402

    whl = _make_cuda_wheel(tmp_path / "zwaan_inference_cuda-0.1.0a5.whl")
    remote_report = tmp_path / "report.json"
    remote_log = tmp_path / "remote.log"
    remote_done = tmp_path / "done.json"
    remote_hb = tmp_path / "hb.json"
    runner_src = (
        "import json, os, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "sub_dir = pathlib.Path(os.environ['ZWAAN_SUBSTRATE_DIR'])\n"
        "assert (sub_dir / 'libggml-cuda.so').is_file()\n"
        "assert not list(sub_dir.rglob('libzwaan_*'))\n"
        "out.write_text(json.dumps({'schema_version': 1, 'outcome': 'PASS', 'exit_code': 0, "
        "'backend_dir': os.environ['ZWAAN_BACKEND_DIR']}), encoding='utf-8')\n"
    )
    sub_src = (TOOLS / "validation" / "colab_substrate.py").read_text(encoding="utf-8")
    cache_src = (TOOLS / "packaging" / "cuda_substrate_cache.py").read_text(encoding="utf-8")
    worker = colab.build_worker_source(
        runner_src,
        "",
        [],
        str(remote_report),
        str(remote_log),
        str(remote_done),
        str(remote_hb),
        0.5,
        substrate_src=sub_src,
        cache_src=cache_src,
        release_cuda_wheel=str(whl),
    )
    ns: dict = {}
    exec(compile(worker, "<worker>", "exec"), ns)
    done = json.loads(remote_done.read_text(encoding="utf-8"))
    assert done["rc"] == 0
    rep = json.loads(remote_report.read_text(encoding="utf-8"))
    assert rep["substrate_telemetry"]["source"] == "release_wheel"
    assert rep["substrate_telemetry"]["cache_hit"] is True
    assert len(rep["substrate_telemetry"]["so_sha256"]) == 64
    assert hashlib.sha256(remote_report.read_bytes()).hexdigest() == done["report_sha256"]
