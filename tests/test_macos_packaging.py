"""Unit tests for macOS portable tarball packaging and workflow invariants (Z4.5)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "packaging"))

import build_macos_tarball as pkg  # noqa: E402


def _make_fake_inputs(tmp_path: Path, *, with_metal: bool = False) -> tuple[Path, Path, Path]:
    rust_bin = tmp_path / "rust"
    eng_lib = tmp_path / "engine"
    ggml_lib = tmp_path / "ggml"
    for d in (rust_bin, eng_lib, ggml_lib):
        d.mkdir(parents=True, exist_ok=True)
    for exe in ("zwaan", "zwaand"):
        (rust_bin / exe).write_bytes(b"fake-bin")
    for lib in ("libzwaan_native_core.dylib", "libzwaan_native_runtime.dylib", "libzwaan_native_engine.dylib", "libzwaan_native_ext.dylib"):
        (eng_lib / lib).write_bytes(b"fake-dylib")
    for lib in ("libggml.dylib", "libggml-base.dylib", "libggml-cpu.so", "libggml-blas.so"):
        (ggml_lib / lib).write_bytes(b"fake-ggml")
    if with_metal:
        (ggml_lib / "libggml-metal.so").write_bytes(b"fake-metal")
    return rust_bin, eng_lib, ggml_lib


def test_build_macos_tarball_cpu_and_metal(tmp_path: Path):
    rust_bin, eng_lib, ggml_lib = _make_fake_inputs(tmp_path, with_metal=True)
    out = tmp_path / "out"

    cpu_tar = pkg.build_tarball(
        repo_root=REPO,
        version="0.1.0-beta.2",
        arch="arm64",
        variant="cpu",
        rust_bin_dir=rust_bin,
        engine_lib_dir=eng_lib,
        ggml_lib_dir=ggml_lib,
        out_dir=out,
        git_sha="deadbeef" * 5,
        compiler_version="Apple clang version 16.0.0",
        sdk_version="15.2",
        deployment_target="13.3",
        skip_macho_audit=True,
    )
    assert cpu_tar.name == "zwaan-inference-0.1.0-beta.2-macos-arm64-cpu.tar.gz"
    assert (out / f"{cpu_tar.name}.sha256").is_file()
    with tarfile.open(cpu_tar, "r:gz") as tf:
        names = tf.getnames()
        assert not any("metal" in n.lower() for n in names)
        assert any(n.endswith("/libzwaan_native_ext.dylib") for n in names)
        for hdr in ("zwaan_encode.h", "zwaan_encdec.h", "zwaan_mm.h", "zwaan_spec.h", "zwaan_diffusion.h"):
            assert any(n.endswith(f"/include/{hdr}") for n in names), f"missing {hdr}"
        prov_member = next(n for n in names if n.endswith("/BUILD_PROVENANCE.json"))
        prov = json.loads(tf.extractfile(prov_member).read().decode("utf-8"))  # type: ignore[union-attr]
        assert prov["signed"] is False
        assert prov["notarized"] is False
        assert prov["backend_capabilities"] == ["cpu"]

    metal_tar = pkg.build_tarball(
        repo_root=REPO,
        version="0.1.0-beta.2",
        arch="arm64",
        variant="metal",
        rust_bin_dir=rust_bin,
        engine_lib_dir=eng_lib,
        ggml_lib_dir=ggml_lib,
        out_dir=out,
        git_sha="deadbeef" * 5,
        compiler_version="Apple clang version 16.0.0",
        sdk_version="15.2",
        deployment_target="13.3",
        skip_macho_audit=True,
    )
    with tarfile.open(metal_tar, "r:gz") as tf:
        names = tf.getnames()
        assert any(n.endswith("/libggml-metal.so") for n in names)
        prov_member = next(n for n in names if n.endswith("/BUILD_PROVENANCE.json"))
        prov = json.loads(tf.extractfile(prov_member).read().decode("utf-8"))  # type: ignore[union-attr]
        assert prov["metal_shader_packaging"] == "embedded_in_plugin"
        assert "metal_experimental" in prov["backend_capabilities"]


def test_build_macos_tarball_rejects_forbidden_libs(tmp_path: Path):
    rust_bin, eng_lib, ggml_lib = _make_fake_inputs(tmp_path, with_metal=False)
    (ggml_lib / "libllama.dylib").write_bytes(b"forbidden")
    with pytest.raises(ValueError, match="forbidden"):
        pkg.build_tarball(
            repo_root=REPO,
            version="0.1.0-beta.2",
            arch="x86_64",
            variant="cpu",
            rust_bin_dir=rust_bin,
            engine_lib_dir=eng_lib,
            ggml_lib_dir=ggml_lib,
            out_dir=tmp_path / "out",
            skip_macho_audit=True,
        )


def test_macos_workflows_use_supported_runners_and_least_privilege():
    ci_data = yaml.safe_load((REPO / ".github" / "workflows" / "macos-ci.yml").read_text(encoding="utf-8"))
    rel_data = yaml.safe_load((REPO / ".github" / "workflows" / "release-macos.yml").read_text(encoding="utf-8"))

    assert ci_data["permissions"] == {"contents": "read"}
    assert rel_data["permissions"] == {"contents": "read"}
    assert rel_data["jobs"]["upload-release-assets"]["permissions"] == {"contents": "write"}

    for data in (ci_data, rel_data):
        text = yaml.dump(data)
        assert "macos-13" not in text
        assert "macos-14" not in text
        assert "macos-15" in text
        assert "macos-15-intel" in text

    assert "macos-ci-gate" in ci_data["jobs"]
    assert ci_data["jobs"]["macos-ci-gate"]["if"] == "always()"


def test_metal_plugin_lib_dirs_honors_disable_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(REPO))
    from zwaan import native

    lib_dir = tmp_path / "pkg" / "_lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libggml-metal.so").write_bytes(b"fake")
    monkeypatch.setattr(native, "_METAL_PLUGIN_NAMES", ("libggml-metal.so",))

    monkeypatch.delenv("ZWAAN_DISABLE_METAL", raising=False)
    assert native._metal_plugin_lib_dirs(lib_dir) == [lib_dir]

    monkeypatch.setenv("ZWAAN_DISABLE_METAL", "1")
    assert native._metal_plugin_lib_dirs(lib_dir) == []


def test_validate_macos_flash_attn_cli_contract(tmp_path: Path):
    import subprocess

    script = REPO / "tools" / "validation" / "validate-macos.sh"
    out = tmp_path / "report.json"

    bad = subprocess.run(
        ["bash", str(script), "--dry-run", "--flash-attn", "maybe", "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert "--flash-attn must be 'true' or 'false'" in bad.stderr

    ok = subprocess.run(
        ["bash", str(script), "--dry-run", "--flash-attn", "false", "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["status"] == "DRY_RUN"
    assert report["request"]["flash_attn"] is False

def _load_macos_relocated_smoke_block() -> str:
    ci_data = yaml.safe_load((REPO / ".github" / "workflows" / "macos-ci.yml").read_text(encoding="utf-8"))
    steps = ci_data["jobs"]["macos-native"]["steps"]
    step = next(s for s in steps if "clean-env smoke test" in str(s.get("name", "")))
    run_script = str(step["run"])
    assert "doctor --json |" not in run_script, "doctor --json must not be piped directly into head/tail/etc."
    start = run_script.index('DOCTOR_JSON="$RUNNER_TEMP/macos-cpu-doctor.json"')
    end = run_script.index('(cd "dist-macos-${ARCH}" && shasum -a 256 -c *.sha256)')
    return run_script[start:end].strip()


def _run_macos_smoke_block(tmp_path: Path, launcher_body: str) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash not available")
    pkg_dir = tmp_path / "zwaan reloc — café's" / "zwaan-inference-test-cpu"
    pkg_dir.mkdir(parents=True)
    launcher = pkg_dir / "start-zwaan.sh"
    launcher.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + launcher_body, encoding="utf-8")
    launcher.chmod(0o755)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    script = "set -euo pipefail\n" + _load_macos_relocated_smoke_block()
    return subprocess.run(
        [bash, "-c", script],
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "RUNNER_TEMP": str(runner_temp),
            "PKG_DIR": str(pkg_dir),
        },
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )


def test_macos_relocated_smoke_passes_on_valid_multiline_json(tmp_path: Path):
    payload = json.dumps(
        {
            "ok": True,
            "checks": [{"name": f"check_{i}", "status": "ok", "detail": "ok"} for i in range(15)],
        },
        indent=2,
    )
    assert payload.count("\n") > 40
    res = _run_macos_smoke_block(
        tmp_path,
        f'if [ "$1" = "--version" ]; then echo "zwaan 0.1.0-beta.4"; exit 0; fi\n'
        f"cat <<'JSON'\n{payload}\nJSON\n",
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "PASS: relocated CPU tarball doctor JSON valid (ok=True, checks=15)" in res.stdout


@pytest.mark.parametrize(
    ("label", "launcher_body", "expected_rc"),
    [
        (
            "sigabrt_after_json",
            'if [ "$1" = "--version" ]; then echo "zwaan 0.1.0-beta.4"; exit 0; fi\n'
            'echo \'{"ok": true, "checks": []}\'\n'
            'echo "GGML_ASSERT failed" >&2\n'
            "kill -ABRT $$\n",
            134,
        ),
        (
            "nonzero_exit_after_json",
            'if [ "$1" = "--version" ]; then echo "zwaan 0.1.0-beta.4"; exit 0; fi\n'
            'echo \'{"ok": true, "checks": []}\'\n'
            "exit 1\n",
            1,
        ),
        (
            "invalid_json",
            'if [ "$1" = "--version" ]; then echo "zwaan 0.1.0-beta.4"; exit 0; fi\n'
            'echo "{truncated"\n',
            None,
        ),
        (
            "doctor_ok_false",
            'if [ "$1" = "--version" ]; then echo "zwaan 0.1.0-beta.4"; exit 0; fi\n'
            'echo \'{"ok": false, "checks": []}\'\n',
            None,
        ),
        (
            "version_failure",
            "exit 2\n",
            2,
        ),
    ],
)
def test_macos_relocated_smoke_fails_closed(
    tmp_path: Path,
    label: str,
    launcher_body: str,
    expected_rc: int | None,
):
    res = _run_macos_smoke_block(tmp_path, launcher_body)
    assert res.returncode != 0, f"{label} unexpectedly passed: stdout={res.stdout}\nstderr={res.stderr}"
    if expected_rc is not None:
        assert res.returncode == expected_rc, f"{label}: expected rc={expected_rc}, got {res.returncode}"
