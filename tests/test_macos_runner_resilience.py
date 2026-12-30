"""Tests for configurable macOS ARM64 runner resilience and Mach-O minos enforcement."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO / ".github" / "workflows"
sys.path.insert(0, str(REPO / "tools" / "packaging"))

import build_macos_tarball as pkg  # noqa: E402


def _resolve_bash() -> str:
    return shutil.which("bash") or "bash"


def _load_wf(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS_DIR / name).read_text(encoding="utf-8"))


def _run_selector(wf_name: str, tmp_path: Path, *, input_runner: str = "", var_runner: str = "") -> tuple[subprocess.CompletedProcess[str], str]:
    data = _load_wf(wf_name)
    script = str(data["jobs"]["resolve-macos-runner"]["steps"][0]["run"])
    gh_out = tmp_path / "github_output.txt"
    gh_out.write_text("", encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GITHUB_OUTPUT": str(gh_out),
        "INPUT_RUNNER": input_runner,
        "VAR_RUNNER": var_runner,
    }
    res = subprocess.run(
        [_resolve_bash(), "-c", script],
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    return res, gh_out.read_text(encoding="utf-8")


@pytest.mark.parametrize("wf_name", ["macos-ci.yml", "release-macos.yml"])
@pytest.mark.parametrize(
    ("input_runner", "var_runner", "expected"),
    [
        ("", "", "macos-15"),
        ("default", "", "macos-15"),
        ("", "macos-15", "macos-15"),
        ("", "macos-26", "macos-26"),
        ("", "xcode-27", "xcode-27"),
        ("default", "xcode-27", "xcode-27"),
        ("macos-26", "xcode-27", "macos-26"),
        ("xcode-27", "macos-15", "xcode-27"),
        ("macos-15", "xcode-27", "macos-15"),
    ],
)
def test_resolve_macos_runner_allowlist_accepts_valid_labels(
    wf_name: str, tmp_path: Path, input_runner: str, var_runner: str, expected: str
):
    res, out = _run_selector(wf_name, tmp_path, input_runner=input_runner, var_runner=var_runner)
    assert res.returncode == 0, res.stderr
    assert out.strip() == f"arm64_runner={expected}"


@pytest.mark.parametrize("wf_name", ["macos-ci.yml", "release-macos.yml"])
@pytest.mark.parametrize(
    "bad_label",
    [
        "macos-26-xlarge",
        "macos-15-large",
        "xcode-27-xlarge",
        "macos-14",
        "macos-13",
        "macos-latest",
        "macos-15-intel",
        "self-hosted",
        '["self-hosted","macOS"]',
        "ubuntu-latest",
        " xcode-27",
        "xcode-27 ",
        "macos-15;id",
        "$(id)",
    ],
)
def test_resolve_macos_runner_rejects_disallowed_labels(wf_name: str, tmp_path: Path, bad_label: str):
    res_var, out_var = _run_selector(wf_name, tmp_path, input_runner="default", var_runner=bad_label)
    assert res_var.returncode != 0, f"Expected var {bad_label!r} to be rejected in {wf_name}"
    assert "arm64_runner=" not in out_var

    res_inp, out_inp = _run_selector(wf_name, tmp_path, input_runner=bad_label, var_runner="")
    assert res_inp.returncode != 0, f"Expected input {bad_label!r} to be rejected in {wf_name}"
    assert "arm64_runner=" not in out_inp


def test_macos_workflows_wire_preflight_deployment_target_and_gates():
    ci = _load_wf("macos-ci.yml")
    rel = _load_wf("release-macos.yml")

    for wf_name, data, mac_job in (
        ("macos-ci.yml", ci, "macos-native"),
        ("release-macos.yml", rel, "build-macos"),
    ):
        assert data["env"]["MACOS_DEPLOYMENT_TARGET"] == "13.3"
        assert data["env"]["MACOSX_DEPLOYMENT_TARGET"] == "13.3"

        pre = data["jobs"]["resolve-macos-runner"]
        assert pre["runs-on"] == "ubuntu-latest"
        assert pre["permissions"] == {"contents": "read"}
        assert "vars.MACOS_ARM64_RUNNER" in str(pre["steps"][0]["env"]["VAR_RUNNER"])
        assert "inputs.arm64_runner" in str(pre["steps"][0]["env"]["INPUT_RUNNER"])

        on_block = data.get("on") or data[True]
        inp = on_block["workflow_dispatch"]["inputs"]["arm64_runner"]
        assert inp["type"] == "choice"
        assert inp["default"] == "default"
        assert inp["options"] == ["default", "macos-15", "macos-26", "xcode-27"]

        job = data["jobs"][mac_job]
        assert job["needs"] == ["resolve-macos-runner"], wf_name
        assert job["runs-on"] == "${{ matrix.runner }}"
        arm_entry = next(e for e in job["strategy"]["matrix"]["include"] if e["arch"] == "arm64")
        x64_entry = next(e for e in job["strategy"]["matrix"]["include"] if e["arch"] == "x86_64")
        assert arm_entry["runner"] == "${{ needs.resolve-macos-runner.outputs.arm64_runner }}"
        assert x64_entry["runner"] == "macos-15-intel"

        # 47-symbol ABI check and deployment-target packaging stay enforced.
        job_text = str(job["steps"])
        assert 'test "$SYM_COUNT" -eq 47' in job_text
        assert '--deployment-target "$MACOS_DEPLOYMENT_TARGET"' in job_text

    # macos-ci-gate must fail closed if classify-changes or resolve-macos-runner fails, cancels, or skips unexpectedly.
    gate = ci["jobs"]["macos-ci-gate"]
    assert "classify-changes" in gate["needs"]
    assert "resolve-macos-runner" in gate["needs"]
    gate_script = str(gate["steps"][0]["run"])
    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "EVENT_NAME": "pull_request",
        "GITHUB_REF": "refs/pull/1/merge",
        "RES_CLASSIFY": "success",
        "DOCS_ONLY": "false",
        "RES_RUNNER": "success",
        "RES_NATIVE": "success",
        "RES_PARITY": "success",
    }
    assert subprocess.run([_resolve_bash(), "-c", gate_script], env=base_env, check=False).returncode == 0
    for bad in ("failure", "cancelled", "skipped", ""):
        env = dict(base_env, RES_RUNNER=bad)
        assert subprocess.run([_resolve_bash(), "-c", gate_script], env=env, check=False).returncode != 0
        env_cls = dict(base_env, RES_CLASSIFY=bad)
        assert subprocess.run([_resolve_bash(), "-c", gate_script], env=env_cls, check=False).returncode != 0
    docs_env = dict(base_env, DOCS_ONLY="true", RES_RUNNER="skipped", RES_NATIVE="skipped", RES_PARITY="skipped")
    assert subprocess.run([_resolve_bash(), "-c", gate_script], env=docs_env, check=False).returncode == 0

    # Release upload remains strictly downstream of build-macos (and therefore preflight).
    assert rel["jobs"]["upload-release-assets"]["needs"] == ["build-macos"]
    assert rel["jobs"]["upload-release-assets"]["if"] == "github.event_name == 'release'"
    # Metal probe remains honest and #71 is not silently claimed fixed.
    assert "|| true" in str(ci["jobs"]["macos-native"]["steps"])


@pytest.mark.parametrize(
    ("otool_text", "expected"),
    [
        (
            "Load command 1\n  cmd LC_BUILD_VERSION\n  cmdsize 32\n  platform 1\n  minos 13.3\n  sdk 27.0\n",
            "13.3",
        ),
        (
            "Load command 1\n  cmd LC_BUILD_VERSION\n  cmdsize 32\n  platform 1\n  minos 11.0\n  sdk 15.5\n",
            "11.0",
        ),
        (
            "Load command 1\n  cmd LC_VERSION_MIN_MACOSX\n  cmdsize 16\n  version 13.3\n  sdk 13.3\n",
            "13.3",
        ),
        ("Load command 1\n  cmd LC_RPATH\n  path @loader_path\n", None),
    ],
)
def test_parse_macho_minos(otool_text: str, expected: str | None):
    assert pkg.parse_macho_minos(otool_text) == expected


def _mock_audit_macho(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, otool_l_out: str, expected_target: str | None):
    fake_bin = tmp_path / "zwaan"
    fake_bin.write_bytes(b"macho")
    monkeypatch.setattr(pkg.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_run(cmd: list[str], capture_output: bool, text: bool, check: bool):
        if cmd[0].endswith("lipo"):
            return SimpleNamespace(stdout="arm64\n")
        if "-L" in cmd:
            return SimpleNamespace(stdout=f"{fake_bin}:\n\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0)\n")
        if "-l" in cmd:
            return SimpleNamespace(stdout=otool_l_out)
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(pkg.subprocess, "run", fake_run)
    return pkg.audit_macho(
        fake_bin,
        "arm64",
        "cpu",
        is_dylib=False,
        expected_deployment_target=expected_target,
    )


def test_audit_macho_enforces_deployment_target(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    ok_133 = _mock_audit_macho(
        monkeypatch,
        tmp_path,
        "cmd LC_BUILD_VERSION\n  platform 1\n  minos 13.3\n  sdk 27.0\n",
        "13.3",
    )
    assert ok_133["minos"] == "13.3"

    ok_110 = _mock_audit_macho(
        monkeypatch,
        tmp_path,
        "cmd LC_BUILD_VERSION\n  platform 1\n  minos 11.0\n  sdk 27.0\n",
        "13.3",
    )
    assert ok_110["minos"] == "11.0"

    with pytest.raises(RuntimeError, match="exceeds deployment target 13.3"):
        _mock_audit_macho(
            monkeypatch,
            tmp_path,
            "cmd LC_BUILD_VERSION\n  platform 1\n  minos 27.0\n  sdk 27.0\n",
            "13.3",
        )

    with pytest.raises(RuntimeError, match="exceeds deployment target 13.3"):
        _mock_audit_macho(
            monkeypatch,
            tmp_path,
            "cmd LC_BUILD_VERSION\n  platform 1\n  minos 14.0\n  sdk 15.5\n",
            "13.3",
        )

    with pytest.raises(RuntimeError, match="missing minimum macOS version"):
        _mock_audit_macho(
            monkeypatch,
            tmp_path,
            "cmd LC_RPATH\n  path @loader_path (offset 12)\n",
            "13.3",
        )
