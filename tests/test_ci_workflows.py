"""Verify GitHub Actions workflow invariants and exact ci-gate decision matrix."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO / ".github" / "workflows"


def _load_ci_gate_script() -> str:
    data = yaml.safe_load((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"))
    steps = data["jobs"]["ci-gate"]["steps"]
    assert len(steps) == 1
    return str(steps[0]["run"])


def _resolve_bash() -> str:
    if os.name == "nt":
        for cand in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if Path(cand).is_file():
                return cand
    return shutil.which("bash") or "bash"


def _run_ci_gate(**overrides: str) -> subprocess.CompletedProcess[str]:
    script = _load_ci_gate_script()
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "EVENT_NAME": "pull_request",
        "RES_CHANGES": "success",
        "DOCS_ONLY": "false",
        "RES_PY": "success",
        "RES_ABI": "success",
        "RES_RUST": "success",
        "RES_NATIVE": "success",
        "RES_WHEEL": "success",
        "RES_ORACLE": "success",
        "RES_VULKAN": "success",
        "RES_DEPREV": "success",
    }
    env.update(overrides)
    return subprocess.run(
        [_resolve_bash(), "-c", script],
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )


def test_ci_gate_passes_when_all_required_succeed_and_conditionals_succeed_or_skip():
    assert _run_ci_gate().returncode == 0
    assert _run_ci_gate(RES_ORACLE="skipped", RES_VULKAN="skipped").returncode == 0
    assert _run_ci_gate(RES_DEPREV="skipped").returncode == 0
    assert _run_ci_gate(RES_ORACLE="skipped", RES_VULKAN="skipped", RES_DEPREV="skipped").returncode == 0


@pytest.mark.parametrize("req_var", ["RES_PY", "RES_ABI", "RES_RUST", "RES_NATIVE", "RES_WHEEL"])
@pytest.mark.parametrize("bad_status", ["failure", "cancelled", "skipped", ""])
def test_ci_gate_fails_on_any_required_job_failure_cancel_or_skip(req_var: str, bad_status: str):
    res = _run_ci_gate(**{req_var: bad_status})
    assert res.returncode != 0, f"Expected failure when {req_var}={bad_status!r}, got rc=0"


def test_ci_gate_docs_only_fast_path_and_fail_closed_guards():
    # Verified docs-only PR AND verified docs-only main push allow intentionally skipped compute jobs.
    for event_name, gh_ref in (("pull_request", "refs/pull/1/merge"), ("push", "refs/heads/main")):
        assert (
            _run_ci_gate(
                EVENT_NAME=event_name,
                GITHUB_REF=gh_ref,
                RES_CHANGES="success",
                DOCS_ONLY="true",
                RES_PY="skipped",
                RES_RUST="skipped",
                RES_NATIVE="skipped",
                RES_WHEEL="skipped",
                RES_ORACLE="skipped",
                RES_VULKAN="skipped",
            ).returncode
            == 0
        )

    # Always-required jobs still fail if skipped/failed/cancelled/missing on docs-only PRs.
    for always_var in ("RES_CHANGES", "RES_ABI"):
        for bad in ("skipped", "failure", "cancelled", ""):
            assert _run_ci_gate(DOCS_ONLY="true", **{always_var: bad}).returncode != 0

    # Compute jobs still fail if failed/cancelled/missing even on docs-only PRs.
    for comp_var in ("RES_PY", "RES_RUST", "RES_NATIVE", "RES_WHEEL"):
        for bad in ("failure", "cancelled", ""):
            assert _run_ci_gate(DOCS_ONLY="true", **{comp_var: bad}).returncode != 0

    # Tag pushes, non-main pushes, non-PR events, or ambiguous/empty classifier outputs NEVER allow skipping compute jobs.
    for event, ref in (
        ("push", "refs/tags/v0.1.1"),
        ("push", "refs/heads/release/v0.1"),
        ("push", ""),
        ("workflow_dispatch", "refs/heads/main"),
        ("release", "refs/tags/v0.1.1"),
    ):
        assert _run_ci_gate(EVENT_NAME=event, GITHUB_REF=ref, DOCS_ONLY="true", RES_RUST="skipped").returncode != 0
    for bad_docs_flag in ("", "false", "unknown", "TRUE"):
        assert _run_ci_gate(EVENT_NAME="pull_request", DOCS_ONLY=bad_docs_flag, RES_RUST="skipped").returncode != 0


@pytest.mark.parametrize("opt_var", ["RES_ORACLE", "RES_VULKAN", "RES_DEPREV"])
@pytest.mark.parametrize("bad_status", ["failure", "cancelled"])
def test_ci_gate_fails_on_conditional_job_failure_or_cancel(opt_var: str, bad_status: str):
    res = _run_ci_gate(**{opt_var: bad_status})
    assert res.returncode != 0, f"Expected failure when {opt_var}={bad_status}, got rc=0"


def test_workflows_sha_pinning_permissions_and_pr_target_safety():
    for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
        text = wf.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        assert "permissions" in data, f"Missing permissions in {wf.name}"
        for m in re.finditer(r"uses:\s*([^\s#]+)", text):
            assert re.search(r"@[0-9a-f]{40}$", m.group(1)), f"Unpinned action in {wf.name}: {m.group(1)}"
        if "pull_request_target" in text:
            assert "persist-credentials: false" in text
            assert "github.event.pull_request.head" not in text
            assert "default_branch" in text
        for bad in (
            "pull_request.title",
            "pull_request.body",
            "pull_request.head.ref",
            "pull_request.user.login",
            "comment.body",
        ):
            assert bad not in text, f"Untrusted interpolation {bad} in {wf.name}"


def test_discussion_and_issue_forms_valid_github_schema():
    disc_dir = REPO / ".github" / "DISCUSSION_TEMPLATE"
    disc_files = sorted(disc_dir.glob("*.yml"))
    assert {f.stem for f in disc_files} == {
        "hardware-reports",
        "performance-research",
        "architecture-rfcs",
        "contributor-coordination",
        "experimental-features",
    }
    allowed_top = {"title", "labels", "body"}
    allowed_types = {"markdown", "input", "textarea", "dropdown", "checkboxes"}
    for f in disc_files:
        data = yaml.safe_load(f.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert set(data.keys()) <= allowed_top, f"Disallowed top-level key in {f.name}: {set(data.keys()) - allowed_top}"
        body = data.get("body")
        assert isinstance(body, list) and body
        non_md = [item for item in body if item.get("type") != "markdown"]
        assert non_md, f"{f.name} must contain at least one non-markdown input"
        for item in body:
            assert item.get("type") in allowed_types, f"Invalid field type in {f.name}: {item.get('type')}"

    for f in sorted((REPO / ".github" / "ISSUE_TEMPLATE").glob("*.yml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"Invalid issue template YAML: {f.name}"


def test_publish_pypi_trusted_publishing_invariants():
    wf = WORKFLOWS_DIR / "publish-pypi.yml"
    assert wf.exists(), "Missing .github/workflows/publish-pypi.yml"
    text = wf.read_text(encoding="utf-8")
    data = yaml.safe_load(text)

    # Top-level permissions stay minimal; OIDC id-token: write lives ONLY on publish jobs.
    assert data.get("permissions") == {"contents": "read"}
    jobs = data["jobs"]
    for j in ("build-cpu", "build-cuda", "verify-dual-package", "publish-pypi-cpu", "publish-pypi-cuda"):
        assert j in jobs, f"Missing job {j!r} in publish-pypi.yml"
    assert jobs["build-cpu"].get("permissions") == {"contents": "read"}
    assert jobs["build-cuda"].get("permissions") == {"contents": "read"}
    assert jobs["verify-dual-package"].get("permissions") == {"contents": "read"}
    assert "needs" not in jobs["build-cuda"], "build-cuda should run in parallel with build-cpu"
    assert jobs["verify-dual-package"].get("needs") == ["build-cpu", "build-cuda"]

    pub_cpu = jobs["publish-pypi-cpu"]
    assert pub_cpu.get("needs") == ["build-cpu", "build-cuda", "verify-dual-package"]
    assert pub_cpu.get("permissions") == {"id-token": "write"}
    assert pub_cpu.get("environment") == {
        "name": "pypi",
        "url": "https://pypi.org/p/zwaan-inference",
    }
    cpu_dl = [s for s in pub_cpu["steps"] if "download-artifact" in str(s.get("uses", ""))]
    cpu_pub = [s for s in pub_cpu["steps"] if "gh-action-pypi-publish" in str(s.get("uses", ""))]
    assert len(cpu_dl) == 1 and cpu_dl[0]["with"]["name"] == "pypi-dist-cpu"
    assert len(cpu_pub) == 1 and cpu_pub[0]["with"]["packages-dir"] == "dist-cpu/"

    pub_cuda = jobs["publish-pypi-cuda"]
    assert pub_cuda.get("needs") == ["build-cuda", "verify-dual-package", "publish-pypi-cpu"]
    assert pub_cuda.get("permissions") == {"id-token": "write"}
    assert pub_cuda.get("environment") == {
        "name": "pypi-cuda",
        "url": "https://pypi.org/p/zwaan-inference-cuda",
    }
    assert pub_cpu["environment"]["name"] != pub_cuda["environment"]["name"]
    cuda_dl = [s for s in pub_cuda["steps"] if "download-artifact" in str(s.get("uses", ""))]
    cuda_pub = [s for s in pub_cuda["steps"] if "gh-action-pypi-publish" in str(s.get("uses", ""))]
    assert len(cuda_dl) == 1 and cuda_dl[0]["with"]["name"] == "pypi-dist-cuda"
    assert len(cuda_pub) == 1 and cuda_pub[0]["with"]["packages-dir"] == "dist-cuda/"

    # Must use OIDC Trusted Publishing with zero long-lived API tokens or secrets.
    assert text.count("pypa/gh-action-pypi-publish@") == 2
    assert "manylinux_2_28_x86_64" in text
    assert "build_native_wheel.py" in text
    assert "--variant cpu" in text and "--variant cuda" in text
    assert "--cuda-runtime-deps cu12" in text
    assert not re.search(r"secrets\.\w+", text), "GitHub secret reference found in publish-pypi.yml"
    for forbidden in ("PYPI_API_TOKEN", "password:", "__token__"):
        assert forbidden not in text, f"Forbidden secret/token pattern {forbidden!r} in publish-pypi.yml"


def test_publish_pypi_cuda_substrate_cache_invariants():
    wf = WORKFLOWS_DIR / "publish-pypi.yml"
    text = wf.read_text(encoding="utf-8")
    data = yaml.safe_load(text)

    # Container image must be pinned by immutable sha256 digest in BOTH build-cpu and build-cuda.
    ml_img = data["env"]["MANYLINUX_IMAGE"]
    assert re.search(r"@sha256:[0-9a-f]{64}$", ml_img), f"Unpinned MANYLINUX_IMAGE: {ml_img!r}"
    cpu_steps = {s["name"]: s for s in data["jobs"]["build-cpu"]["steps"] if "name" in s}
    cpu_build_run = cpu_steps["Build manylinux_2_28_x86_64 native CPU wheel (ZERO libllama)"]["run"]
    assert '"$MANYLINUX_IMAGE"' in cpu_build_run, "build-cpu must use pinned $MANYLINUX_IMAGE"

    steps = {s["name"]: s for s in data["jobs"]["build-cuda"]["steps"] if "name" in s}
    restore = steps["Restore content-addressed CUDA substrate cache (exact key only)"]
    assert "restore-keys" not in restore["with"], "Loose restore-keys must not be used for release CUDA substrate cache"
    assert restore["uses"].startswith("actions/cache/restore@")

    verify = steps["Verify restored CUDA substrate cache (fail-closed)"]
    assert "cuda_substrate_cache.py verify" in verify["run"]
    assert "--require-provenance" in verify["run"]
    assert "rm -rf .cuda-substrate-cache" in verify["run"]

    cuda_build = steps["Build manylinux_2_28_x86_64 CUDA 12 plugin wheel (ZERO libllama, ZERO redistributed NVIDIA libs)"]
    assert "PINNED_RPMS" in cuda_build["run"], "build-cuda must pin CUDA RPM NEVRAs from cuda-key"
    assert "diff -u /work/.cuda-cache-meta/cuda_rpms.txt" in cuda_build["run"]
    assert "cuda-cuobjdump-12-8" in cuda_build["run"], "build-cuda must include cuda-cuobjdump-12-8 for manifest"
    assert "cuda-cuobjdump-12-8" in steps["Compute content-addressed CUDA substrate cache identity"]["run"]
    assert "cuda_substrate_cache.py preflight --require-packaging" in cuda_build["run"]
    assert cuda_build["run"].index("preflight") < cuda_build["run"].index("cmake --build")
    assert "--source-sha" in cuda_build["run"]
    assert "--run-id" in cuda_build["run"]
    assert "cuda_substrate_cache.py verify" in cuda_build["run"]
    assert "--require-provenance" in cuda_build["run"]
    assert "--expected-source-sha" in cuda_build["run"]

    save = steps["Save verified CUDA substrate cache (trusted release workflows only)"]
    assert save["uses"].startswith("actions/cache/save@")
    cond = str(save.get("if", ""))
    assert "github.event_name == 'release'" in cond
    assert "cache_valid != 'true'" in cond


def test_cuda_substrate_cache_main_workflow_invariants():
    wf = WORKFLOWS_DIR / "cuda-substrate-cache.yml"
    text = wf.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    code_lines = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))

    assert data.get("permissions") == {"contents": "read"}
    assert "id-token" not in code_lines
    assert "gh-action-pypi-publish" not in code_lines
    assert "restore-keys" not in code_lines

    ml_img = data["env"]["MANYLINUX_IMAGE"]
    assert re.search(r"@sha256:[0-9a-f]{64}$", ml_img)
    pub_data = yaml.safe_load((WORKFLOWS_DIR / "publish-pypi.yml").read_text(encoding="utf-8"))
    assert data["env"]["LLAMA_CPP_REV"] == pub_data["env"]["LLAMA_CPP_REV"]
    assert data["env"]["CUDA_ARCHITECTURES"] == pub_data["env"]["CUDA_ARCHITECTURES"]
    assert data["env"]["MANYLINUX_IMAGE"] == pub_data["env"]["MANYLINUX_IMAGE"]

    job = data["jobs"]["warm-cuda-substrate"]
    assert "environment" not in job
    assert "github.ref == 'refs/heads/main'" in str(job.get("if", ""))
    steps = {s["name"]: s for s in job["steps"] if "name" in s}
    save = steps["Save verified CUDA substrate cache on main (for cross-release reuse)"]
    assert save["uses"].startswith("actions/cache/save@")
    cond = str(save.get("if", ""))
    assert "github.ref == 'refs/heads/main'" in cond
    assert "cache_valid != 'true'" in cond
    assert "cuda-cuobjdump-12-8" in steps["Compute content-addressed CUDA substrate cache identity"]["run"]
    assert "cuda-cuobjdump-12-8" in steps["Build and verify libggml-cuda.so (when cache miss/rejected)"]["run"]
    main_build = steps["Build and verify libggml-cuda.so (when cache miss/rejected)"]["run"]
    assert "cuda_substrate_cache.py preflight" in main_build
    assert main_build.index("preflight") < main_build.index("cmake --build")
    assert "--require-provenance" in main_build
    assert "--expected-source-sha" in main_build
    assert "--require-provenance" in steps["Verify restored CUDA substrate cache (fail-closed)"]["run"]

    # Producer/consumer canonical CPU substrate fingerprint parity (#48 P0 fix).
    cpu_hash_run = steps["Build CPU GGML base substrate in pinned image to compute cpu_substrate_sha256"]["run"]
    assert "cuda_substrate_cache.py canonical-cpu-hash" in cpu_hash_run
    assert 'sha256sum "$BASE_SO"' not in cpu_hash_run
    pub_cuda_steps = {s["name"]: s for s in pub_data["jobs"]["build-cuda"]["steps"] if "name" in s}
    pub_key_run = pub_cuda_steps["Compute content-addressed CUDA substrate cache identity"]["run"]
    assert "cuda_substrate_cache.py canonical-cpu-hash" in pub_key_run
    assert 'sha256sum "$BASE_SO"' not in pub_key_run
    pub_audit_steps = {s["name"]: s for s in pub_data["jobs"]["verify-dual-package"]["steps"] if "name" in s}
    pub_sha_check = pub_audit_steps["Assert parallel CPU wheel & CUDA substrate canonical SHA256 match"]["run"]
    assert "extract-cpu-hash --cpu-wheel" in pub_sha_check
    assert "--verify-elf" in pub_sha_check
    assert 'test "$WHL_SHA" = "$CUDA_BASE_SHA"' in pub_sha_check
    main_key_run = steps["Compute content-addressed CUDA substrate cache identity"]["run"]
    assert re.findall(r'--cmake-flag="[^"]+"|--cmake-flag=\'[^\']+\'', main_key_run) == re.findall(
        r'--cmake-flag="[^"]+"|--cmake-flag=\'[^\']+\'', pub_key_run
    )
    assert re.findall(r"rpm -q ([^|]+)\|", main_key_run) == re.findall(r"rpm -q ([^|]+)\|", pub_key_run)

    # ci.yml must pin the exact same manylinux_2_28 digest.
    ci_data = yaml.safe_load((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"))
    assert ci_data["env"]["MANYLINUX_IMAGE"] == pub_data["env"]["MANYLINUX_IMAGE"]
    ci_wheel_run = next(
        s["run"] for s in ci_data["jobs"]["native-wheel-linux"]["steps"] if "manylinux_2_28" in s.get("name", "")
    )
    assert '"$MANYLINUX_IMAGE"' in ci_wheel_run


def test_persistent_cuda_containers_cleaned_up_after_all_exec_steps():
    for wf_name in ("cuda-substrate-cache.yml", "publish-pypi.yml"):
        data = yaml.safe_load((WORKFLOWS_DIR / wf_name).read_text(encoding="utf-8"))
        for jname, job in (data.get("jobs") or {}).items():
            steps = job.get("steps") or []
            started: dict[str, int] = {}
            last_exec: dict[str, int] = {}
            cleaned: dict[str, int] = {}
            for idx, step in enumerate(steps):
                run = str(step.get("run", ""))
                for m in re.finditer(r"docker run -d --name ([\w-]+)", run):
                    started[m.group(1)] = idx
                for m in re.finditer(r"docker exec (?:[^\n]*?\s)?(zwaan-cuda-[\w-]+)\b", run):
                    last_exec[m.group(1)] = idx
                for m in re.finditer(r"docker rm -f ([\w-]+)", run):
                    if idx != started.get(m.group(1), -1):
                        cleaned[m.group(1)] = idx
                        assert step.get("if") == "always()", f"{wf_name}:{jname} cleanup must use if: always()"
            for cname, start_idx in started.items():
                assert cname in cleaned, f"{wf_name}:{jname} missing cleanup for {cname}"
                assert cleaned[cname] > start_idx
                assert cleaned[cname] > last_exec.get(cname, -1), (
                    f"{wf_name}:{jname} cleans up {cname} before its last docker exec!"
                )


def test_rust_cache_consolidation_and_windows_reuse_invariants():
    # Release workflows must reuse main's Rust cache keys and never save tag-scoped duplicates.
    rwin = yaml.safe_load((WORKFLOWS_DIR / "release-windows.yml").read_text(encoding="utf-8"))
    rmac = yaml.safe_load((WORKFLOWS_DIR / "release-macos.yml").read_text(encoding="utf-8"))
    wci = yaml.safe_load((WORKFLOWS_DIR / "windows-ci.yml").read_text(encoding="utf-8"))
    mci = yaml.safe_load((WORKFLOWS_DIR / "macos-ci.yml").read_text(encoding="utf-8"))

    rwin_cpu_cache = next(s for s in rwin["jobs"]["build-windows-cpu"]["steps"] if "rust-cache" in str(s.get("uses", "")))
    assert rwin_cpu_cache["with"]["key"] == "windows-msvc"
    assert str(rwin_cpu_cache["with"]["save-if"]) == "false"
    assert not any("rust-cache" in str(s.get("uses", "")) for s in rwin["jobs"]["build-windows-cuda"]["steps"])
    assert not any("rust-cache" in str(s.get("uses", "")) for s in wci["jobs"]["windows-cuda-dryrun"]["steps"])

    rmac_cache = next(s for s in rmac["jobs"]["build-macos"]["steps"] if "rust-cache" in str(s.get("uses", "")))
    mci_cache = next(s for s in mci["jobs"]["macos-native"]["steps"] if "rust-cache" in str(s.get("uses", "")))
    assert rmac_cache["with"]["key"] == mci_cache["with"]["key"]
    assert str(rmac_cache["with"]["save-if"]) == "false"
    assert "refs/heads/main" in str(mci_cache["with"]["save-if"])

    # Downstream Windows CUDA packagers must verify Rust binary artifact manifest before zipping.
    assert wci["jobs"]["package-windows-cuda-dryrun"]["needs"] == ["windows-cpu", "windows-cuda-dryrun"]
    assert "rust_bin_artifact.py verify" in str(wci["jobs"]["package-windows-cuda-dryrun"])
    assert rwin["jobs"]["package-windows-cuda"]["needs"] == ["build-windows-cpu", "build-windows-cuda"]
    assert "rust_bin_artifact.py verify" in str(rwin["jobs"]["package-windows-cuda"])
    assert rwin["jobs"]["upload-release-assets"]["needs"] == ["build-windows-cpu", "package-windows-cuda"]
    assert rmac["jobs"]["build-macos"]["strategy"]["fail-fast"] is False

    # Windows CUDA cache save must happen strictly after substrate verification and BEFORE native/Rust builds.
    for wf_name, job_name, trusted_token in (
        ("windows-ci.yml", "windows-cuda-dryrun", "refs/heads/main"),
        ("release-windows.yml", "build-windows-cuda", "github.event_name == 'release'"),
    ):
        wf_data = yaml.safe_load((WORKFLOWS_DIR / wf_name).read_text(encoding="utf-8"))
        steps = wf_data["jobs"][job_name]["steps"]
        idx_sub = next(i for i, s in enumerate(steps) if "substrate-cold" in str(s.get("run", "")))
        idx_ver = next(i for i, s in enumerate(steps) if "--expected-source-sha" in str(s.get("run", "")))
        idx_save = next(i for i, s in enumerate(steps) if "actions/cache/save@" in str(s.get("uses", "")))
        idx_nat = next(i for i, s in enumerate(steps) if 'build_windows_cuda.cmd" native' in str(s.get("run", "")))
        assert idx_sub < idx_ver < idx_save < idx_nat, (wf_name, idx_sub, idx_ver, idx_save, idx_nat)
        assert "substrate-warm" in str(steps[idx_sub]["run"])
        assert "--verify-exports" in str(steps[idx_ver]["run"])
        assert "--require-provenance" in str(steps[idx_ver]["run"])
        assert "steps.cuda-verify.outputs.cache_valid != 'true'" in str(steps[idx_save].get("if", ""))
        assert trusted_token in str(steps[idx_save].get("if", ""))
        assert not any("cargo build" in str(s.get("run", "")) for s in steps)

    cmd_txt = (REPO / "tools" / "packaging" / "build_windows_cuda.cmd").read_text(encoding="utf-8")
    assert 'if "%SUB_ONLY%"=="1" exit /b 0' in cmd_txt
    assert cmd_txt.count('if "%SUB_ONLY%"=="1" exit /b 0') == 2
    assert 'if /I "%MODE%"=="native" exit /b 0' in cmd_txt
    assert cmd_txt.index('if /I "%MODE%"=="native" exit /b 0') < cmd_txt.index("cargo build")


def test_pr_template_contains_ai_disclosure_and_responsibility_checklist():
    tpl = (REPO / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    for opt in (
        "- [ ] No AI assistance",
        "- [ ] AI-assisted research or review",
        "- [ ] AI-assisted implementation",
        "- [ ] Substantially AI-generated implementation",
    ):
        assert opt in tpl, f"Missing AI disclosure option in PR template: {opt}"
    for item in (
        "- [ ] I reviewed and understand the submitted changes.",
        "- [ ] I can explain the implementation and its trade-offs.",
        "- [ ] I remain responsible for all submitted code.",
        "- [ ] I disclosed relevant AI assistance.",
        "- [ ] I reported the tests I actually performed.",
        "- [ ] I documented known limitations and untested scenarios.",
        "- [ ] I checked licensing and attribution where applicable.",
    ):
        assert item in tpl, f"Missing contributor responsibility item in PR template: {item}"
    assert (REPO / "AI_POLICY.md").is_file()
    assert (REPO / "AGENTS.md").is_file()


def test_only_pr_policy_workflow_can_write_checks_or_name_pr_policy_gate():
    for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
        if wf.name == "pr-policy.yml":
            continue
        text = wf.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        assert "pr-policy-gate" not in text, f"Unexpected pr-policy-gate reference in {wf.name}"
        top_perms = data.get("permissions") or {}
        if isinstance(top_perms, dict):
            assert top_perms.get("checks") != "write", f"Unexpected top-level checks:write in {wf.name}"
        for jname, job in (data.get("jobs") or {}).items():
            jperms = job.get("permissions") or {}
            if isinstance(jperms, dict):
                assert jperms.get("checks") != "write", f"Unexpected checks:write in {wf.name}:{jname}"


def test_windows_jobs_do_not_use_bash_heredoc_without_shell_bash():
    for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
        data = yaml.safe_load(wf.read_text(encoding="utf-8"))
        for jname, job in (data.get("jobs") or {}).items():
            runs_on = str(job.get("runs-on", ""))
            if "windows" not in runs_on.lower():
                continue
            for step in job.get("steps") or []:
                run = str(step.get("run", ""))
                shell = str(step.get("shell", "pwsh")).lower()
                if "<<'EOF'" in run or '<<"EOF"' in run:
                    assert shell == "bash", (
                        f"{wf.name}:{jname}:{step.get('name')} uses bash heredoc with shell={shell!r}"
                    )


def test_workflow_container_images_are_digest_pinned():
    for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
        for lineno, line in enumerate(wf.read_text(encoding="utf-8").splitlines(), start=1):
            if re.match(r"^\s*image:\s*\S+", line):
                assert re.search(r"@sha256:[0-9a-f]{64}\b", line), (
                    f"{wf.name}:{lineno} uses unpinned container image: {line.strip()}"
                )


def test_no_workflow_applies_removed_pr33386_patch():
    patch_token = "ggml-cpu-q40-repack-pr33386.patch"
    assert not (REPO / "engine" / "patches" / patch_token).exists()
    for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
        text = wf.read_text(encoding="utf-8")
        assert patch_token not in text, f"{wf.name} must not reference removed {patch_token}"


def test_retired_workflows_remain_removed():
    for wf_name in (
        "validate-z52-fast-gates.yml",
        "validate-cuda-substrate-cache.yml",
        "validate-windows-cuda-cache.yml",
        "cuda-sharded-build.yml",
        "hardware-manual.yml",
    ):
        assert not (WORKFLOWS_DIR / wf_name).exists(), f"Retired workflow must remain removed: {wf_name}"


def test_windows_ci_gate_decision_matrix():
    data = yaml.safe_load((WORKFLOWS_DIR / "windows-ci.yml").read_text(encoding="utf-8"))
    script = str(data["jobs"]["windows-ci-gate"]["steps"][0]["run"])

    def run_gate(**overrides: str) -> int:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "EVENT_NAME": "pull_request",
            "GITHUB_REF": "refs/pull/1/merge",
            "RES_CLASSIFY": "success",
            "DOCS_ONLY": "false",
            "GPU_REQ": "true",
            "RES_WIN_CPU": "success",
            "RES_CUDA_KEY": "success",
            "RES_GOLDEN": "skipped",
            "RES_WIN_CUDA": "success",
            "RES_WIN_PKG": "success",
            "RES_WARM": "skipped",
        }
        env.update(overrides)
        return subprocess.run([_resolve_bash(), "-c", script], env=env, capture_output=True, check=False).returncode

    assert run_gate() == 0
    assert run_gate(DOCS_ONLY="true", GPU_REQ="false", RES_WIN_CPU="skipped", RES_CUDA_KEY="skipped", RES_WIN_CUDA="skipped", RES_WIN_PKG="skipped") == 0
    assert run_gate(EVENT_NAME="push", GITHUB_REF="refs/heads/main", DOCS_ONLY="true", GPU_REQ="false", RES_WIN_CPU="skipped", RES_CUDA_KEY="skipped", RES_WIN_CUDA="skipped", RES_WIN_PKG="skipped", RES_GOLDEN="skipped") == 0
    assert run_gate(GPU_REQ="false", RES_WIN_CUDA="skipped", RES_WIN_PKG="skipped") == 0
    assert run_gate(EVENT_NAME="push", GITHUB_REF="refs/tags/v0.1.1", DOCS_ONLY="true", RES_WIN_CPU="skipped") != 0
    assert run_gate(EVENT_NAME="push", GITHUB_REF="refs/heads/main", RES_GOLDEN="skipped") != 0
    assert run_gate(RES_CLASSIFY="failure") != 0
    assert run_gate(RES_WIN_CUDA="failure") != 0
    assert run_gate(RES_WARM="failure") != 0


def test_windows_cuda_cmd_verifies_47_and_57_abi_exports():
    cmd_txt = (REPO / "tools" / "packaging" / "build_windows_cuda.cmd").read_text(encoding="utf-8")
    assert "zwaan_native_engine.dll" in cmd_txt and "assert len(syms)==47" in cmd_txt
    assert "zwaan_native_ext.dll" in cmd_txt and "assert len(syms)==57" in cmd_txt
    assert "test_zwaan_c99_abi.exe" in cmd_txt
    assert "test_zwaan_ext_c99_abi.exe" in cmd_txt


def test_all_engine_building_workflows_provision_rust_toolchain():
    for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
        text = wf.read_text(encoding="utf-8")
        if "cmake -S engine " in text or 'build_windows_cuda.cmd" native' in text:
            assert ("dtolnay/rust-toolchain@" in text) or ("sh.rustup.rs" in text), (
                f"{wf.name} builds engine/ without provisioning a Rust toolchain"
            )


def test_sanitizer_source_lists_stay_synced_with_engine_cmake():
    cmake = (REPO / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    core_m = re.search(r"add_library\(zwaan_native_core_objs OBJECT(.*?)\)", cmake, re.S)
    rt_m = re.search(r"add_library\(zwaan_native_runtime_objs OBJECT(.*?)\)", cmake, re.S)
    assert core_m and rt_m
    expected = {f"engine/{s}" for s in re.findall(r"src/[a-zA-Z0-9_]+\.cpp", core_m.group(1) + rt_m.group(1))}

    ci_text = (WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")
    ec_m = re.search(r'EC_PROD_SRCS="([^"]+)"', ci_text)
    assert ec_m
    actual = set(ec_m.group(1).split())
    assert actual == expected, (
        f"EC_PROD_SRCS drift vs engine/CMakeLists.txt: "
        f"missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
    )

    assert 'zwaan_add_native_cpp_test(test_zwaan_paged_kv "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_paged_kv.cpp")' in cmake
    for glm_src in (
        "src/zwaan_paged_kv_glm.cpp",
        "src/zwaan_glm_elastic.cpp",
        "src/zwaan_glm_fence.cpp",
        "src/zwaan_glm_bipolar.cpp",
    ):
        assert f"engine/{glm_src}" in expected, f"engine/CMakeLists.txt runtime missing {glm_src}"

    nightly_text = (WORKFLOWS_DIR / "nightly.yml").read_text(encoding="utf-8")
    assert "cmake -S engine -B build-asan" in nightly_text
    assert "-DZWAAN_BUILD_TESTS=ON" in nightly_text
    assert "-fsanitize=address,undefined" in nightly_text
    assert "cmake --build build-asan --target test_zwaan_paged_kv" in nightly_text
    assert "./build-asan/test_zwaan_paged_kv" in nightly_text
    assert "ASAN_OPTIONS=detect_leaks=1" in nightly_text
    assert "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1" in nightly_text


def test_workflows_zero_argus_patch_and_native_vulkan_rocm_substrate():
    forbidden = ("argus.patch", "argus_cache/csrc", "ARGUS_CORE_DIR")
    for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
        text = wf.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in text, f"{wf.name} must not reference retired legacy token {tok!r}"

    ci_data = yaml.safe_load((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"))
    assert "llama-cpp-patch-build" not in ci_data["jobs"]
    assert "llama-oracle-compile" in ci_data["jobs"]
    oracle_txt = "\n".join(str(s.get("run", "")) for s in ci_data["jobs"]["llama-oracle-compile"]["steps"])
    assert "llama_oracle_diff_diag.cpp" in oracle_txt
    assert "llama_oracle_tokenize.cpp" in oracle_txt
    assert "llama_oracle_trace.cpp" in oracle_txt
    assert "git apply" not in oracle_txt

    vk_txt = "\n".join(str(s.get("run", "")) for s in ci_data["jobs"]["vulkan-compile"]["steps"])
    assert "cmake -S engine/cmake/ggml_substrate" in vk_txt
    assert "-DGGML_VULKAN=ON" in vk_txt
    assert "libggml-vulkan.so" in vk_txt

    nightly_data = yaml.safe_load((WORKFLOWS_DIR / "nightly.yml").read_text(encoding="utf-8"))
    rocm_txt = "\n".join(str(s.get("run", "")) for s in nightly_data["jobs"]["rocm-compile-only"]["steps"])
    assert "cmake -S engine/cmake/ggml_substrate" in rocm_txt
    assert "-DGGML_HIP=ON" in rocm_txt
    assert "libggml-hip.so" in rocm_txt


