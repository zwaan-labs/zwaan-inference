import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "validation"
SPEC = importlib.util.spec_from_file_location("validation_runner", TOOLS / "run.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def test_numeric_guard_detects_probability_drift_with_identical_greedy_token():
    config = {"logit_atol": 0.2, "logprob_atol": 0.05}
    previous = [(0, [1.0, 0.9])]
    result, details = RUNNER.compare(previous, [(0, [1.0, 0.75])], config)
    assert not result
    assert details["max_abs_logit_delta"] < config["logit_atol"]
    assert details["max_abs_cold_token_logprob_delta"] > config["logprob_atol"]
    assert RUNNER.compare(previous, previous, config)[1]["bit_exact_logits"]
    result, details = RUNNER.compare([(0, [1.0, -0.0])], [(0, [1.0, 0.0])], config)
    assert result and not details["bit_exact_logits"]


def test_logit_diagnostics_distinguish_shift_from_top_two_margin_change():
    config = {"logit_atol": 0.2, "logprob_atol": 0.05, "prompt_tokens": 200}
    result, details = RUNNER.compare([(0, [1.0, 0.75, -1.0])], [(0, [2.0, 1.75, 0.0])], config)
    row = details["positions"][0]

    assert not result
    assert row["position"] == 199
    assert row["abs_logit_delta"] == 1.0
    assert row["relative_logit_l2"] == pytest.approx((3 / 2.5625) ** 0.5)
    assert row["abs_logprob_delta"] == pytest.approx(0.0)
    assert row["cold"] == row["candidate"] == {"top1": 0, "top2": 1, "margin": 0.25}


def test_matched_warm_matrix_requires_exact_logits(monkeypatch):
    class Context:
        def __init__(self):
            self.position = -1
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def prefill(self, tokens, *, pos_start=0, **kwargs):
            self.position = pos_start + len(tokens) - 1
            self.calls += 1

    class Model:
        def create_context(self, **kwargs):
            return Context()

    monkeypatch.setattr(RUNNER, "abi_position", lambda ctx: ctx.position)
    monkeypatch.setattr(
        RUNNER, "continuation",
        lambda ctx, *args, **kwargs: [(0, [1.0, 0.01 * (ctx.calls - 1)])],
    )
    cold = [(0, [1.0, 0.0])]
    cfg = {"matrix_ubatches": [2], "prefix_tokens": 2, "logit_atol": 0.2, "logprob_atol": 0.05}
    report = {"tests": {}}
    RUNNER.run_shape_matrix(report, Model(), cfg, {}, [0, 0, 0], cold, 2, [])
    assert report["tests"]["matrix_cold_2"]["outcome"] == "PASS"
    warm = report["tests"]["matrix_matched_warm_2"]
    assert warm["max_abs_logit_delta"] < cfg["logit_atol"]
    assert warm["outcome"] == "FAIL"


@pytest.mark.parametrize("exit_code", [RUNNER.EXIT_CODES["FAIL"], RUNNER.EXIT_CODES["SKIP"]])
def test_colab_preserves_remote_outcome(tmp_path, exit_code):
    fake = tmp_path / "colab"
    store = tmp_path / "remote_fs"
    store.mkdir()
    remote = {"schema_version": 1, "outcome": "FAIL" if exit_code == 1 else "SKIP", "exit_code": exit_code}
    remote_json = json.dumps(remote)
    remote_sha = __import__("hashlib").sha256(remote_json.encode("utf-8")).hexdigest()
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import ast, hashlib, json, pathlib, shutil, sys\n"
        f"store = pathlib.Path({str(store)!r})\n"
        "cmd = sys.argv[1]\n"
        "if cmd == 'upload':\n"
        "    src, dst = pathlib.Path(sys.argv[-2]), sys.argv[-1]\n"
        "    code = ast.parse(src.read_text())\n"
        "    entry = next(n for n in ast.walk(code) if isinstance(n, ast.Assign)\n"
        "                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'args')\n"
        "    assert ast.literal_eval(entry.value)[:2] == ['--backend', 'cuda']\n"
        "    shutil.copy2(src, store / pathlib.Path(dst).name)\n"
        "elif cmd == 'exec':\n"
        "    launcher = pathlib.Path(sys.argv[-1]).read_text()\n"
        "    assert 'DETACHED_PID=' in launcher and 'SHA256 mismatch' in launcher\n"
        "    # Execute the SHA check against the uploaded fake worker.\n"
        "    ns = {}\n"
        "    code = launcher.replace('/tmp/', str(store) + '/').replace('subprocess.Popen', 'type(\"P\", (), {\"pid\": 1}) or (lambda *a, **kw: None)')\n"
        "    exec(compile(code, 'launcher', 'exec'), ns)\n"
        "elif cmd == 'download':\n"
        "    rpath, lpath = sys.argv[-2], pathlib.Path(sys.argv[-1])\n"
        "    if rpath.endswith('.done'):\n"
        f"        lpath.write_text(json.dumps({{'rc': {exit_code}, 'elapsed_s': 0.1, 'report_sha256': {remote_sha!r}}}))\n"
        "    elif rpath.endswith('.hb'):\n"
        "        lpath.write_text(json.dumps({'ts': 1.0, 'elapsed_s': 0.1, 'pid': 1, 'log_bytes': 0, 'alive': False}))\n"
        "    else:\n"
        f"        lpath.write_text({remote_json!r})\n"
    )
    fake.chmod(0o755)
    out = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(TOOLS / "colab.py"), "--session", "test", "--out", str(out),
         "--poll-interval", "1", "--", "--backend", "cuda"],
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        check=False,
    )
    assert result.returncode == exit_code
    data = json.loads(out.read_text())
    assert data["exit_code"] == exit_code
    assert data["transport"] == "colab_cli_detached"
    assert out.with_suffix(out.suffix + ".colab-state.json").exists()


def test_colab_resume_and_checksum_mismatch(tmp_path):
    fake = tmp_path / "colab"
    state = tmp_path / "job.colab-state.json"
    state.write_text(json.dumps({
        "schema_version": 1,
        "session": "s1",
        "remote_stem": "/tmp/zwaan-validation-abc",
        "remote_worker": "/tmp/zwaan-validation-abc.py",
        "remote_report": "/tmp/zwaan-validation-abc.json",
        "remote_log": "/tmp/zwaan-validation-abc.log",
        "remote_done": "/tmp/zwaan-validation-abc.done",
        "remote_heartbeat": "/tmp/zwaan-validation-abc.hb",
        "worker_sha256": "0" * 64,
        "launched": True,
    }))
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "cmd = sys.argv[1]\n"
        "if cmd in ('upload', 'exec'):\n"
        "    raise SystemExit(99)\n"
        "if cmd != 'download' or len(sys.argv) < 4:\n"
        "    raise SystemExit(0)\n"
        "rpath, lpath = sys.argv[-2], pathlib.Path(sys.argv[-1])\n"
        "if rpath.endswith('.done'):\n"
        "    lpath.write_text(json.dumps({'rc': 0, 'elapsed_s': 0.5, 'report_sha256': 'deadbeef'}))\n"
        "elif rpath.endswith('.json'):\n"
        "    lpath.write_text(json.dumps({'schema_version': 1, 'outcome': 'PASS', 'exit_code': 0}))\n"
        "else:\n"
        "    lpath.write_text('partial log line')\n"
    )
    fake.chmod(0o755)
    out = tmp_path / "resumed.json"
    result = subprocess.run(
        [sys.executable, str(TOOLS / "colab.py"), "--resume", str(state), "--out", str(out),
         "--retries", "1", "--poll-interval", "1"],
        cwd=tmp_path,
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        check=False,
    )
    data = json.loads(out.read_text())
    assert result.returncode == RUNNER.EXIT_CODES["INFRASTRUCTURE_ERROR"]
    assert "SHA256 mismatch" in data["tests"]["colab_transport"]["detail"]
    assert "partial log line" in data["tests"]["colab_transport"]["partial_log_tail"]


def test_colab_heartbeat_stall_aborts_with_infrastructure_error(tmp_path):
    fake = tmp_path / "colab"
    state = tmp_path / "stall.colab-state.json"
    state.write_text(json.dumps({
        "schema_version": 1,
        "session": "s1",
        "remote_stem": "/tmp/zwaan-validation-stall",
        "remote_worker": "/tmp/zwaan-validation-stall.py",
        "remote_report": "/tmp/zwaan-validation-stall.json",
        "remote_log": "/tmp/zwaan-validation-stall.log",
        "remote_done": "/tmp/zwaan-validation-stall.done",
        "remote_heartbeat": "/tmp/zwaan-validation-stall.hb",
        "worker_sha256": "0" * 64,
        "launched": True,
    }))
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "if len(sys.argv) < 4 or sys.argv[1] != 'download':\n"
        "    raise SystemExit(0)\n"
        "rpath, lpath = sys.argv[-2], pathlib.Path(sys.argv[-1])\n"
        "if rpath.endswith('.done'):\n"
        "    raise SystemExit(1)\n"
        "elif rpath.endswith('.hb'):\n"
        "    lpath.write_text(json.dumps({'ts': 10.0, 'elapsed_s': 1.0, 'pid': 1, 'log_bytes': 0, 'alive': True}))\n"
        "else:\n"
        "    lpath.write_text('still building')\n"
    )
    fake.chmod(0o755)
    out = tmp_path / "stalled.json"
    result = subprocess.run(
        [sys.executable, str(TOOLS / "colab.py"), "--resume", str(state), "--out", str(out),
         "--heartbeat-timeout", "2", "--poll-interval", "1", "--transport-timeout", "15"],
        cwd=tmp_path,
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        check=False,
    )
    data = json.loads(out.read_text())
    assert result.returncode == RUNNER.EXIT_CODES["INFRASTRUCTURE_ERROR"]
    assert "heartbeat stalled" in data["tests"]["colab_transport"]["detail"]
    assert "still building" in data["tests"]["colab_transport"]["partial_log_tail"]


def test_invalid_source_artifact_produces_infrastructure_error(tmp_path):
    out = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(TOOLS / "run.py"), "--library", str(tmp_path / "missing.so"),
         "--out", str(out)],
        check=False,
    )
    report = json.loads(out.read_text())
    assert result.returncode == report["exit_code"] == 2
    assert report["outcome"] == "INFRASTRUCTURE_ERROR"
    assert report["tests"]["cold_prefill"]["outcome"] == "NOT_TESTED"


def test_z02_metrics_include_mean_topk_and_greedy_agreement():
    config = {"logit_atol": 0.2, "logprob_atol": 0.05, "prompt_tokens": 128}
    expected = [(0, [5.0, 4.0, 3.0, 2.0, 1.0, 0.0])]
    actual = [(0, [5.0, 4.0, 3.0, 2.0, 0.5, 1.5])]
    equal, details = RUNNER.compare(expected, actual, config)
    assert not equal
    assert details["greedy_agreement"] == 1.0
    assert details["mean_abs_logit_delta"] == pytest.approx((0.5 + 1.5) / 6.0)
    assert details["mean_top5_agreement"] == pytest.approx(0.8)
    row = details["positions"][0]
    assert row["greedy_match"] is True
    assert row["top1_margin_delta"] == pytest.approx(0.0)
    assert row["top5_agreement"] == pytest.approx(0.8)


def test_z02_kernel_dispatch_classification():
    hw = {"nvidia": {"gpus": [{"pci": "0000:01:00.0", "compute_capability": "8.6"}]}}
    spec = {"backend": "cuda", "flash_attn": True, "pci": "0000:01:00.0"}
    single_q4 = RUNNER.describe_kernel_dispatch(spec, hw, "q4_0", 1)
    multi_q4 = RUNNER.describe_kernel_dispatch(spec, hw, "q4_0", 17)
    assert single_q4["query_shape"] == "single_query"
    assert single_q4["inferred_ggml_rule"] == "cuda_fattn_vec_q8_1_query"
    assert multi_q4["query_shape"] == "multi_query"
    assert multi_q4["inferred_ggml_rule"] == "cuda_fattn_mma_f16"


def test_run_kv_probe_executes_inside_tempdir(tmp_path):
    probe = tmp_path / "fake_probe.py"
    probe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "print(json.dumps({'kv_dtype': sys.argv[3], 'prefix_bytes_identical': True, 'altered_kv_tensors': 0}))\n"
    )
    probe.chmod(0o755)
    spec = {
        "kv_probe_bin": str(probe),
        "model": str(tmp_path / "dummy.gguf"),
        "backend": "cpu",
        "kv": "f16",
        "matrix_kv": ["f16", "q8_0"],
        "flash_attn": False,
        "prompt_tokens": 64,
        "prompts": ["observatory_needle"],
        "timeout": 10,
    }
    report = {"tests": {}}
    RUNNER.run_kv_probe(spec, report, tmp_path, dict(os.environ))
    assert report["tests"]["kv_probe_f16"]["outcome"] == "PASS"
    assert report["tests"]["kv_probe_q8_0"]["outcome"] == "PASS"
    assert report["kv_probe"]["q8_0"]["prefix_bytes_identical"] is True


def test_pypi_ld_library_path_keeps_driver_only(tmp_path, monkeypatch):
    drv_dir = tmp_path / "nvidia_drv"
    drv_dir.mkdir()
    (drv_dir / "libnvidia-ml.so.1").write_text("")
    amb_dir = tmp_path / "ambient_build"
    amb_dir.mkdir()
    (amb_dir / "libnvidia-ml.so.1").write_text("")
    (amb_dir / "libggml-cuda.so").write_text("")
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{amb_dir}:{drv_dir}:/tmp/nonexistent")

    captured = {}

    def fake_run(cmd, *_a, **_kw):
        captured["venv_env"] = dict(_kw.get("env", {}))
        return None

    monkeypatch.setattr(RUNNER, "probe", lambda *_a, **_kw: {"output": "deadbeef"})
    monkeypatch.setattr(
        RUNNER.subprocess,
        "run",
        lambda *a, **kw: type("R", (), {"returncode": 1, "stdout": "", "stderr": ""})(),
    )
    monkeypatch.setattr(RUNNER, "run_command", fake_run)
    report = RUNNER.run(
        {
            "library": None,
            "wheel": None,
            "pypi": "0.1.0a2",
            "source_root": "/",
            "artifact_revision": None,
            "cuda_wheel": None,
            "plugin_cycle": False,
            "backend": "cuda",
            "pci": None,
            "gpu_layers": 99,
            "model": None,
            "kv": "f16",
            "flash_attn": True,
            "context": 512,
            "prompt_tokens": 200,
            "prefix_tokens": 63,
            "chunk_tokens": 17,
            "matrix_ubatches": [],
            "matrix_kv": [],
            "prompts": ["observatory_needle"],
            "matrix_contexts": [],
            "check_task_quality": False,
            "z02_matrix": False,
            "kv_probe_bin": None,
            "cold_chunk_tokens": None,
            "decode_tokens": 4,
            "teacher_token_ids": None,
            "threads": 4,
            "logit_atol": 0.2,
            "logprob_atol": 0.05,
            "benchmark_bin": None,
            "benchmark_prompts": [],
            "benchmark_repeats": 1,
            "benchmark_decode_tokens": 8,
            "timeout": 10,
        }
    )
    assert captured["venv_env"].get("LD_LIBRARY_PATH") == str(drv_dir)


def test_abi_context_call_treats_void_cancel_symbols_as_none():
    import ctypes as ct

    class FakeFn:
        def __init__(self, garbage):
            self.garbage = garbage
            self.argtypes = None
            self.restype = "unset"

        def __call__(self, *args):
            return None if self.restype is None else self.garbage

    class FakeLib:
        def __init__(self):
            self.zwaan_context_cancel = FakeFn(123456)
            self.zwaan_context_reset_cancel = FakeFn(1429638656)
            self.zwaan_kv_rollback = FakeFn(0)

    class FakeCtx:
        def __init__(self):
            self._lib = FakeLib()
            self._handle = ct.c_void_p(1)

    ctx = FakeCtx()
    RUNNER.abi_context_call(ctx, "zwaan_context_cancel")
    RUNNER.abi_context_call(ctx, "zwaan_context_reset_cancel")
    RUNNER.abi_context_call(ctx, "zwaan_kv_rollback", 0, 1, -1)
    assert ctx._lib.zwaan_context_cancel.restype is None
    assert ctx._lib.zwaan_context_reset_cancel.restype is None
    assert ctx._lib.zwaan_kv_rollback.restype is ct.c_int32
