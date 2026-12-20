#!/usr/bin/env python3
"""Run validation detached on a named Google Colab CLI session with bounded REST polling."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from colab_substrate import parse_compute_units, stop_and_verify_session
from run import EXIT_CODES, write_report


def colab_cmd():
    exe = shutil.which("colab")
    if exe:
        return [exe]
    if shutil.which("uvx"):
        return ["uvx", "--offline", "--from", "google-colab-cli", "colab"]
    return ["colab"]


def colab_env():
    env = os.environ.copy()
    if "DBUS_SESSION_BUS_ADDRESS" not in env:
        bus = Path(f"/run/user/{os.getuid()}/bus")
        if bus.exists():
            env.setdefault("XDG_RUNTIME_DIR", str(bus.parent))
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def invoke(timeout, *args):
    """Run a single colab CLI invocation in its own process group so timeouts cannot hang."""
    proc = subprocess.Popen(
        [*colab_cmd(), *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=colab_env(),
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise
    if proc.returncode:
        detail = (err or out or "").strip()[-240:]
        suffix = f" ({detail})" if detail else ""
        raise RuntimeError(f"colab {args[0]} exited {proc.returncode}{suffix}")
    return out


def invoke_retry(timeout, retries, backoff_s, *args):
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            return invoke(timeout, *args)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(min(backoff_s * attempt, 10.0))
    raise last_exc


def build_worker_source(runner_src: str, matrix_src: str, runner_args, remote_report: str,
                        remote_log: str, remote_done: str, remote_heartbeat: str,
                        heartbeat_interval: float,
                        substrate_src: str = "", cache_src: str = "",
                        substrate_cache_dir: str | None = None,
                        release_cuda_wheel: str | None = None,
                        release_cpu_wheel: str | None = None) -> str:
    return (
        "import hashlib, json, os, pathlib, subprocess, sys, tempfile, threading, time\n"
        f"args = {list(runner_args)!r}\n"
        f"remote_report = {remote_report!r}\n"
        f"remote_log = {remote_log!r}\n"
        f"remote_done = {remote_done!r}\n"
        f"remote_hb = {remote_heartbeat!r}\n"
        f"hb_interval = {float(heartbeat_interval)!r}\n"
        f"sub_cache_dir = {substrate_cache_dir!r}\n"
        f"rel_cuda_wheel = {release_cuda_wheel!r}\n"
        f"rel_cpu_wheel = {release_cpu_wheel!r}\n"
        "def write_atomic(path, payload):\n"
        "    tmp = path + '.tmp'\n"
        "    pathlib.Path(tmp).write_text(json.dumps(payload), encoding='utf-8')\n"
        "    os.replace(tmp, path)\n"
        "t0 = time.monotonic()\n"
        "stop_evt = threading.Event()\n"
        "def emit_hb(alive):\n"
        "    try:\n"
        "        lb = os.path.getsize(remote_log) if os.path.exists(remote_log) else 0\n"
        "    except OSError:\n"
        "        lb = 0\n"
        "    write_atomic(remote_hb, {'ts': time.time(), 'elapsed_s': round(time.monotonic() - t0, 2), 'pid': os.getpid(), 'log_bytes': lb, 'alive': alive})\n"
        "def hb_loop():\n"
        "    while not stop_evt.wait(hb_interval):\n"
        "        try:\n"
        "            emit_hb(True)\n"
        "        except OSError:\n"
        "            pass\n"
        "emit_hb(True)\n"
        "hb_thread = threading.Thread(target=hb_loop, daemon=True)\n"
        "hb_thread.start()\n"
        "rc = 2\n"
        "sub_tel = {'source': 'none', 'cache_hit': False, 'substrate_resolve_s': 0.0}\n"
        "try:\n"
        "    with tempfile.TemporaryDirectory(prefix='zwaan-validation-') as directory:\n"
        "        dpath = pathlib.Path(directory)\n"
        "        runner = dpath / 'run.py'\n"
        f"        runner.write_text({runner_src!r}, encoding='utf-8')\n"
        "        matrix = dpath / 'z02_matrix.py'\n"
        f"        matrix.write_text({matrix_src!r}, encoding='utf-8')\n"
        f"        if {bool(substrate_src)!r}:\n"
        f"            (dpath / 'colab_substrate.py').write_text({substrate_src!r}, encoding='utf-8')\n"
        f"        if {bool(cache_src)!r}:\n"
        f"            (dpath / 'cuda_substrate_cache.py').write_text({cache_src!r}, encoding='utf-8')\n"
        "        run_env = dict(os.environ, COLAB_RELEASE_TAG='cli', PYTHONUNBUFFERED='1')\n"
        "        if rel_cuda_wheel or sub_cache_dir:\n"
        "            ts0 = time.monotonic()\n"
        "            sys.path.insert(0, str(dpath))\n"
        "            import colab_substrate as cs\n"
        "            sub_stage = dpath / 'substrate'\n"
        "            if rel_cuda_wheel:\n"
        "                whl_p = pathlib.Path(rel_cuda_wheel)\n"
        "                so_p = cs.extract_substrate_only_from_wheel(whl_p, sub_stage)\n"
        "                run_env['ZWAAN_SUBSTRATE_DIR'] = str(sub_stage)\n"
        "                run_env['ZWAAN_BACKEND_DIR'] = str(sub_stage) + (':' + run_env['ZWAAN_BACKEND_DIR'] if run_env.get('ZWAAN_BACKEND_DIR') else '')\n"
        "                sub_tel = {'source': 'release_wheel', 'cache_hit': True, 'so_path': str(so_p), 'so_sha256': hashlib.sha256(so_p.read_bytes()).hexdigest(), 'substrate_resolve_s': round(time.monotonic() - ts0, 3)}\n"
        "            elif sub_cache_dir:\n"
        "                run_env['ZWAAN_SUBSTRATE_CACHE_DIR'] = str(sub_cache_dir)\n"
        "                sub_tel = {'source': 'persistent_cache_dir', 'cache_hit': False, 'cache_dir': str(sub_cache_dir), 'substrate_resolve_s': round(time.monotonic() - ts0, 3)}\n"
        "        if rel_cpu_wheel:\n"
        "            run_env['ZWAAN_RELEASE_CPU_WHEEL'] = str(rel_cpu_wheel)\n"
        "        full_args = [*args, '--out', remote_report]\n"
        "        with open(remote_log, 'w', encoding='utf-8', buffering=1) as lf:\n"
        "            lf.write(f'[start] args={full_args!r} substrate={sub_tel!r}\\n')\n"
        "            lf.flush()\n"
        "            proc = subprocess.run([sys.executable, '-u', str(runner), *full_args], stdout=lf, stderr=subprocess.STDOUT,\n"
        "                                  check=False, env=run_env)\n"
        "            rc = proc.returncode\n"
        "            elapsed = round(time.monotonic() - t0, 2)\n"
        "            lf.write(f'[end] rc={rc} elapsed_s={elapsed}\\n')\n"
        "        rp = pathlib.Path(remote_report)\n"
        "        if rp.exists():\n"
        "            rdata = json.loads(rp.read_text(encoding='utf-8'))\n"
        "            rdata['substrate_telemetry'] = sub_tel\n"
        "            write_atomic(remote_report, rdata)\n"
        "finally:\n"
        "    stop_evt.set()\n"
        "    hb_thread.join(timeout=2.0)\n"
        "    elapsed = round(time.monotonic() - t0, 2)\n"
        "    report_sha = None\n"
        "    rp = pathlib.Path(remote_report)\n"
        "    if rp.exists():\n"
        "        report_sha = hashlib.sha256(rp.read_bytes()).hexdigest()\n"
        "    emit_hb(False)\n"
        "    write_atomic(remote_done, {'rc': rc, 'elapsed_s': elapsed, 'report_sha256': report_sha})\n"
    )


def build_launcher_source(remote_worker: str, worker_sha256: str) -> str:
    return (
        "import hashlib, pathlib, subprocess, sys\n"
        f"wp = pathlib.Path({remote_worker!r})\n"
        "got = hashlib.sha256(wp.read_bytes()).hexdigest()\n"
        f"expected = {worker_sha256!r}\n"
        "if got != expected:\n"
        "    raise RuntimeError(f'worker SHA256 mismatch: {got} != {expected}')\n"
        "p = subprocess.Popen([sys.executable, '-u', str(wp)], stdin=subprocess.DEVNULL, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
        "print(f'DETACHED_PID={p.pid}')\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=False)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--transport-timeout", type=int, default=1200)
    parser.add_argument("--io-timeout", type=int, default=60)
    parser.add_argument("--exec-timeout", type=int, default=35)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--heartbeat-interval", type=float, default=5.0)
    parser.add_argument("--heartbeat-timeout", type=int, default=180)
    parser.add_argument("--poll-interval", type=int, default=10)
    parser.add_argument("--detached", action="store_true", help="Kept for compatibility; detached mode is always enabled")
    parser.add_argument("--state-file", type=Path, help="Path for resumable remote state metadata")
    parser.add_argument("--resume", type=Path, help="Resume polling/downloading from an existing state JSON")
    parser.add_argument("--auto-stop", action=argparse.BooleanOptionalAction, default=True,
                        help="Terminate the Colab session after validation and evidence collection (default: enabled)")
    parser.add_argument("--substrate-cache-dir", default=None,
                        help="Optional persistent remote cache dir for #48 content-addressed GGML/CUDA substrate")
    parser.add_argument("--release-cuda-wheel", default=None,
                        help="Optional compatible official release CUDA wheel (substrate-only reuse)")
    parser.add_argument("--release-cpu-wheel", default=None,
                        help="Optional compatible official release CPU wheel (for cpu_substrate_sha256 check)")
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.transport_timeout < 1 or args.poll_interval < 1 or args.io_timeout < 1 or args.exec_timeout < 1:
        parser.error("timeouts must be positive")
    if args.retries < 1 or args.heartbeat_timeout < 1 or args.heartbeat_interval <= 0:
        parser.error("retries and heartbeat settings must be positive")

    runner_args = args.runner_args
    if runner_args[:1] == ["--"]:
        runner_args = runner_args[1:]

    state_path = args.state_file or args.out.with_suffix(args.out.suffix + ".colab-state.json")

    if args.resume:
        state = json.loads(args.resume.read_text(encoding="utf-8"))
        session = state["session"]
        remote_stem = state["remote_stem"]
        remote_report = state["remote_report"]
        remote_log = state["remote_log"]
        remote_done = state["remote_done"]
        remote_hb = state["remote_heartbeat"]
        remote_worker = state["remote_worker"]
        worker_sha = state["worker_sha256"]
    else:
        if not args.session:
            parser.error("--session is required unless --resume is supplied")
        if not runner_args:
            parser.error("supply run.py arguments after --; paths are on the remote runtime")
        session = args.session
        remote_stem = f"/tmp/zwaan-validation-{uuid4().hex}"
        remote_report = f"{remote_stem}.json"
        remote_log = f"{remote_stem}.log"
        remote_done = f"{remote_stem}.done"
        remote_hb = f"{remote_stem}.hb"
        remote_worker = f"{remote_stem}.py"
        worker_sha = None
        state = None

    compute_units_before = None
    compute_units_after = None
    session_terminated = None
    remote_cleanup_ok = False
    try:
        if not args.resume:
            try:
                compute_units_before = parse_compute_units(invoke(min(20, args.io_timeout), "usage"))
            except Exception:
                compute_units_before = None

        with tempfile.TemporaryDirectory(prefix="zwaan-colab-") as temp:
            tdir = Path(temp)
            downloaded = tdir / "report.json"
            downloaded_log = tdir / "remote.log"
            downloaded_done = tdir / "done.json"
            downloaded_hb = tdir / "hb.json"
            try:
                if not args.resume:
                    runner = Path(__file__).with_name("run.py").read_text(encoding="utf-8")
                    matrix_mod = Path(__file__).with_name("z02_matrix.py").read_text(encoding="utf-8")
                    substrate_mod = Path(__file__).with_name("colab_substrate.py").read_text(encoding="utf-8")
                    cache_mod = (Path(__file__).resolve().parents[1] / "packaging" / "cuda_substrate_cache.py").read_text(encoding="utf-8")
                    worker_src = build_worker_source(
                        runner, matrix_mod, runner_args, remote_report, remote_log,
                        remote_done, remote_hb, args.heartbeat_interval,
                        substrate_src=substrate_mod,
                        cache_src=cache_mod,
                        substrate_cache_dir=args.substrate_cache_dir,
                        release_cuda_wheel=args.release_cuda_wheel,
                        release_cpu_wheel=args.release_cpu_wheel,
                    )
                    worker = tdir / "worker.py"
                    worker.write_text(worker_src, encoding="utf-8")
                    worker_sha = sha256_file(worker)
                    launcher = tdir / "launcher.py"
                    launcher.write_text(build_launcher_source(remote_worker, worker_sha), encoding="utf-8")

                    invoke_retry(args.io_timeout, args.retries, 2.0, "upload", "-s", session, str(worker), remote_worker)
                    state = {
                        "schema_version": 1,
                        "session": session,
                        "remote_stem": remote_stem,
                        "remote_worker": remote_worker,
                        "remote_report": remote_report,
                        "remote_log": remote_log,
                        "remote_done": remote_done,
                        "remote_heartbeat": remote_hb,
                        "worker_sha256": worker_sha,
                        "launched": False,
                        "created_at": time.time(),
                    }
                    write_report(state_path, state)
                    invoke_retry(
                        args.exec_timeout, args.retries, 2.0,
                        "exec", "--timeout", str(max(1, args.exec_timeout - 5)), "-s", session, "-f", str(launcher),
                    )
                    state["launched"] = True
                    write_report(state_path, state)

                deadline = time.monotonic() + args.transport_timeout
                last_hb_progress = time.monotonic()
                last_hb_marker = None
                done_info = None
                while True:
                    if time.monotonic() > deadline:
                        raise subprocess.TimeoutExpired("colab detached poll", args.transport_timeout)
                    try:
                        invoke(min(30, args.io_timeout), "download", "-s", session, remote_done, str(downloaded_done))
                        if downloaded_done.exists():
                            done_info = json.loads(downloaded_done.read_text(encoding="utf-8"))
                            break
                    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired):
                        pass
                    try:
                        invoke(min(30, args.io_timeout), "download", "-s", session, remote_hb, str(downloaded_hb))
                        if downloaded_hb.exists():
                            hb = json.loads(downloaded_hb.read_text(encoding="utf-8"))
                            marker = (hb.get("ts"), hb.get("elapsed_s"), hb.get("log_bytes"))
                            if marker != last_hb_marker:
                                last_hb_marker = marker
                                last_hb_progress = time.monotonic()
                    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired):
                        pass
                    if time.monotonic() - last_hb_progress > args.heartbeat_timeout:
                        raise RuntimeError(f"remote heartbeat stalled for >{args.heartbeat_timeout}s; resume with --resume {state_path}")
                    time.sleep(args.poll_interval)

                invoke_retry(args.io_timeout, args.retries, 2.0, "download", "-s", session, remote_report, str(downloaded))
                raw_report = downloaded.read_bytes()
                expected_sha = done_info.get("report_sha256") if isinstance(done_info, dict) else None
                if expected_sha and sha256_bytes(raw_report) != expected_sha:
                    raise RuntimeError("downloaded remote report SHA256 mismatch")
                report = json.loads(raw_report.decode("utf-8"))
                outcome = report["outcome"]
                if report["schema_version"] != 1 or report["exit_code"] != EXIT_CODES[outcome]:
                    raise ValueError("inconsistent remote report schema or outcome")
                if state is not None:
                    state["completed"] = True
                    state["report_sha256"] = sha256_bytes(raw_report)
                    write_report(state_path, state)
                remote_cleanup_ok = True
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
                outcome = "INFRASTRUCTURE_ERROR"
                detail = {"outcome": outcome, "detail": str(exc), "state_file": str(state_path)}
                try:
                    invoke(min(20, args.io_timeout), "download", "-s", session, remote_log, str(downloaded_log))
                    detail["partial_log_tail"] = downloaded_log.read_text(encoding="utf-8", errors="replace")[-4096:]
                except Exception:
                    pass
                report = {
                    "schema_version": 1, "outcome": outcome, "exit_code": EXIT_CODES[outcome],
                    "tests": {"colab_transport": detail},
                }
            if remote_cleanup_ok:
                cleanup_script = tdir / "cleanup.py"
                cleanup_targets = [remote_worker, remote_report, remote_log, remote_done, remote_hb, remote_done + ".tmp", remote_hb + ".tmp"]
                cleanup_script.write_text(
                    "import pathlib\n"
                    f"for p in {cleanup_targets!r}:\n"
                    "    try:\n"
                    "        pathlib.Path(p).unlink(missing_ok=True)\n"
                    "    except OSError:\n"
                    "        pass\n",
                    encoding="utf-8",
                )
                try:
                    invoke(min(20, args.io_timeout), "exec", "--timeout", "15", "-s", session, "-f", str(cleanup_script))
                except Exception:
                    pass
    finally:
        if args.auto_stop and session:
            session_terminated = stop_and_verify_session(session, invoke, timeout=min(30, args.io_timeout))
        try:
            compute_units_after = parse_compute_units(invoke(min(20, args.io_timeout), "usage"))
        except Exception:
            compute_units_after = None

    report["transport"] = "colab_cli_detached"
    report["session_terminated"] = session_terminated
    report["substrate_policy"] = {
        "cache_module": "tools/packaging/cuda_substrate_cache.py",
        "substrate_cache_dir": args.substrate_cache_dir,
        "release_cuda_wheel": args.release_cuda_wheel,
        "release_cpu_wheel": args.release_cpu_wheel,
        "engine_rebuild_required": True,
    }
    report["compute_units"] = {
        "before": compute_units_before,
        "after": compute_units_after,
        "delta": (
            round(compute_units_before - compute_units_after, 4)
            if compute_units_before is not None and compute_units_after is not None
            else None
        ),
    }
    write_report(args.out, report)
    print(f"{outcome}: {args.out}")
    return EXIT_CODES[outcome]


if __name__ == "__main__":
    raise SystemExit(main())
