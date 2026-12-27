#!/usr/bin/env python3
"""Resumable host-side orchestrator for Z10-B Google Colab validation (Stages C0-C5).

Reuses `colab.py` (invoke/retry/env), `colab_substrate.py` (compute units & safe
stop/verify). Always launches the VM worker detached and polls via REST downloads,
never long synchronous `colab exec`. Always terminates the Colab session in finally:.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab import invoke, invoke_retry  # noqa: E402
from colab_substrate import parse_compute_units, stop_and_verify_session  # noqa: E402

ALL_STAGES = ("C0", "C1", "C2", "C3", "C4", "C5")
BASE_SHA = "b9894d9c72d5bb536492a3b91015d87205f4bf1c"
REMOTE_DIR = "/content/z10b"


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _download_opt(session: str, remote_path: str, local_path: Path, timeout: int = 60) -> bool:
    try:
        invoke(timeout, "download", "-s", session, remote_path, str(local_path))
        return local_path.is_file()
    except Exception:
        return False


def _self_test() -> int:
    assert ALL_STAGES == ("C0", "C1", "C2", "C3", "C4", "C5")
    assert parse_compute_units("Current balance: 3822.62 compute units") == 3822.62
    print("colab_z10b_suite self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out-dir", type=Path, required=False)
    parser.add_argument("--session", default="zwaan-z10b-sm75")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--high-mem", action="store_true", default=True)
    parser.add_argument("--poll-s", type=int, default=20)
    parser.add_argument("--max-wait-s", type=int, default=5400)
    args = parser.parse_args()

    if args.self_test:
        return _self_test()
    if not args.out_dir:
        parser.error("--out-dir is required")

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"completed_stages": []}
    pending = [s for s in ALL_STAGES if s not in state["completed_stages"]]
    if not pending:
        print("All stages C0-C5 already completed.")
        return 0
    # A resumed Colab VM has a fresh /content/z10b filesystem, so always run C0 first.
    stages_to_run = list(pending) if "C0" in pending else ["C0", *pending]

    cand_sha = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    bundle_path = out_dir / "z10b.bundle"
    subprocess.check_call(["git", "-C", str(args.repo), "bundle", "create", str(bundle_path), "HEAD", BASE_SHA])

    cu_before = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
    state["compute_units_before"] = cu_before
    state["cand_sha"] = cand_sha
    state["base_sha"] = BASE_SHA
    state["session"] = args.session
    _save_state(state_path, state)

    started = False
    try:
        start_args = ["start", "-s", args.session, "--gpu", args.gpu]
        if args.high_mem:
            try:
                invoke(180, *start_args, "--high-mem")
                started = True
                state["high_mem"] = True
            except Exception as exc:
                print(f"[warn] --high-mem start failed ({exc}); retrying standard {args.gpu}", file=sys.stderr)
        if not started:
            invoke_retry(180, 2, 5.0, *start_args)
            started = True
            state["high_mem"] = False
        _save_state(state_path, state)

        with tempfile.TemporaryDirectory(prefix="z10b_launch_") as ltd:
            mkdir_py = Path(ltd) / "mkdir_remote.py"
            mkdir_py.write_text(f"import os\nos.makedirs({REMOTE_DIR!r}, exist_ok=True)\nprint('DIR_OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mkdir_py))
            invoke_retry(180, 3, 3.0, "upload", "-s", args.session, str(bundle_path), f"{REMOTE_DIR}/z10b.bundle")
            worker_local = SCRIPT_DIR / "colab_z10b_worker.py"
            invoke_retry(60, 3, 2.0, "upload", "-s", args.session, str(worker_local), f"{REMOTE_DIR}/colab_z10b_worker.py")

            launch_py = Path(ltd) / "launch_worker.py"
            launch_py.write_text(
                f"import subprocess, sys\n"
                f"p = subprocess.Popen([sys.executable, '-u', '{REMOTE_DIR}/colab_z10b_worker.py', *{stages_to_run!r}], "
                f"stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
                f"print(f'PID={{p.pid}}')\n",
                encoding="utf-8",
            )
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch_py)).strip(), flush=True)

        t0 = time.monotonic()
        downloaded: set[str] = set()
        while (time.monotonic() - t0) < args.max_wait_s:
            time.sleep(args.poll_s)
            hb_local = out_dir / "heartbeat.json"
            if _download_opt(args.session, f"{REMOTE_DIR}/heartbeat.json", hb_local):
                hb = json.loads(hb_local.read_text(encoding="utf-8"))
                print(f"[poll {int(time.monotonic()-t0)}s] stage={hb.get('stage')} alive={hb.get('alive')} log_bytes={hb.get('log_bytes')}", flush=True)
            for st in pending:
                if st in downloaded:
                    continue
                done_local = out_dir / f"{st}_done.json"
                if _download_opt(args.session, f"{REMOTE_DIR}/done/{st}.json", done_local):
                    res_local = out_dir / f"{st.lower()}_result.json"
                    _download_opt(args.session, f"{REMOTE_DIR}/{st.lower()}_result.json", res_local)
                    downloaded.add(st)
                    done_obj = json.loads(done_local.read_text(encoding="utf-8"))
                    if done_obj.get("status") == "PASS" and st not in state["completed_stages"]:
                        state["completed_stages"].append(st)
                        _save_state(state_path, state)
                    print(f"[stage] {st} -> {done_obj.get('status')}", flush=True)
            all_done_local = out_dir / "all_done.json"
            if _download_opt(args.session, f"{REMOTE_DIR}/all_done.json", all_done_local):
                break

        _download_opt(args.session, f"{REMOTE_DIR}/worker.log", out_dir / "worker.log")
        _download_opt(args.session, f"{REMOTE_DIR}/hw_fingerprint.json", out_dir / "hw_fingerprint.json")
        _download_opt(args.session, f"{REMOTE_DIR}/done/FATAL.json", out_dir / "FATAL.json")
    finally:
        if started:
            terminated = stop_and_verify_session(args.session, invoke, timeout=45)
            state["session_terminated"] = terminated
            print(f"[cleanup] session={args.session} terminated={terminated}", flush=True)
        try:
            cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
            state["compute_units_after"] = cu_after
            if cu_before is not None and cu_after is not None:
                state["compute_units_delta"] = round(cu_before - cu_after, 4)
        except Exception:
            pass
        _save_state(state_path, state)

    all_done = out_dir / "all_done.json"
    if all_done.is_file():
        return int(json.loads(all_done.read_text(encoding="utf-8")).get("rc", 1))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
