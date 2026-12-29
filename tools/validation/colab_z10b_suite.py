#!/usr/bin/env python3
"""Resumable host-side orchestrator for Z10-B/Z10-Final Colab validation (Stages C0-C5).

Reuses `colab.py` (invoke/retry/env), `colab_substrate.py` (compute units & safe
stop/verify), and `colab_z10b_worker.check_hw_compatibility`. Always launches the
VM worker detached and polls via REST downloads, never long synchronous `colab exec`.
Enforces dead-session detection, bounded transport retries, heartbeat stall detection,
incremental artifact persistence, resumed-VM hardware revalidation, and reliable
`finally:` teardown confirming `session_terminated: true`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab import invoke, invoke_retry  # noqa: E402
from colab_substrate import parse_compute_units, stop_and_verify_session  # noqa: E402
from colab_z10b_worker import check_hw_compatibility  # noqa: E402

ALL_STAGES = ("C0", "C1", "C2", "C3", "C4", "C5")
BASE_SHA = "b9894d9c72d5bb536492a3b91015d87205f4bf1c"
REMOTE_DIR = "/content/z10b"


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _download_opt(
    session: str,
    remote_path: str,
    local_path: Path,
    timeout: int = 60,
    invoke_fn: Callable[..., str] = invoke,
) -> bool:
    try:
        invoke_fn(timeout, "download", "-s", session, remote_path, str(local_path))
        return local_path.is_file()
    except Exception:
        return False


def _stop_with_retries(
    session: str,
    invoke_fn: Callable[..., str] = invoke,
    *,
    retries: int = 3,
    timeout: int = 45,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    for attempt in range(1, retries + 1):
        if stop_and_verify_session(session, invoke_fn, timeout=timeout):
            return True
        if attempt < retries:
            sleep_fn(min(2.0 * attempt, 6.0))
    return False


def _session_alive(session: str, invoke_fn: Callable[..., str]) -> bool | None:
    """Return True if session appears active, False if confirmed absent, None on query error."""
    try:
        out = invoke_fn(30, "sessions")
    except Exception:
        return None
    if "No active sessions found" in out:
        return False
    return session in out


def _sync_artifacts(
    session: str,
    out_dir: Path,
    *,
    preserve_prior: bool,
    invoke_fn: Callable[..., str] = invoke,
) -> None:
    """Best-effort incremental download of logs, fingerprints, metadata, and stage JSONs."""
    pairs = [
        ("worker.log", "worker_resumed.log" if preserve_prior else "worker.log"),
        ("hw_fingerprint.json", "hw_fingerprint_resumed.json" if preserve_prior else "hw_fingerprint.json"),
        ("build_fingerprints.json", "build_fingerprints.json"),
        ("models_meta.json", "models_meta.json"),
        ("done/FATAL.json", "FATAL.json"),
        ("c2_result.json", "c2_result.json"),
        ("c3_result.json", "c3_result.json"),
        ("c4_result.json", "c4_result.json"),
        ("c5_result.json", "c5_result.json"),
        ("d11/experiment_a_accumulated_pressure_summary.json", "d11/experiment_a_accumulated_pressure_summary.json"),
        ("d11/experiment_b_controlled_recovery_summary.json", "d11/experiment_b_controlled_recovery_summary.json"),
        ("d11/experiment_c_matched_capacity_repack_summary.json", "d11/experiment_c_matched_capacity_repack_summary.json"),
        ("d11/experiment_c_matched_capacity_repack_raw.jsonl", "d11/experiment_c_matched_capacity_repack_raw.jsonl"),
        ("d11/experiment_d_mixed_transitions_summary.json", "d11/experiment_d_mixed_transitions_summary.json"),
        ("d11/experiment_d_transitions.json", "d11/experiment_d_transitions.json"),
        ("benny93/benny93_live_results.json", "benny93/benny93_live_results.json"),
    ]
    for rname, lname in pairs:
        dst = out_dir / lname
        dst.parent.mkdir(parents=True, exist_ok=True)
        _download_opt(session, f"{REMOTE_DIR}/{rname}", dst, timeout=45, invoke_fn=invoke_fn)


def _drain_pending_stages(
    *,
    session: str,
    out_dir: Path,
    pending: list[str],
    downloaded: set[str],
    stage_statuses: dict[str, str],
    state: dict[str, Any],
    state_path: Path,
    preserve_prior: bool,
    invoke_fn: Callable[..., str],
    download_fn: Callable[..., bool],
) -> None:
    c0_done_dst = out_dir / ("C0_resumed_done.json" if preserve_prior else "C0_done.json")
    c0_res_dst = out_dir / ("c0_resumed_result.json" if preserve_prior else "c0_result.json")
    if "C0" not in downloaded:
        got_c0_done = download_fn(session, f"{REMOTE_DIR}/done/C0.json", c0_done_dst, 45, invoke_fn)
        got_c0_res = download_fn(session, f"{REMOTE_DIR}/c0_result.json", c0_res_dst, 60, invoke_fn)
        if got_c0_done or got_c0_res:
            download_fn(session, f"{REMOTE_DIR}/build_fingerprints.json", out_dir / "build_fingerprints.json", 45, invoke_fn)
            downloaded.add("C0")
            c0_obj = (_load_json(c0_done_dst) if got_c0_done else None) or (_load_json(c0_res_dst) if got_c0_res else None) or {}
            c0_st = str(c0_obj.get("status", "UNKNOWN"))
            stage_statuses["C0"] = c0_st
            if c0_st == "PASS" and "C0" not in state["completed_stages"]:
                state["completed_stages"].append("C0")
                _save_state(state_path, state)
            print(f"[stage] C0 (fresh VM) -> {c0_st}", flush=True)

    for st in pending:
        if st in downloaded or st == "C0":
            continue
        done_local = out_dir / f"{st}_done.json"
        res_local = out_dir / f"{st.lower()}_result.json"
        got_done = download_fn(session, f"{REMOTE_DIR}/done/{st}.json", done_local, 45, invoke_fn)
        got_res = download_fn(session, f"{REMOTE_DIR}/{st.lower()}_result.json", res_local, 60, invoke_fn) if got_done else False
        if not got_done:
            # Always probe result JSON as fallback when done marker missed an exit race.
            got_res = download_fn(session, f"{REMOTE_DIR}/{st.lower()}_result.json", res_local, 60, invoke_fn)
        if got_done or got_res:
            downloaded.add(st)
            done_obj = (_load_json(done_local) if got_done else None) or (_load_json(res_local) if got_res else None) or {}
            st_status = str(done_obj.get("status", "UNKNOWN"))
            stage_statuses[st] = st_status
            if st_status == "PASS" and st not in state["completed_stages"]:
                state["completed_stages"].append(st)
                _save_state(state_path, state)
            print(f"[stage] {st} -> {st_status}", flush=True)


def poll_worker(
    *,
    session: str,
    out_dir: Path,
    pending: list[str],
    state: dict[str, Any],
    state_path: Path,
    expected_hw: dict[str, Any] | None = None,
    preserve_prior: bool = False,
    poll_s: int = 20,
    max_wait_s: int = 5400,
    heartbeat_timeout_s: int = 240,
    max_transport_failures: int = 12,
    invoke_fn: Callable[..., str] = invoke,
    download_fn: Callable[..., bool] = _download_opt,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Bounded poll loop with dead-session, heartbeat-stall, and HW-mismatch detection."""
    t0 = clock_fn()
    last_progress = t0
    last_marker: tuple[Any, ...] | None = None
    last_log_bytes = -1
    consec_dl_failures = 0
    downloaded: set[str] = set()
    stage_statuses: dict[str, str] = {}
    hw_checked = False
    early_dead_polls = 0
    hw_dst = out_dir / ("hw_fingerprint_resumed.json" if preserve_prior else "hw_fingerprint.json")
    log_dst = out_dir / ("worker_resumed.log" if preserve_prior else "worker.log")

    while (clock_fn() - t0) < max_wait_s:
        sleep_fn(poll_s)
        elapsed = int(clock_fn() - t0)
        hb_local = out_dir / "heartbeat.json"
        hb_ok = download_fn(session, f"{REMOTE_DIR}/heartbeat.json", hb_local, 60, invoke_fn)
        if not hb_ok:
            consec_dl_failures += 1
            print(f"[poll {elapsed}s] heartbeat download failed ({consec_dl_failures}/{max_transport_failures})", flush=True)
            if consec_dl_failures >= max_transport_failures:
                alive_chk = _session_alive(session, invoke_fn)
                if alive_chk is False:
                    return {"outcome": "SESSION_DEAD", "error": f"session {session!r} vanished after {consec_dl_failures} failed polls", "stage_statuses": stage_statuses}
                return {"outcome": "TRANSPORT_FAILURE", "error": f"exceeded {max_transport_failures} consecutive heartbeat download failures", "stage_statuses": stage_statuses}
            if consec_dl_failures >= 3 and consec_dl_failures % 3 == 0:
                if _session_alive(session, invoke_fn) is False:
                    return {"outcome": "SESSION_DEAD", "error": f"session {session!r} no longer active on server", "stage_statuses": stage_statuses}
        else:
            consec_dl_failures = 0
            hb = _load_json(hb_local) or {}
            marker = (hb.get("ts"), hb.get("elapsed_s"), hb.get("log_bytes"), hb.get("stage"), hb.get("substage"))
            if marker != last_marker:
                last_marker = marker
                last_progress = clock_fn()
            print(
                f"[poll {elapsed}s] stage={hb.get('stage')} sub={hb.get('substage')} alive={hb.get('alive')} log_bytes={hb.get('log_bytes')}",
                flush=True,
            )
            cur_lb = int(hb.get("log_bytes") or 0)
            if cur_lb > last_log_bytes:
                if download_fn(session, f"{REMOTE_DIR}/worker.log", log_dst, 45, invoke_fn):
                    last_log_bytes = cur_lb
            if hb.get("alive") is False:
                if download_fn(session, f"{REMOTE_DIR}/all_done.json", out_dir / "all_done.json", 45, invoke_fn):
                    break
                early_dead_polls += 1
                if early_dead_polls >= 2:
                    return {"outcome": "WORKER_EXITED_EARLY", "error": f"worker alive=False (rc={hb.get('rc')}) without all_done.json", "stage_statuses": stage_statuses}

        if not hw_checked and download_fn(session, f"{REMOTE_DIR}/hw_fingerprint.json", hw_dst, 45, invoke_fn):
            hw_checked = True
            actual_hw = _load_json(hw_dst) or {}
            if expected_hw is not None:
                errs, warns = check_hw_compatibility(expected_hw, actual_hw)
                for w in warns:
                    print(f"[hw-warn] {w}", flush=True)
                if errs:
                    return {"outcome": "HW_MISMATCH", "error": "; ".join(errs), "stage_statuses": stage_statuses}

        # Always check fresh C0 + pending stages on every poll before breaking on all_done/alive=False.
        _drain_pending_stages(
            session=session, out_dir=out_dir, pending=pending, downloaded=downloaded,
            stage_statuses=stage_statuses, state=state, state_path=state_path,
            preserve_prior=preserve_prior, invoke_fn=invoke_fn, download_fn=download_fn,
        )
        if stage_statuses.get("C0") == "HW_MISMATCH":
            return {"outcome": "HW_MISMATCH", "error": "worker C0 rejected mismatched hardware", "stage_statuses": stage_statuses}

        if download_fn(session, f"{REMOTE_DIR}/all_done.json", out_dir / "all_done.json", 45, invoke_fn):
            break

        if (clock_fn() - last_progress) > heartbeat_timeout_s:
            return {"outcome": "HEARTBEAT_STALL", "error": f"heartbeat stalled for >{heartbeat_timeout_s}s", "stage_statuses": stage_statuses}

    # Final unconditional drain eliminates alive=False / all_done exit races.
    _drain_pending_stages(
        session=session, out_dir=out_dir, pending=pending, downloaded=downloaded,
        stage_statuses=stage_statuses, state=state, state_path=state_path,
        preserve_prior=preserve_prior, invoke_fn=invoke_fn, download_fn=download_fn,
    )
    all_done = _load_json(out_dir / "all_done.json")
    if all_done is None:
        return {"outcome": "TIMEOUT", "error": f"exceeded max_wait_s={max_wait_s}s without all_done.json", "stage_statuses": stage_statuses}
    rc = int(all_done.get("rc", 1))
    if rc == 0:
        if any(v == "FAIL" for v in stage_statuses.values()):
            return {"outcome": "FAIL", "error": "one or more stages reported FAIL", "stage_statuses": stage_statuses}
        if any(v in ("PARTIAL", "IN_PROGRESS", "UNKNOWN") for v in stage_statuses.values()):
            return {"outcome": "PARTIAL", "error": "one or more stages reported PARTIAL/incomplete", "stage_statuses": stage_statuses}
        missing_st = [s for s in pending if s not in stage_statuses]
        if missing_st:
            return {"outcome": "PARTIAL", "error": f"missing stage status after drain: {', '.join(missing_st)}", "stage_statuses": stage_statuses}
        return {"outcome": "PASS", "error": None, "stage_statuses": stage_statuses}
    fatal_path = out_dir / "FATAL.json"
    download_fn(session, f"{REMOTE_DIR}/done/FATAL.json", fatal_path, 30, invoke_fn)
    fatal = _load_json(fatal_path)
    if fatal:
        out_lbl = "HW_MISMATCH" if fatal.get("status") == "HW_MISMATCH" else "WORKER_FATAL"
        return {"outcome": out_lbl, "error": str(fatal.get("error")), "stage_statuses": stage_statuses}
    if any(v in ("PASS", "PARTIAL") for v in stage_statuses.values()):
        return {"outcome": "PARTIAL", "error": f"worker finished with rc={rc}", "stage_statuses": stage_statuses}
    return {"outcome": "FAIL", "error": f"worker finished with rc={rc}", "stage_statuses": stage_statuses}


def _self_test() -> int:
    assert ALL_STAGES == ("C0", "C1", "C2", "C3", "C4", "C5")
    assert parse_compute_units("Current balance: 3822.62 compute units") == 3822.62

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        sp = out / "state.json"
        st: dict[str, Any] = {"completed_stages": ["C0", "C1"]}
        now = [0.0]

        def clk() -> float:
            return now[0]

        def slp(dt: float) -> None:
            now[0] += dt

        # 1. Dead session detection
        def inv_dead(_t: int, *args: str) -> str:
            if args[0] == "sessions":
                return "[colab] No active sessions found on server.\n"
            raise RuntimeError("boom")

        r1 = poll_worker(
            session="s1", out_dir=out, pending=["C2"], state=st, state_path=sp,
            poll_s=1, max_wait_s=60, heartbeat_timeout_s=10, max_transport_failures=4,
            invoke_fn=inv_dead, download_fn=lambda *a, **k: False, sleep_fn=slp, clock_fn=clk,
        )
        assert r1["outcome"] == "SESSION_DEAD", r1

        # 2. Repeated transport failure while session still listed
        r2 = poll_worker(
            session="s1", out_dir=out, pending=["C2"], state=st, state_path=sp,
            poll_s=1, max_wait_s=60, heartbeat_timeout_s=10, max_transport_failures=3,
            invoke_fn=lambda _t, *a: "s1 active\n", download_fn=lambda *a, **k: False, sleep_fn=slp, clock_fn=clk,
        )
        assert r2["outcome"] == "TRANSPORT_FAILURE", r2

        # 3. Heartbeat stall detection
        def dl_stale(_s: str, rp: str, lp: Path, _t: int, _inv: Any) -> bool:
            if rp.endswith("heartbeat.json"):
                lp.write_text(json.dumps({"ts": 1.0, "elapsed_s": 5.0, "log_bytes": 10, "stage": "C2", "substage": "x", "alive": True}))
                return True
            return False

        r3 = poll_worker(
            session="s1", out_dir=out, pending=["C2"], state=st, state_path=sp,
            poll_s=5, max_wait_s=100, heartbeat_timeout_s=10, max_transport_failures=5,
            invoke_fn=lambda _t, *a: "s1\n", download_fn=dl_stale, sleep_fn=slp, clock_fn=clk,
        )
        assert r3["outcome"] == "HEARTBEAT_STALL", r3

        # 4. HW mismatch fail-closed
        exp_hw = {"gpu": {"name": "Tesla T4", "compute_cap": "7.5", "vram_total_mib": 15360.0}, "logical_cpus": 8, "cpu_isa": {"avx2": True}, "nvcc_version": "release 13.0"}

        def dl_bad_hw(_s: str, rp: str, lp: Path, _t: int, _inv: Any) -> bool:
            if rp.endswith("heartbeat.json"):
                lp.write_text(json.dumps({"ts": now[0], "elapsed_s": now[0], "log_bytes": 10, "stage": "C0", "alive": True}))
                return True
            if rp.endswith("hw_fingerprint.json"):
                lp.write_text(json.dumps({**exp_hw, "gpu": {"name": "NVIDIA L4", "compute_cap": "8.9", "vram_total_mib": 24000.0}}))
                return True
            return False

        r4 = poll_worker(
            session="s1", out_dir=out, pending=["C2"], state=st, state_path=sp,
            expected_hw=exp_hw, preserve_prior=True, poll_s=1, max_wait_s=30, heartbeat_timeout_s=10,
            invoke_fn=lambda _t, *a: "s1\n", download_fn=dl_bad_hw, sleep_fn=slp, clock_fn=clk,
        )
        assert r4["outcome"] == "HW_MISMATCH", r4

        # 5. Teardown retry confirms termination on 2nd attempt
        calls = {"n": 0}

        def inv_flaky(_t: int, *args: str) -> str:
            if args[0] == "stop":
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("transient stop error")
                return "stopped"
            return "[colab] No active sessions found on server."

        assert _stop_with_retries("s1", inv_flaky, retries=3, sleep_fn=lambda _: None) is True
        assert calls["n"] == 2

        # 6. Normal completion preserves prior C0 and records completed C2
        out2 = out / "ok"
        out2.mkdir()
        def dl_ok(_s: str, rp: str, lp: Path, _t: int, _inv: Any) -> bool:
            if rp.endswith("heartbeat.json"):
                lp.write_text(json.dumps({"ts": now[0], "elapsed_s": now[0], "log_bytes": 0, "stage": "C2", "alive": True}))
                return True
            if rp.endswith("done/C2.json"):
                lp.write_text(json.dumps({"stage": "C2", "status": "PASS"}))
                return True
            if rp.endswith("all_done.json"):
                lp.write_text(json.dumps({"rc": 0, "elapsed_s": 10.0}))
                return True
            return False

        r6 = poll_worker(
            session="s1", out_dir=out2, pending=["C2"], state=st, state_path=sp,
            preserve_prior=True, poll_s=1, max_wait_s=30, heartbeat_timeout_s=10,
            invoke_fn=lambda _t, *a: "s1\n", download_fn=dl_ok, sleep_fn=slp, clock_fn=clk,
        )
        assert r6["outcome"] == "PASS" and "C2" in st["completed_stages"], r6

        # 7. PARTIAL stage reported honestly even if worker rc=0
        out3 = out / "partial"
        out3.mkdir()
        def dl_partial(_s: str, rp: str, lp: Path, _t: int, _inv: Any) -> bool:
            if rp.endswith("heartbeat.json"):
                lp.write_text(json.dumps({"ts": now[0], "elapsed_s": now[0], "log_bytes": 0, "stage": "C4", "alive": True}))
                return True
            if rp.endswith("done/C4.json"):
                lp.write_text(json.dumps({"stage": "C4", "status": "PARTIAL"}))
                return True
            if rp.endswith("all_done.json"):
                lp.write_text(json.dumps({"rc": 0, "elapsed_s": 10.0}))
                return True
            return False

        r7 = poll_worker(
            session="s1", out_dir=out3, pending=["C4"], state={"completed_stages": ["C0", "C1"]}, state_path=out3 / "s.json",
            preserve_prior=True, poll_s=1, max_wait_s=30, heartbeat_timeout_s=10,
            invoke_fn=lambda _t, *a: "s1\n", download_fn=dl_partial, sleep_fn=slp, clock_fn=clk,
        )
        assert r7["outcome"] == "PARTIAL", r7

        # 8. Exit-race regression (task-270): alive=False + all_done.rc=0 before C5_done.json exists -> falls back to c5_result.json PARTIAL
        out4 = out / "exit_race"
        out4.mkdir()
        def dl_race(_s: str, rp: str, lp: Path, _t: int, _inv: Any) -> bool:
            if rp.endswith("heartbeat.json"):
                lp.write_text(json.dumps({"ts": now[0], "elapsed_s": now[0], "log_bytes": 50, "stage": "C5", "alive": False, "rc": 0}))
                return True
            if rp.endswith("all_done.json"):
                lp.write_text(json.dumps({"rc": 0, "elapsed_s": 50.0}))
                return True
            if rp.endswith("c5_result.json"):
                lp.write_text(json.dumps({"stage": "C5", "status": "PARTIAL", "cells": []}))
                return True
            return False

        r8 = poll_worker(
            session="s1", out_dir=out4, pending=["C5"], state={"completed_stages": ["C0", "C1"]}, state_path=out4 / "s.json",
            preserve_prior=True, poll_s=1, max_wait_s=30, heartbeat_timeout_s=10,
            invoke_fn=lambda _t, *a: "s1\n", download_fn=dl_race, sleep_fn=slp, clock_fn=clk,
        )
        assert r8["outcome"] == "PARTIAL" and r8["stage_statuses"].get("C5") == "PARTIAL", r8

    print("colab_z10b_suite self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out-dir", type=Path, required=False)
    parser.add_argument("--expected-hw", type=Path, default=None, help="Baseline hw_fingerprint.json for resumed-VM validation.")
    parser.add_argument("--preserve-prior", action="store_true", help="Do not overwrite prior C0/hw/worker.log files.")
    parser.add_argument("--session", default="zwaan-z10f-sm75")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--poll-s", type=int, default=20)
    parser.add_argument("--max-wait-s", type=int, default=5400)
    parser.add_argument("--heartbeat-timeout-s", type=int, default=240)
    parser.add_argument("--max-transport-failures", type=int, default=12)
    parser.add_argument("--stages", nargs="+", choices=ALL_STAGES, default=None, help="Explicit stage subset (default: pending).")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()
    if not args.out_dir:
        parser.error("--out-dir is required")

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    state: dict[str, Any] = _load_json(state_path) or {"completed_stages": []}
    state.setdefault("completed_stages", [])
    state.setdefault("runs", [])
    pending = [s for s in (args.stages or ALL_STAGES) if s not in state["completed_stages"]]
    if not pending:
        print("All requested stages already completed.")
        return 0
    stages_to_run = list(pending) if "C0" in pending else ["C0", *pending]
    expected_hw = _load_json(args.expected_hw) if args.expected_hw else None

    cand_sha = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    engine_tree_sha = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD:engine"], text=True).strip()
    cand_tar = out_dir / "src_cand.tar.gz"
    base_tar = out_dir / "src_base.tar.gz"
    src_meta_path = out_dir / "src_meta.json"
    archive_paths = ("engine", "include", "tests/cpp", "tools")
    subprocess.check_call(["git", "-C", str(args.repo), "archive", "--format=tar.gz", "-o", str(cand_tar), "HEAD", *archive_paths])
    subprocess.check_call(["git", "-C", str(args.repo), "archive", "--format=tar.gz", "-o", str(base_tar), BASE_SHA, *archive_paths])
    src_meta = {
        "cand_sha": cand_sha,
        "base_sha": BASE_SHA,
        "engine_tree_sha": engine_tree_sha,
        "cand_tar_sha256": hashlib.sha256(cand_tar.read_bytes()).hexdigest(),
        "base_tar_sha256": hashlib.sha256(base_tar.read_bytes()).hexdigest(),
        "paths": list(archive_paths),
    }
    _save_state(src_meta_path, src_meta)

    cu_before = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
    run_rec: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cand_sha": cand_sha,
        "engine_tree_sha": engine_tree_sha,
        "base_sha": BASE_SHA,
        "session": args.session,
        "stages_requested": stages_to_run,
        "compute_units_before": cu_before,
        "session_terminated": None,
        "outcome": "STARTING",
        "error": None,
    }
    state["cand_sha"] = cand_sha
    state["engine_tree_sha"] = engine_tree_sha
    state["base_sha"] = BASE_SHA
    state["session"] = args.session
    state["compute_units_before"] = cu_before
    _save_state(state_path, state)

    started = False
    outcome_rec: dict[str, Any] = {"outcome": "UNKNOWN", "error": None, "stage_statuses": {}}
    try:
        start_args = ["start", "-s", args.session, "--gpu", args.gpu]
        if args.high_mem:
            if expected_hw is not None:
                # Matched-HW resume must not silently fall back to standard 2-vCPU T4.
                for attempt in range(1, 3):
                    try:
                        invoke(240, *start_args, "--high-mem")
                        started = True
                        run_rec["high_mem"] = True
                        state["high_mem"] = True
                        break
                    except Exception as exc:
                        print(f"[warn] --high-mem start attempt {attempt}/2 failed ({exc})", file=sys.stderr)
                        _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                        if attempt == 2:
                            raise
                        time.sleep(5.0)
            else:
                try:
                    invoke(240, *start_args, "--high-mem")
                    started = True
                    run_rec["high_mem"] = True
                    state["high_mem"] = True
                except Exception as exc:
                    print(f"[warn] --high-mem start failed ({exc}); retrying standard {args.gpu}", file=sys.stderr)
        if not started:
            invoke_retry(180, 2, 5.0, *start_args)
            started = True
            run_rec["high_mem"] = False
            state["high_mem"] = False
        _save_state(state_path, state)

        with tempfile.TemporaryDirectory(prefix="z10b_launch_") as ltd:
            mkdir_py = Path(ltd) / "mkdir_remote.py"
            mkdir_py.write_text(f"import os\nos.makedirs({REMOTE_DIR!r}, exist_ok=True)\nprint('DIR_OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mkdir_py))
            invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(cand_tar), f"{REMOTE_DIR}/src_cand.tar.gz")
            invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(base_tar), f"{REMOTE_DIR}/src_base.tar.gz")
            invoke_retry(60, 4, 2.0, "upload", "-s", args.session, str(src_meta_path), f"{REMOTE_DIR}/src_meta.json")
            worker_local = SCRIPT_DIR / "colab_z10b_worker.py"
            invoke_retry(60, 3, 2.0, "upload", "-s", args.session, str(worker_local), f"{REMOTE_DIR}/colab_z10b_worker.py")
            worker_args = ["--expected-cand-sha", cand_sha]
            if args.expected_hw and args.expected_hw.is_file():
                invoke_retry(60, 3, 2.0, "upload", "-s", args.session, str(args.expected_hw), f"{REMOTE_DIR}/expected_hw.json")
                worker_args += ["--expected-hw", f"{REMOTE_DIR}/expected_hw.json"]
            worker_args += stages_to_run

            launch_py = Path(ltd) / "launch_worker.py"
            launch_py.write_text(
                "import subprocess, sys\n"
                f"p = subprocess.Popen([sys.executable, '-u', '{REMOTE_DIR}/colab_z10b_worker.py', *{worker_args!r}], "
                "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
                "print(f'PID={p.pid}')\n",
                encoding="utf-8",
            )
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch_py)).strip(), flush=True)

        outcome_rec = poll_worker(
            session=args.session,
            out_dir=out_dir,
            pending=pending,
            state=state,
            state_path=state_path,
            expected_hw=expected_hw,
            preserve_prior=args.preserve_prior,
            poll_s=args.poll_s,
            max_wait_s=args.max_wait_s,
            heartbeat_timeout_s=args.heartbeat_timeout_s,
            max_transport_failures=args.max_transport_failures,
        )
    except KeyboardInterrupt:
        outcome_rec = {"outcome": "INTERRUPTED", "error": "KeyboardInterrupt", "stage_statuses": {}}
    except Exception as exc:
        outcome_rec = {"outcome": "INFRASTRUCTURE_ERROR", "error": str(exc), "stage_statuses": {}}
    finally:
        if started:
            try:
                _sync_artifacts(args.session, out_dir, preserve_prior=args.preserve_prior)
            except Exception:
                pass
            terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45)
            state["session_terminated"] = terminated
            run_rec["session_terminated"] = terminated
            print(f"[cleanup] session={args.session} terminated={terminated}", flush=True)
        try:
            cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
            state["compute_units_after"] = cu_after
            run_rec["compute_units_after"] = cu_after
            if cu_before is not None and cu_after is not None:
                delta = round(cu_before - cu_after, 4)
                state["compute_units_delta"] = delta
                run_rec["compute_units_delta"] = delta
        except Exception as exc:
            run_rec["cu_after_error"] = str(exc)
        run_rec["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        run_rec["outcome"] = outcome_rec["outcome"]
        run_rec["error"] = outcome_rec.get("error")
        run_rec["stage_statuses"] = outcome_rec.get("stage_statuses", {})
        state["runs"].append(run_rec)
        _save_state(state_path, state)
        _save_state(out_dir / "outcome.json", run_rec)

    print(f"[outcome] {outcome_rec['outcome']} error={outcome_rec.get('error')}", flush=True)
    return 0 if outcome_rec["outcome"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
