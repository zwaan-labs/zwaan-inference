"""Tests for tools/validation/fetch_pinned_model.py and CI fixture caching contracts."""

from __future__ import annotations

import hashlib
import http.server
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO / ".github" / "workflows"
sys.path.insert(0, str(REPO / "tools" / "validation"))

import fetch_pinned_model as fm  # noqa: E402

REV = "9217f5db79a29953eb74d5343926648285ec7e67"
PAYLOAD = b"ZWAAN_FIXTURE_" * 1024
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()
PAYLOAD_BYTES = len(PAYLOAD)


class _ScriptedServer:
    def __init__(self, handler_fn):
        self.calls = 0
        self._handler_fn = handler_fn

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):  # noqa: N802
                outer.calls += 1
                outer._handler_fn(self, outer.calls)

            def log_message(self, fmt, *args):
                pass

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_port}/resolve/{REV}/fixture.gguf"
        self._thr = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self):
        self._thr.start()
        return self

    def __exit__(self, *exc):
        self._srv.shutdown()
        self._srv.server_close()
        self._thr.join(timeout=5)


def test_transient_http_504_retries_with_exponential_backoff(tmp_path: Path):
    sleeps: list[float] = []

    def handler(req: http.server.BaseHTTPRequestHandler, n: int):
        if n <= 2:
            req.send_response(504)
            req.send_header("Content-Length", "0")
            req.end_headers()
            return
        req.send_response(200)
        req.send_header("Content-Length", str(PAYLOAD_BYTES))
        req.end_headers()
        req.wfile.write(PAYLOAD)

    dest = tmp_path / "out" / "fixture.gguf"
    with _ScriptedServer(handler) as srv:
        cache_hit, attempts = fm.fetch_pinned_model(
            url=srv.url,
            dest=dest,
            expected_rev=REV,
            expected_sha256=PAYLOAD_SHA,
            expected_bytes=PAYLOAD_BYTES,
            max_attempts=4,
            base_delay_s=0.5,
            max_delay_s=4.0,
            allow_insecure_http=True,
            sleep_fn=sleeps.append,
        )
        assert srv.calls == 3

    assert cache_hit is False
    assert attempts == 3
    assert sleeps == [0.5, 1.0]
    assert dest.read_bytes() == PAYLOAD
    assert not list(dest.parent.glob("*.part"))


def test_interrupted_transfer_cleans_temp_and_recovers(tmp_path: Path):
    def handler(req: http.server.BaseHTTPRequestHandler, n: int):
        if n == 1:
            # Send full Content-Length header, truncate mid-body, and close socket.
            req.send_response(200)
            req.send_header("Content-Length", str(PAYLOAD_BYTES))
            req.end_headers()
            req.wfile.write(PAYLOAD[: PAYLOAD_BYTES // 3])
            req.wfile.flush()
            req.close_connection = True
            return
        req.send_response(200)
        req.send_header("Content-Length", str(PAYLOAD_BYTES))
        req.end_headers()
        req.wfile.write(PAYLOAD)

    dest = tmp_path / "fixture.gguf"
    with _ScriptedServer(handler) as srv:
        cache_hit, attempts = fm.fetch_pinned_model(
            url=srv.url,
            dest=dest,
            expected_rev=REV,
            expected_sha256=PAYLOAD_SHA,
            expected_bytes=PAYLOAD_BYTES,
            max_attempts=3,
            base_delay_s=0.1,
            allow_insecure_http=True,
            sleep_fn=lambda _: None,
        )
        assert srv.calls == 2

    assert cache_hit is False
    assert attempts == 2
    assert dest.read_bytes() == PAYLOAD
    assert not list(tmp_path.glob("*.part"))


def test_corrupt_cache_rejected_and_refetched(tmp_path: Path):
    cache_file = tmp_path / "cache" / "fixture.gguf"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_bytes(b"corrupt" * 10)
    dest = tmp_path / "models" / "zwaan café model" / "fixture.gguf"

    def handler(req: http.server.BaseHTTPRequestHandler, n: int):
        req.send_response(200)
        req.send_header("Content-Length", str(PAYLOAD_BYTES))
        req.end_headers()
        req.wfile.write(PAYLOAD)

    with _ScriptedServer(handler) as srv:
        cache_hit, attempts = fm.fetch_pinned_model(
            url=srv.url,
            dest=dest,
            cache_path=cache_file,
            expected_rev=REV,
            expected_sha256=PAYLOAD_SHA,
            expected_bytes=PAYLOAD_BYTES,
            allow_insecure_http=True,
            sleep_fn=lambda _: None,
        )
        assert srv.calls == 1

    assert cache_hit is False
    assert attempts == 1
    assert cache_file.read_bytes() == PAYLOAD
    assert dest.read_bytes() == PAYLOAD
    assert not list(cache_file.parent.glob("*.part"))


def test_valid_cache_restored_without_network(tmp_path: Path):
    cache_file = tmp_path / "cache" / "fixture.gguf"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_bytes(PAYLOAD)
    dest = tmp_path / "models" / "zwaan café model" / "fixture.gguf"

    def handler(req: http.server.BaseHTTPRequestHandler, n: int):
        raise AssertionError("network must not be called on valid cache hit")

    with _ScriptedServer(handler) as srv:
        cache_hit, attempts = fm.fetch_pinned_model(
            url=srv.url,
            dest=dest,
            cache_path=cache_file,
            expected_rev=REV,
            expected_sha256=PAYLOAD_SHA,
            expected_bytes=PAYLOAD_BYTES,
            allow_insecure_http=True,
        )
        assert srv.calls == 0

    assert cache_hit is True
    assert attempts == 0
    assert dest.read_bytes() == PAYLOAD


def test_same_size_mismatched_sha256_cache_rejected(tmp_path: Path):
    cache_file = tmp_path / "cache" / "fixture.gguf"
    cache_file.parent.mkdir(parents=True)
    bad = bytearray(PAYLOAD)
    bad[0] ^= 0xFF
    cache_file.write_bytes(bytes(bad))
    dest = tmp_path / "fixture.gguf"

    def handler(req: http.server.BaseHTTPRequestHandler, n: int):
        req.send_response(200)
        req.send_header("Content-Length", str(PAYLOAD_BYTES))
        req.end_headers()
        req.wfile.write(PAYLOAD)

    with _ScriptedServer(handler) as srv:
        cache_hit, attempts = fm.fetch_pinned_model(
            url=srv.url,
            dest=dest,
            cache_path=cache_file,
            expected_rev=REV,
            expected_sha256=PAYLOAD_SHA,
            expected_bytes=PAYLOAD_BYTES,
            allow_insecure_http=True,
            sleep_fn=lambda _: None,
        )
        assert srv.calls == 1

    assert cache_hit is False
    assert attempts == 1
    assert dest.read_bytes() == PAYLOAD


def test_retry_exhaustion_fails_closed_with_no_temp_or_dest(tmp_path: Path):
    def handler(req: http.server.BaseHTTPRequestHandler, n: int):
        req.send_response(504)
        req.send_header("Content-Length", "0")
        req.end_headers()

    dest = tmp_path / "fixture.gguf"
    with _ScriptedServer(handler) as srv:
        with pytest.raises(RuntimeError, match="failed to acquire verified fixture"):
            fm.fetch_pinned_model(
                url=srv.url,
                dest=dest,
                expected_rev=REV,
                expected_sha256=PAYLOAD_SHA,
                expected_bytes=PAYLOAD_BYTES,
                max_attempts=3,
                base_delay_s=0.1,
                allow_insecure_http=True,
                sleep_fn=lambda _: None,
            )
        assert srv.calls == 3

    assert not dest.exists()
    assert not list(tmp_path.glob("*.part"))


def test_stalled_transfer_respects_time_budget(tmp_path: Path):
    def handler(req: http.server.BaseHTTPRequestHandler, n: int):
        time.sleep(1.5)
        try:
            req.send_response(200)
            req.send_header("Content-Length", str(PAYLOAD_BYTES))
            req.end_headers()
            req.wfile.write(PAYLOAD)
        except OSError:
            pass

    dest = tmp_path / "fixture.gguf"
    with _ScriptedServer(handler) as srv:
        with pytest.raises(RuntimeError, match="failed to acquire verified fixture"):
            fm.fetch_pinned_model(
                url=srv.url,
                dest=dest,
                expected_rev=REV,
                expected_sha256=PAYLOAD_SHA,
                expected_bytes=PAYLOAD_BYTES,
                max_attempts=2,
                base_delay_s=0.05,
                socket_timeout_s=0.25,
                max_attempt_seconds=0.4,
                max_total_seconds=1.2,
                allow_insecure_http=True,
                sleep_fn=lambda _: None,
            )

    assert not dest.exists()
    assert not list(tmp_path.glob("*.part"))


def test_rejects_unpinned_url_and_http_by_default(tmp_path: Path):
    dest = tmp_path / "fixture.gguf"
    with pytest.raises(ValueError, match="URL scheme"):
        fm.fetch_pinned_model(
            url=f"http://example.com/resolve/{REV}/fixture.gguf",
            dest=dest,
            expected_rev=REV,
            expected_sha256=PAYLOAD_SHA,
            expected_bytes=PAYLOAD_BYTES,
        )
    with pytest.raises(ValueError, match="pin revision"):
        fm.fetch_pinned_model(
            url="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf",
            dest=dest,
            expected_rev=REV,
            expected_sha256=PAYLOAD_SHA,
            expected_bytes=PAYLOAD_BYTES,
        )


def test_workflow_fixture_cache_contracts():
    expected_key = "model-fixture-v1-${{ env.PINNED_MODEL_REV }}-${{ env.PINNED_MODEL_SHA256 }}"
    specs = [
        ("macos-ci.yml", "macos-native", "refs/heads/main"),
        ("macos-ci.yml", "macos-parity-compare", "refs/heads/main"),
        ("windows-ci.yml", "linux-cpu-golden", "refs/heads/main"),
        ("ci.yml", "native-independence", "refs/heads/main"),
    ]
    for wf_name, job_name, trusted_token in specs:
        data = yaml.safe_load((WORKFLOWS_DIR / wf_name).read_text(encoding="utf-8"))
        job = data["jobs"][job_name]
        steps = job["steps"]
        restore = next(s for s in steps if s.get("id") == "fixture-restore")
        fetch = next(s for s in steps if s.get("id") == "fixture-fetch")
        save = next(s for s in steps if "Save verified model fixture cache" in s.get("name", ""))

        assert restore["with"]["key"] == expected_key, (wf_name, job_name)
        assert "restore-keys" not in restore["with"], (wf_name, job_name)
        assert save["with"]["key"] == expected_key, (wf_name, job_name)
        assert "fetch_pinned_model.py" in fetch["run"]
        assert "curl " not in fetch["run"]
        save_if = str(save.get("if", ""))
        assert "steps.fixture-restore.outputs.cache-hit != 'true'" in save_if
        assert "steps.fixture-fetch.outputs.cache_hit_valid != 'true'" in save_if
        assert trusted_token in save_if

    # Preserve Unicode+space model path in macos-native.
    mci = yaml.safe_load((WORKFLOWS_DIR / "macos-ci.yml").read_text(encoding="utf-8"))
    m_fetch = next(s for s in mci["jobs"]["macos-native"]["steps"] if s.get("id") == "fixture-fetch")
    assert "zwaan café model" in m_fetch["run"]
