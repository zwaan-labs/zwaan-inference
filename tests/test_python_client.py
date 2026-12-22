"""Tests for the thin zero-dependency Python `ZwaanClient` SDK."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from zwaan import ZwaanClient, ZwaanClientError

REPO = Path(__file__).resolve().parent.parent


def test_zwaan_client_imports_without_heavy_dependencies():
    code = (
        "import sys; import zwaan; "
        "from zwaan import ZwaanClient; "
        "banned = {'fastapi', 'uvicorn', 'pydantic', 'numpy', 'torch', 'httpx'}; "
        "leaked = banned.intersection(sys.modules); "
        "assert not leaked, f'Unexpected runtime deps loaded: {leaked}'"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_zwaan_client_json_and_sse_streaming():
    seen_auth: list[str] = []
    seen_payloads: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            seen_auth.append(self.headers.get("Authorization", ""))
            if self.path == "/health":
                body = json.dumps({"status": "ok", "service": "zwaand"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/models":
                body = json.dumps({"models": [{"name": "gemma4", "path": "/m.gguf"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            seen_payloads.append(json.loads(raw.decode("utf-8")))
            if self.path == "/api/chat":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'event: meta\ndata: {"moe_top_k":2,"lora":"kat"}\n\n')
                self.wfile.write(b'event: token\ndata: {"text":"Merhaba"}\n\n')
                self.wfile.write(b'event: done\ndata: {"tok_s":48.1}\n\n')
            elif self.path == "/api/chat/stop":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true,"stopped":false}')
            else:
                self.send_response(429)
                self.end_headers()
                self.wfile.write(b'{"error":"queue_full"}')

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = ZwaanClient(f"http://127.0.0.1:{port}", api_token="secret_token_123456")
        assert client.health()["service"] == "zwaand"
        assert client.models()[0]["name"] == "gemma4"
        assert seen_auth[0] == "Bearer secret_token_123456"

        events = list(
            client.chat_stream(
                [{"role": "user", "content": "hi"}],
                routing="fast",
                lora_id=0,
            )
        )
        assert [e.event for e in events] == ["meta", "token", "done"]
        assert events[1].data["text"] == "Merhaba"
        assert seen_payloads[0]["lora_id"] == 0
        assert client.stop()["ok"] is True

        with pytest.raises(ZwaanClientError) as exc_info:
            client.reset_profile()
        assert exc_info.value.status_code == 429
    finally:
        srv.shutdown()
        srv.server_close()


def test_native_bindings_import_and_missing_library_error(monkeypatch):
    from zwaan import NativeEngine, NativeEngineError, native_library_path
    from zwaan.native import _discover_cuda_runtime_dirs
    import zwaan._cli as zwaan_cli

    assert callable(zwaan_cli.run_zwaan)
    assert callable(zwaan_cli.run_zwaand)
    assert isinstance(_discover_cuda_runtime_dirs(), list)

    monkeypatch.delenv("ZWAAN_NATIVE_ENGINE_LIB", raising=False)
    monkeypatch.setenv("ARGUS_NATIVE_ENGINE_LIB", "/legacy/should_be_ignored.so")
    assert native_library_path() != Path("/legacy/should_be_ignored.so")
    assert native_library_path("/nonexistent/libzwaan_native_engine.so") == Path(
        "/nonexistent/libzwaan_native_engine.so"
    )

    with pytest.raises(NativeEngineError) as exc_info:
        NativeEngine(library_path="/nonexistent/libzwaan_native_engine.so")
    import os
    import platform
    if os.name == "nt":
        expected_lib = "zwaan_native_engine.dll"
    elif platform.system() == "Darwin":
        expected_lib = "libzwaan_native_engine.dylib"
    else:
        expected_lib = "libzwaan_native_engine.so"
    assert f"Unable to load {expected_lib}" in str(exc_info.value)
