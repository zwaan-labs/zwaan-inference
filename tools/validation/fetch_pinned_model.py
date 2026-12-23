#!/usr/bin/env python3
"""Resilient, fail-closed pinned model fixture fetcher for CI validation (stdlib-only).

Guarantees:
- Requires an explicit 40-char pinned revision present in the HTTPS URL.
- Rejects HTTP downgrades (including redirects) on the CLI.
- Uses HTTP/1.1 via stdlib `http`/`urllib` to avoid HTTP/2 stream resets (`curl: (92)`).
- Validates any pre-existing cached fixture (exact byte size + SHA-256) before use;
  corrupt, partial, or mismatched cache entries are deleted and re-fetched cleanly.
- Bounded retries with exponential backoff across transient HTTP, connection,
  timeout, truncated-transfer, and checksum errors.
- Explicit connect/read timeout, per-attempt transfer budget, and total wall-clock budget.
- Atomic download via same-directory temp file + `os.replace`, always cleaning up temp files.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
CHUNK_BYTES = 1 << 20


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https":
            raise urllib.error.URLError(f"refusing non-HTTPS redirect target scheme: {parsed.scheme!r}")
        print(f"FIXTURE_FETCH_REDIRECT: {code} -> {parsed.scheme}://{parsed.netloc}", file=sys.stderr)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _validate_inputs(
    url: str,
    expected_rev: str,
    expected_sha256: str,
    expected_bytes: int,
    *,
    allow_insecure_http: bool,
) -> None:
    parsed = urllib.parse.urlparse(url)
    allowed_schemes = ("https", "http") if allow_insecure_http else ("https",)
    if parsed.scheme not in allowed_schemes or not parsed.netloc:
        raise ValueError(f"unsupported or invalid URL scheme: {url!r}")
    if not HEX40_RE.fullmatch(expected_rev):
        raise ValueError(f"expected-rev must be a 40-char lowercase hex commit SHA, got {expected_rev!r}")
    if f"/{expected_rev}/" not in parsed.path:
        raise ValueError(f"URL path must pin revision '/{expected_rev}/', got {parsed.path!r}")
    if not HEX64_RE.fullmatch(expected_sha256):
        raise ValueError(f"expected-sha256 must be a 64-char lowercase hex digest, got {expected_sha256!r}")
    if expected_bytes <= 0:
        raise ValueError(f"expected-bytes must be > 0, got {expected_bytes}")


def verify_fixture_file(path: Path, expected_sha256: str, expected_bytes: int) -> tuple[bool, str]:
    """Return `(ok, reason)` after checking regular file, exact byte size, and SHA-256."""
    if not path.exists():
        return False, "missing"
    if path.is_symlink() or not path.is_file():
        return False, "not a regular file"
    actual_size = path.stat().st_size
    if actual_size != expected_bytes:
        return False, f"size mismatch (got {actual_size}, expected {expected_bytes})"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_BYTES), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if digest != expected_sha256:
        return False, f"sha256 mismatch (got {digest}, expected {expected_sha256})"
    return True, "ok"


def _compute_backoff(attempt: int, base_delay_s: float, max_delay_s: float, retry_after: str | None) -> float:
    delay = min(max_delay_s, base_delay_s * (2 ** max(0, attempt - 1)))
    if retry_after:
        try:
            ra = float(retry_after.strip())
            if ra > 0:
                delay = min(max_delay_s, max(delay, ra))
        except ValueError:
            pass
    return delay


def _download_attempt(
    url: str,
    dest: Path,
    *,
    expected_sha256: str,
    expected_bytes: int,
    socket_timeout_s: float,
    attempt_deadline: float,
    opener: urllib.request.OpenerDirector,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "zwaan-ci-fixture-fetcher/1",
            "Accept-Encoding": "identity",
            "Connection": "close",
        },
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    h = hashlib.sha256()
    written = 0
    try:
        with os.fdopen(fd, "wb") as out:
            remaining = attempt_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("attempt time budget exhausted before connect")
            eff_timeout = max(0.1, min(socket_timeout_s, remaining))
            with opener.open(req, timeout=eff_timeout) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise urllib.error.HTTPError(url, status, f"unexpected HTTP status {status}", resp.headers, None)
                cl_hdr = resp.headers.get("Content-Length") if resp.headers else None
                if cl_hdr is not None:
                    try:
                        cl_val = int(cl_hdr.strip())
                    except ValueError as exc:
                        raise RuntimeError(f"invalid Content-Length header: {cl_hdr!r}") from exc
                    if cl_val != expected_bytes:
                        raise RuntimeError(f"Content-Length mismatch (got {cl_val}, expected {expected_bytes})")
                while True:
                    if time.monotonic() >= attempt_deadline:
                        raise TimeoutError("attempt transfer time budget exceeded")
                    chunk = resp.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
                    written += len(chunk)
                    if written > expected_bytes:
                        raise RuntimeError(f"response exceeded expected byte count ({expected_bytes})")
            out.flush()
            os.fsync(out.fileno())
        if written != expected_bytes:
            raise RuntimeError(f"truncated transfer (got {written} bytes, expected {expected_bytes})")
        digest = h.hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(f"downloaded sha256 mismatch (got {digest}, expected {expected_sha256})")
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def fetch_pinned_model(
    *,
    url: str,
    dest: Path,
    expected_rev: str,
    expected_sha256: str,
    expected_bytes: int,
    cache_path: Path | None = None,
    max_attempts: int = 5,
    base_delay_s: float = 2.0,
    max_delay_s: float = 30.0,
    socket_timeout_s: float = 70.0,
    max_attempt_seconds: float = 180.0,
    max_total_seconds: float = 540.0,
    allow_insecure_http: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[bool, int]:
    """Ensure verified fixture exists at `dest`. Return `(cache_hit_valid, attempts_used)`."""
    _validate_inputs(
        url,
        expected_rev,
        expected_sha256,
        expected_bytes,
        allow_insecure_http=allow_insecure_http,
    )
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    if socket_timeout_s <= 0 or max_attempt_seconds <= 0 or max_total_seconds <= 0:
        raise ValueError("time budgets must be > 0")

    target_cache = cache_path or dest
    if target_cache.exists() or target_cache.is_symlink():
        ok, reason = verify_fixture_file(target_cache, expected_sha256, expected_bytes)
        if ok:
            if target_cache.resolve() != dest.resolve():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target_cache, dest)
                ok_dest, reason_dest = verify_fixture_file(dest, expected_sha256, expected_bytes)
                if not ok_dest:
                    dest.unlink(missing_ok=True)
                    raise RuntimeError(f"copied fixture failed verification: {reason_dest}")
            print(f"FIXTURE_CACHE_HIT_VALID: {target_cache} ({expected_bytes} bytes, sha256={expected_sha256})")
            return True, 0
        print(f"FIXTURE_CACHE_REJECT: removing invalid cached fixture {target_cache}: {reason}", file=sys.stderr)
        try:
            target_cache.unlink()
        except OSError:
            pass

    handlers = [] if allow_insecure_http else [_HttpsOnlyRedirectHandler()]
    opener = urllib.request.build_opener(*handlers)
    overall_deadline = time.monotonic() + max_total_seconds
    last_err: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        remaining_total = overall_deadline - time.monotonic()
        if remaining_total <= 0:
            last_err = TimeoutError(f"overall time budget ({max_total_seconds}s) exhausted before attempt {attempt}")
            break
        attempt_deadline = time.monotonic() + min(max_attempt_seconds, remaining_total)
        t0 = time.monotonic()
        try:
            _download_attempt(
                url,
                target_cache,
                expected_sha256=expected_sha256,
                expected_bytes=expected_bytes,
                socket_timeout_s=socket_timeout_s,
                attempt_deadline=attempt_deadline,
                opener=opener,
            )
            elapsed = time.monotonic() - t0
            if target_cache.resolve() != dest.resolve():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target_cache, dest)
                ok_dest, reason_dest = verify_fixture_file(dest, expected_sha256, expected_bytes)
                if not ok_dest:
                    dest.unlink(missing_ok=True)
                    raise RuntimeError(f"copied fixture failed verification: {reason_dest}")
            print(
                f"FIXTURE_FETCH_OK: {target_cache} ({expected_bytes} bytes, "
                f"sha256={expected_sha256}, attempt={attempt}/{max_attempts}, elapsed_s={elapsed:.2f})"
            )
            return False, attempt
        except Exception as exc:  # noqa: BLE001 — retry-all-errors with bounded attempts and total deadline
            last_err = exc
            elapsed = time.monotonic() - t0
            retry_after = exc.headers.get("Retry-After") if isinstance(exc, urllib.error.HTTPError) and exc.headers else None
            print(
                f"FIXTURE_FETCH_RETRY: attempt={attempt}/{max_attempts} elapsed_s={elapsed:.2f} error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            if attempt >= max_attempts:
                break
            delay = _compute_backoff(attempt, base_delay_s, max_delay_s, retry_after)
            remaining_after = overall_deadline - time.monotonic()
            if remaining_after <= 0:
                last_err = TimeoutError(f"overall time budget ({max_total_seconds}s) exhausted after attempt {attempt}: {exc}")
                break
            sleep_s = min(delay, remaining_after)
            print(f"FIXTURE_FETCH_BACKOFF: sleeping {sleep_s:.2f}s before attempt {attempt + 1}", file=sys.stderr)
            sleep_fn(sleep_s)

    raise RuntimeError(f"failed to acquire verified fixture after {max_attempts} max attempts: {last_err}") from last_err


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-path", type=Path, default=None)
    ap.add_argument("--expected-rev", required=True)
    ap.add_argument("--expected-sha256", required=True)
    ap.add_argument("--expected-bytes", type=int, required=True)
    ap.add_argument("--max-attempts", type=int, default=5)
    ap.add_argument("--base-delay-s", type=float, default=2.0)
    ap.add_argument("--max-delay-s", type=float, default=30.0)
    ap.add_argument("--socket-timeout-s", type=float, default=70.0)
    ap.add_argument("--max-attempt-seconds", type=float, default=180.0)
    ap.add_argument("--max-total-seconds", type=float, default=540.0)
    ap.add_argument("--github-output", action="store_true")
    args = ap.parse_args(argv)

    cache_hit_valid, _ = fetch_pinned_model(
        url=args.url,
        dest=args.out,
        cache_path=args.cache_path,
        expected_rev=args.expected_rev,
        expected_sha256=args.expected_sha256,
        expected_bytes=args.expected_bytes,
        max_attempts=args.max_attempts,
        base_delay_s=args.base_delay_s,
        max_delay_s=args.max_delay_s,
        socket_timeout_s=args.socket_timeout_s,
        max_attempt_seconds=args.max_attempt_seconds,
        max_total_seconds=args.max_total_seconds,
    )
    if args.github_output and os.environ.get("GITHUB_OUTPUT"):
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as f:
            f.write(f"cache_hit_valid={'true' if cache_hit_valid else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
