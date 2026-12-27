#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate a deterministic static PEP 503 Simple Repository index (#41).

Pure Python 3 stdlib only. Produces `index.html` and `<normalized>/index.html`
with `#sha256=<digest>` fragments and zero timestamps so generated indexes are
byte-for-byte reproducible for `--extra-index-url` or GitHub Pages hosting.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import re
import sys
import tempfile
from pathlib import Path
from typing import Mapping

_SDIST_SUFFIXES = (".tar.gz", ".zip")


def normalize_name(name: str) -> str:
    """Normalize a Python distribution name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def extract_dist_name(filename: str) -> str:
    """Extract normalized PEP 503 distribution name from a wheel or sdist filename."""
    if filename.endswith(".whl"):
        parts = filename[:-4].split("-")
        if len(parts) < 5:
            raise ValueError(f"Invalid wheel filename: {filename}")
        return normalize_name(parts[0])
    for suffix in _SDIST_SUFFIXES:
        if filename.endswith(suffix):
            stem = filename[: -len(suffix)]
            m = re.match(r"^(?P<name>.+?)-\d", stem)
            if not m:
                raise ValueError(f"Invalid sdist filename: {filename}")
            return normalize_name(m.group("name"))
    raise ValueError(f"Unsupported distribution artifact: {filename}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_artifacts(dist_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """Scan `dist_dir` for `.whl`, `.tar.gz`, and `.zip` artifacts with SHA-256 digests."""
    if not dist_dir.is_dir():
        raise FileNotFoundError(f"Distribution directory does not exist: {dist_dir}")
    grouped: dict[str, list[tuple[str, str]]] = {}
    for entry in sorted(dist_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        if not (entry.name.endswith(".whl") or entry.name.endswith(_SDIST_SUFFIXES)):
            continue
        pkg = extract_dist_name(entry.name)
        grouped.setdefault(pkg, []).append((entry.name, _sha256_file(entry)))
    for pkg in grouped:
        grouped[pkg].sort(key=lambda item: item[0])
    return dict(sorted(grouped.items()))


def render_pep503_files(
    grouped: Mapping[str, list[tuple[str, str]]],
    *,
    base_url: str = "../",
) -> dict[str, str]:
    """Render deterministic PEP 503 root and per-package HTML pages."""
    prefix = base_url if not base_url or base_url.endswith("/") else f"{base_url}/"
    files: dict[str, str] = {}

    root_links = [
        f'    <a href="{html.escape(pkg, quote=True)}/">{html.escape(pkg)}</a>'
        for pkg in sorted(grouped)
    ]
    files["index.html"] = "\n".join(
        [
            "<!DOCTYPE html>",
            "<html>",
            "  <head>",
            '    <meta name="pypi:repository-version" content="1.1">',
            "    <title>Simple Index</title>",
            "  </head>",
            "  <body>",
            *root_links,
            "  </body>",
            "</html>",
            "",
        ]
    )

    for pkg, items in sorted(grouped.items()):
        links = [
            f'    <a href="{html.escape(prefix + fname, quote=True)}#sha256={digest}">{html.escape(fname)}</a>'
            for fname, digest in sorted(items, key=lambda item: item[0])
        ]
        files[f"{pkg}/index.html"] = "\n".join(
            [
                "<!DOCTYPE html>",
                "<html>",
                "  <head>",
                '    <meta name="pypi:repository-version" content="1.1">',
                f"    <title>Links for {html.escape(pkg)}</title>",
                "  </head>",
                "  <body>",
                f"    <h1>Links for {html.escape(pkg)}</h1>",
                *links,
                "  </body>",
                "</html>",
                "",
            ]
        )
    return files


def write_or_check_index(out_dir: Path, files: Mapping[str, str], *, check: bool = False) -> int:
    """Write rendered HTML files, or return 1 if `--check` detects drift."""
    if check:
        drift: list[str] = []
        for rel, expected in sorted(files.items()):
            target = out_dir / rel
            if not target.is_file() or target.read_text(encoding="utf-8") != expected:
                drift.append(rel)
        if drift:
            print(f"PEP 503 index drift detected: {drift}", file=sys.stderr)
            return 1
        print(f"PEP 503 index check PASS ({len(files)} files)")
        return 0

    for rel, content in sorted(files.items()):
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print(f"Generated PEP 503 index ({len(files)} files) in {out_dir}")
    return 0


def _self_test() -> int:
    assert normalize_name("Zwaan_Inference.CUDA") == "zwaan-inference-cuda"
    assert extract_dist_name("zwaan_inference-0.1.0b5-py3-none-manylinux_2_28_x86_64.whl") == "zwaan-inference"
    assert extract_dist_name("zwaan_inference_cuda-0.1.0b5-py3-none-manylinux_2_28_x86_64.whl") == "zwaan-inference-cuda"
    assert extract_dist_name("zwaan_inference-0.1.0b5.tar.gz") == "zwaan-inference"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dist = root / "dist"
        out = root / "simple"
        dist.mkdir()
        (dist / "zwaan_inference-0.1.0b5.tar.gz").write_bytes(b"sdist-bytes")
        (dist / "zwaan_inference-0.1.0b5-py3-none-linux_x86_64.whl").write_bytes(b"wheel-bytes")
        (dist / "zwaan_inference_cuda-0.1.0b5-py3-none-linux_x86_64.whl").write_bytes(b"cuda-bytes")

        grouped = collect_artifacts(dist)
        rendered_a = render_pep503_files(grouped, base_url="https://example.invalid/files")
        rendered_b = render_pep503_files(grouped, base_url="https://example.invalid/files")
        assert rendered_a == rendered_b
        assert 'href="zwaan-inference/"' in rendered_a["index.html"]
        assert 'href="zwaan-inference-cuda/"' in rendered_a["index.html"]
        assert "#sha256=" in rendered_a["zwaan-inference/index.html"]
        assert "https://example.invalid/files/zwaan_inference-0.1.0b5.tar.gz#sha256=" in rendered_a["zwaan-inference/index.html"]
        assert write_or_check_index(out, rendered_a, check=False) == 0
        assert write_or_check_index(out, rendered_a, check=True) == 0
        (out / "index.html").write_text("drift\n", encoding="utf-8")
        assert write_or_check_index(out, rendered_a, check=True) == 1
    print("generate_pep503_index self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, help="Directory containing .whl / .tar.gz / .zip artifacts")
    parser.add_argument("--out-dir", type=Path, help="Output directory for static PEP 503 HTML index")
    parser.add_argument("--base-url", default="../", help="Base URL prefix for artifact links (default: ../)")
    parser.add_argument("--check", action="store_true", help="Fail with exit 1 if --out-dir differs from rendered output")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = parser.parse_args()
    if args.self_test:
        return _self_test()
    if not args.dist_dir or not args.out_dir:
        parser.error("--dist-dir and --out-dir are required unless --self-test is passed")
    grouped = collect_artifacts(args.dist_dir)
    if not grouped:
        print(f"No distribution artifacts found in {args.dist_dir}", file=sys.stderr)
        return 1
    files = render_pep503_files(grouped, base_url=args.base_url)
    return write_or_check_index(args.out_dir, files, check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
