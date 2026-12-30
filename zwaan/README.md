# `zwaan/` — Zero-Dependency Python SDK

## Responsibility

Provides the stdlib-only Python API and CLI launchers bundled in the `zwaan-inference` package (`pyproject.toml`, `dependencies = []`):

- In-process native execution (`NativeEngine`) via `ctypes` over the frozen C99 ABI.
- HTTP/SSE client (`ZwaanClient`) targeting a running `zwaand` daemon.
- Entry-point wrappers exposing the bundled `zwaan` and `zwaand` Rust binaries.

## Main Submodules

- **`__init__.py`** — Public package exports and version (`0.1.1a1`).
- **`native.py`** — High-level `NativeEngine`, model/context lifecycle, and `SamplingParams`.
- **`_native_abi.py`** — `ctypes` bindings for [`include/zwaan_engine.h`](../include/zwaan_engine.h).
- **`_ext_ffi.py`** — Optional `ctypes` bindings for `libzwaan_native_ext`.
- **`_native_loader.py`** — Shared library discovery and disjoint CUDA plugin loader (`zwaan_cuda/_lib/libggml-cuda.so`).
- **`client.py`** — Stdlib-only HTTP/SSE client (`ZwaanClient`) for `/v1/*` and `/api/*`.
- **`_cli.py`** — Console script entry points (`zwaan`, `zwaand`).

## Relationships

- Wraps [`../include/`](../include/README.md) C99 ABI implemented by [`../engine/`](../engine/README.md).
- Talks over HTTP/SSE to `zwaand` built from [`../rust/`](../rust/README.md).
- On unsupported platforms (sdist install), only pure-Python `ZwaanClient` is available without prebuilt native binaries.

## Install & Test

```bash
python3 -m pip install --no-build-isolation --no-deps -e .
python3 -m pytest -q tests/test_python_client.py tests/test_import_hygiene.py tests/test_ext_ffi.py
```

## Documentation Links

- [API Reference Hub](../docs/api/README.md)
- [Getting Started Quickstart](../docs/getting-started/quickstart.md)
- [CLI, Python, ABI & HTTP Reference](../docs/guides/cli-python-http-reference.md)
- [PyPI Package Notes](../docs/packaging/pypi-readme.md)
