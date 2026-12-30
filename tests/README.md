# `tests/` — Verification Suites

## Responsibility

Holds Zwaan Inference's Python unit/hygiene tests, C99 ABI compile/load checks, and native C++ unit, concurrency, sanitizer, and parity tests.

## Main Submodules

- **`cpp/`** — C++17 native engine tests (`CMakeLists.txt` registers targets when `-DZWAAN_BUILD_TESTS=ON`): loader, buffer pool, paged KV, `ExpertCache`, GLM elastic/ownership, speculative framework, architectures, tokenizer, sampling, and C99 ABI tests (`test_zwaan_c99_abi.c`, `test_zwaan_ext_c99_abi.c`).
- **`test_*.py`** — Python packaging, SDK, compatibility registry, CI workflow invariants, GPU-impact classifier, PR policy, triage, and native integration tests (`test_compatibility_registry.py`, `test_import_hygiene.py`, `test_ci_workflows.py`, `test_gpu_impact.py`, `test_pr_policy.py`, `test_python_client.py`, `test_ext_ffi.py`, `test_native_z1.py`, `test_native_z2.py`).
- **`test_native_libargus.py`** — Legacy reference adapter test suite (excluded from native-only source distributions).

## Relationships

- Tests [`../engine/`](../engine/README.md), [`../include/`](../include/README.md), [`../zwaan/`](../zwaan/README.md), and workflow/tooling invariants in `.github/workflows/` and `tools/`.
- Rust workspace unit/integration tests live inside [`../rust/`](../rust/README.md).

## Running Tests

```bash
# Python hygiene, registry, CI, and SDK suites
python3 -m pytest -q tests/test_compatibility_registry.py tests/test_import_hygiene.py tests/test_ci_workflows.py tests/test_gpu_impact.py tests/test_pr_policy.py tests/test_python_client.py

# Strict C99 ABI header check
cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi
/tmp/test_zwaan_c99_abi
```

## Documentation Links

- [Testing Guide](../docs/development/testing.md)
- [Development & Contributing](../docs/development/README.md)
- [`engine/README.md`](../engine/README.md)
