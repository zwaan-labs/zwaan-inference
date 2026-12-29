# AGENTS.md — Coding Agent Instructions for Zwaan Inference

This file provides concise, repository-specific rules for automated coding agents working on **Zwaan Inference**. Follow [`AI_POLICY.md`](AI_POLICY.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md) alongside these operational constraints.

## 1. Architecture Boundaries

- **Rust Control Plane (`rust/crates/`):** Hardware discovery, GGUF layout inspection, dynamic VRAM/RAM/PSI admission planning, CLI (`zwaan`), OpenAI-compatible HTTP/SSE daemon (`zwaand`), and safe RAII FFI bindings (`Send + !Sync`).
- **Public C99 ABI (`include/zwaan_engine.h`):** Backend-independent C99 header (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `47` `zwaan_*` symbols). **Never** leak `llama_*` or `ggml_*` types into `include/zwaan_engine.h`. Keep C ABI version / SONAME (`1.0.0`) strictly decoupled from product release versions (`0.1.0-beta.5` line).
- **Native Zero-`libllama` Engine (`engine/`):** `libzwaan_native_{core,runtime,engine}.so` (GGUF loader, `ZwaanBufferPool`, `ResidencyController`, contiguous KV cache, BPE tokenizer, Qwen2 dense execution directly over isolated `libggml` via `engine/cmake/ggml_substrate`). **Zero `libllama` compile, link, or runtime dependency** in native-only builds (`-DZWAAN_BUILD_REFERENCE=OFF`).
- **Temporary Reference Backend (`integrations/llama.cpp/`, `argus_cache/csrc/`):** Optional transition adapter against pinned `llama.cpp` revision `1579b02545274244eb159d204218d8dfab37baf0`. Never rename or mechanically rewrite `integrations/llama.cpp/argus.patch`. Scheduled for retirement under the [Permanent Legacy Retirement Policy](docs/architecture/zwaan-legacy-retirement-policy.md): never introduce new `ARGUS_*` compatibility layers or shims in new development.
- **Python Package (`zwaan/`, `tools/packaging/build_native_wheel.py`):** Zero third-party Python runtime dependencies (`dependencies = []`). Base CPU wheel (`zwaan-inference`) owns `zwaan/`; separate CUDA plugin wheel (`zwaan-inference-cuda`) owns `zwaan_cuda/` with zero file overlap and zero redistributed NVIDIA proprietary binaries.

## 2. Repository Structure

- `include/` — Public C99 ABI header (`zwaan_engine.h`).
- `engine/` — Independent C++17 native engine + `cmake/ggml_substrate/` wrapper.
- `rust/` — Rust workspace (`zwaan-core`, `zwaan-cli` -> `zwaan`, `zwaand` -> `zwaand`).
- `zwaan/` — Python `NativeEngine` (`ctypes`), `ZwaanClient` (stdlib HTTP/SSE), CLI entry points.
- `tools/` — Packaging (`packaging/build_native_wheel.py`), differential diagnostics (`diff_diag/`), benchmarks (`bench/`), GitHub config (`github/`).
- `tests/` — Python hygiene/SDK/CI/PR-policy tests and C/C++ ABI/loader tests (`tests/cpp/`).
- `docs/` — Architecture, installation, release notes, and immutable historical measurements (`docs/measurements/`).
- `docs/architecture/windows-compatibility-matrix.md` — Native Windows x86_64 compatibility matrix (`Z4.4`).
- `docs/installation/windows.md` — Windows x86_64 MSVC/CMake/Ninja/CUDA build & release workflow guide.

## 3. Build and Test Commands

```bash
# Rust format, strict lint, workspace tests, and release binaries
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace
cargo build --manifest-path rust/Cargo.toml --release --bins

# Python hygiene, SDK, CI workflow, and PR policy tests
python3 -m pytest -q tests/test_import_hygiene.py tests/test_python_client.py tests/test_ci_workflows.py tests/test_pr_policy.py

# Strict C99 public header compile check
cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi

# Standalone native-only engine build (requires isolated libggml build in $GGML_BUILD/bin)
cmake -S engine -B build-native -DCMAKE_BUILD_TYPE=Release \
  -DZWAAN_BUILD_REFERENCE=OFF -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF \
  -DZWAAN_GGML_INCLUDE_DIR="$GGML_SRC/include" -DZWAAN_GGML_LIB_DIR="$GGML_BUILD/bin" \
  -DZWAAN_OUTPUT_DIR="$PWD/build-native/out"
cmake --build build-native -j"$(nproc)"
```

## 3b. Windows x86_64 Commands (MSVC + Ninja)

```powershell
# Strict C99 header compile check (from x64 Native Tools prompt / vcvars64.bat)
cl /nologo /W4 /WX /TC /Iinclude tests\cpp\test_zwaan_c99_abi.c /Fe:test_zwaan_c99_abi.exe

# GPU-impact classification (conservative fail-closed)
python tools\validation\classify_gpu_impact.py --base origin/main

# Maintainer physical GPU validation (quick / full / changed)
powershell -ExecutionPolicy Bypass -File tools\validation\validate-windows-gpu.ps1 -Profile quick
```

## 4. Coding, Minimal Diff, and Comment Standards

- Keep diffs minimal and scoped to the task; avoid unrelated refactors, formatting churn, speculative abstractions, or unnecessary dependencies.
- Reuse existing helpers across `rust/`, `engine/`, and `zwaan/`.
- Write concise English comments explaining *why*, invariants, edge cases, `SAFETY` contracts, CUDA stream/event synchronization, and memory ownership. Never leave prompt artifacts, chat debris, emojis, or obvious restatements.
- Never alter historical benchmark logs/JSONs in `docs/measurements/**` unless explicitly requested.

## 5. Hardware Discovery, Memory Ownership, and Correctness

- **Dynamic discovery only:** Never hardcode GPU device indices, vendor/model names, or static VRAM constants. Reconcile requested placement against live discovered engine capabilities (`caps.backend_name`, `discover_devices()`).
- **Explicit ownership:** Separate immutable shared model weights from mutable per-context state (`ZwaanBufferPool`, `NativeKvCache`). Synchronize streams/events before buffer reuse; ensure mid-prefill cancellation rolls back state or marks the context invalid cleanly.
- **Correctness before speed:** Never accept or report a performance optimization without matching correctness verification. Keep `Q4_0` KV cache experimental (never default on native).

## 6. Verification & Performance Reporting Rules

- **Never report unverified results as passing.** Distinguish empirically verified outputs (`VERIFIED`) from unexecuted paths (`NOT TESTED`).
- Follow [`docs/architecture/compatibility-expansion-policy.md`](docs/architecture/compatibility-expansion-policy.md) (`#60`) and [`docs/architecture/compatibility-registry.json`](docs/architecture/compatibility-registry.json) for architecture/quantization/tokenizer wave taxonomy and fail-closed support promotion. Keep the GGML compute substrate (`1579b02545274244eb159d204218d8dfab37baf0`) unmodified with zero GGML patches (the interim `pr33386` CPU patch was removed in Z10-Final Wave 1.1; never introduce new GGML patches).
- Separate cold (dropped page cache) and warm (RAM-resident) benchmarks. Always disclose model, quantization, context, KV dtype, backend, hardware, comparison revision, and outliers.
- Never weaken, skip, or delete existing tests solely to pass CI.

## 7. Git and Release Safety

Without **explicit human approval**, coding agents MUST NOT:

- Merge into `main` or push directly to `main`.
- Force-push, rebase shared history, delete tags/releases, or run destructive git commands (`reset --hard`, `clean -fd` on tracked/user data).
- Create git tags, publish GitHub Releases, publish to PyPI or `crates.io`, activate repository rulesets, or post to external communities/PRs/issues.
- Read, print, or commit secrets, tokens, or local credentials.
