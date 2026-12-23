# Zwaan Inference — macOS Compatibility Matrix (`Z4.5`)

> **Status:** Experimental — Automated GitHub Actions builds and CPU runtime validation verified on `macos-15` (Apple Silicon `arm64`) and `macos-15-intel` (`x86_64`) in workflow run [`51020826225`](https://github.com/zwaan-labs/zwaan-inference/actions/runs/51020826225) (`3246248`). **The maintainer does not have access to physical Mac hardware.** Metal GPU inference remains **`EXPERIMENTAL` / `NOT_TESTED`** at runtime until community validation reports on physical Apple Silicon / Intel Macs are received.
> **Baseline:** `v0.1.0-beta.2` (`main` at `61d907d`)
> **Branch:** `sprint/z4.5-macos-support` (Draft PR `#70`, tracking issue `#67`)
> **Target Release:** `v0.1.0-beta.3` (C99 ABI version remains `1u`, `47` symbols)
> **Pinned Upstream Substrate:** `llama.cpp` / `ggml` revision `1579b02545274244eb159d204218d8dfab37baf0`
> **Pinned Validation Model:** `Qwen/Qwen2.5-0.5B-Instruct-GGUF` rev `9217f5db79a29953eb74d5343926648285ec7e67` (`qwen2.5-0.5b-instruct-q4_0.gguf`, `428730208` bytes, SHA256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`)

## Summary

This matrix audits every platform-sensitive subsystem of Zwaan Inference for native macOS (`arm64` and `x86_64`) compatibility, documents the pinned upstream `ggml-metal` behavior and hosted-runner paravirtual Metal probe findings, records verified cross-platform CPU numerical parity, and tracks the Apple Silicon unified-memory discovery foundation — **without** starting Z5 adaptive planning or duplicating the native inference core.

Status definitions:
- **`VERIFIED`**: Compiled and empirically tested on matching architecture hosted CI runner (**not** physical Mac hardware).
- **`IMPLEMENTED_UNVERIFIED`**: Code path implemented and compiled; matching physical-hardware runtime scenario not yet exercised.
- **`PARTIAL`**: Works with disclosed scope limitations.
- **`EXPERIMENTAL`**: Compiled/integrated behind explicit opt-in or disclosure; lacks verified GPU runtime execution.
- **`NOT_TESTED`**: No runtime execution evidence (e.g., Metal GPU inference on physical Apple Silicon / Intel Mac).
- **`MISSING`**: Not yet implemented (intentionally out of scope for Z4.5).
- **`UNSUPPORTED`**: Not available on macOS by platform design.

## 1. Component Capability Audit

| Area | File(s) | macOS Implementation / Behavior | Status |
| --- | --- | --- | --- |
| **GGUF File Access & mmap** | `engine/src/zwaan_gguf_loader.cpp`, `engine/include_internal/zwaan_platform.h` | Portable POSIX `open`, `fstat`, `pread_exact`, `mmap`/`munmap`, `posix_madvise` (no `posix_fadvise` on Darwin); Unicode + whitespace paths verified via `test_posix_platform` and live model test | **`VERIFIED`** (hosted CI) |
| **Memory Allocation & Alignment** | `engine/src/zwaan_buffer_pool.cpp`, `engine/src/zwaan_gguf_loader.cpp` | Standard aligned POSIX allocation; ARM64 NEON-only `is_neon_only()` guard falls back from `cpu_repack` to `mmap` on Q5_K (no Q5_K un-repacker) | **`VERIFIED`** (hosted CI) |
| **Residency & Process Memory** | `engine/src/zwaan_residency.cpp`, `engine/include_internal/zwaan_platform.h` | `MADV_FREE` on macOS, `mincore` (`char*` + `MINCORE_INCORE`), `mach_task_basic_info` / `getrusage` (`ru_maxrss` normalized bytes→KiB) | **`VERIFIED`** (hosted CI) |
| **Host Memory & Pressure Telemetry** | `engine/include_internal/zwaan_admission.h`, `rust/crates/zwaan-core/src/telemetry.rs` | `sysctlbyname("hw.memsize")` + `host_statistics64(HOST_VM_INFO64)` (`avail_is_estimated=true`) + `kern.memorystatus_vm_pressure_level` (`1=normal`, `2=warn`, `4=critical`); Linux PSI/cgroup reported unavailable | **`VERIFIED`** (hosted CI) |
| **Apple Silicon Unified Memory Foundation** | `engine/include_internal/zwaan_backend.h`, `engine/include_internal/zwaan_platform.h` | `is_apple_silicon_host()` (`hw.optional.arm64`) + `zwaan_backend_dev_is_metal()` (checks `ggml_backend_reg_name` `"Metal"` and device name `"MTL*"` / `"Metal*"`) classifies Apple Silicon Metal as `integrated_uma` (`is_uma = true`); verified on hosted `macos-15`: `5010800640` B (~4.67 GiB advisory `recommendedMaxWorkingSetSize`) vs `7516192768` B (7.0 GiB total RAM), never double-counted | **`VERIFIED`** (discovery on hosted CI; physical GPU **`NOT_TESTED`**) |
| **Dynamic Library Loading & RPATH** | `engine/CMakeLists.txt`, `engine/include_internal/zwaan_qwen2_runner.h` | `@rpath` / `@loader_path`, `MACOSX_RPATH ON`, no `-Wl,--allow-shlib-undefined`; CMake `SHARED` libs emit `.dylib`, `MODULE` backend plugins emit `.so` (`libggml-cpu.so`, `libggml-blas.so`, `libggml-metal.so`); `ZWAAN_DISABLE_METAL=1` skips Metal plugin scan | **`VERIFIED`** (hosted CI) |
| **Explicit Backend Selection (Fail-Closed)** | `engine/src/zwaan_native_abi_lifecycle.cpp`, `engine/src/zwaan_qwen2_runner.cpp` | `ZWAAN_DEVICE_BACKEND` (case-insensitive, normalized via `zwaan_parse_backend_request`) and `ZWAAN_DEVICE_PCI_BUS_ID` / `pci_bus_id` fail closed; verified refusal (`ZWAAN_STATUS_UNSUPPORTED`) when Metal lacks requested capability (`FlashAttention` rejected by `ggml-metal-device.m:1849` `has_simdgroup_mm == false`, not `GGML_PREC_F32`; `macos-15-intel` reports `spdisplays_metal2`, `macos-15` `arm64` reports `metal_displays: []`) — zero silent CPU fallback | **`VERIFIED`** (fail-closed) |
| **C99 Public ABI (`1u`, 47 symbols)** | `include/zwaan_engine.h`, `tests/cpp/test_zwaan_c99_abi.c` | Strict C99 compile check (`clang -std=c99 -Wall -Wextra -Werror`) + exact 47-symbol export check; zero `llama_*`/`ggml_*`/`argus_*` leakage | **`VERIFIED`** (hosted CI) |
| **Rust Core, CLI (`zwaan`) & Daemon (`zwaand`)** | `rust/crates/zwaan-core/`, `zwaan-cli/`, `zwaand/` | Target-gated `libc` for `sysctlbyname`, `.dylib` FFI discovery, `DYLD_LIBRARY_PATH`, `ps -p {pid} -o command=` orphan cleanup, `metal` in `DEVICE_MODES`, macOS `doctor` reporting | **`VERIFIED`** (hosted CI) |
| **Python Bindings & Native Discovery** | `zwaan/native.py`, `zwaan/_cli.py`, `tools/validation/run.py` | `.dylib` discovery, `_METAL_PLUGIN_NAMES` (`.so`/`.dylib`), `dyld` check in `mapped_libraries()`, `ru_maxrss` bytes→KiB normalization, `void` `restype` for both `zwaan_context_cancel` and `zwaan_context_reset_cancel` | **`VERIFIED`** (CPU hosted CI) |
| **Process Management & Shared Memory** | `rust/crates/zwaand/src/supervisor.rs`, `lock.rs` | POSIX `flock` + `tokio::signal::unix` + `ps` orphan verification | **`VERIFIED`** (hosted CI) |
| **Compiler-Specific SIMD Assumptions** | `engine/cmake/ggml_substrate/CMakeLists.txt`, `.github/workflows/macos-ci.yml` | ARM64 uses NEON (`-DGGML_NATIVE=OFF`); Intel `x86_64` builds portable AVX2 (`-DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF`) | **`VERIFIED`** (hosted CI) |
| **GGML CPU & Accelerate BLAS** | `engine/cmake/ggml_substrate/CMakeLists.txt` | `libggml-cpu.so` + auto-detected Apple `Accelerate.framework` (`libggml-blas.so`); zero `libllama` | **`VERIFIED`** (hosted CI) |
| **GGML Metal Backend** | `engine/cmake/ggml_substrate/CMakeLists.txt`, `zwaan_backend.h` | Compiles cleanly with `GGML_METAL=ON`, `GGML_METAL_EMBED_LIBRARY=ON` (embedded shaders, zero external `.metallib`); `MTL0` device discovery verified on hosted runners (`macos-15` `integrated_uma`, `macos-15-intel` `discrete_gpu`); inference failed closed on `FlashAttention` (`has_simdgroup_mm == false` at `ggml-metal-device.m:1849`) `head_dim=64 / f16/f16` (`macos-15-intel`: `spdisplays_metal2`; `macos-15` `arm64`: `metal_displays: []`, exact Metal family pending `ggml-metal` init log capture) | **`EXPERIMENTAL` / `NOT_TESTED`** (inference) |
| **Portable `.tar.gz` Packaging** | `tools/packaging/build_macos_tarball.py` | Separate `-cpu.tar.gz` and `-metal.tar.gz` archives, Mach-O `lipo`/`otool` audit, relocation to Unicode+space dir, clean-env smoke test, `BUILD_PROVENANCE.json` (`signed: false`, `notarized: false`), `.sha256` | **`VERIFIED`** (unsigned/un-notarized) |
| **Apple Developer Signing & Notarization** | — | Not configured; maintainer has no Apple Developer ID / physical Mac | **`MISSING`** (explicitly disclosed) |
| **macOS PyPI Native Wheels** | — | Deferred until physical Mac hardware validation is available | **`MISSING`** (sdist `ZwaanClient` only) |
| **Community Validation Harness** | `tools/validation/validate-macos.sh` | Offline, privacy-safe harness verified in CI (`status: PASS` on CPU for both `arm64` and `x86_64`, zero PII leak); ready for physical Mac reports | **`VERIFIED`** (CI CPU) / **`NOT_TESTED`** (physical Mac) |

## 2. Verified Cross-Platform CPU Numerical Parity (`51020826225`)

Model: `Qwen2.5-0.5B-Instruct Q4_0` (`ngl=0`, `n_ctx=512`, `n_ubatch=256`, `n_threads=4`, `kv=f16`, `decode_steps=16`) vs. Linux `x86_64` GCC reference built from the same pinned GGML revision (`1579b02545274244eb159d204218d8dfab37baf0`):

| Platform / Mode | Exact Parity | Max Abs Logit Diff | Mean Abs Logit Diff | Teacher-Forced Argmax | Free-Gen Matched | First Divergence | Top-1 / Top-2 Margin Note |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **macOS `x86_64` CPU (`fa=true`)** | **`true` (bit-exact)** | **`0.0`** | **`0.0`** | **`16/16`** | **`16/16`** | `None` | Step 0: `1.343483` (identical) |
| **macOS `x86_64` CPU (`fa=false`)** | **`true` (bit-exact)** | **`0.0`** | **`0.0`** | **`16/16`** | **`16/16`** | `None` | Step 0: `1.43541` (identical) |
| **macOS `arm64` CPU (`fa=true`)** | `false` (tolerance) | `0.678622` | `0.07306` | `12/13` | `12/16` | step `12` | Step 12 near-tie: `11941` vs `29720` (ref margin `0.02244`, cand margin `0.021799` — same near-tie observed on Windows MSVC) |
| **macOS `arm64` CPU (`fa=false`)** | `false` (tolerance) | `0.50849` | `0.069986` | **`16/16`** | **`16/16`** | `None` | Step 0: ref `1.43541`, cand `1.496105` |

All `validation-cpu.json` runtime checks (`backend_discovery`, `cold_prefill`, `retained_prefix`, `incremental_prefill`, `rollback_reuse`, `reset_and_reuse`, `failed_append_rollback`, `cancel_before_launch`, `stale_prefix_fault`, `matrix_cold_{17,64,128,200}`, `matrix_matched_warm_{17,64,128}`) reported **`PASS`** (`exit_code: 0`) on **both** `arm64` and `x86_64` (`matrix_matched_warm_200` is `NOT_TESTED` by design when `prefix == prompt_tokens`).

## 3. Pinned Upstream `ggml-metal` Audit & Hosted Runner Probe Findings

Direct inspection of upstream GGML sources at revision `1579b02545274244eb159d204218d8dfab37baf0` plus live hosted runner probing (`51020826225`):

- `GGML_METAL_DEFAULT` is `ON` on `APPLE`, and `GGML_METAL_EMBED_LIBRARY` defaults to `ON` (shaders embed directly inside `libggml-metal.so`, zero external `.metallib` needed).
- **Device naming (`MTL0` fix in `3246248`):** Upstream `ggml-metal` reports device name `"MTL0"` while registry name is `"Metal"`. `zwaan_backend_dev_is_metal()` now checks both `ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))` and `ggml_backend_dev_name(dev)` (`"Metal*"`/`"MTL*"`), ensuring accurate `backend_kind = "metal"`, `primary_backend_name = "metal"`, and `is_uma = true` classification on Apple Silicon.
- `ggml-metal.cpp:763` reports `GGML_BACKEND_DEVICE_TYPE_GPU` (not `IGPU`) even on Apple Silicon unified memory. Zwaan classifies Apple Silicon Metal as `integrated_uma` (`is_uma = true`) dynamically via `hw.optional.arm64` so unified memory is never double-counted as separate RAM + VRAM.
- `memory_total` reports Metal's `recommendedMaxWorkingSetSize` (`5010800640` B ≈ `4.67 GiB` on `macos-15` vs `7516192768` B = `7.0 GiB` total RAM), and `memory_free` reports saturating `(recommendedMaxWorkingSetSize - currentAllocatedSize)`. Zwaan treats this strictly as an **advisory** working-set cap, never guaranteed allocatable memory.
- Capability flags: `async=true`, `events=true`, `host_buffer=false`, `get_host_buffer_type=NULL`. Because `host_buffer=false`, `PinnedHostBuf` falls back to pageable host buffers on Metal.
- `device_id` is a Metal registry ID token, not a PCI BDF.
- **Hosted runner paravirtual Metal probe (`validate-macos-metal.json`):** Both `macos-15` (`arm64`) and `macos-15-intel` (`x86_64`) exposed `"Apple Paravirtual device"`. Direct inspection of pinned `ggml-metal-device.m:1766-1849` (`1579b02`) confirms `case GGML_OP_FLASH_ATTN_EXT` does **not** check `ggml_prec_get_acc` / `GGML_PREC_F32`: for `Qwen2.5-0.5B` (`head_dim=64`, `K/V=f16/f16`, no bias, no row list), the sole rejection gate is `return has_simdgroup_mm;` (line `1849`). On `macos-15-intel`, `system_profiler` reported `spdisplays_metal2`; on `macos-15` `arm64` (`51151016853`), `metal_displays` was `[]`, so `has_simdgroup_mm == false` is inferred from `ggml-metal-device.m:1849` pending `ggml-metal` init log capture. Zwaan **failed closed** with `ZWAAN_STATUS_UNSUPPORTED` (no silent fallback to CPU or standard attention). `validate-macos.sh` accepts `--flash-attn true|false` (default `true`) and records `flash_attn_unsupported` in `unsupported_capabilities`. Note: `.github/workflows/macos-ci.yml:415-421` (shifted after PR `#82` / `#83`) still suppresses exit status via `|| true` and is coordinated separately with Agent 3 to avoid overlapping workflow edits.

### Native Feature Compatibility on Metal (Untested on Physical Hardware)

Runtime compatibility for every feature below remains **`NOT_TESTED`** (`EXPERIMENTAL`):
- Native model loading, tensor allocation, quantized ops (`Q4_0`, `Q4_K_M`, `F16`)
- FlashAttention (`has_simdgroup_mm` support on Apple Silicon / Metal 3 vs. paravirtual Metal 2) and standard attention (`--flash-attn false`, explicitly opted in)
- Contiguous & paged KV cache (`F16`, `Q8_0`; `Q4_0` remains experimental everywhere)
- Hybrid recurrent state (`DeltaNet`, `HC`, `QSA`, `PLE`)
- Multi-sequence batched execution & Z3 continuous batching
- Native layer-major MoE streaming (`NativeMoEStreamer`, given `host_buffer=false`)

## 4. Packaging Decision & Verified CI Artifacts (`51020826225`)

Zwaan ships separate `cpu` and `metal` `.tar.gz` archives rather than a Linux-style separate PyPI plugin wheel because Apple frameworks ship with macOS and `GGML_METAL_EMBED_LIBRARY=ON` embeds shaders directly inside `libggml-metal.so`. Keeping `-cpu.tar.gz` free of `libggml-metal.so` guarantees CPU-only operation never links or initializes Metal.

Note on CMake plugin extensions on macOS: `GGML_BACKEND_DL=ON` emits `SHARED` libraries as `.dylib` (`libggml-base.dylib`, `libggml.dylib`, `libzwaan_native_*.dylib`) and `MODULE` backend plugins as `.so` (`libggml-cpu.so`, `libggml-blas.so`, `libggml-metal.so`).

| Archive (unsigned, un-notarized) | SHA256 | Compiler / SDK / Deployment Target | Validation Status in Provenance |
| --- | --- | --- | --- |
| `zwaan-inference-0.1.0-beta.2-macos-arm64-cpu.tar.gz` | `ff56796261498e042c9a6f3adab97b31465e3d7b29b5cfe43b81341765e00fc6` | Apple clang `17.0.0 (clang-1700.0.13.5)` / macOS SDK `15.5` / target `13.3` | `ci_cpu_runtime_verified` |
| `zwaan-inference-0.1.0-beta.2-macos-arm64-metal.tar.gz` | `c909a9ff642e72a8e626d87dd94499f13607556b03d129cffbdd8228afb1c9af` | Apple clang `17.0.0 (clang-1700.0.13.5)` / macOS SDK `15.5` / target `13.3` | `ci_metal_compile_only_experimental` |
| `zwaan-inference-0.1.0-beta.2-macos-x86_64-cpu.tar.gz` | `6cd3b6375ac1e6209d325adf6bac342480331b2eb9f48dd408103a44bc945070` | Apple clang `17.0.0 (clang-1700.0.13.5)` / macOS SDK `15.5` / target `13.3` | `ci_cpu_runtime_verified` |
| `zwaan-inference-0.1.0-beta.2-macos-x86_64-metal.tar.gz` | `12e498bae0a250750c1aa3fe10a7e824cd11fdc891212ef1323c239fa0cef5b1` | Apple clang `17.0.0 (clang-1700.0.13.5)` / macOS SDK `15.5` / target `13.3` | `ci_metal_compile_only_experimental` |

*(Note: Pre-bump PR CI run `51020826225` packaged branch version `0.1.0-beta.2`; final `v0.1.0-beta.3` release archives are built with exact tag/version alignment by `.github/workflows/release-macos.yml` using the same `tools/packaging/build_macos_tarball.py` implementation.)*

### Affected Published `v0.1.0-beta.4` macOS CPU Artifacts (Do Not Silently Replace)

During Z5.2 PR `#77` log auditing (`51347704088`, `x86_64` job `158635193785`), a pre-existing runtime defect was uncovered (also reproduced in PR `#82` `51319284031`, jobs `158538180340` `x86_64` and `158538180366` `arm64`):

- **Root cause:** `tools/packaging/build_macos_tarball.py:198` dereferences versioned symlinks into regular file copies (`libggml-base.{1.2.0,1,}.dylib`), and the `ZWAAN_DISABLE_METAL=1` branch in `engine/include_internal/zwaan_qwen2_runner.h` previously passed every `libggml-*.{dylib,so}` (including `libggml-base*.dylib`) to `ggml_backend_load()`. On macOS `dyld`, loading a second copy of `libggml-base.dylib` fires `_GLOBAL__sub_I_ggml.cpp` → `GGML_ASSERT(prev != ggml_uncaught_exception) failed` (`ggml.cpp:22`, `SIGABRT`) inside `./start-zwaan.sh doctor --json`. `.github/workflows/macos-ci.yml:483` piped `doctor --json | head -n 40` inside `bash -c` without `set -o pipefail`, masking the crash exit code.
- **Affected immutable `v0.1.0-beta.4` release assets (left untouched; remediate in next release):**
  - `zwaan-inference-0.1.0-beta.4-macos-arm64-cpu.tar.gz` (`8,327,460` B, `sha256:dfc6019a0a64a35a8ce52b59b98273d8f7a991280e467e33b84b7b79fa094877`)
  - `zwaan-inference-0.1.0-beta.4-macos-x86_64-cpu.tar.gz` (`8,847,731` B, `sha256:1084581b8c7836a6b59e70465b62deb89cb14da383508f1137f31fcbe72e4f2c`)
- **Fix (Z5.2 PR `#77`):** Pure backend-plugin allowlist + versioned-alias rejection + canonical path/key deduplication (`zwaan_ggml_backend_plugin_key` / `zwaan_select_ggml_backend_plugins` in `zwaan_backend.h`, wired in `zwaan_qwen2_runner.h` for POSIX/macOS and Windows). `build_macos_tarball.py` symlink dereferencing is intentionally left unchanged because it no longer causes duplicate loading once core/support libraries are excluded from `ggml_backend_load()`.
- **Smoke-test hardening:** Coordinated with Agent 3 to enforce `set -euo pipefail`, JSON validation, and relocated CPU inference in `.github/workflows/macos-ci.yml:483`.

## 5. Hosted Runner Environment & Limitations

| Runner Label | Arch | Observed Hardware & OS | Notes |
| --- | --- | --- | --- |
| `macos-15` | `arm64` | macOS `15.8.3`, `Apple M1 (Virtual)`, `3P/3T`, `7516192768` B (~7.0 GiB), `Apple Paravirtual device` (`5010800640` B advisory Metal working set) | CPU runtime verified (`load 110.96 ms`, `decode 64.32 tok/s`, `RSS 414.0 MiB` on CI quick smoke); Metal FA inference `NOT_TESTED` |
| `macos-15-intel` | `x86_64` | macOS `15.8.3`, `Intel(R) Core(TM) i7-8700B CPU @ 3.20GHz`, `4P/4T`, `15032385536` B (~14.0 GiB), `Apple Paravirtual device` (`1073741824` B, `spdisplays_metal2`) | CPU runtime verified (`load 106.44 ms`, `decode 54.95 tok/s`, `RSS 398.8 MiB` on CI quick smoke); GitHub retires `macos-15-intel` Aug/Nov 2027 |

*(CI smoke latencies are single-run VM diagnostics from `validate-macos.sh --profile quick`, not formal benchmarks.)*

## 6. Non-Goals & Safety Boundaries

- Zero `libllama` compile, link, or runtime dependency in native macOS builds.
- Zero Metal linkage in `libzwaan_native_{core,runtime,engine}.dylib` or `-cpu.tar.gz`.
- Zero hardcoded Apple chip names or fixed device indices.
- Zero double-counting of unified memory as separate RAM + VRAM pools.
- Zero claims of Apple Developer signing, notarization, or physical Mac hardware validation without evidence.
- Z5 Adaptive Execution Planner implementation is explicitly out of scope for Z4.5.
