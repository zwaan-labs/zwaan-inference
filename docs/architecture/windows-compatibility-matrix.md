# Zwaan Inference — Windows x86_64 Compatibility Matrix (Z4.4)

> **Status:** Active sprint (`sprint/z4.4-windows-support`)
> **Baseline:** `v0.1.0-beta.1` (`3dd452595c771092c13ce7b3c051adfae98ea62a`)
> **Target:** `v0.1.0-beta.2` (subject to validation & explicit release authorization)
> **Toolchain Target:** Windows x86_64, MSVC x64, Rust `x86_64-pc-windows-msvc`, CMake + Ninja, CUDA Toolkit 12.8

## Summary

This matrix catalogs every Linux/POSIX assumption found across Zwaan Inference before implementing native Windows support. The goal is a **single shared inference engine** across Linux and Windows with small, reusable platform abstractions — never a Windows-specific fork and never a new `ARGUS_*` compatibility shim.

## Component Audit Matrix

| Area | File(s) | Linux/POSIX Assumption | Windows Replacement Strategy | Priority | Status |
| --- | --- | --- | --- | --- | --- |
| **GGUF File Access & mmap** | `engine/src/zwaan_gguf_loader.cpp` | `<fcntl.h>`, `<sys/mman.h>`, `<sys/stat.h>`, `<unistd.h>`, `open(O_CLOEXEC)`, `fstat`, `pread`, `mmap`, `munmap`, `posix_madvise` | Shared `engine/include_internal/zwaan_platform.h`: `CreateFileW` (UTF-8→UTF-16 for Unicode/space paths), `GetFileSizeEx`, `GetFileType`, 64-bit `OVERLAPPED` `ReadFile` positional read, `CreateFileMappingW` + `MapViewOfFile` | P0 | Planned |
| **Residency & Process Memory** | `engine/src/zwaan_residency.cpp` | `sysconf(_SC_PAGESIZE)`, `madvise(MADV_DONTNEED)`, `posix_fadvise`, `mincore`, `/proc/self/status`, `/proc/self/smaps_rollup`, `getrusage` | `GetSystemInfo` page size, `K32GetProcessMemoryInfo` (WorkingSetSize / PrivateUsage / PageFaultCount), `DiscardVirtualMemory` / safe no-op for reclaim & advice | P0 | Planned |
| **Host Memory & Pressure Admission** | `engine/include_internal/zwaan_admission.h` | `/proc/meminfo`, `/proc/self/status`, `/proc/pressure/memory`, `/proc/self/cgroup`, `/sys/fs/cgroup` | `GlobalMemoryStatusEx` (`ullTotalPhys`, `ullAvailPhys`, `ullTotalPageFile`, `ullAvailPageFile`) + `K32GetProcessMemoryInfo`; PSI & cgroup remain Linux-only (reported unavailable, not fabricated) | P0 | Planned |
| **GGML Dynamic Backend Loading** | `engine/include_internal/zwaan_qwen2_runner.h` | `<dlfcn.h>`, `dladdr`, `access`, `:`-separated `ZWAAN_BACKEND_DIR`, `libggml-cuda.so` | `GetModuleHandleExW(FROM_ADDRESS)` + `GetModuleFileNameW`, `;`-separated `ZWAAN_BACKEND_DIR`, `GetFileAttributesW`, `ggml-cuda.dll` sibling probe | P0 | Planned |
| **C ABI Exports & MSVC Build** | `include/zwaan_engine.h`, `engine/CMakeLists.txt` | `-Wall -Wextra -fvisibility=hidden`, `-Wl,--allow-shlib-undefined`, `LIBRARY_OUTPUT_DIRECTORY`, `$ORIGIN` RPATH, `libggml-cuda.so` check | `ZWAAN_API` already handles `_WIN32` `__declspec(dllexport/dllimport)`. Update CMake: `/W4 /utf-8`, `NOMINMAX`, `WIN32_LEAN_AND_MEAN`, `RUNTIME_OUTPUT_DIRECTORY`, `WINDOWS_EXPORT_ALL_SYMBOLS` for core/runtime DLLs, link `psapi` | P0 | Planned |
| **C99 ABI Test** | `tests/cpp/test_zwaan_c99_abi.c` | `<dlfcn.h>`, `dlopen`, `dlsym`, `dlclose` | Win32 `LoadLibraryW` / `GetProcAddress` / `FreeLibrary` behind `#ifdef _WIN32` | P0 | Planned |
| **Rust Engine FFI Discovery** | `rust/crates/zwaan-core/src/engine/ffi.rs` | `libzwaan_native_engine.so*`, `libzwaan_engine.so*` | `#[cfg(windows)]` DLL names (`zwaan_native_engine.dll`, `zwaan_engine.dll`), bundled `_lib/` and exe-dir search | P0 | Planned |
| **Rust Binary Backend Inspection & Env** | `rust/crates/zwaan-core/src/command/binary.rs`, `command/mod.rs` | `std::os::unix::fs::PermissionsExt`, `libggml-*.so`, `LD_LIBRARY_PATH`, `:` separator | Guard `PermissionsExt`, match `ggml-*.dll`, build `PATH` with `;` separator on Windows (including CUDA Toolkit `bin/`) | P0 | Planned |
| **Rust Hardware & Telemetry** | `rust/crates/zwaan-core/src/telemetry.rs`, `hw_discovery/` | `/proc/meminfo`, `/proc/pressure/memory`, `/sys/bus/pci/devices`, `/sys/fs/cgroup`, `libnvidia-ml.so.1` | Graceful Windows fallback: `nvidia-smi` for GPU telemetry, non-fatal `/proc` absence, Windows RAM query via `GlobalMemoryStatusEx` / safe fallback | P1 | Planned |
| **Rust Daemon Singleton Lock** | `rust/crates/zwaand/src/lock.rs` | `libc::flock`, `std::os::unix::io::AsRawFd` | Windows `std::fs::OpenOptions` exclusive share mode (`share_mode(0)`) via `std::os::windows::fs::OpenOptionsExt` (automatic OS release on crash) | P0 | Planned |
| **Rust Daemon Signals & Supervisor** | `rust/crates/zwaand/src/main.rs`, `supervisor.rs` | `tokio::signal::unix`, `libc::kill`, `PR_SET_PDEATHSIG`, `setpgid`, `/proc/<pid>/cmdline` | `#[cfg(unix)]` guards; Windows `tokio::signal::ctrl_c()` and `Child::kill()` / Win32 `OpenProcess` + `TerminateProcess` | P0 | Planned |
| **Rust CLI Process Lifecycle & Tuner** | `rust/crates/zwaan-cli/src/main.rs`, `lifecycle.rs`, `tuner/mod.rs`, `tuner/candidates.rs` | `libc::kill`, `libc::setpgid`, `libc::prctl`, `libc::nice`, `/proc/meminfo` | `#[cfg(unix)]` guards; Windows `taskkill`/Win32 alive check & terminate | P0 | Planned |
| **Rust Integration Tests** | `rust/crates/zwaand/tests/*.rs`, `zwaan-core/tests/native_engine_live.rs` | `PermissionsExt`, `/proc/self/maps` | Guard `PermissionsExt` with `#[cfg(unix)]`; Windows module check or skip `/proc/self/maps` | P1 | Planned |
| **Python Bindings & CLI Wrapper** | `zwaan/native.py`, `zwaan/_cli.py` | `libzwaan_native_engine.so*`, `libggml-cuda.so*`, `LD_LIBRARY_PATH`, `libcudart.so`, `os.execv` | Windows DLL names (`zwaan_native_engine.dll`, `ggml-cuda.dll`), `os.add_dll_directory()`, `PATH` (`;`), `cudart64_12.dll`/`cublas64_12.dll` discovery, `subprocess.call` on Windows instead of `os.execv` quirk | P0 | Planned |
| **CUDA Runtime & Pinned Host Memory** | `engine/src/zwaan_moe_streamer.cpp`, `ggml-cuda` | Relies on `libggml-cuda` backend APIs | No Linux-only syscalls in Zwaan code; CUDA 12.8 on Windows uses `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll` (user-supplied, never redistributed in Apache-2.0 bundles) | P1 | Compile/HW Pending |
| **CI & Release Infrastructure** | `.github/workflows/ci.yml`, `tools/packaging/` | Linux-only jobs (`ubuntu-latest`), `.so`/manylinux wheels | Add `windows-cpu` and `windows-cuda-compile` jobs (non-required initially), `build_windows_zip.py` for CPU/CUDA ZIPs + SHA256, content-addressed Windows CUDA cache identity | P0 | Planned |
| **GPU-Impact Policy & Validation** | `tools/validation/` | Linux-only validation runner | Add `classify_gpu_impact.py` (conservative fail-closed) + `validate-windows-gpu.ps1` (quick/full/changed profiles, JSON + human reports) | P0 | Planned |

## Local Maintainer Environment Discovery (`2026-12-21`)

- **Host OS:** Windows (x86_64)
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096 MiB VRAM, driver `621.24`, compute capability `8.6`
- **Visual Studio:** Visual Studio Community 2026 (`18.12.12405.243`), MSVC `14.52.37025`, Windows SDK `10.0.26100.0`, bundled `cmake.exe` & `ninja.exe`
- **Python:** Python `3.13` (`pytest`, `ruff`, `build`, `pywin32`)
- **Missing locally (required for local Windows binary builds / GPU validation / GitHub Issue API):**
  - Rust toolchain (`rustup` / `cargo`, `x86_64-pc-windows-msvc`)
  - CUDA Toolkit 12.8 (`nvcc`, `cuobjdump`, `compute-sanitizer`)
  - GitHub CLI (`gh`) for creating/updating GitHub Issues & Project #2
  - Local GGUF test models (e.g., `qwen2.5-0.5b-instruct-q4_0.gguf`)

## Non-Goals & Safety Boundaries

- Zero `libllama` compile, link, or runtime dependency in native Windows builds (`-DZWAAN_BUILD_REFERENCE=OFF`).
- Zero new `ARGUS_*` compatibility layers or shims.
- Zero redistribution of proprietary NVIDIA DLLs (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`).
- Do **not** report CUDA runtime execution as `VERIFIED` based solely on compilation; physical RTX 3050 Ti validation is required.
- Do **not** claim architecture parity with Linux until the corresponding Windows tests execute.
