# Zwaan Inference — Windows x86_64 Compatibility Matrix (Z4.4)

> **Historical snapshot (`v0.1.0-beta.2` baseline):** Retained unchanged for Z4.4 audit provenance. For current platform status and `NOT TESTED` follow-ups, see [`../hardware/compatibility.md`](../hardware/compatibility.md) and [`../installation/windows.md`](../installation/windows.md). Community reports by `@Alias4D` in [Discussion `#93`](https://github.com/zwaan-labs/zwaan-inference/discussions/93) ran `v0.1.0-beta.4` `standalone_ephemeral` (`llama-server.exe`), not the native engine.

> **Status:** Completed & independently audited for `v0.1.0-beta.2` (`sprint/z4.4-windows-support`)
> **Baseline:** `v0.1.0-beta.1` (`3dd452595c771092c13ce7b3c051adfae98ea62a`)
> **Target:** `v0.1.0-beta.2` (Python `0.1.0b2`; C99 ABI remains `1u`, 47 symbols)
> **Toolchain Target:** Windows x86_64, MSVC x64, Rust `x86_64-pc-windows-msvc`, CMake + Ninja, CUDA Toolkit 12.8

## Summary

This matrix catalogs every Linux/POSIX assumption found across Zwaan Inference before implementing native Windows support. The goal is a **single shared inference engine** across Linux and Windows with small, reusable platform abstractions — never a Windows-specific fork and never a new `ARGUS_*` compatibility shim.

## Component Audit Matrix

| Area | File(s) | Linux/POSIX Assumption | Windows Replacement Strategy | Priority | Status |
| --- | --- | --- | --- | --- | --- |
| **GGUF File Access & mmap** | `engine/src/zwaan_gguf_loader.cpp` | `<fcntl.h>`, `<sys/mman.h>`, `<sys/stat.h>`, `<unistd.h>`, `open(O_CLOEXEC)`, `fstat`, `pread`, `mmap`, `munmap`, `posix_madvise` | Shared `engine/include_internal/zwaan_platform.h`: strict UTF-8 `CreateFileW` (`MB_ERR_INVALID_CHARS`), `GetFileSizeEx`, `GetFileType`, `SRWLOCK`-serialized 64-bit `OVERLAPPED` `ReadFile` positional read, `CreateFileMappingW` + `MapViewOfFile` | P0 | Implemented |
| **Residency & Process Memory** | `engine/src/zwaan_residency.cpp` | `sysconf(_SC_PAGESIZE)`, `madvise(MADV_DONTNEED)`, `posix_fadvise`, `mincore`, `/proc/self/status`, `/proc/self/smaps_rollup`, `getrusage` | `GetSystemInfo` page size, `K32GetProcessMemoryInfo` (documented Windows semantics: WorkingSetSize != true PSS, PrivateUsage != resident anon, PageFaultCount = soft+hard, swap = 0) | P0 | Implemented |
| **Host Memory & Pressure Admission** | `engine/include_internal/zwaan_admission.h` | `/proc/meminfo`, `/proc/self/status`, `/proc/pressure/memory`, `/proc/self/cgroup`, `/sys/fs/cgroup` | `GlobalMemoryStatusEx` (`ullTotalPhys`, `ullAvailPhys`, `ullTotalPageFile`, `ullAvailPageFile` commit-headroom rule) + `K32GetProcessMemoryInfo`; PSI & cgroup reported unavailable | P0 | Implemented |
| **GGML Dynamic Backend Loading** | `engine/include_internal/zwaan_qwen2_runner.h` | `<dlfcn.h>`, `dladdr`, `access`, `:`-separated `ZWAAN_BACKEND_DIR`, `libggml-cuda.so` | `GetModuleHandleExW(FROM_ADDRESS)` + `GetModuleFileNameW`, `;`-separated `ZWAAN_BACKEND_DIR`, strict 3-DLL CUDA 12 check (`cudart64_12`, `cublas64_12`, `cublasLt64_12`), numeric `v12.*` sorting, deduplicated `AddDllDirectory`, `LoadLibraryExW`, diagnostics on all backend load errors | P0 | Implemented |
| **C ABI Exports & MSVC Build** | `include/zwaan_engine.h`, `engine/CMakeLists.txt` | `-Wall -Wextra -fvisibility=hidden`, `-Wl,--allow-shlib-undefined`, `LIBRARY_OUTPUT_DIRECTORY`, `$ORIGIN` RPATH, `libggml-cuda.so` check | `ZWAAN_API` `__declspec(dllexport/dllimport)`, `/W4 /utf-8 /permissive-`, `NOMINMAX`, `WIN32_LEAN_AND_MEAN`, `RUNTIME_OUTPUT_DIRECTORY`, `WINDOWS_EXPORT_ALL_SYMBOLS` for core/runtime, link `psapi`, exact 47-symbol `dumpbin /exports` check | P0 | Implemented |
| **C99 ABI Test** | `tests/cpp/test_zwaan_c99_abi.c` | `<dlfcn.h>`, `dlopen`, `dlsym`, `dlclose` | Win32 `wmain` Unicode argv + `LoadLibraryExW` / `GetProcAddress` / `FreeLibrary` + Win32 error codes | P0 | Implemented |
| **Rust Engine FFI Discovery** | `rust/crates/zwaan-core/src/engine/ffi.rs` | `libzwaan_native_engine.so*`, `libzwaan_engine.so*` | `#[cfg(windows)]` DLL names (`zwaan_native_engine.dll` before legacy `argus_native_engine.dll`), bundled `_lib/` and exe-dir search | P0 | Implemented |
| **Rust Binary Backend Inspection & Env** | `rust/crates/zwaan-core/src/command/binary.rs`, `command/mod.rs` | `std::os::unix::fs::PermissionsExt`, `libggml-*.so`, `LD_LIBRARY_PATH`, `:` separator | Guard `PermissionsExt`, match `ggml-*.dll`, validated CUDA 12 `PATH` builder (`;` separator, numeric `v12.*` sorting, skips CUDA 13.x) | P0 | Implemented |
| **Rust Hardware, Telemetry & Doctor** | `rust/crates/zwaan-core/src/telemetry.rs`, `hw_discovery/`, `zwaan-cli/src/doctor.rs` | `/proc/meminfo`, `/proc/pressure/memory`, `/sys/bus/pci/devices`, `/sys/fs/cgroup`, `libnvidia-ml.so.1` | `GlobalMemoryStatusEx` + `nvidia-smi` fallback aligned across `hw_discovery` and `telemetry` (PCIe BW computed), `doctor` validates native engine without failing on absent `llama-server.exe`, explicit Windows unsupported metric labels | P0 | Implemented |
| **Rust Daemon Singleton Lock** | `rust/crates/zwaand/src/lock.rs` | `libc::flock`, `std::os::unix::io::AsRawFd` | Windows `std::fs::OpenOptions` exclusive `share_mode(0)` (auto-released on crash) | P0 | Implemented |
| **Rust Daemon Signals & Supervisor** | `rust/crates/zwaand/src/main.rs`, `supervisor.rs` | `tokio::signal::unix`, `libc::kill`, `PR_SET_PDEATHSIG`, `setpgid`, `/proc/<pid>/cmdline` | `#[cfg(unix)]` guards; Windows `tokio::signal::ctrl_c()`, `WinJobGuard` kill-on-close Job Object, basename-verified orphan cleanup | P0 | Implemented |
| **Rust CLI Process Lifecycle & Tuner** | `rust/crates/zwaan-cli/src/main.rs`, `lifecycle.rs`, `tuner/mod.rs`, `tuner/candidates.rs` | `libc::kill`, `libc::setpgid`, `libc::prctl`, `libc::nice`, `/proc/meminfo` | `#[cfg(unix)]` guards; `CREATE_NEW_PROCESS_GROUP \| DETACHED_PROCESS`, `QueryFullProcessImageNameW` verified termination | P0 | Implemented |
| **Rust Integration Tests** | `rust/crates/zwaand/tests/*.rs`, `zwaan-core/tests/native_engine_live.rs` | `PermissionsExt`, `/proc/self/maps` | Guard `PermissionsExt` with `#[cfg(unix)]` | P1 | Implemented |
| **Python Bindings & CLI Wrapper** | `zwaan/native.py`, `zwaan/_cli.py` | `libzwaan_native_engine.so*`, `libggml-cuda.so*`, `LD_LIBRARY_PATH`, `libcudart.so`, `os.execv` | Windows DLL names, strict 3-DLL CUDA 12 filter + numeric `v12.*` sorting, `os.add_dll_directory()`, `PATH` (`;`), `subprocess.call` on Windows | P0 | Implemented |
| **CUDA Runtime & Pinned Host Memory** | `engine/src/zwaan_moe_streamer.cpp`, `ggml-cuda` | Relies on `libggml-cuda` backend APIs | CUDA 12.8 baseline (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`, user-supplied, never redistributed in Apache-2.0 ZIPs) | P1 | Implemented |
| **CI & Release Infrastructure** | `.github/workflows/windows-ci.yml`, `release-windows.yml`, `tools/packaging/` | Linux-only jobs (`ubuntu-latest`), `.so`/manylinux wheels | Shared `windows_cuda_build_config.json` (`win-v1` cache key), activated `%VCToolsVersion%` provenance, 47-symbol + C99 ABI checks on both CPU and CUDA release builds, separate CPU/CUDA ZIPs + SHA256 | P0 | Implemented |
| **GPU-Impact Policy & Validation** | `tools/validation/` | Linux-only validation runner | `classify_gpu_impact.py` (`.github/` normalization fixed, conservative fail-closed) + `validate-windows-gpu.ps1` (quick/full/changed profiles, JSON + human reports) | P0 | Implemented |

## Local Maintainer Environment Discovery (`2026-12-21`)

- **Host OS:** Windows 11 (x86_64)
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096 MiB VRAM, driver `621.24`, compute capability `8.6`
- **Visual Studio:** VS 2022 BuildTools (`MSVC 14.44.35207`, bundled `cmake.exe` & `ninja.exe`) + VS 18 Community
- **CUDA Toolkit:** `12.8.93` (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe`)
- **Rust:** `rustc 1.100.1` / `cargo 1.100.1` (`x86_64-pc-windows-msvc`)
- **Python:** Python `3.13`
- **GitHub CLI:** `gh` installed & authenticated
- **Unavailable locally:** `compute-sanitizer` (marked `SKIPPED`), WSL/Docker Linux host (matched Linux pure-CPU `ngl=0` golden not generated locally), CUDA 13.x toolkit (coexistence tested via synthetic fixtures), non-Qwen2 Windows CUDA runs (`NOT_TESTED`).

## Non-Goals & Safety Boundaries

- Zero `libllama` compile, link, or runtime dependency in native Windows builds (`-DZWAAN_BUILD_REFERENCE=OFF`).
- Zero new `ARGUS_*` compatibility layers or shims.
- Zero redistribution of proprietary NVIDIA DLLs (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`).
- Do **not** report CUDA runtime execution as `VERIFIED` based solely on compilation; physical RTX 3050 Ti validation is required.
- Do **not** claim architecture parity with Linux until the corresponding Windows tests execute.
