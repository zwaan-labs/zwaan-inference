# Installing & Building Zwaan Inference on Windows x86_64

> **Status:** `v0.1.0-beta.5` — Native Windows x86_64 CPU and CUDA 12.8 portable ZIP archives are produced by `.github/workflows/release-windows.yml` on GitHub Releases (no Windows PyPI wheels). Z6 Windows CUDA CI is **compile-only**; prior `v0.1.0-beta.2` physical CUDA runtime validation covered **RTX 3050 Ti 4 GB (SM 8.6)** + `Qwen2.5-0.5B-Instruct Q4_0` only (`SM 7.5`/`8.0`/`8.9` and Z6–Z10-B changes are `NOT_TESTED` physically on Windows). *GGML patch honesty (`D-04`):* CI/release Windows builds apply pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`INTERIM_RETAINED` until native `ZwaanBlockQ4_0x8` gates pass).

## Prerequisites (Building from Source)

- **Windows 10/11 x86_64**
- **Visual Studio 2022 / 2026** with **Desktop development with C++** (MSVC x64 toolset + Windows 10/11 SDK)
- **CMake >= 3.18** and **Ninja** (bundled with Visual Studio or standalone)
- **Rust** (`x86_64-pc-windows-msvc` target via `rustup`)
- **Python >= 3.10** (optional, for `NativeEngine` / `ZwaanClient` bindings)
- **NVIDIA CUDA Toolkit 12.8** (optional, CUDA builds only; **not** redistributed inside Zwaan ZIPs)

## Build Steps (CPU-Only, Zero `libllama`)

Open **x64 Native Tools Command Prompt for VS** (or run `vcvars64.bat`):

```powershell
# 1. Fetch isolated GGML compute substrate (delete llama.cpp sources/headers)
git init ggml-substrate
git -C ggml-substrate remote add origin https://github.com/ggml-org/llama.cpp.git
git -C ggml-substrate fetch --depth 1 origin 1579b02545274244eb159d204218d8dfab37baf0
git -C ggml-substrate checkout FETCH_HEAD
Remove-Item -Recurse -Force ggml-substrate\src, ggml-substrate\include, ggml-substrate\common, ggml-substrate\tools, ggml-substrate\examples

# 2. Build standalone GGML (portable AVX2)
cmake -S engine\cmake\ggml_substrate -B build-ggml -G Ninja `
  -DZWAAN_GGML_SRC_DIR="$PWD\ggml-substrate\ggml" `
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON `
  -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=ON `
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF
cmake --build build-ggml

# 3. Build Zwaan native engine DLLs (ZERO libllama)
cmake -S engine -B build-native -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DZWAAN_BUILD_REFERENCE=OFF -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF `
  -DZWAAN_GGML_INCLUDE_DIR="$PWD\ggml-substrate\ggml\include" `
  -DZWAAN_GGML_LIB_DIR="$PWD\build-ggml\bin" `
  -DZWAAN_OUTPUT_DIR="$PWD\build-native\out"
cmake --build build-native

# 4. Build Rust CLI and daemon
cargo build --manifest-path rust\Cargo.toml --release --bins
```

## Build Steps (CUDA 12.8)

Add `-DGGML_CUDA=ON -DGGML_CUDA_COMPRESSION_MODE=size -DCMAKE_CUDA_ARCHITECTURES="75-virtual;80-virtual;86-real;89-real"` when configuring `build-ggml` (with `CUDA_PATH` pointing to CUDA Toolkit 12.8; canonical flags live in `tools/packaging/windows_cuda_build_config.json`). Ensure all three CUDA 12.8 runtime DLLs (`cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll`) are discoverable via `CUDA_PATH\bin`, `PATH`, or `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*\bin` at runtime. When CUDA 12.8 and 13.x coexist, Zwaan's C++, Rust, Python, PowerShell, and CMD loaders validate all three CUDA 12 DLLs and select the highest numeric `v12.*` directory (never CUDA 13.x).

Native-only portable ZIPs intentionally omit `llama-server.exe`; `zwaan.exe doctor --json` validates the native engine (`zwaan_native_engine.dll`) directly and reports optional `llama-server.exe` as non-fatal.

## Packaging Portable Release ZIPs

```powershell
python tools\packaging\build_windows_zip.py `
  --version 0.1.0-beta.5 --variant cpu `
  --rust-bin-dir rust\target\release `
  --engine-lib-dir build-native\out `
  --ggml-lib-dir build-ggml\bin `
  --out-dir dist-windows
```

Produces `zwaan-inference-{version}-windows-x86_64-cpu.zip` (or `-cuda.zip`) plus a `.sha256` checksum and embedded `BUILD_PROVENANCE.json`.

## Physical GPU Validation (Maintainer)

```powershell
powershell -ExecutionPolicy Bypass -File tools\validation\validate-windows-gpu.ps1 `
  -ArtifactDir dist-unpacked -ModelDir C:\models -Profile full
```

## Permanent Release Workflow

1. CI builds Linux and Windows distributions automatically.
2. CI executes platform-appropriate automated tests (hosted Windows runners validate CPU + CUDA compilation only, never runtime CUDA).
3. `tools/validation/classify_gpu_impact.py` determines whether fresh physical GPU validation is required (conservative fail-closed).
4. Maintainer runs `tools/validation/validate-windows-gpu.ps1` on physical RTX 3050 Ti when required.
5. Validation evidence is attached to the release candidate.
6. Authorized release publication emits separate platform artifacts with SHA256 checksums.
