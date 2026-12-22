# Installing & Building Zwaan Inference on macOS (`arm64` & `x86_64`)

> **Status:** Experimental — Automated GitHub Actions builds and CPU runtime validation run on `macos-15` (Apple Silicon `arm64`) and `macos-15-intel` (`x86_64`). **The maintainer does not have access to physical Mac hardware.** Metal GPU acceleration remains **EXPERIMENTAL / NOT_TESTED** on physical Apple Silicon / Intel Mac hardware until community validation reports are received.

## Packaging Design Choice

Unlike NVIDIA CUDA on Linux/Windows (which depends on large external proprietary runtime libraries), Apple's `Metal.framework`, `Foundation.framework`, and `MetalKit.framework` ship with macOS. At pinned upstream revision `1579b02545274244eb159d204218d8dfab37baf0`, `GGML_METAL_EMBED_LIBRARY=ON` embeds Metal shaders directly into `libggml-metal.dylib` — **no separate `.metallib` or `kernels/` directory is required at runtime.**

To guarantee CPU-only operation never ships or touches Metal, Zwaan publishes separate portable `.tar.gz` archives:

- `zwaan-inference-{version}-macos-arm64-cpu.tar.gz` (+ `.sha256`, CPU-only, zero Metal linkage)
- `zwaan-inference-{version}-macos-arm64-metal.tar.gz` (+ `.sha256`, includes experimental `libggml-metal.dylib`)
- `zwaan-inference-{version}-macos-x86_64-cpu.tar.gz` (+ `.sha256`, CPU-only, zero Metal linkage)
- `zwaan-inference-{version}-macos-x86_64-metal.tar.gz` (+ `.sha256`, includes experimental `libggml-metal.dylib`)

**Signing & Notarization Disclosure:** GitHub Actions macOS archives are **unsigned and un-notarized**. Verify SHA256 checksums first. If macOS Gatekeeper quarantines an extracted archive, you may inspect and remove quarantine explicitly with:

```bash
shasum -a 256 -c zwaan-inference-*.tar.gz.sha256
tar -xzf zwaan-inference-*.tar.gz
xattr -dr com.apple.quarantine zwaan-inference-*/
```

**Python Wheels:** macOS PyPI native wheels are not yet published; Python users currently receive the pure-Python `ZwaanClient` sdist or can load a built/downloaded `libzwaan_native_engine.dylib` via `ZWAAN_NATIVE_ENGINE_LIB`.

## Quick Start (Portable Archive)

```bash
cd zwaan-inference-*-macos-*/
./start-zwaan.sh --version
./start-zwaan.sh doctor --json
```

To force CPU-only mode even when using a `-metal` archive:

```bash
ZWAAN_DISABLE_METAL=1 ./start-zwaan.sh doctor --json
```

To explicitly require Metal (fails cleanly if unavailable; never silently falls back to CPU):

```bash
ZWAAN_DEVICE_BACKEND=metal ./start-zwaan.sh doctor --json
```

## Building from Source (Zero `libllama`)

Prerequisites:
- macOS 13.3+ (Apple Silicon `arm64` or Intel `x86_64`)
- Xcode Command Line Tools (`clang`, `clang++`, macOS SDK)
- CMake `>= 3.18`
- Rust `stable` (`aarch64-apple-darwin` or `x86_64-apple-darwin`)

```bash
# 1. Fetch isolated GGML compute substrate (physically delete llama.cpp sources/headers)
git init ggml-substrate
git -C ggml-substrate remote add origin https://github.com/ggml-org/llama.cpp.git
git -C ggml-substrate fetch --depth 1 origin 1579b02545274244eb159d204218d8dfab37baf0
git -C ggml-substrate checkout FETCH_HEAD
rm -rf ggml-substrate/src ggml-substrate/include ggml-substrate/common ggml-substrate/tools ggml-substrate/examples

# 2. Build standalone GGML CPU (add -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF on x86_64)
cmake -S engine/cmake/ggml_substrate -B build-ggml-cpu \
  -DZWAAN_GGML_SRC_DIR="$PWD/ggml-substrate/ggml" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3 \
  -DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=OFF -DGGML_METAL=OFF -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF
cmake --build build-ggml-cpu -j"$(sysctl -n hw.ncpu)"

# Optional: Build experimental Metal backend plugin (embedded shaders)
cmake -S engine/cmake/ggml_substrate -B build-ggml-metal \
  -DZWAAN_GGML_SRC_DIR="$PWD/ggml-substrate/ggml" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3 \
  -DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF
cmake --build build-ggml-metal -j"$(sysctl -n hw.ncpu)"

# 3. Build Zwaan native engine dylibs (zero libllama, zero Metal linkage in core)
cmake -S engine -B build-native \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3 \
  -DZWAAN_BUILD_REFERENCE=OFF -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF \
  -DZWAAN_GGML_INCLUDE_DIR="$PWD/ggml-substrate/ggml/include" \
  -DZWAAN_GGML_LIB_DIR="$PWD/build-ggml-cpu/bin" \
  -DZWAAN_OUTPUT_DIR="$PWD/build-native/out"
cmake --build build-native -j"$(sysctl -n hw.ncpu)"

# 4. Build Rust CLI and daemon
cargo build --manifest-path rust/Cargo.toml --release --bins
```

## Community Hardware Validation (Privacy-Safe)

If you have physical Apple Silicon or Intel Mac hardware, run the offline validation harness and inspect the generated JSON before voluntarily sharing it in [GitHub Discussions — Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports):

```bash
# CPU validation
bash tools/validation/validate-macos.sh \
  --backend cpu --profile quick \
  --model /path/to/qwen2.5-0.5b-instruct-q4_0.gguf \
  --out zwaan-macos-cpu-report.json

# Experimental Metal validation (fails explicitly if Metal is unavailable)
bash tools/validation/validate-macos.sh \
  --backend metal --profile quick \
  --model /path/to/qwen2.5-0.5b-instruct-q4_0.gguf \
  --out zwaan-macos-metal-report.json
```

Privacy guarantees: no usernames, hostnames, serial numbers, hardware UUIDs, personal filesystem paths (model reported by basename only), credentials, or prompt contents; zero automatic upload.

## Note on Intel (`x86_64`) Hosted Runners

GitHub Actions has scheduled deprecation of `macos-15-intel` (the final Intel macOS hosted runner) for August 2027 / retirement November 2027. After that date, automated Intel macOS coverage may require community runners or transition to `NOT_TESTED`.
