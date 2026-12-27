# Building from Source

Zwaan supports two distinct C++ build modes:

1. **Native-Only Build (`ZWAAN_BUILD_REFERENCE=OFF`):** Builds `libzwaan_native_core.so`, `libzwaan_native_runtime.so`, and `libzwaan_native_engine.so` against GGML headers and libraries only — **zero `libllama` source, header, or link dependency**.
2. **Full Transition Build (`ZWAAN_BUILD_REFERENCE=ON`):** Also builds the temporary `libzwaan_engine.so` reference adapter against pinned `llama.cpp` revision `1579b02545274244eb159d204218d8dfab37baf0`.

## 1. Native-Only Engine Build (Zero `libllama`)

Build the isolated `libggml` compute substrate using `engine/cmake/ggml_substrate` (pass `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89"` to include NVIDIA CUDA support; omit for portable CPU-only). *(GGML patch honesty `D-04`: Z8/Z9/Z10-B added zero new GGML patches; pre-existing CPU-only `engine/patches/ggml-cpu-q40-repack-pr33386.patch`, SHA-256 `9b1f8482...`, remains `INTERIM_RETAINED` across CI/release CPU builds and `scripts/build_backend.sh:162` until Zwaan-owned native `ZwaanBlockQ4_0x8` clears real-model graph wiring, `Q4_K`/`Q2_K`, and `D-11` Exp C gates.)*

```bash
cmake -S engine/cmake/ggml_substrate -B build-ggml \
  -DZWAAN_GGML_SRC_DIR="$GGML_SRC" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DCMAKE_INSTALL_RPATH='$ORIGIN' \
  -DGGML_OPENMP=OFF \
  -DGGML_BACKEND_DL=ON

cmake --build build-ggml -j"$(nproc)"
```

Then build the Zwaan native libraries against `$GGML_SRC/include` and `build-ggml/bin` (**zero `llama.h` or `libllama.so`**):

```bash
cmake -S engine -B build-native \
  -DCMAKE_BUILD_TYPE=Release \
  -DZWAAN_BUILD_REFERENCE=OFF \
  -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF \
  -DZWAAN_GGML_INCLUDE_DIR="$GGML_SRC/include" \
  -DZWAAN_GGML_LIB_DIR="$PWD/build-ggml/bin" \
  -DZWAAN_OUTPUT_DIR="$PWD/build-native/out"

cmake --build build-native -j"$(nproc)"
```

Verify zero `libllama` linkage:

```bash
readelf -d build-native/out/libzwaan_native_*.so | grep NEEDED
nm -D build-native/out/libzwaan_native_*.so | grep -i llama || echo "OK: zero llama symbols"
```

## 2. Rust Control Plane (`zwaan` & `zwaand`)

```bash
cargo build --manifest-path rust/Cargo.toml --release --bins
```

Binaries emitted to `rust/target/release/`:
- `zwaan` (canonical CLI)
- `zwaand` (canonical daemon)

Optional legacy `argus` / `argusd` symlinks can be created via `./scripts/install_zwaan.sh --with-legacy-aliases`.

## 3. Building Local Native Python Wheels (CPU Base + Disjoint CUDA Plugin)

```bash
# 1. Base Linux x86_64 CPU wheel (`zwaan_inference-0.1.0b5-py3-none-linux_x86_64.whl`)
python3 tools/packaging/build_native_wheel.py \
  --zwaan-lib-dir "$PWD/build-native/out" \
  --ggml-lib-dir "$PWD/build-ggml/bin" \
  --rust-bin-dir "$PWD/rust/target/release" \
  --variant cpu \
  --plat-name linux_x86_64 \
  --out-dir "$PWD/dist"

# 2. Separate CUDA backend plugin wheel (`zwaan_inference_cuda-0.1.0b5-py3-none-linux_x86_64.whl`)
#    Owns ONLY `zwaan_cuda/_lib/libggml-cuda.so` — zero filename collision, zero overlap:
python3 tools/packaging/build_native_wheel.py \
  --ggml-lib-dir "$PWD/build-ggml-cuda/bin" \
  --variant cuda \
  --plat-name linux_x86_64 \
  --out-dir "$PWD/dist"

# Install CPU-only OR CPU + CUDA via the local wheel directory:
pip install --no-index --find-links "$PWD/dist" zwaan-inference==0.1.0b5
pip install --no-index --find-links "$PWD/dist" "zwaan-inference[cuda]==0.1.0b5"
```

Proprietary NVIDIA CUDA runtime libraries (`libcudart`, `libcublas`, `libcublasLt`) are never redistributed inside either wheel; at runtime `zwaan.NativeEngine` and the bundled `zwaan`/`zwaand` entry points discover your installed system CUDA runtime or official NVIDIA PyPI runtime wheels (`nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`). Uninstalling `zwaan-inference-cuda` cleanly returns `zwaan-inference` to CPU execution.

## 4. Temporary Reference Backend (`llama.cpp` Transition)

See [`integrations/llama.cpp/README.md`](../../integrations/llama.cpp/README.md) for the exact pinned revision (`1579b02545274244eb159d204218d8dfab37baf0`) and patch contract. Never rename or rewrite `integrations/llama.cpp/argus.patch` mechanically.

## 5. Python Package (Editable Development Install)

```bash
python3 -m pip install --no-build-isolation --no-deps -e .
```

The Python package has zero third-party runtime dependencies (`dependencies = []`).
