# `engine/` — Native C++17 Execution Engine

## Responsibility

Implements Zwaan Inference's zero-`libllama` native runtime directly over unmodified upstream GGML `1579b02`, emitting `libzwaan_native_core.so`, `libzwaan_native_runtime.so`, `libzwaan_native_engine.so` (`47` frozen C99 ABI v1 symbols), and optional `libzwaan_native_ext.so` (`57` additive extension symbols).

## Main Submodules

- **`cmake/ggml_substrate/`** — Isolated CMake wrapper building unmodified `libggml` (zero patches, zero `libgomp` in release builds).
- **`include_internal/`** — Internal C++ headers (`zwaan_buffer_pool.h`, `zwaan_residency.h`, `zwaan_admission.h`, `zwaan_kv_cache.h`, `zwaan_paged_kv.h`, `zwaan_expert_cache.h`, `zwaan_glm_elastic.h`, `zwaan_spec_framework.h`, `zwaan_engram_io_ring.h`, `zwaan_qwen2_runner.h`).
- **`src/`** — Implementation units grouped into:
  - Core: `zwaan_gguf_*.cpp`, `zwaan_quant_caps.cpp`, `zwaan_buffer_pool.cpp`, `zwaan_residency.cpp`, `zwaan_cpu_isa.cpp`, `zwaan_kernel_dispatch.cpp`, `zwaan_autotune.cpp`, `zwaan_safetensors_loader.cpp` *(synthetic-only)*.
  - Runtime: `zwaan_arch_*.cpp`, `zwaan_qwen2_*.cpp`, `zwaan_kv_cache.cpp`, `zwaan_paged_kv_*.cpp`, `zwaan_expert_cache*.cpp`, `zwaan_moe_split_*.cpp`, `zwaan_recurrent_*.cpp`, `zwaan_sampling.cpp`, `zwaan_tokenizer*.cpp`, `zwaan_engram_*.cpp`, `zwaan_mgpu_*.cpp` *(synthetic-only)*.
  - Experimental opt-in: `zwaan_glm_*.cpp`, `zwaan_paged_kv_glm.cpp`, `zwaan_qwen2_glm.cpp`, `zwaan_spec_*.cpp`.
  - Public ABI facade: `zwaan_native_abi_{lifecycle,exec}.cpp`, `zwaan_ext_abi_*.cpp`.
  - Optional legacy reference/compat (OFF by default): `llama_ref_*.cpp`, `argus_abi_compat.cpp`.
- **`tests/`** — Internal engine tests wired when `-DZWAAN_BUILD_TESTS=ON`.

## Relationships

- Exports public C99 symbols defined in [`../include/`](../include/README.md).
- Loaded by [`../rust/`](../rust/README.md) (`zwaan-core::engine`, `ext_ffi.rs`) and [`../zwaan/`](../zwaan/README.md) (`NativeEngine`).
- Consumes `libggml` / `libggml-base` as a compute substrate (`D-10`); never links `libllama` in native-only builds.

## Build & Test

```bash
# 1. Build isolated GGML 1579b02 substrate
cmake -S engine/cmake/ggml_substrate -B build-ggml \
  -DZWAAN_GGML_SRC_DIR="$GGML_SRC" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=ON
cmake --build build-ggml -j"$(nproc)"

# 2. Build native libraries + C++ tests
cmake -S engine -B build-native -DCMAKE_BUILD_TYPE=Release \
  -DZWAAN_BUILD_REFERENCE=OFF -DZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF -DZWAAN_BUILD_TESTS=ON \
  -DZWAAN_GGML_INCLUDE_DIR="$GGML_SRC/include" \
  -DZWAAN_GGML_LIB_DIR="$PWD/build-ggml/bin" \
  -DZWAAN_OUTPUT_DIR="$PWD/build-native/out"
cmake --build build-native -j"$(nproc)"
```

## Documentation Links

- [Canonical Architecture Guide](../docs/architecture/README.md)
- [Building from Source](../docs/installation/building-from-source.md)
- [ZAEF Experimental Boundaries](../docs/research/zaef/README.md)
- [Tests Overview](../tests/README.md)
