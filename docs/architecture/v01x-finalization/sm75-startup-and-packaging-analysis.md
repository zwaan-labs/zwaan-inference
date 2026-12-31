# SM75 Startup Overhead, PTX JIT Cache & CUDA Wheel Packaging Analysis (`#34`)

- **Date:** `2026-12-30`
- **Tracking issues:** `#34` (SM75 PTX JIT & Z6 dynamic-shape CUDA Graph bucketization), `#41` (PEP 503 `--find-links` multi-arch CUDA wheels)
- **Status:** Diagnostics & persistent cache mitigation implemented; **no separate distribution channel introduced** (awaiting maintainer approval under `#41`).

## 1. Empirical T4 Cold vs. Warm Startup Breakdown

Measured on physical Tesla T4 (`SM75`) using `tools/validation/cuda_startup_diag.py --isolate-jit-cache` (`OLMoE` fixture, PR `#131` recovery campaign `s1_cuda_startup_t4.json`):

| Phase | Cold Cache (`ms`) | Warm Cache (`ms`) | Cold − Warm (`ms`) | Attribution |
| --- | ---: | ---: | ---: | --- |
| `engine_init` | `821.51` | `461.38` | `360.13` | Library load + CUDA backend init (warm OS page cache) |
| `model_load` | `986.96` | `104.92` | `882.04` | Model I/O (`250.2 MB read_bytes`, `mincore` `0 -> 238.5 MiB` cold) |
| `context_create_and_hw_probe` | `15,032.51` | `509.74` | **`14,522.77`** | SM75 PTX JIT during adaptive probe kernels |
| `first_prefill` | `112,669.72` | `1,233.85` | **`111,435.87`** | SM75 PTX JIT during first MoE/attention prefill |
| `steady_prefill` | `801.37` | `824.71` | `−23.34` | Steady-state compute (`0` majflt, `0` disk reads) |
| **Total cold→steady** | **`129,510.70`** | **`2,309.89`** | **`125,958.64` JIT** | **`19` JIT cache files (`89.19 MB`)** |

**Key findings:**
1. **`97.3%` of cold startup (`125.96 s` of `129.51 s`) is SM75 PTX JIT compilation** caused by `75-virtual` in the PyPI CUDA wheel (`CUDA_ARCHITECTURES="75-virtual;80-virtual;86-real;89-real"`).
2. **`cuBLAS`/VMM warmup (`warm first_prefill - steady_prefill`) is only `409.15 ms`** once the persistent CUDA compute cache is populated.
3. Model I/O (`986.96 ms` cold) and hardware probe + CUDA context init (`509.74 ms` warm) are secondary.

## 2. Wheel Size Budget & Native `75-real` SASS Evaluation

Current `.github/workflows/publish-pypi.yml` configuration:
- `CUDA_ARCHITECTURES: "75-virtual;80-virtual;86-real;89-real"`
- `-DGGML_CUDA_COMPRESSION_MODE=size`
- CI gate: `--max-mib 99` (PyPI default per-file cap: `100 MiB`)
- Measured wheel size (`zwaan_inference_cuda-0.1.1a1`): **`97.92 MiB`** (`2.08 MiB` remaining headroom)

| Option | Fits 100 MiB PyPI Cap? | SM75 First-Run UX | Maintenance / Tradeoff |
| --- | --- | --- | --- |
| Keep `75-virtual;80-virtual;86-real;89-real` + default `1 GiB` JIT cache (**chosen for `v0.1.x`**) | **Yes (`97.92 MiB`)** | First launch JITs (`~126 s` OLMoE, `~90 MB` cached); warm launches **`2.31 s`** | Zero new distribution channels; preserves all 4 archs (`SM75/80/86/89`). |
| Add `75-real` SASS into single PyPI wheel | **No** (estimated `+25–35 MiB` `[MODELED]`, exceeds `100 MiB`) | Fast cold start on SM75 | Fails `--max-mib 99` and PyPI upload without special PyPI quota increase. |
| Drop `89-real` to `89-virtual` to fit `75-real` | Uncertain | Moves `~100+ s` JIT penalty onto Ada (`RTX 40xx`) users | Regresses newer consumer GPU UX; rejected. |
| Split arch-specific wheels via PEP 503 `--find-links` (`#41`) | N/A (GitHub Releases) | Native SASS for `75-real`, `80-real`, `86-real`, `89-real` | **Requires separate maintainer approval** (tracked in `#41`; not created here). |

## 3. Mitigations Implemented in `v0.1.x`

1. **`zwaan/_native_loader.py`:** `_apply_cuda_jit_cache_defaults()` sets `CUDA_CACHE_MAXSIZE=1073741824` (`1 GiB`) via `os.environ.setdefault` strictly when a CUDA plugin directory is discovered and neither `CUDA_CACHE_DISABLE=1`, `ZWAAN_NO_CUDA_CACHE_DEFAULTS=1`, nor an explicit user `CUDA_CACHE_MAXSIZE` is set. Prevents NVIDIA's smaller default cache cap from evicting `~89+ MB` SM75 JIT artifacts when switching models.
2. **`zwaan/_native_loader.py`:** `cuda_jit_cache_status()` inspects cache path, size limit, file count, and byte count without waking or initializing any GPU.
3. **`tools/validation/cuda_startup_diag.py`:**
   - Fixed `audit_cuda_discovery()` to locate `libggml-cuda.so*` / `ggml-cuda.dll` alongside `eng_lib.parent` (resolves `plugin_so_absent` observed on local-build T4 runs).
   - Added explicit `phase_attribution` (`model_io_cold_ms`, `cuda_init_and_hw_probe_warm_ms`, `ptx_jit_estimated_ms`, `cublas_vmm_warmup_ms`) and `--cuda-cache-maxsize` (default `1 GiB`).

## 4. Remaining Work (`#34` Stays `OPEN`)

- Clean-wheel `NativeEngine` SM75 validation run verifying `cuobjdump` target classification (`ptx_only_virtual` for `sm_75`) and `CUDA_CACHE_MAXSIZE=1 GiB` persistence across two distinct models (`[NOT TESTED]`).
- Multi-shape CUDA Graph bucketization / `cudaErrorGraphExecUpdateFailure (910)` evaluation (Z6 scope).
- Separate decision on PEP 503 `--find-links` multi-arch wheels (`#41`).
