# Research Note: `ggml-cuda` `fattn-mma-f16` `VKQ_C` FP16 Accumulation & Row-Offset Sensitivity

> **Status:** Separate upstream GGML research track (not part of Z3 release-critical fixes; production GGML substrate `1579b02` is intentionally unmodified during Z3 closure; draft issue below has NOT been posted externally).

## 1. Summary

When `ggml_flash_attn_ext` runs on NVIDIA Tensor Core GPUs (`BEST_FATTN_KERNEL_MMA_F16` on SM75 Turing and SM86 Ampere), shifting an identical contiguous sequence of KV rows across an **8-row MMA tile boundary** changes attention output by up to **`1.330e-03`** (`max_abs`) — roughly **8,700×–11,000×** larger than `ggml_mul_mat + ggml_soft_max_ext` with `GGML_PREC_F32` (`0.000e+00` to `1.192e-07`), even when the caller sets `ggml_prec_set_acc(fa, GGML_PREC_F32)`.

In multi-sequence continuous batching with contiguous KV packing (where sequences occupy arbitrary row offsets such as `[0..4]`, `[5..9]`, `[10..14]`), this Layer-0 error (`2.930e-05` in `__fattn__-0` on Qwen2.5-0.5B-Instruct Q4_0) propagates through 24 layers to `~0.32–0.40` logit drift. Under stochastic sampling (`seed=777, temp=0.8`), on Tesla T4 SM75 step 4, a `0.0055` rank swap between `#1` (`264`: `18.066` vs `18.109`) and `#2` (`7407`: `18.060` vs `18.150`) exchanged their CDF intervals across the identical PCG32 draw `0.739705701` (`7407` vs `264`).

## 2. Standalone Reproducer (Zero Zwaan Dependencies)

- File: [`repro_ggml_fattn_row_offset.cpp`](repro_ggml_fattn_row_offset.cpp)
- SHA256: `128fd175b0a76ea253a155b984e40d189836abefcf31e1c3885e444013d12464`
- Build & run:
  ```bash
  g++ -std=c++17 -O2 -Wall -Wextra -I<ggml>/include \
    repro_ggml_fattn_row_offset.cpp -L<ggml-bin> -Wl,-rpath,<ggml-bin> \
    -lggml -lggml-base -o /tmp/repro_ggml_fattn_row_offset
  ZWAAN_GGML_BIN=<ggml-bin> /tmp/repro_ggml_fattn_row_offset
  ```
- Keeps `Q`, `K`, `V`, mask semantics, `n_kv`, tensor dimensions, and strides identical; sweeps physical KV row offsets `[0..64] ∪ {96, 128, 192, 240, 248, 250}`.

## 3. Measured Results (`ggml` `1579b02545274244eb159d204218d8dfab37baf0`)

| Backend | Mode | `n_q` | `n_kv` | `seq` | Exact-Zero Offsets | Worst Offset | Worst `max_abs` |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU (i5-11300H) | FA (`F16`) | 1 / 3 / 15 | 256 / 512 | 5 / 6 | 71/71 | — | `0.000e+00` |
| CPU (Xeon Colab) | FA (`F16`) | 1 / 3 / 15 | 256 / 512 | 5 / 6 | 71/71 | — | `0.000e+00` |
| CPU (i5-11300H) | STD (`F16`) | 1 / 3 / 15 | 256 / 512 | 5 / 6 | 51–55/71 | 12 / 14 | `3.576e-07` |
| SM86 (RTX 3050 Ti) | FA (`MMA_F16`) | 1 | 256 | 5 | 39/71 (`off%8 ∈ {0..3}`) | 4 | **`1.224e-03`** |
| SM86 (RTX 3050 Ti) | STD (`F16`) | 1 | 256 | 5 | 71/71 | — | `0.000e+00` |
| SM86 (RTX 3050 Ti) | FA (`MMA_F16`) | 3 | 256 | 5 | `off%8 ∈ {0,2}` exact (`{1,3}`: `2.38e-7`) | 4 | **`1.330e-03`** |
| SM86 (RTX 3050 Ti) | FA (`MMA_F16`) | 15 | 256 | 5 | 23/71 | 5 | **`1.283e-03`** |
| SM86 (RTX 3050 Ti) | STD (`F16`) | 15 | 256 | 5 | 39/71 | 4 | `1.192e-07` |
| SM86 (RTX 3050 Ti) | FA (`MMA_F16`) | 3 | 64 (`gqa_opt=false`) | 5 | 32/65 | 4 | **`1.330e-03`** |
| SM86 (RTX 3050 Ti) | FA (`MMA_F16`) | 3 | 512 | 6 | 23/71 (`off%8 ∈ {0,2}`) | 3 | **`1.037e-03`** |
| SM86 (RTX 3050 Ti) | STD (`F16`) | 3 | 512 | 6 | 31/71 | 3 | `1.192e-07` |
| SM75 (Tesla T4) | FA (`MMA_F16`) | 1 | 256 | 5 | 39/71 (`off%8 ∈ {0..3}`) | 4 | **`1.224e-03`** |
| SM75 (Tesla T4) | STD (`F16`) | 1 | 256 | 5 | 71/71 | — | `0.000e+00` |
| SM75 (Tesla T4) | FA (`MMA_F16`) | 3 | 256 | 5 | 23/71 | 4 | **`1.330e-03`** |
| SM75 (Tesla T4) | STD (`F16`) | 3 | 256 | 5 | 69/71 | 62 | `5.960e-08` |
| SM75 (Tesla T4) | FA (`MMA_F16`) | 15 | 256 | 5 | 23/71 | 5 | **`1.283e-03`** |
| SM75 (Tesla T4) | STD (`F16`) | 15 | 256 | 5 | 39/71 | 4 | `1.192e-07` |
| SM75 (Tesla T4) | FA (`MMA_F16`) | 3 | 64 (`gqa_opt=false`) | 5 | 32/65 | 4 | **`1.330e-03`** |
| SM75 (Tesla T4) | FA (`MMA_F16`) | 3 | 512 | 6 | 23/71 | 3 | **`1.037e-03`** |
| SM75 (Tesla T4) | STD (`F16`) | 3 | 512 | 6 | 71/71 | — | `0.000e+00` |

## 4. Source-Level Root Cause & Precision-Contract Assessment

- `ggml/include/ggml.h:1275` documents:
  > `GGML_PREC_F32 - requires accumulation of the results in F32`
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp:9501` honors this for FlashAttention:
  `const bool f32acc = !ctx->device->fp16 || !ggml_vk_prec_allows_f16acc(ggml_prec_get_acc(dst)) || k->type == GGML_TYPE_BF16;`
- `ggml/src/ggml-cuda/fattn-mma-f16.cuh:1016-1032` (and upstream `ggml-org/llama.cpp` `master` commit `d2413cefa`, 2026-12-19T17:14:41Z, lines `1090-1130`) hardcodes `T_C_VKQ = tile<16, 8, half2>` / `tile<16, 4, half2>` for NVIDIA Tensor Cores. `ggml_prec_get_acc` has **zero references** across `fattn.cu`, `fattn-common.cuh`, and `fattn-mma-f16.cuh` in both `1579b02` and `master` `d2413cefa`.
- Instruction comparison (`ggml/src/ggml-cuda/mma.cuh:1126-1172`):
  - **SM86 (`__CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE`)**: `KQ` uses `m16n8k16.row.col.f32.f16.f16.f32`; `VKQ` uses `m16n8k16.row.col.f16.f16.f16.f16` (FP16 accumulator `half2`).
  - **SM75 (Turing)**: `m16n8k16` is unavailable, so `mma.cuh` emits `2×` or `4× m16n8k8.row.col.f16.f16.f16.f16` (intermediate FP16 rounding every 8 KV rows).
- **Assessment:** **Precision-contract violation / undocumented backend limitation** relative to `ggml.h:1275` and `ggml-vulkan.cpp:9501`. FP16 `VKQ_C` accumulation is clearly an intentional throughput/register optimization for default `GGML_PREC_UNDEFINED`/`GGML_PREC_F16`, but silently ignoring explicit `GGML_PREC_F32` breaks the documented contract.

## 5. Status of Upstream Research & Follow-Up

- Verified **still present** on `ggml-org/llama.cpp` `master` @ `d2413cefa` (2026-12-19); GitHub search found no open issue specifically covering `VKQ_C` `half2` ignoring `GGML_PREC_F32` in `fattn-mma-f16.cuh`.
- **Isolated FP32-accumulator experiment (`NOT_RUN` during Z3 closure):** In a separate research worktree, evaluate templating `T_C_VKQ` on `float` (`m16n8k16.f32.f16.f16.f32` / `2× m16n8k8.f32.f16.f16.f32`) when `ggml_prec_get_acc(dst) == GGML_PREC_F32`, measuring numerical error across row offsets, `ptxas` register count, occupancy, tok/s throughput, and VRAM overhead.

## 6. Draft Upstream Issue Candidate (NOT Posted)

> **Title:** `CUDA: ggml_flash_attn_ext (fattn-mma-f16) ignores GGML_PREC_F32 on VKQ_C accumulator (up to 1.3e-3 row-offset drift)`
>
> **Body summary:**
> - `ggml.h` defines `GGML_PREC_F32` as requiring F32 accumulation, and `ggml-vulkan` checks `ggml_prec_get_acc(dst)` in FlashAttention.
> - `ggml-cuda` `fattn-mma-f16.cuh` (`d2413cefa`) never checks `ggml_prec_get_acc(dst)` and hardcodes `T_C_VKQ` as `half2` (`mma.sync.aligned.m16n8k16/k8...f16`).
> - Attach minimal standalone `repro_ggml_fattn_row_offset.cpp` (zero external deps) showing `0.000e+00` on CPU FA, `0–1.2e-7` on CUDA standard attention, and `1.04e-3..1.33e-3` on both SM75 (T4) and SM86 (RTX 3050 Ti) whenever contiguous KV rows straddle an 8-row MMA tile boundary.
> - Proposed fix direction: either dispatch `T_C_VKQ = float` (or fall back to `tile`/`vec`/F32-accum path) when `ggml_prec_get_acc(dst) == GGML_PREC_F32`, or explicitly document / return `false` from `ggml_prec_set_acc` / `supports_op` if FP16 `VKQ_C` is the only intended MMA contract.

## 7. Controlled Tile-Aligned Contiguous KV Experiment (`2026-12-20`, Benny Labs HF Topic 194039 #17)

Standalone reproducer: [`repro_tile_aligned_kv.cpp`](repro_tile_aligned_kv.cpp) (zero Zwaan runtime deps; production GGML kernels unmodified).

**Attribution:** Experiment proposed by Benny Labs ([HF topic 194039 post #17](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039/17), `2026-12-20T12:33:36Z`).

Measured on **RTX 3050 Ti (`SM86`)**, `ggml` `1579b02`:

- **Representative batch padding overhead** (`seq_lens = {5, 13, 37, 64, 129, 200, 311, 505}`):
  `tile=8`: **`1.90%`**, `tile=16`: **`5.06%`**, `tile=32`: `11.39%`, `tile=64`: `21.52%`, `tile=128`: `51.90%`, `tile=256`: `102.53%`.

| Mode | `hd` | `nh/nkv` | `n_q` | `n_kv` | `seq` | Exact / Total | Worst Unaligned | `align=8` | `align=16` | Mean (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FA_contig` | 64 | 14/2 | 1 | 256 | 5 | 37/69 | `3.211e-04` (`o=14`) | `0.000e+00` | `0.000e+00` | 30.1 |
| `STD_contig` | 64 | 14/2 | 1 | 256 | 5 | 69/69 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 44.1 |
| `FA_align16` | 64 | 14/2 | 1 | 256 | 5 | 68/68 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 28.6 |
| `FA_contig` | 64 | 14/2 | 3 | 256 | 5 | 21/69 | `3.211e-04` (`o=14`) | `0.000e+00` | `0.000e+00` | 30.4 |
| `FA_align16` | 64 | 14/2 | 3 | 256 | 5 | 68/68 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 30.1 |
| `FA_contig` | 64 | 14/2 | 15 | 256 | 5 | 21/69 | `4.206e-04` (`o=4`) | `0.000e+00` | `0.000e+00` | 38.7 |
| `FA_align16` | 64 | 14/2 | 15 | 256 | 5 | 68/68 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 37.8 |
| `FA_contig` | 64 | 14/2 | 3 | 512 | 6 | 22/70 | `2.210e-04` (`o=11`) | `0.000e+00` | `0.000e+00` | 32.3 |
| `FA_align16` | 64 | 14/2 | 3 | 512 | 6 | 70/70 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 31.7 |
| `FA_contig` | 128 | 8/2 | 3 | 512 | 6 | 22/70 | `3.604e-04` (`o=3`) | `0.000e+00` | `0.000e+00` | 31.1 |
| `FA_align16` | 128 | 8/2 | 3 | 512 | 6 | 70/70 | `0.000e+00` | `0.000e+00` | `0.000e+00` | 30.4 |

**Interpretation (SM86 only; NOT generalized across all GPUs/kernels):** Aligning contiguous sequence KV row starts to multiples of the measured MMA tile boundary (`8` rows here, `1.90%` padding) eliminates row-offset divergence (`0.000e+00`) across all 5 short-sequence shapes without sacrificing latency. Targeted FP32 `VKQ_C` accumulation (`#35`) remains a separate Z6 kernel experiment to isolate accumulation-precision effects from tile-partition effects; production GGML kernels were NOT modified. Saved-state compatibility contract (incl. effective attention semantics) is implemented in `engine/include_internal/zwaan_state_compat.h`.

### 7.1 Extended Z4.1b Distributions, Shapes & Batch-Permutation Check (SM86, `2026-12-20`)

Added 4 realistic 64-sequence distributions, 2 extra shapes (`hd=128` `16/8`, `hd=256` `4/1`), and a batch-permutation test (`{13,37,7,25}` vs reversed order) in [`repro_tile_aligned_kv.cpp`](repro_tile_aligned_kv.cpp):

| Distribution | `t=8` | `t=16` | `t=32` | `t=64` | `t=128` | `t=256` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `canary_8` | 1.90% | 5.06% | 11.39% | 21.52% | 51.90% | 102.53% |
| `short_chat_64` (`U[8,64]`) | 8.65% | 16.26% | 35.64% | 77.16% | 254.33% | 608.65% |
| `bimodal_rag_64` | 1.08% | 2.30% | 5.13% | 9.86% | 25.28% | 51.09% |
| `longtail_64` (`[4,1024]`) | 1.94% | 4.25% | 9.00% | 18.52% | 43.53% | 95.72% |
| `uniform_1k_64` (`U[1,1024]`) | 0.80% | 1.53% | 2.95% | 6.48% | 13.15% | 28.51% |

- All 7 tested single-sequence shapes (`hd=64,128,256`) gave `0.000e+00` at `a=8` and `a=16`, with `FA_align16` slightly faster than unaligned `FA_contig` on every shape (`28.4 vs 29.8`, `42.1 vs 44.4`, `27.8 vs 28.8`, `29.7 vs 31.1 µs`).
- **Key Z4.1b finding (Batch Permutation, FA `hd=64`, `14/2`, `n_q=1`, `n_kv=256`, `{13,37,7,25}` vs reversed):**
  - `perm_tile=1`: `worst_max_abs = 1.785e-04`
  - `perm_tile=8`: `worst_max_abs = 6.299e-05` (**non-zero** for longer sequences!)
  - `perm_tile=16`: `worst_max_abs = 1.490e-08` (4,200× reduction, single F32 ULP)
  - `perm_tile=32`: `worst_max_abs = 1.490e-08`
- This proves **`tile=8` cannot be hardcoded globally**: longer sequences hit an additional partition boundary between 8 and 16 rows. Remains research-only until cross-architecture validation completes.

### 7.2 Cross-Architecture Confirmation on Tesla T4 (`SM75`, `2026-12-20`)

Exact same standalone reproducer (`repro_tile_aligned_kv.cpp`, production GGML unmodified) executed on Colab **Tesla T4 (`SM75`, `15360 MiB`, CUDA `13.0`)**:

- All 7 single-sequence shapes (`hd=64,128,256`) matched SM86 identically (`0.000e+00` at `a=8/16/32/64/256`; unaligned `FA_contig` worst `2.210e-04 .. 4.206e-04`), with `FA_align16` faster than unaligned `FA_contig` on 6/7 shapes (`33.9 vs 47.9`, `38.6 vs 45.5`, `46.0 vs 46.8`, `38.5 vs 39.4`, `44.7 vs 44.9 µs`).
- **Batch permutation (`{13,37,7,25}` vs reversed, `hd=64`, `14/2`, `n_q=1`, `n_kv=256`):**
  - `perm_tile=1`: `1.785e-04`
  - `perm_tile=8`: `6.299e-05`
  - `perm_tile=16`: `1.490e-08`
  - `perm_tile=32`: `1.490e-08`
- Identical bit-for-bit drift magnitudes across **both Turing (`SM75`) and Ampere (`SM86`)** confirm the effect is deterministic MMA tile partitioning inside `ggml-cuda` `fattn-mma-f16`, not architecture-specific noise. Remains research-only pending isolated Z6 FP32 `VKQ_C` accumulation evaluation (`#35`).
