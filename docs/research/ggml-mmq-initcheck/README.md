# Research Note: `ggml-cuda` MMQ `src1_q8_1_padding` Uninitialized Global Reads (`initcheck`)

> **Status:** Tracked separately from the FlashAttention `VKQ_C` FP16 accumulation note ([`../ggml-fattn-fp16acc/`](../ggml-fattn-fp16acc/)). Production GGML substrate `1579b02` is unmodified during Z3 closure. **Do not suppress `initcheck` findings or claim the full end-to-end CUDA execution path is `initcheck`-clean while these reports remain unresolved.**

## 1. Summary

NVIDIA `compute-sanitizer --tool initcheck` reports **38,800** uninitialized 4-byte global memory reads during `z3_native_live` on SM86 (`25,080` in `mul_mat_q<(ggml_type)2, 16, ...>` and `13,720` in `mul_mat_q<(ggml_type)2, 32, ...>`), and **14,332** during a 17-token prefill on the published **`zwaan-inference==0.1.0a4`** PyPI wheel (`mul_mat_q<(ggml_type)2, 24, ...>`).

All observed reads fall strictly inside the allocated `src1_q8_1_padding` tail of the `ctx.pool()` staging buffer (`mmq.cu:269-281`), which `quantize_mmq_q8_1` never writes and `mul_mat_q_process_tile` loads unconditionally (`mmq.cuh:979-1002`). Even aligned batch sizes `B == J` (`B=16, J=16` and `B=32, J=32`) trigger uninitialized reads because `tile_y` loads `GGML_PAD(J * MMQ_TILE_Y_K, nwarps * warp_size)` ints (`768` vs `576` ints for `B=16`; `1280` vs `1152` ints for `B=32`).

- **Exact count formula verified on standalone pure-GGML (`K=896, N ∈ {896, 4864}`, 45 I-tiles):** `count = 45 × (pad_up(J × 36, 256) − B × 36)`:
  - `B=16, J=16`: `45 × (768 − 576) = 8,640` (observed: `8,640`).
  - `B=17, J=24`: `45 × (1024 − 612) = 18,540` (observed: `18,540`).
  - `B=32, J=32`: `45 × (1280 − 1152) = 5,760` (observed: `5,760`).
  - `B=33, J=40`: `45 × (1536 − 1188) = 15,660` (observed: `15,660`).
  - `B=5` (`MMVQ` path, not `MMQ`): `0`.

## 2. Standalone Reproducer (Zero Zwaan Dependencies)

- File: [`repro_ggml_mmq_initcheck.cpp`](repro_ggml_mmq_initcheck.cpp)
- SHA256: `7fba95fc446a2767223c9b49e120ee4ed4fceea85f48e9744a4c98cbdb39b43a`
- Build against a pure `GGML_BACKEND_DL=ON` build directory (avoid mixing `GGML_BACKEND_DL=OFF` `rpath` libraries):
  ```bash
  g++ -std=c++17 -O2 -Wall -Wextra -I<ggml>/include \
    repro_ggml_mmq_initcheck.cpp -L<ggml-dl-bin> -Wl,-rpath,<ggml-dl-bin> \
    -lggml -lggml-base -o /tmp/repro_ggml_mmq_initcheck
  ZWAAN_GGML_BIN=<ggml-dl-bin> compute-sanitizer --tool initcheck \
    /tmp/repro_ggml_mmq_initcheck 17 1
  ```

## 3. Source-Level Dataflow Analysis

- **Allocation (`mmq.cu:269-278`):** `src1_q8_1_padding = round_up(J_best * sizeof(block_q8_1_mmq), nthreads_best * sizeof(int))`. `quantize_mmq_q8_1` (`quantize.cu:540-638`) zeroes `xi` for `i0 >= ne00` up to `ne10_padded`, so all valid `[0 .. nbytes_src1_q8_1_valid)` bytes are initialized, while the trailing `src1_q8_1_padding` bytes are left uninitialized.
- **Load (`mmq.cuh:979-1002`):** Every thread block loads `tile_y[l] = by0[l]` across `l < GGML_PAD(J * MMQ_TILE_Y_K, nwarps * warp_size)`. On the final `K` iteration, loads past `ncols_y * sz` hit `src1_q8_1_padding` (not out of bounds; `memcheck` reports `0 errors`).
- **Compute & Store (`mmq-vec-dot.cuh:245-265`, `mmq.cuh:484,544,1419,1456`):** Each output column `j` in `sum` uses only column `j` of `tile_y` and `dB[j]`. Both `write_back_dp4a` (`mmq.cuh:484`), `write_back_mma` (`mmq.cuh:544`), and Stream-K `mul_mat_q_stream_k_fixup` (`mmq.cuh:1419,1456`) guard writes with `if (j >= j_sup) return/continue;`. Extra loaded lanes with `l >= J * MMQ_TILE_Y_K` are never read by `vec_dot`.
- **Untested branch:** The MoE `ids` path (`mmq.cu:327-360`, including `ids_dst` and `src1_scale` padding) is not exercised by dense Qwen2.5-0.5B-Instruct Q4_0 and remains untested.

## 4. Upstream Status

- Checked `ggml-org/llama.cpp` `master` commit **`5ceda6dfc410503d493fb303e9ddb72e0b4ef6f5`** (`2026-12-19T18:59:57Z`): `ggml/src/ggml-cuda/mmq.cu:280-295,359-364` still leaves `src1_q8_1_padding` uninitialized (`cudaMemsetAsync` only clears `src0`/`gate` compute-buffer padding at line `237`). Not fixed upstream.

## 5. Controlled Padding-Pattern & Isolated Fix Experiments (SM86, RTX 3050 Ti)

An isolated `ggml-1579b02` `GGML_BACKEND_DL=ON` SM86 build (`/tmp/mmq-research/build-pat`, zero changes to production substrate) added an env-controlled `cudaMemsetAsync(src1_q8_1.get() + nbytes_src1_q8_1_valid, mode, src1_q8_1_padding, stream)` for modes `none`, `0x00`, `0xFF` (`-NaN`), `0x7F` (`+NaN`), `0x7C` (`+Inf`), `0xAA`, and `0x55`.

### 5.1 Bit-Exactness & `initcheck` Verification

| Workload | Shapes | Patterns Tested | Valid Output Diffs | Non-finite | `initcheck` (`none` -> `0x00`) |
|---|---|---|---|---|---|
| Standalone pure-GGML | `K=896, N ∈ {896, 4864}, B ∈ {16, 17, 32, 33}` | 7/7 (`28` runs) | **`0`** (`fnv64` exact) | `0` | `8,640 / 18,540 / 5,760 / 15,660` -> **`0`** |
| Full Qwen2.5-0.5B Q4_0 (`151,936` logits) | `n_tok ∈ {16, 17, 32, 33}` | 7/7 (`28` runs) | **`0`** (raw `.bin` exact) | `0` | — |
| `z3_native_live` (Graphs ON, `970823ab17a33f6a`) | Full suite (contig + paged + RNG) | `none` vs `0x00` | PASS | `0` | **`38,800` -> `0`** (`98.84s` -> `69.20s`) |

### 5.2 Naive `cudaMemsetAsync` Overhead (Qwen2.5-0.5B Q4_0, `iters=100`, 3 Alternating A/B/A Pairs, SM86)

| `n_tok` | `none` Median (ms) | `0x00` Median (ms) | Delta (ms) | Delta (%) |
|---:|---:|---:|---:|---:|
| 17 | 5.4323 `[5.4100, 5.4773, 5.4323]` | 5.9902 `[6.0422, 5.9902, 5.8887]` | `+0.5579` | **`+10.27%`** |
| 32 | 6.0089 `[5.9962, 6.0089, 6.0247]` | 6.2274 `[6.2004, 6.2274, 6.2377]` | `+0.2185` | `+3.64%` |
| 33 | 6.3311 `[6.3686, 6.3045, 6.3311]` | 6.5188 `[7.9279, 6.5188, 6.5168]` | `+0.1877` | `+2.96%` |
| 64 | 7.7891 `[7.7891, 7.7764, 7.7933]` | 8.0014 `[8.0000, 8.0014, 8.0299]` | `+0.2123` | `+2.73%` |
| 128 | 11.5269 `[11.5248, 11.5269, 11.5338]` | 11.8056 `[11.7855, 11.8136, 11.8056]` | `+0.2787` | `+2.42%` |

Adding a separate `cudaMemsetAsync` kernel launch per `MUL_MAT_Q` (`168` launches per forward pass) adds `+0.19–0.56 ms` (`+2.4%` to `+10.3%`) prefill latency overhead. Do **not** integrate naive `cudaMemsetAsync`. A preferred upstream fix would zero the tail inside `quantize_mmq_q8_1` (zero extra kernel launch) or predicate `tile_y` loads against `ncols_y * sz` on the final `K` block.

## 6. Release-Impact Classification

- **Memory safety (out-of-bounds):** No demonstrated violation on dense `!ids` Q4_0 (`memcheck`: `0 errors` on SM86 and SM75; reads stay inside `src1_q8_1_padding`).
- **Numerical correctness:** No demonstrated corruption on dense `!ids` Q4_0 (`0` bit diffs across all `28` standalone and `28` full-vocab Qwen2.5-0.5B pattern tests, including `NaN`/`Inf` fill patterns).
- **Sanitizer hygiene & observability:** **P2 (unresolved `initcheck` noise, non-blocking for Z3 dense correctness/memory safety, NOT `initcheck`-clean).** All 38,800 errors prevent declaring the full CUDA path `initcheck`-clean and can mask future genuine uninitialized reads unless resolved upstream (without suppressing reports).
- **Side note discovered during repro:** Pre-existing local `/tmp/z2-ggml-bin/libggml.so.1` carries an `rpath` resolving `libggml-cuda.so.1` to `scratch/llama.cpp-v240/build-cuda/bin/libggml-cuda.so.1` (`GGML_BACKEND_DL=OFF`); standalone DL experiments must link against a pure `GGML_BACKEND_DL=ON` directory (as `/tmp/mmq-research/lib-pat` does).
