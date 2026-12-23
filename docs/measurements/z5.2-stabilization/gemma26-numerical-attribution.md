# Gemma-4-26B `pp=256` Hybrid Numerical Divergence Attribution (Z5.2 Phase 1)

- **Date:** `2026-12-22`
- **Branch / Base:** `sprint/z5.2-core-stabilization` @ `49444169dad2a42ba294ecba8e8e8603a51b5e70`
- **Oracle:** `llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0` (`scratch/llama.cpp-v240/build-cuda/bin/libllama.so`)
- **Model:** `gemma-4-26B_q4_0-it.gguf` (SHA-256 `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d`, 30 layers, 128 experts, top-8, `shared_kv_layers=0`, vocab `262144`)
- **Prompt:** `prompt_i = 100 + ((i * 97 + 17) % (50000 - 100))` for `i in 0..255` (`fnv1a_64` over little-endian `int32_t` bytes = `d0b724e310b5dad6`)
- **Config:** `n_ctx=512`, `ubatch=512`, `kv=f16`, `threads=4`, `threads_batch=8`, `flash_attn=1`, `ngl=99` with routed experts (`\.ffn_(up|down|gate|gate_up)_(ch|)exps`) kept on CPU (`CUDA0 model buffer = 1504.14 MiB` in `llama.cpp` vs `1504.09 MiB` in Zwaan; `12251.3 MiB` experts on CPU)
- **Hardware / CUDA disclosure:** Local RTX 3050 Ti Laptop GPU (SM86), CUDA `13.5 V13.5.79`, driver `620.85.02`, local `libggml-cpu.so.1` linked with `libgomp` (NOT release CUDA `12.8` / `-DGGML_OPENMP=OFF`).

## Verdict

**`MOE_ROUTER_CASCADE` CONFIRMED — ZERO Zwaan-specific numerical defect.**

No numerical thresholds were relaxed. `ZWAAN_CPU_REPACK=1` remains opt-in (`Q4_0`/`Q4_K` only) and `Q2_K` repack remains disabled.

## Full 262,144-Logit Matched Comparisons (Step 0)

| Comparison | `max_abs` | `rms` | `rel_l2` | `cos` | Top-1 (`logit`, margin) vs Ref |
| --- | ---: | ---: | ---: | ---: | --- |
| `zw_cpu` vs `lo_cpu` (pure CPU, no observer) | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | **`1.00000000`** | `100` (`17.513`, `m=0.048`) == `100` |
| `zw_oo0_nf` vs `lo_oo0_nf` (`GGML_CUDA_DISABLE_FUSION=1`, `oo=0`, no observer) | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | **`1.00000000`** | `100` (`15.971`, `m=0.358`) == `100` |
| `zw_oo1_nf` vs `lo_oo1_nf` (`GGML_CUDA_DISABLE_FUSION=1`, `oo=1`, no observer) | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | **`1.00000000`** | `100` (`18.321`, `m=0.837`) == `100` |
| `all_zw` vs `all_lo` (all 30 layers, `152` tensors, `result_norm`, `result_output`) | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | **`1.00000000`** | `67406` (`17.051`, `m=0.304`) == `67406` |
| `lo_oo0_nf` vs `lo_oo0_rp0` (fusion OFF vs ON **within `llama.cpp` itself**) | `9.181e+00` | `2.265e+00` | `5.463e-01` | `0.85556599` | `100` (`15.971`) vs `100` (`17.529`) |
| `lo_oo0_rp0` vs `lo_cpu` (`llama.cpp` hybrid `oo=0` vs CPU) | `9.206e+00` | `2.084e+00` | `4.739e-01` | `0.88263205` | `100` (`17.529`, `m=0.824`) vs `100` |
| `lo_oo1_rp0` vs `lo_cpu` (`llama.cpp` hybrid `oo=1` vs CPU) | `1.505e+01` | `5.174e+00` | `1.177e+00` | `0.40178479` | `67406` (`16.242`, `m=1.487`) vs `100` |
| `lo_oo0_nf` vs `lo_cpu` (`llama.cpp` no-fusion `oo=0` vs CPU) | `1.267e+01` | `3.699e+00` | `8.412e-01` | `0.63617237` | `100` (`15.971`, `m=0.358`) vs `100` |
| `lo_oo1_nf` vs `lo_cpu` (`llama.cpp` no-fusion `oo=1` vs CPU) | `1.454e+01` | `3.773e+00` | `8.579e-01` | `0.65533616` | `100` (`18.321`, `m=0.837`) vs `100` |
| `zw_oo0_rp0` vs `lo_cpu` (Zwaan hybrid `oo=0` vs CPU) | `1.121e+01` | `3.175e+00` | `7.219e-01` | `0.73310466` | `67406` (`17.051`, `m=0.304`) vs `100` |
| `zw_oo1_rp0` vs `lo_cpu` (Zwaan hybrid `oo=1` vs CPU) | `1.456e+01` | `3.445e+00` | `7.834e-01` | `0.70333884` | `237044` (`18.268`, `m=0.203`) vs `100` |
| `zw_oo0_rp0` vs `lo_oo0_rp0` (fusion ON, different fusion boundary) | `7.279e+00` | `1.694e+00` | `3.949e-01` | `0.91991233` | `67406` (`17.051`) vs `100` (`17.529`) |
| `lo_oo1_rp0` vs `lo_oo0_rp0` (`llama.cpp` `oo=1` vs `oo=0`) | `1.289e+01` | `3.665e+00` | `8.839e-01` | `0.69517838` | `67406` (`16.242`) vs `100` (`17.529`) |

## Layer-by-Layer Root Cause (`lo_oo0` vs `lo_cpu` and `zw_oo0` vs `lo_oo0`)

1. **`zw_oo0` vs `lo_oo0` (matched observer boundaries across `L00..L29`):** All `152` captured tensors (`attn_out`/`ffn_inp`, `ffn_moe_probs`, `ffn_moe_down`, `l_out` across layers `0..29`, plus `result_norm` and `result_output`) are **`0.000e+00` bit-exact**. Moreover, `all_lo/result_output.bin` matches unperturbed `zw_oo0_rp0.bin` bit-for-bit (`0.000e+00`).
2. **`lo_oo0` vs `lo_cpu` (earliest divergence inside upstream `llama.cpp 1579b02`):**
   - `attn_norm-0`: `max=1.526e-05` (`cos=1.00000000`).
   - `ffn_moe_probs-0`: `max=8.689e-04`, **`top8_flips=1/256` (gap `0.000003`)**.
   - `ffn_moe_down-0`: `max=1.874e+00`, `cos=0.99377945` (first flipped expert selection).
   - `ffn_moe_probs-1`: **`top8_flips=12/256` (gap `[0.000000, med=0.000126, max=0.001368]`)**.
   - `ffn_moe_probs-2`: **`top8_flips=32/256` (gap `[0.000002, med=0.000127, max=0.000736]`)**.
   - Final `result_output`: `max=1.303e+01`, `cos=0.74501145`.
3. **Why unperturbed `zw_oo0_rp0` differed from `lo_oo0_rp0`:** Purely `ggml-cuda` kernel fusion (`ggml_cuda_try_fuse` FP32 rounding differences on the order of `1e-5`), proved by both:
   - `GGML_CUDA_DISABLE_FUSION=1` (zero observer) producing **`0.000e+00`** for both `oo=0` and `oo=1`, and
   - toggling `GGML_CUDA_DISABLE_FUSION=1` alone inside upstream `llama.cpp 1579b02` producing `max=9.181e+00`, `cos=0.85556599` (the same magnitude as hybrid vs CPU).

## Reproduction

Compiled standalone probes against isolated `/tmp/zwaan-ggml-cuda-z52` (zero `libllama` in Zwaan build) and `scratch/llama.cpp-v240/build-cuda/bin`:
- Pure CPU: `lo_cpu` vs `zw_cpu` -> `gen=[100,236771,236771,236771,236771,236771,236771,236771]`, `max=0.000e+00`.
- Unfused hybrid: `GGML_CUDA_DISABLE_FUSION=1` for `oo=0` (`top1=100, 15.971001`) and `oo=1` (`top1=100, 18.320843`) -> `max=0.000e+00` between Zwaan and `llama.cpp`.

## Clean Vanilla `1579b02` Revalidation (Z5.2 Audit Remediation — `2026-12-23`)

Because `scratch/llama.cpp-v240` carries local dirty modifications (`ggml/` `+704/-44` across 18 files; `src/models/gemma4.cpp`, `ggml-cuda/{fattn,fusion,ggml-cuda}.cu`, `ggml-cpu/repack.cpp` `+199/-24`), the full `pp=256` comparison was re-run against a **clean** `1579b02` checkout (`scratch/llama.cpp-vanilla-v1.1.1`) for both the oracle and Zwaan's `libggml` substrate.

### Exact Oracle Provenance
- **Repository:** `scratch/llama.cpp-vanilla-v1.1.1`
- **Commit:** `1579b02545274244eb159d204218d8dfab37baf0` (tags `v1.1.1`, `b12977`; `git status -s` clean)
- **Build flags:** `CMAKE_BUILD_TYPE=Release`, `CMAKE_CUDA_ARCHITECTURES=86`, `GGML_OPENMP=ON` (`libgomp.so.1`), CUDA 13 (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`) — NOT release CUDA `12.8` / `-DGGML_OPENMP=OFF`.
- **Library SHA-256:**
  - `libllama.so.1.1.1`: `a6681f56433551701035694617a3c3193a29fe0588b07bb960fb95a5aea3e881`
  - `libggml-cuda.so.1.2.0`: `711dffc0f87d503332ffc1689e67f9f036c94484857c05ce77f765ddf9583f7c`
  - `libggml-cpu.so.1.2.0`: `243f1410ed66ccb639068b1f634ff88c2b69c0c9266e2696c705a7f076b59a6a`
  - `libggml-base.so.1.2.0`: `7644a4084d7de6b210b3a3cac21dcf6ddbe4acbd38e31d74405be45601ef6e80`
- **Model:** `gemma-4-26B_q4_0-it.gguf` (SHA-256 `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d`)
- **Prompt FNV-1a (`256` little-endian `int32_t`):** `d0b724e310b5dad6` (`n_vocab=262144`, `gpu_alloc=1504.14 MiB`)

### Clean Vanilla `1579b02` Results (`262,144` logits)

| Comparison | `max_abs` | `rms` | `rel_l2` | `cos` | Top-1 (`logit`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `zw_cpu` vs `van_cpu` | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | **`1.00000000`** | `100` (`17.513`) vs `100` (`17.513`) |
| `zw_oo0_nf` vs `van_oo0_nf` (`GGML_CUDA_DISABLE_FUSION=1`, `oo=0`) | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | **`1.00000000`** | `100` (`15.971`) vs `100` (`15.971`) |
| `zw_oo1_nf` vs `van_oo1_nf` (`GGML_CUDA_DISABLE_FUSION=1`, `oo=1`) | **`0.000e+00`** | **`0.000e+00`** | **`0.000e+00`** | **`1.00000000`** | `100` (`18.321`) vs `100` (`18.321`) |
| `zw_oo0` vs `van_oo0` (fusion ON) | `7.279e+00` | `1.694e+00` | `4.084e-01` | `0.91991233` | `67406` (`17.051`) vs `100` (`17.529`) |
| `van_oo0_nf` vs `van_oo0` (fusion OFF vs ON inside clean vanilla) | `9.181e+00` | `2.265e+00` | `5.463e-01` | `0.85556599` | `100` (`15.971`) vs `100` (`17.529`) |
| `van_oo0` vs `van_cpu` | `9.206e+00` | `2.084e+00` | `4.739e-01` | `0.88263205` | `100` (`17.529`) vs `100` (`17.513`) |
| `van_oo0_nf` vs `van_cpu` | `1.267e+01` | `3.699e+00` | `8.412e-01` | `0.63617237` | `100` (`15.971`) vs `100` (`17.513`) |
| `van_oo1_nf` vs `van_cpu` | `1.454e+01` | `3.773e+00` | `8.579e-01` | `0.65533616` | `100` (`18.321`) vs `100` (`17.513`) |

Every bit-exact comparison (`zw_cpu`, `zw_oo0_nf`, `zw_oo1_nf`) and clean-vanilla fusion/hybrid sensitivity reproduces the earlier `v240` attribution identically (`0.000e+00` across all `262,144` logits). No Zwaan numerical defect exists in `Gemma-4-26B pp=256`.
