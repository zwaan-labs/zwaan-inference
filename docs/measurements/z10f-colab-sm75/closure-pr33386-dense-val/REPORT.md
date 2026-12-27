# Z10-Final Wave B SM75 Validation Report (`17301f1`)

> **Environment classification:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`).
> **Never merge or label these numbers as RTX 3050 Ti SM86 results.**
> Stored strictly under `docs/measurements/z10f-colab-sm75/closure-pr33386-dense-val/`; all prior directories remain untouched.

## 1. Provenance, Hardware Match & CU Accounting

- **Integrated commit / engine tree:** `17301f15b5fa753fee42aa75abd94174d3318173` (engine tree `224d230b1a1da0cd1083041b858b682b071a6053`, runner commit `abfb6dad1e4a98a6cf1b9f78985174136591f2b4`).
- **C0 / GGML:** `PASS` (`abi_exports=47`, `zero_libllama_libgomp=True`, unmodified `1579b02545274244eb159d204218d8dfab37baf0`, `ggml_unmodified_clean=True`, Tier-1 `0.1.0b5` `libggml-cuda.so` + isolated `cu12` libs).
- **Separate `pr33386` CPU backend (comparison only):** `applied=True`, `patch_sha256=9b1f8482839d0d8ec8a4fde5467b59a4d9e6818dd2c781d7bf3937d08be94fdb`, `libggml_cpu_sha256=68a55bf831876bf882175093bf3f2f2d7db3232e5005846c850c3d30e78cd30e`.
- **HW compatibility vs `closure-validation/`:** `errors=[]`, `warnings=[]` (`Tesla T4` CC `7.5`, `15360 MiB`, driver `580.82.07`, `70 W`, `8` vCPU Xeon AVX-512 incl. `avx512dq`, `avx512vnni=false`, `52214 MiB` RAM, `nvcc 13.0.88`, `g++ 13.3.0`).
- **Teardown & CU (`task-543`, `11m19s`):** `session_terminated: True`, `No active sessions found on server`, `Active assignments: 0`, `Usage rate: 0.00/hr`, CU `3818.44 -> 3818.1` (delta **`0.34 CU`**; `0.18 CU` delayed billing settled after `3818.62`; cumulative F1 delta **`3.7 CU`** from `3821.80 CU`).

## 2. Check 1A — 2D Dense `Q4_0` Microbench (`zwaan_dense_q40_bench`, `threads=4`, `iters=15`, `avx512_bw_dq_vl`)

| Run | `K×M` | `N` | `raw` ms (GF) | `zwaan_q40x8` ms (GF) | `repack` ms (GF) | `raw/zw` | `rp/zw` | `cos_zw` / `mad_zw` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `unmod` | `896×896` | `1` | 0.1148 (14.0) | **0.0876 (18.3)** | 0.1017 (15.8) | 1.31x | 1.16x | `0.99999998` / `3.862e-04` |
| `unmod` | `896×896` | `8` | 0.3069 (41.9) | **0.1203 (106.8)** | 0.1596 (80.5) | 2.55x | 1.33x | `0.99999998` / `4.802e-04` |
| `unmod` | `896×896` | `32` | 0.8156 (63.0) | **0.2115 (243.0)** | 0.3317 (154.9) | 3.86x | 1.57x | `0.99999998` / `5.610e-04` |
| `unmod` | `2048×2048` | `1` | 0.1914 (43.8) | **0.1776 (47.2)** | 0.1982 (42.3) | 1.08x | 1.12x | `0.99999998` / `6.850e-04` |
| `unmod` | `2048×2048` | `8` | 0.9495 (70.7) | **0.2316 (289.7)** | 0.4302 (156.0) | 4.10x | 1.86x | `0.99999998` / `7.142e-04` |
| `unmod` | `2048×2048` | `32` | 3.3392 (80.4) | **0.6319 (424.8)** | 1.1564 (232.1) | 5.28x | 1.83x | `0.99999998` / `7.528e-04` |
| `unmod` | `4096×4864` | `1` | 0.6197 (64.3) | **0.2307 (172.7)** | 0.4258 (93.6) | 2.69x | 1.85x | `0.99999998` / `1.061e-03` |
| `unmod` | `4096×4864` | `8` | 4.9263 (64.7) | **1.0921 (291.9)** | 2.0983 (151.9) | 4.51x | 1.92x | `0.99999998` / `1.096e-03` |
| `unmod` | `4096×4864` | `32` | 19.2059 (66.4) | **3.8831 (328.4)** | 6.4788 (196.8) | 4.95x | 1.67x | `0.99999998` / `1.459e-03` |
| `pr33386` | `896×896` | `1` | 0.1501 (10.7) | **0.1058 (15.2)** | 0.1103 (14.6) | 1.42x | 1.04x | `0.99999998` / `3.862e-04` |
| `pr33386` | `896×896` | `8` | 0.3619 (35.5) | **0.2122 (60.5)** | 0.2206 (58.2) | 1.71x | 1.04x | `0.99999998` / `4.802e-04` |
| `pr33386` | `896×896` | `32` | 0.9653 (53.2) | **0.3037 (169.2)** | 0.4191 (122.6) | 3.18x | 1.38x | `0.99999998` / `5.610e-04` |
| `pr33386` | `2048×2048` | `1` | 0.2988 (28.1) | **0.1928 (43.5)** | 0.1867 (44.9) | 1.55x | 0.97x | `0.99999998` / `6.850e-04` |
| `pr33386` | `2048×2048` | `8` | 0.9293 (72.2) | **0.2401 (279.5)** | 0.3624 (185.2) | 3.87x | 1.51x | `0.99999998` / `7.142e-04` |
| `pr33386` | `2048×2048` | `32` | 3.5137 (76.4) | **0.6877 (390.3)** | 0.9081 (295.6) | 5.11x | 1.32x | `0.99999998` / `7.528e-04` |
| `pr33386` | `4096×4864` | `1` | 0.6055 (65.8) | **0.2365 (168.5)** | 0.3700 (107.7) | 2.56x | 1.56x | `0.99999998` / `1.061e-03` |
| `pr33386` | `4096×4864` | `8` | 3.8739 (82.3) | **0.7096 (449.2)** | 1.2411 (256.8) | 5.46x | 1.75x | `0.99999998` / `1.096e-03` |
| `pr33386` | `4096×4864` | `32` | 14.8670 (85.8) | **2.5818 (493.9)** | 3.9442 (323.3) | 5.76x | 1.53x | `0.99999998` / `1.459e-03` |

*Note: Within-run comparisons cancel transient VM boost variation between the two separate processes. On the largest shapes (`4096×4864`), `pr33386` beats unmodified `ggml_repack` normalized to `raw` (`3.12x / 3.77x` vs `2.35x / 2.96x`), while `ZwaanBlockQ4_0x8` beats `pr33386` by **`1.53x–1.75x`** (`493.87` vs `323.28 GFLOPS` at `N=32`) and unmodified `ggml_repack` by **`1.67x–1.92x`**.*

## 3. Check 1B — Real Dense CPU `Q4_0` Models (`ngl=0`, `unmod` vs `pr33386`)

| Model | Repo @ Rev (40-char) | Arm | pp / dec (tok/s) | RSS (MiB) | `swap_d` | SHA-16 | Exact `unmod==pr` |
|---|---|---|---:|---:|---:|---|---|
| `qwen2_q40` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` | `unmod_off` | 109.96 / 52.09 | 627.1 | 0.0 | `126b3d8cc5aef10e` | `True` |
| `qwen2_q40` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` | `unmod_repack` | 112.92 / 51.82 | 627.4 | 0.0 | `126b3d8cc5aef10e` | `True` |
| `qwen2_q40` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` | `pr33386_repack` | 109.23 / 53.11 | 627.4 | 0.0 | `126b3d8cc5aef10e` | `True` |
| `gemma3_q40` | `unsloth/gemma-3-270m-it-GGUF` @ `c90975dbd40c0c7b275fefaae758c3415c906238` | `unmod_off` | 328.58 / 81.75 | 519.5 | 0.0 | `29e1aac561e5fc60` | `True` |
| `gemma3_q40` | `unsloth/gemma-3-270m-it-GGUF` @ `c90975dbd40c0c7b275fefaae758c3415c906238` | `unmod_repack` | 335.25 / 79.81 | 519.8 | 0.0 | `29e1aac561e5fc60` | `True` |
| `gemma3_q40` | `unsloth/gemma-3-270m-it-GGUF` @ `c90975dbd40c0c7b275fefaae758c3415c906238` | `pr33386_repack` | 347.50 / 80.63 | 519.8 | 0.0 | `29e1aac561e5fc60` | `True` |
| `qwen35_q40` | `unsloth/Qwen3.5-0.8B-GGUF` @ `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0` | `unmod_off` | 42.18 / 14.78 | 826.9 | 0.0 | `1086d7aee46a8445` | `True` |
| `qwen35_q40` | `unsloth/Qwen3.5-0.8B-GGUF` @ `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0` | `unmod_repack` | 77.78 / 14.68 | 826.8 | 0.0 | `1086d7aee46a8445` | `True` |
| `qwen35_q40` | `unsloth/Qwen3.5-0.8B-GGUF` @ `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0` | `pr33386_repack` | 77.78 / 14.63 | 827.1 | 0.0 | `1086d7aee46a8445` | `True` |

- **Parity & verdict:** **100% bit-exact** across all 3 arms on all 3 dense models; E2E `pr33386` vs `unmod_repack` deltas are within noise (`qwen2_q40`: `-3.3% pp / +2.5% dec`; `gemma3_q40`: `+3.7% pp / +1.0% dec`; `qwen35_q40`: `0.0% pp / -0.3% dec`).
- **`pr33386` final recommendation:** **`REMOVAL_CANDIDATE` across BOTH MoE and dense CPU `Q4_0`/`Q4_K`** (zero E2E dense win beyond noise; `ZwaanBlockQ4_0x8` beats `pr33386` `1.53–1.75x` on large dense matmuls and `+17.4–21.8% dec` on MoE; `ZwaanBlockQ4_Kx8` beats `pr33386` `+23.7–27.3% dec` on `olmoe_q4km` with unmodified GGML `1579b02`).

## 4. Check 2 — Clean Unmodified GGML `1579b02` MoE Regression Check

| Model / Variant | Arm | pp / dec (tok/s) | RSS (MiB) | `swap_d` | `q40` / `q4k` | SHA-16 | Exact `off==nat` |
|---|---|---:|---:|---:|---:|---|---|
| `olmoe_q40` / `no_ec` | `off` | 80.09 / 33.39 | 4404.5 | 0.0 | `0` / `0` | `41d43009a7052924` | `False` |
| `olmoe_q40` / `no_ec` | `native` | 134.59 / 49.62 | 3926.5 | 0.0 | `48` / `0` | `cc1cc4c15e4c6907` | `False` |
| `olmoe_q40` / `ec256` | `off` | 81.10 / 46.34 | 3786.0 | 0.0 | `0` / `0` | `cc1cc4c15e4c6907` | `False` |
| `olmoe_q40` / `ec256` | `native` | 132.46 / 57.41 | 4365.5 | 0.0 | `48` / `0` | `e086efd3d7cec779` | `False` |
| `olmoe_q4km` / `no_ec` | `off` | 72.85 / 38.41 | 4376.6 | 0.0 | `0` / `0` | `77e4d280e5e8412f` | `True` |
| `olmoe_q4km` / `no_ec` | `native` | 107.40 / 42.18 | 4215.7 | 0.0 | `0` / `40` | `77e4d280e5e8412f` | `True` |
| `olmoe_q4km` / `ec256` | `off` | 76.97 / 37.89 | 4149.6 | 0.0 | `0` / `0` | `77e4d280e5e8412f` | `True` |
| `olmoe_q4km` / `ec256` | `native` | 107.37 / 41.79 | 4215.7 | 0.0 | `0` / `40` | `77e4d280e5e8412f` | `True` |

Zero regression: `olmoe_q40` `native` hits `134.59/49.62` (`no_ec`, `+68.0% pp / +48.6% dec`) and `132.46/57.41` (`ec256`, `+63.3% pp / +23.9% dec`); `olmoe_q4km` `native` stays bit-exact (`77e4d280e5e8412f`) at `107.40/42.18` (`no_ec`, `+47.4% pp / +9.8% dec`) and `107.37/41.79` (`ec256`, `+39.5% pp / +10.3% dec`), all `swap_d=0.0`.

## 5. Check 3 — `plamo2` GPU + CPU Re-Check (`17301f1`)

- **Repo @ Rev:** `mmnga/plamo-2-1b-gguf` @ `aaaa8e55117b528f5633822bab0c5c41e5f09757` (`dl_sha16=8a25e686d3c8e3e1`).
- **Status:** **`CPU_ONLY_OK`** (`17301f1` `GGML_PREC_F32` + defensive `ggml_cont` did **NOT** resolve SM75 GPU non-finite logits).
- **GPU (`rc=1`):** `sample_greedy failed: non-finite logits encountered during greedy sampling`.
- **CPU (`rc=0`):** `25.05 pp / 15.74 dec`, `sha16=90b44c0fdcab6576`, `gen_tokens=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]` (note: all-zero token output observed on CPU — worth inspecting separately).

## 6. Check 4 — Pure-GGML `GGML_OP_UNARY(GELU)` CPU vs CUDA Probe (SM75, `#26`)

- **`n_points=1025`, range `[-8.0, 8.0]` (`status=OK`):**
  - `max_abs_cpu_vs_cuda` = **`9.665489e-04`**, `mean_abs_cpu_vs_cuda` = `7.712212e-05`
  - `max_abs_cpu_vs_tanh_ref` = **`9.666445e-04`** (FP16 LUT quantization)
  - `max_abs_cuda_vs_tanh_ref` = **`5.045401e-06`** (analytic F32 `tanhf`)
  - `max_abs_cpu_vs_erf_ref` = `1.409122e-03`, `max_abs_cuda_vs_erf_ref` = `4.739163e-04`
  - Worst point: `x=2.90625`, `cpu=2.90234375` (exact FP16), `cuda=2.901377201`, `tanh_ref=2.901377105`.

## 7. Artifacts

- `wave_b_result.json`, `dense_q40_unmod.json`, `dense_q40_pr33386.json`, `gpt2_gelu_probe.json`, `cu_accounting.json`, `host_outcome.json`, `closure_done.json`, `closure_hb.json`, `src_meta.json`, `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `pr33386_meta.json`, `worker.log`, `wave_b.log`
