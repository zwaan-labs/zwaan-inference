# Z10-Final SM75 Closure Recheck Report (`53677cf` Fixes)

> **Environment classification:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`).
> **Never merge or label these numbers as RTX 3050 Ti SM86 results.**
> Stored strictly under `docs/measurements/z10f-colab-sm75/closure-recheck/`; `preserved-c0-c1/`, `matched-c0-c5/`, `integrated-rerun/`, and `closure-validation/` remain untouched.

## 1. Provenance, Hardware Match & CU Accounting

- **Integrated commit / engine tree:** `53677cfd2ab4cb7e3017b47b2723d01c0b12176a` (engine tree `4eecaa79b3ce9a965ed906e0eb05bf57e7692d1c`, runner commit `97a1c76d30c651ee23dc3deee921ef3d11326638`).
- **C0 status:** `PASS` (`abi_exports=47`, `zero_libllama_libgomp=True`, unmodified GGML `1579b02545274244eb159d204218d8dfab37baf0`, `ggml_unmodified_clean=True`).
- **CUDA substrate (Tier-1 wheel reuse, zero `libzwaan_*`):** `zwaan_inference_cuda-0.1.0b5-py3-none-manylinux_2_28_x86_64.whl` (`sha256: cf0563d4448ac7a2cb236608ce244df476db074ae33eedc844f8deefc2764257`) + isolated `cu12` runtime libs.
- **HW compatibility vs `closure-validation/`:** `errors=[]`, `warnings=[]` (exact match: `Tesla T4` CC `7.5`, `15360 MiB`, driver `580.82.07`, `70 W`, `8` vCPU Xeon AVX-512 incl. `avx512dq`, `avx512vnni=false`, `52214 MiB` RAM, `nvcc 13.0.88`, `g++ 13.3.0`).
- **Teardown & CU (`task-502`):** `session_terminated: True`, `No active sessions found on server`, `Active assignments: 0`, `Usage rate: 0.00/hr`, CU `3818.86 -> 3818.62` (delta **`0.24 CU`**; cumulative F1 delta **`3.18 CU`** from `3821.80 CU`).

## 2. Part A Recheck — 5 Fixed HF Checkpoints + `gpt2` Diagnosis

| Key | Arch | Repo @ Rev (40-char) | File SHA-256 (16) | Status | Exact | GPU rc / dec / pp | CPU rc / dec / pp | GPU / CPU SHA-16 |
|---|---|---|---|---|---|---:|---:|---|
| `openelm` | `openelm` | `RichardErkhov/apple_-_OpenELM-270M-Instruct-gguf` @ `2075c58812eb88a591f9e708eed162ad7ddc5fca` | `f3ba2a2a985ee73b` | **`OK`** | `False` | `0` / 310.35 / 6618.50 | `0` / 95.75 / 186.60 | `296e2e773e10f1d6` / `336fc4b7a7774372` |
| `falcon_h1` | `falcon-h1` | `tiiuae/Falcon-H1-0.5B-Instruct-GGUF` @ `9bf0c2d4391cf4850aa62bfee1d8fe71afba8be2` | `05bf28a1fdb3ffe9` | **`OK`** | `False` | `0` / 138.47 / 1564.45 | `0` / 12.68 / 69.71 | `bed01b177456f83e` / `9d653e5b9ea4314f` |
| `plamo2` | `plamo2` | `mmnga/plamo-2-1b-gguf` @ `aaaa8e55117b528f5633822bab0c5c41e5f09757` | `8a25e686d3c8e3e1` | **`CPU_ONLY_OK`** | `False` | `1` / - / - | `0` / 16.68 / 27.37 | `-` / `90b44c0fdcab6576` |
| `rwkv6` | `rwkv6` | `mradermacher/rwkv-6-world-1b6-GGUF` @ `ee849b0695764084e9650c5e8c4129acacf43bc3` | `ec297ea0459a83b3` | **`OK`** | `False` | `0` / 111.52 / 961.84 | `0` / 13.24 / 57.34 | `e07ced12f6371bcc` / `fd94690fecf6b2db` |
| `rwkv7` | `rwkv7` | `mradermacher/rwkv7-0.1B-g1-GGUF` @ `f93aaafdb5ec6b7d2c4ad6928681de67090e7699` | `4b271491962023df` | **`OK`** | `False` | `0` / 197.80 / 4725.12 | `0` / 91.13 / 465.08 | `6b3650d53a663949` / `aa51836bfbe538a2` |
| `gpt2` | `gpt2` | `mradermacher/gpt2-GGUF` @ `0cda0c2b1459ccd32256c6ddde9d230934112c1c` | `371425b33a2f6ec6` | **`OK`** | `False` | `0` / 448.04 / 9924.98 | `0` / 203.85 / 841.73 | `374f05e2a338edd4` / `35b84b9d051c4850` |

- **Combined 34-checkpoint matrix (`closure-validation/` + `closure-recheck/`):** **`33/34 OK`** (`31/32` unique archs runnable on BOTH SM75 GPU and Xeon CPU; `18/33` exact GPU==CPU, `15/33` diff), **`1/34 CPU_ONLY_OK`** (`plamo2`), **`0/34` hard crashes** (`openelm`, `falcon_h1`, `rwkv6`, `rwkv7` all flipped `FAIL -> OK`!).
- **`plamo2` GPU error (`CPU_ONLY_OK`, `g_rc=1`, `c_rc=0`):** `sample_greedy failed: non-finite logits encountered during greedy sampling` (clean fail-closed error, zero abort/crash).
- **`gpt2` `--dump-logits-topk 5` (`f16` KV vs `f32` KV):**
  - `f16` KV GPU tokens: `[69, 396, 308, 83, 13, 198, 198, 464, 717, 1517, 284, 466, 318, 284, 2198, 262]` (`s0` top-5: `[(69, -69.6161), (11, -69.8933), (13, -69.9936), (774, -70.1464), (33, -70.204)]`)
  - `f16` KV CPU tokens: `[11, 262, 11, 262, 11, 262, 11, 262, 11, 262, 11, 262, 11, 262, 11, 262]` (`s0` top-5: `[(11, -69.8919), (262, -70.0023), (13, -70.4725), (257, -70.5388), (287, -70.5812)]`)
  - `f32` KV GPU tokens: `[69, 396, 308, 83, 13, 198, 198, 464, 717, 1517, 284, 466, 318, 284, 2198, 262]` (`s0` top-5: `[(69, -69.6161), (11, -69.8933), (13, -69.9936), (774, -70.1464), (33, -70.204)]` — **identical to `f16` KV!**)
  - `f32` KV CPU tokens: `[11, 262, 11, 262, 11, 262, 11, 262, 11, 262, 11, 262, 11, 262, 11, 262]` (`s0` top-5: `[(11, -69.8919), (262, -70.0023), (13, -70.4725), (257, -70.5388), (287, -70.5812)]` — **identical to `f16` KV!**)
  - **Diagnosis:** KV precision (`f16` vs `f32`) has zero effect. Token `11` matches closely (`-69.8919` CPU vs `-69.8933` GPU, `Δ=0.0014`), whereas token `69` shifts by **`>= 0.96` logits** (`-69.6161` GPU rank-1 vs `< -70.5812` CPU outside top-5), consistent with upstream GGML `GGML_GELU_FP16` LUT on CPU vs `tanhf` F32 on CUDA compounding across 12 `Q4_K_M` layers (worth verifying against upstream `llama-cli` CPU vs GPU if exact `gpt2` CPU==GPU parity is required).

## 3. Part C Recheck — `olmoe_q4km` (`ZwaanBlockQ4_Kx8` Optimized SIMD)

| Variant | Arm | pp / dec (tok/s) | Prev `closure-validation` pp / dec | Δ vs prev native | RSS (MiB) | `swap_d` | `q4k` | SHA-16 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `no_ec` | `off` | 74.79 / 40.04 | 75.60 / 38.59 | - | 4377.4 | 0.0 | `0` | `77e4d280e5e8412f` |
| `no_ec` | `native` | 104.89 / 42.14 | 63.50 / 31.82 | `+65.2%` pp / `+32.4%` dec | 4215.8 | 0.0 | `40` | `77e4d280e5e8412f` |
| `no_ec` | `ggml_repack` | 97.58 / 39.26 | 91.77 / 38.45 | - | 4128.6 | 0.0 | `0` | `77e4d280e5e8412f` |
| `ec256` | `off` | 74.73 / 40.44 | 74.08 / 39.07 | - | 4149.3 | 0.0 | `0` | `77e4d280e5e8412f` |
| `ec256` | `native` | 108.18 / 42.43 | 64.51 / 30.17 | `+67.7%` pp / `+40.6%` dec | 4215.6 | 0.0 | `40` | `77e4d280e5e8412f` |
| `ec256` | `ggml_repack` | 88.59 / 38.66 | 85.85 / 37.45 | - | 4191.9 | 0.0 | `0` | `77e4d280e5e8412f` |

- **Parity:** **100% bit-exact (`77e4d280e5e8412f`)** across `off`, `native`, and `ggml_repack` in both `no_ec` and `ec256` (`q4k=40`, `skip=none`, `swap_delta_mib=0.0`).
- **Speedup:** Optimized `ZwaanBlockQ4_Kx8` (`9c9803e` + `585da09`) jumped from slowest to **#1 on BOTH prefill and decode**:
  - `no_ec`: `104.89 pp / 42.14 dec` (**`+65.2% pp / +32.4% dec`** vs prior `native`; `+40.2% pp / +5.2% dec` vs `off`; `+7.5% pp / +7.3% dec` vs `ggml_repack`; `+12.6% pp / +23.7% dec` vs prior `pr33386` `93.14 / 34.06`).
  - `ec256`: `108.18 pp / 42.43 dec` (**`+67.7% pp / +40.6% dec`** vs prior `native`; `+44.8% pp / +4.9% dec` vs `off`; `+22.1% pp / +9.8% dec` vs `ggml_repack`; `+18.3% pp / +27.3% dec` vs prior `pr33386` `91.41 / 33.33`).
- **`pr33386` recommendation:** **`REMOVAL_CANDIDATE` for all MoE (`Q4_0` and `Q4_K`)** — native `ZwaanBlockQ4_0x8` and `ZwaanBlockQ4_Kx8` now beat both unmodified `ggml_repack` and `pr33386` on prefill AND decode with zero GGML patching. Keep `pr33386` `INTERIM_RETAINED` solely until owner approves patch removal or checks dense non-MoE CPU `Q4_0` repack.

## 4. Artifacts

- `real_models_result.json`, `host_outcome.json`, `cu_accounting.json`, `closure_done.json`, `closure_hb.json`, `src_meta.json`, `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `worker.log`, `closure.log`
