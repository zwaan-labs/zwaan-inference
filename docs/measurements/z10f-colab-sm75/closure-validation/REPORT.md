# Z10-Final SM75 Closure Validation Report (`5031112` Engine Tree)

> **Environment classification:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`).
> **Never merge or label these numbers as RTX 3050 Ti SM86 results.**
> Written strictly under `docs/measurements/z10f-colab-sm75/closure-validation/`; `preserved-c0-c1/`, `matched-c0-c5/`, and `integrated-rerun/` remain untouched.

## 1. Provenance, Hardware Match & Substrate

- **Engine tree SHA:** `9b0d2f139844fd3140ec67add100c30df8420fae` (identical to integrated `503111203cd29c15003756ecbd83c0dfcbe5608b`).
- **Part 1 VM (`vm1`, `task-407`):** runner commit `706a93257c9d3818d80870f5357c7a19db585124` (first 24 checkpoints; Colab dropped VM at `~1327s` during `mistral3` download; CU `3820.18 -> 3819.4`, delta `0.78 CU`; post-drop `colab sessions` confirmed `0` active).
- **Part 2 VM (`vm2`, `task-434`):** runner commit `c4d3d871c346141c20f7c0f8787c3e027eec0dd5` (`--bc-first`: C0, `pr33386`, Part B, Part C, `openelm` diagnostic, and remaining 10 checkpoints; `phase=done`, `session_terminated: True`, CU `3819.4 -> 3818.86`, delta `0.54 CU`).
- **HW compatibility (`check_hw_compatibility(vm1, vm2)`):** `errors=[]`, `warnings=[]` (exact match: `Tesla T4`, CC `7.5`, `15360 MiB` VRAM, driver `580.82.07`, `70 W`, `8` logical / `4` physical Xeon CPUs, `avx2/fma/f16c/avx512f/bw/vl` + `avx512dq`, `avx512vnni=false`, `52214 MiB` RAM, `nvcc 13.0.88`, `g++ 13.3.0`).
- **C0 status:** `PASS` (`abi_exports=47`, `zero_libllama_libgomp=True`, unmodified GGML `1579b02545274244eb159d204218d8dfab37baf0`, `ggml_unmodified_clean=True`).
- **CUDA substrate (Tier-1 wheel reuse, zero `libzwaan_*`):** `zwaan_inference_cuda-0.1.0b5-py3-none-manylinux_2_28_x86_64.whl` (`sha256: cf0563d4448ac7a2cb236608ce244df476db074ae33eedc844f8deefc2764257`) + isolated `nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`.
- **Separate `pr33386` CPU backend build:** `applied=True`, `patch_sha256=9b1f8482839d0d8ec8a4fde5467b59a4d9e6818dd2c781d7bf3937d08be94fdb`, `libggml_cpu_sha256=68a55bf831876bf882175093bf3f2f2d7db3232e5005846c850c3d30e78cd30e`.
- **Final teardown & CU:** `No active sessions found on server`, `Usage rate: 0.00/hr`, `Active assignments: 0`, balance `3818.86 CU` (closure total delta `1.32 CU`; F1 cumulative delta `2.94 CU` from `3821.80 CU`).

## 2. Part A — 34 Curated Un-Gated HF Checkpoints (32 Unique Architectures)

**Summary:** `34/34` attempted (`32` unique archs): **`29/34 OK`** (`27/32` archs runnable on BOTH SM75 GPU and Xeon CPU; **`18/29` exact GPU==CPU**, `11/29` rounding/token divergence), **`5/34 FAIL`** (`openelm`, `falcon_h1`, `plamo2`, `rwkv6`, `rwkv7`).

| Key | Arch | VM | Repo @ Rev (40-char) | File SHA-256 (16) | Status | Exact | GPU dec / pp | CPU dec / pp |
|---|---|---|---|---|---|---|---:|---:|
| `qwen2_q40` | `qwen2` | `vm1` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` | `7671c0c304e6ce5a` | **`OK`** | `True` | 203.49 / 3410.81 | 35.55 / 35.73 |
| `qwen2_q4km` | `qwen2` | `vm1` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` @ `9217f5db79a29953eb74d5343926648285ec7e67` | `74a4da8c9fdbcd15` | **`OK`** | `True` | 182.27 / 3337.18 | 50.27 / 117.75 |
| `qwen35_q40` | `qwen35` | `vm1` | `unsloth/Qwen3.5-0.8B-GGUF` @ `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0` | `444406ddd926550c` | **`OK`** | `True` | 111.47 / 2435.35 | 13.64 / 74.51 |
| `gemma3_q40` | `gemma3` | `vm1` | `unsloth/gemma-3-270m-it-GGUF` @ `c90975dbd40c0c7b275fefaae758c3415c906238` | `e479ea2962bdcdc7` | **`OK`** | `False` | 314.56 / 7359.90 | 81.87 / 332.61 |
| `olmoe_q40` | `olmoe` | `vm1` | `allenai/OLMoE-1B-7B-0924-Instruct-GGUF` @ `02ab6ea6894a8418eb14f6d8ee1bfb08bd298080` | `361e8d83f0820e50` | **`OK`** | `True` | 136.12 / 960.03 | 22.04 / 38.85 |
| `olmoe_q4km` | `olmoe` | `vm1` | `allenai/OLMoE-1B-7B-0924-Instruct-GGUF` @ `02ab6ea6894a8418eb14f6d8ee1bfb08bd298080` | `8c310f1435a12223` | **`OK`** | `True` | 184.73 / 1451.41 | 26.38 / 66.24 |
| `gpt2` | `gpt2` | `vm1` | `mradermacher/gpt2-GGUF` @ `0cda0c2b1459ccd32256c6ddde9d230934112c1c` | `371425b33a2f6ec6` | **`OK`** | `False` | 609.70 / 13430.60 | 192.83 / 897.97 |
| `gptneox` | `gptneox` | `vm1` | `mradermacher/pythia-160m-deduped-GGUF` @ `bbb0ed303c873c665924c927a11ddcf2f8f18bd0` | `4bfcac985c087381` | **`OK`** | `False` | 580.92 / 13052.40 | 145.50 / 281.76 |
| `phi2` | `phi2` | `vm1` | `TheBloke/phi-2-GGUF` @ `5a454d977c6438bb9fb2df233c8ca70f21c87420` | `a6f246baa29a776a` | **`OK`** | `False` | 89.83 / 1975.67 | 11.11 / 13.94 |
| `gemma_v1` | `gemma` | `vm1` | `bartowski/gemma-1.1-2b-it-GGUF` @ `162c31b2e5af7de4410e96df26ce062dc512e670` | `5ec0c6be4f9ccd65` | **`OK`** | `True` | 110.21 / 2379.09 | 12.71 / 23.15 |
| `gemma2` | `gemma2` | `vm1` | `bartowski/gemma-2-2b-it-GGUF` @ `855f67caed130e1befc571b52bd181be2e858883` | `e0aee85060f168f0` | **`OK`** | `False` | 88.89 / 2076.73 | 12.78 / 43.55 |
| `olmo1` | `olmo` | `vm1` | `mradermacher/OLMo-1B-hf-GGUF` @ `5c66394b0f8d4eab971b357315c480e0f116e6e6` | `5a703d3bc8f864fe` | **`OK`** | `False` | 181.02 / 3233.12 | 27.92 / 90.31 |
| `olmo2` | `olmo2` | `vm1` | `allenai/OLMo-2-0425-1B-Instruct-GGUF` @ `62f8c199538474c3e33ed5d7e0580abd66686a27` | `c5efa891c8220362` | **`OK`** | `False` | 166.46 / 3350.55 | 22.62 / 41.68 |
| `granite` | `granite` | `vm1` | `bartowski/granite-3.1-2b-instruct-GGUF` @ `e47b8b46c04cede00f9e19d5a846551b14b2efce` | `a164a8923d19bb58` | **`OK`** | `True` | 108.06 / 1952.06 | 11.49 / 13.92 |
| `granitemoe` | `granitemoe` | `vm1` | `bartowski/granite-3.0-1b-a400m-instruct-GGUF` @ `0e1c3cecaa6e49ac0721be91ef441ec72eae62d4` | `726a6c488697828d` | **`OK`** | `True` | 209.70 / 2639.73 | 51.32 / 99.61 |
| `smollm3` | `smollm3` | `vm1` | `unsloth/SmolLM3-3B-GGUF` @ `a7bc17204c8a326d6bd6e466e076959eddae2025` | `7077558daebcbb2b` | **`OK`** | `False` | 92.50 / 1697.47 | 9.39 / 12.41 |
| `starcoder2` | `starcoder2` | `vm1` | `second-state/StarCoder2-3B-GGUF` @ `7fca3e2da2ce31df411461e2cb9cae2d2b492f35` | `d8fb39287a463549` | **`OK`** | `True` | 85.42 / 1638.28 | 12.48 / 33.72 |
| `bloom` | `bloom` | `vm1` | `mradermacher/bloomz-560m-GGUF` @ `48db367ef9559188afdf53b4c91a3f3e17de66cd` | `512fe08e88a21920` | **`OK`** | `False` | 209.22 / 5157.65 | 50.45 / 238.03 |
| `stablelm` | `stablelm` | `vm1` | `second-state/stablelm-2-zephyr-1.6b-GGUF` @ `6da77f49f48f36f1a01753ca27ba531bde13b861` | `6d017cc4a473ea30` | **`OK`** | `True` | 135.93 / 2440.35 | 18.17 / 34.97 |
| `internlm2` | `internlm2` | `vm1` | `mradermacher/internlm2_5-1_8b-chat-GGUF` @ `c18c7c9f0a5e352004eb340a7eff9887ee79ff4e` | `aa52361ead0b1ebb` | **`OK`** | `True` | 148.83 / 2647.23 | 19.21 / 30.91 |
| `exaone4` | `exaone4` | `vm1` | `bartowski/LGAI-EXAONE_EXAONE-4.0-1.2B-GGUF` @ `4e4f843c37937a5d43a2f391f59da27d90b45152` | `b7d2de07e27b666b` | **`OK`** | `False` | 139.43 / 2716.16 | 20.98 / 37.22 |
| `openelm` | `openelm` | `vm2` | `RichardErkhov/apple_-_OpenELM-270M-Instruct-gguf` @ `2075c58812eb88a591f9e708eed162ad7ddc5fca` | `f3ba2a2a985ee73b` | **`FAIL`** | `False` | - / - | - / - |
| `jais` | `jais` | `vm1` | `mradermacher/jais-family-590m-chat-GGUF` @ `506bf23f4c9c7ac01d1b8d395d0e7feeef674836` | `18b2bbf7c3aaf656` | **`OK`** | `True` | 239.56 / 4668.78 | 42.88 / 52.81 |
| `hunyuan_dense` | `hunyuan-dense` | `vm1` | `mradermacher/Hunyuan-0.5B-Instruct-GGUF` @ `3482017d4b330122f0548f7c90cee08048691ccf` | `5a904b262006650f` | **`OK`** | `True` | 226.19 / 3929.56 | 49.84 / 196.87 |
| `mistral3` | `mistral3` | `vm2` | `unsloth/Ministral-3-3B-Instruct-2512-GGUF` @ `7564922f37fa5bbb62b87f09a55c12f1f91d7a6a` | `bd1eef40a7fdb1ba` | **`OK`** | `True` | 81.44 / 1623.42 | 8.69 / 13.71 |
| `mamba` | `mamba` | `vm2` | `mradermacher/mamba-130m-hf-GGUF` @ `ecd441bd76c60ebf9c3e71bfc3f83ba64fa1edd1` | `ee04d6721c33e5ff` | **`OK`** | `True` | 264.09 / 5558.92 | 81.16 / 293.21 |
| `mamba2` | `mamba2` | `vm2` | `rpatel622/mamba2-130m-hf-Q8_0-GGUF` @ `0daf70963405439f2102f6fefe92d7584e2c76eb` | `c5d91a0653794a15` | **`OK`** | `False` | 245.68 / 4871.12 | 21.73 / 64.13 |
| `lfm2` | `lfm2` | `vm2` | `LiquidAI/LFM2-350M-GGUF` @ `8fdc9d526b7ed346b19257551b05816c7912ecc2` | `8e3ebc1c608dc868` | **`OK`** | `True` | 334.45 / 6994.04 | 64.34 / 114.56 |
| `falcon_h1` | `falcon-h1` | `vm2` | `tiiuae/Falcon-H1-0.5B-Instruct-GGUF` @ `9bf0c2d4391cf4850aa62bfee1d8fe71afba8be2` | `05bf28a1fdb3ffe9` | **`FAIL`** | `False` | - / - | - / - |
| `granitehybrid` | `granitehybrid` | `vm2` | `ibm-granite/granite-4.0-h-micro-GGUF` @ `4a3531463f3d8d2294ee6f629e2f691f15f8f5c3` | `a7879163f9fdd4bc` | **`OK`** | `True` | 72.18 / 1248.11 | 3.33 / 10.25 |
| `plamo2` | `plamo2` | `vm2` | `mmnga/plamo-2-1b-gguf` @ `aaaa8e55117b528f5633822bab0c5c41e5f09757` | `8a25e686d3c8e3e1` | **`FAIL`** | `False` | - / - | - / - |
| `rwkv6` | `rwkv6` | `vm2` | `mradermacher/rwkv-6-world-1b6-GGUF` @ `ee849b0695764084e9650c5e8c4129acacf43bc3` | `ec297ea0459a83b3` | **`FAIL`** | `False` | - / - | - / - |
| `rwkv7` | `rwkv7` | `vm2` | `mradermacher/rwkv7-0.1B-g1-GGUF` @ `f93aaafdb5ec6b7d2c4ad6928681de67090e7699` | `4b271491962023df` | **`FAIL`** | `False` | - / - | - / - |
| `ernie4_5` | `ernie4_5` | `vm2` | `unsloth/ERNIE-4.5-0.3B-PT-GGUF` @ `32b9743ef4cb56af53d71a6ab4b822d191ccb4fc` | `95acb8aaac992e36` | **`OK`** | `True` | 229.27 / 4882.33 | 62.07 / 140.06 |

### Part A — Exact Failure Root Causes (5/34) & Notable Divergences

- **`openelm` (`SIGABRT -6`, CPU & GPU):** `llama_ggml/ggml/src/ggml.c:5533: GGML_ASSERT(ggml_can_mul_mat(k, q)) failed` (per-layer K/Q shape mismatch in `openelm` graph).
- **`falcon_h1` (`rc=1`, CPU & GPU):** `load failed: missing required tensor 'blk.0.ffn_norm.weight'`.
- **`plamo2` (`rc=1`, CPU & GPU):** `load failed: missing required tensor 'blk.0.ssm_dt_norm.weight'`.
- **`rwkv6` (`rc=1`, CPU & GPU):** `load failed: missing required tensor 'blk.0.ffn_norm.weight'`.
- **`rwkv7` (`rc=1`, CPU & GPU):** `load failed: missing required tensor 'blk.0.ffn_norm.weight'`.
- **Divergent `OK` checkpoints (`11/29`):**
  - Token-0 mismatch: `gemma3_q40` (`[196924,...]` vs `[23476,...]`), `gpt2` (`[69, 396, 308, 83,...]` vs `[11, 262, 11, 262,...]` — notable CPU/GPU divergence worth investigating).
  - Late-step mismatch (head-8 identical): `gptneox`, `phi2`, `olmo1`, `smollm3`.
  - Mid-step mismatch: `gemma2` (diff at idx 5), `olmo2` (idx 7), `bloom` (idx 1), `exaone4` (idx 3), `mamba2` (idx 5).
- **`bitnet` exclusion:** `microsoft/bitnet-b1.58-2B-4T-gguf` only publishes `I2_S` (absent in pinned GGML `1579b02`).

## 3. Part B — `olmoe_q40` Token-1 Flip Diagnosis (`--dump-logits-topk 5`)

| Arm | Status | `repack_q40` | dec / pp (tok/s) | SHA-16 | Step-0 top-1 (margin) | Step-1 top-2 (margin) |
|---|---|---:|---:|---|---|---|
| `no_ec_off` | `OK` | `0` | 32.13 / 80.59 | `5b9ee23e33b8489a` | `272`=6.8098 (`+0.5452`) | `85`=5.7451 vs `61`=5.7149 (`+0.0301`) |
| `no_ec_native` | `OK` | `48` | 48.43 / 133.13 | `fcf47d8ec4d3e77c` | `272`=6.8397 (`+0.5602`) | `61`=5.7706 vs `85`=5.7035 (`+0.0671`) |
| `ec256_off` | `OK` | `0` | 33.00 / 77.75 | `fcf47d8ec4d3e77c` | `272`=6.8098 (`+0.5452`) | `61`=5.8164 vs `85`=5.6405 (`+0.1759`) |
| `ec256_native` | `OK` | `48` | 47.20 / 132.07 | `fcf47d8ec4d3e77c` | `272`=6.8397 (`+0.5602`) | `61`=5.7648 vs `85`=5.6829 (`+0.0819`) |

**Diagnosis:** **Expected near-tie, NOT a `ZwaanBlockQ4_0x8` correctness bug.** Step 0 agrees across all 4 arms (`272`, margin `+0.545–0.560`). At step 1, tokens `85` and `61` sit only **`0.0301`** logits apart in `no_ec_off` (`5.7451` vs `5.7150`), flipping to `61` in `no_ec_native` (`+0.0671`), `ec256_off` (`+0.1759`), and `ec256_native` (`+0.0819`) — all three share identical `gen_tokens_sha256_16 = fcf47d8ec4d3e77c`.

## 4. Part C — D-04 `Q4_0` + `Q4_K` Matrix (`off` vs `native` vs `ggml` vs `pr33386`)

| Model / Variant | Arm | pp / dec (tok/s) | RSS (MiB) | `swap_d` | `q40` / `q4k` | `skip` | SHA-16 | s0 / s1 margin |
|---|---|---:|---:|---:|---:|---|---|---|
| `qwen2_q40` / `no_ec` | `off` | 113.51 / 50.59 | 627.1 | 0.0 | `0` / `0` | `not_requested` | `126b3d8cc5aef10e` | `+0.0831` (`1669`) / `+0.1914` (`1766`) |
| `qwen2_q40` / `no_ec` | `native` | 110.80 / 46.55 | 627.3 | 0.0 | `0` / `0` | `no_candidates` | `126b3d8cc5aef10e` | `+0.0831` (`1669`) / `+0.1914` (`1766`) |
| `qwen2_q40` / `no_ec` | `ggml_repack` | 110.77 / 48.64 | 627.2 | 0.0 | `0` / `0` | `no_candidates` | `126b3d8cc5aef10e` | `+0.0831` (`1669`) / `+0.1914` (`1766`) |
| `qwen2_q40` / `no_ec` | `pr33386_repack` | 112.54 / 50.27 | 627.3 | 0.0 | `0` / `0` | `no_candidates` | `126b3d8cc5aef10e` | `+0.0831` (`1669`) / `+0.1914` (`1766`) |
| `qwen2_q4km` / `no_ec` | `off` | 119.70 / 49.97 | 673.8 | 0.0 | `0` / `0` | `not_requested` | `126b3d8cc5aef10e` | `+0.8216` (`1669`) / `+1.6682` (`1766`) |
| `qwen2_q4km` / `no_ec` | `native` | 109.13 / 42.44 | 673.9 | 0.0 | `0` / `0` | `no_candidates` | `126b3d8cc5aef10e` | `+0.8216` (`1669`) / `+1.6682` (`1766`) |
| `qwen2_q4km` / `no_ec` | `ggml_repack` | 116.23 / 48.68 | 673.7 | 0.0 | `0` / `0` | `no_candidates` | `126b3d8cc5aef10e` | `+0.8216` (`1669`) / `+1.6682` (`1766`) |
| `qwen2_q4km` / `no_ec` | `pr33386_repack` | 115.14 / 50.16 | 673.9 | 0.0 | `0` / `0` | `no_candidates` | `126b3d8cc5aef10e` | `+0.8216` (`1669`) / `+1.6682` (`1766`) |
| `olmoe_q40` / `no_ec` | `off` | 80.83 / 32.36 | 3829.8 | 0.0 | `0` / `0` | `not_requested` | `41d43009a7052924` | `+0.5452` (`272`) / `+0.0301` (`85`) |
| `olmoe_q40` / `no_ec` | `native` | 130.40 / 48.64 | 3926.2 | 0.0 | `48` / `0` | `none` | `cc1cc4c15e4c6907` | `+0.5602` (`272`) / `+0.0671` (`61`) |
| `olmoe_q40` / `no_ec` | `ggml_repack` | 93.76 / 38.74 | 3921.5 | 0.0 | `0` / `0` | `none` | `2ba9e17b1d70df7f` | `+0.4896` (`272`) / `+0.0630` (`85`) |
| `olmoe_q40` / `no_ec` | `pr33386_repack` | 95.24 / 41.44 | 3921.9 | 0.0 | `0` / `0` | `none` | `2ba9e17b1d70df7f` | `+0.4896` (`272`) / `+0.0630` (`85`) |
| `olmoe_q40` / `ec256` | `off` | 80.59 / 45.85 | 3785.7 | 0.0 | `0` / `0` | `not_requested` | `cc1cc4c15e4c6907` | `+0.5452` (`272`) / `+0.2073` (`61`) |
| `olmoe_q40` / `ec256` | `native` | 83.85 / 55.04 | 4365.4 | 0.0 | `48` / `0` | `none` | `e086efd3d7cec779` | `+0.5602` (`272`) / `+0.0519` (`61`) |
| `olmoe_q40` / `ec256` | `ggml_repack` | 88.10 / 42.32 | 4359.1 | 0.0 | `0` / `0` | `none` | `27bc5df6f6105774` | `+0.4896` (`272`) / `+0.0157` (`85`) |
| `olmoe_q40` / `ec256` | `pr33386_repack` | 97.49 / 45.18 | 4359.7 | 0.0 | `0` / `0` | `none` | `27bc5df6f6105774` | `+0.4896` (`272`) / `+0.0157` (`85`) |
| `olmoe_q4km` / `no_ec` | `off` | 75.60 / 38.59 | 4376.2 | 0.0 | `0` / `0` | `not_requested` | `77e4d280e5e8412f` | `+0.1539` (`10`) / `+0.4684` (`187`) |
| `olmoe_q4km` / `no_ec` | `native` | 63.50 / 31.82 | 4190.4 | 0.0 | `0` / `40` | `none` | `77e4d280e5e8412f` | `+0.1608` (`10`) / `+0.2499` (`187`) |
| `olmoe_q4km` / `no_ec` | `ggml_repack` | 91.77 / 38.45 | 4128.6 | 0.0 | `0` / `0` | `none` | `77e4d280e5e8412f` | `+0.1634` (`10`) / `+0.2225` (`187`) |
| `olmoe_q4km` / `no_ec` | `pr33386_repack` | 93.14 / 34.06 | 4128.9 | 0.0 | `0` / `0` | `none` | `77e4d280e5e8412f` | `+0.1634` (`10`) / `+0.2225` (`187`) |
| `olmoe_q4km` / `ec256` | `off` | 74.08 / 39.07 | 4149.5 | 0.0 | `0` / `0` | `not_requested` | `77e4d280e5e8412f` | `+0.1539` (`10`) / `+0.4684` (`187`) |
| `olmoe_q4km` / `ec256` | `native` | 64.51 / 30.17 | 4135.4 | 0.0 | `0` / `40` | `none` | `77e4d280e5e8412f` | `+0.1460` (`10`) / `+0.3175` (`187`) |
| `olmoe_q4km` / `ec256` | `ggml_repack` | 85.85 / 37.45 | 4192.2 | 0.0 | `0` / `0` | `none` | `77e4d280e5e8412f` | `+0.1036` (`10`) / `+0.2381` (`187`) |
| `olmoe_q4km` / `ec256` | `pr33386_repack` | 91.41 / 33.33 | 4129.2 | 0.0 | `0` / `0` | `none` | `77e4d280e5e8412f` | `+0.1634` (`10`) / `+0.2225` (`187`) |

### Part C — Parity & `pr33386` Verdict

- **Parity summary:**
  - `qwen2_q40` / `qwen2_q4km` (dense CPU `ngl=0`): `skip=no_candidates` (`0/0` repacked), all 4 arms **bit-exact** (`126b3d8cc5aef10e`).
  - `olmoe_q40` (`48` `Q4_0` tensors): `off`/`native`/`ggml` differ solely from the step-1 near-tie (`85` vs `61`, margins `0.0157–0.2073`); **`ggml_repack == pr33386_repack` bit-identically** in both `no_ec` (`2ba9e17b1d70df7f`) and `ec256` (`27bc5df6f6105774`), confirming the `0x08` XOR fix is exact against unmodified GGML.
  - `olmoe_q4km` (`40` `Q4_K` tensors): **ALL 4 arms bit-exact (`77e4d280e5e8412f`)** in both `no_ec` and `ec256`!
- **Throughput verdict (honest):**
  - **`ZwaanBlockQ4_0x8` (`olmoe_q40`):** **clear winner** — `no_ec` `48.64 dec / 130.40 pp` (`+50.3% dec / +61.3% pp` vs `off`, **`+17.4% dec / +36.9% pp` vs `pr33386`**, `+25.6% dec / +39.1% pp` vs `ggml_repack`); `ec256` `55.04 dec / 83.85 pp` (`+20.0% dec` vs `off`, **`+21.8% dec` vs `pr33386`**, `+30.1% dec` vs `ggml_repack`).
  - **`ZwaanBlockQ4_Kx8` (`olmoe_q4km`):** **bit-exact, currently SLOWER** — `no_ec` `31.82 dec / 63.50 pp` (`-17.5% dec / -16.0% pp` vs `off`, `-17.2% dec` vs `ggml_repack`); `ec256` `30.17 dec / 64.51 pp` (`-22.8% dec / -12.9% pp` vs `off`, `-19.4% dec` vs `ggml_repack`). Needs SIMD optimization before default-enabling for `Q4_K`.
- **`pr33386` recommendation:** **`REMOVAL_CANDIDATE` for MoE `Q4_0` and `Q4_K`**, keeping **`INTERIM_RETAINED`** solely as an optional non-default CPU-only fallback patch if dense/non-MoE CPU `Q4_0` speedup matters (since on `olmoe_q40`, native `Q4_0x8` beats `pr33386` by `+17.4%–21.8% dec` with zero GGML patching; on `olmoe_q4km`, unmodified `ggml_repack` beats `pr33386` on decode `38.45 vs 34.06` and `37.45 vs 33.33`).

## 5. Artifacts

- `part1_real_models_result.json`, `part1_host_outcome.json`, `part1_src_meta.json` (`vm1`: first 24 checkpoints)
- `real_models_result.json`, `host_outcome.json`, `closure_done.json`, `closure_hb.json`, `src_meta.json` (`vm2`: Part B, Part C, `openelm` diagnostic, remaining 10 checkpoints)
- `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `pr33386_meta.json`, `worker.log`, `closure.log`
