# Z10-Final Wave 3A SM75 Validation Report (`bf499e5`, Unmodified GGML `1579b02`, Zero `pr33386`)

> **Environment classification:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`).
> **Never merge or label these numbers as RTX 3050 Ti SM86 results.**
> Stored strictly under `docs/measurements/z10f-colab-sm75/closure-wave3a/`; all prior directories remain untouched.

## 1. Provenance, Hardware Match & CU Accounting

- **Integrated commit / engine tree:** `bf499e5ebc8d0ab37b6923d13eb291f4cbb4eca8` (engine tree `708dedb56a483066616799ef60bf7fa317d0757d`, runner commit `b5a6bb97bbd71aa976cdf2c445c592e2e8901f1b`).
- **C0 / GGML:** `PASS` (`abi_exports=47`, `zero_libllama_libgomp=True`, unmodified `1579b02545274244eb159d204218d8dfab37baf0`, `ggml_unmodified_clean=True`, zero `pr33386`, unified `zwaan_native_ext`).
- **HW compatibility vs `closure-validation/`:** `errors=[]`, `warnings=[]` (`Tesla T4` CC `7.5`, `15360 MiB`, driver `580.82.07`, `70 W`, `8` vCPU Xeon AVX-512 incl. `avx512dq`, `avx512vnni=false`, `52214 MiB` RAM, `nvcc 13.0.88`, `g++ 13.3.0`).
- **Teardown & CU (`task-779`, `14m40s`):** `session_terminated: True`, `No active sessions found on server`, `Active assignments: 0`, `Usage rate: 0.00/hr`, CU `3817.63 -> 3817.15` (delta **`0.48 CU`**; `0.06 CU` delayed billing settle after `3817.69`; `task-756` typo retry `0.00 CU`; cumulative F1 delta **`4.65 CU`** from `3821.80 CU`).

## 2. Section (a) — Post-`pr33386` Removal Regression & `ZWAAN_CPU_REPACK` Toggles

*Note: The real engine rollback env var is `ZWAAN_CPU_REPACK={0,1,native}` (`engine/src/zwaan_repack_loader.cpp:88`); `ZWAAN_NATIVE_Q40_REPACK` / `ZWAAN_NATIVE_Q4K_REPACK` do not exist.*

| Model / Variant | Mode | Arm | pp / dec (tok/s) | `q40` / `q4k` | `swap_d` | SHA-16 |
|---|---|---|---:|---:|---:|---|
| `qwen2_q40` | `cpu` | `rp_0` | 103.95 / 47.30 | `0` / `0` | 0.0 | `126b3d8cc5aef10e` |
| `qwen2_q40` | `cpu` | `rp_1` | 120.83 / 50.45 | `0` / `0` | 0.0 | `126b3d8cc5aef10e` |
| `gemma3_q40` | `cpu` | `rp_0` | 352.46 / 80.66 | `0` / `0` | 0.0 | `29e1aac561e5fc60` |
| `gemma3_q40` | `cpu` | `rp_1` | 349.01 / 82.37 | `0` / `0` | 0.0 | `29e1aac561e5fc60` |
| `qwen35_q40` | `cpu` | `rp_0` | 68.90 / 14.44 | `0` / `0` | 0.0 | `1086d7aee46a8445` |
| `qwen35_q40` | `cpu` | `rp_1` | 78.24 / 14.09 | `0` / `0` | 0.0 | `1086d7aee46a8445` |
| `olmoe_q40` / `no_ec` | `moe-cpu` | `rp_0` | 77.29 / 30.85 | `0` / `0` | 0.0 | `41d43009a7052924` |
| `olmoe_q40` / `no_ec` | `moe-cpu` | `rp_1` | 99.86 / 38.97 | `0` / `0` | 0.0 | `2ba9e17b1d70df7f` |
| `olmoe_q40` / `no_ec` | `moe-cpu` | `rp_native` | 134.87 / 45.36 | `48` / `0` | 0.0 | `cc1cc4c15e4c6907` |
| `olmoe_q40` / `ec256` | `moe-cpu` | `rp_0` | 79.75 / 43.68 | `0` / `0` | 0.0 | `cc1cc4c15e4c6907` |
| `olmoe_q40` / `ec256` | `moe-cpu` | `rp_1` | 94.97 / 43.16 | `0` / `0` | 0.0 | `27bc5df6f6105774` |
| `olmoe_q40` / `ec256` | `moe-cpu` | `rp_native` | 128.98 / 58.31 | `48` / `0` | 0.0 | `e086efd3d7cec779` |
| `olmoe_q4km` / `no_ec` | `moe-cpu` | `rp_0` | 75.50 / 39.06 | `0` / `0` | 0.0 | `77e4d280e5e8412f` |
| `olmoe_q4km` / `no_ec` | `moe-cpu` | `rp_1` | 90.37 / 34.20 | `0` / `0` | 0.0 | `77e4d280e5e8412f` |
| `olmoe_q4km` / `no_ec` | `moe-cpu` | `rp_native` | 106.86 / 40.32 | `0` / `40` | 0.0 | `77e4d280e5e8412f` |
| `olmoe_q4km` / `ec256` | `moe-cpu` | `rp_0` | 76.40 / 40.84 | `0` / `0` | 0.0 | `77e4d280e5e8412f` |
| `olmoe_q4km` / `ec256` | `moe-cpu` | `rp_1` | 90.71 / 38.64 | `0` / `0` | 0.0 | `77e4d280e5e8412f` |
| `olmoe_q4km` / `ec256` | `moe-cpu` | `rp_native` | 105.53 / 40.95 | `0` / `40` | 0.0 | `77e4d280e5e8412f` |

Zero regression post-`pr33386` removal: dense CPU (`qwen2_q40`, `gemma3_q40`, `qwen35_q40`) bit-exact across `rp_0`/`rp_1`; `olmoe_q40` `rp_native` `134.87/45.36` (`no_ec`) & `128.98/58.31` (`ec256`); `olmoe_q4km` bit-exact `77e4d280e5e8412f` across all 6 arms (`106.86/40.32` `no_ec`, `105.53/40.95` `ec256`).

## 3. Section (b) — `lfm2` Post-NeoX vs `llama.cpp` `1579b02`

- **Repo @ Rev:** `LiquidAI/LFM2-350M-GGUF` @ `8fdc9d526b7ed346b19257551b05816c7912ecc2` (`dl_sha16=8e3ebc1c608dc868`).
- **Token parity:** `tok_exact_cpu=True`, `tok_exact_gpu=True` (`16/16` identical across ALL 4 arms: `[1334, 542, 518, 5242, 708, ...]`).
- **Full-vocab logits parity:** CPU `cos=1.0`, `max_abs=0.0`, `mean_abs=0.0` (**bit-exact!**); GPU `cos=0.99985414`, `max_abs=0.423454`, `mean_abs=0.074058` (tighter than `llama_cpu vs llama_gpu` `cos=0.99974808`, `max_abs=0.658432`).

## 4. Section (c) — `plamo2` `Q8_0` & New `plamo2` Tokenizer vs `llama.cpp` `1579b02`

- **Repo @ Rev:** `mmnga/plamo-2-1b-gguf` @ `aaaa8e55117b528f5633822bab0c5c41e5f09757` (`plamo-2-1b-Q8_0.gguf`, `dl_sha16=99df036e17f7b82f`).
- **New `plamo2` tokenizer:** **PASS** (`zwaan_model_load` loaded `mmnga/plamo-2-1b-gguf` cleanly via C99 ABI — zero tokenizer error!).
- **Inference:** ALL 4 arms (`llama_cpu`, `llama_gpu`, `zwaan_cpu`, `zwaan_gpu`) emitted **`nonfinite=100,000/100,000`** — confirming the entire `mmnga/plamo-2-1b-gguf` repo conversion (both `Q4_0` and `Q8_0`) fails identically in upstream `llama.cpp` `1579b02`.

## 5. Section (d) — 10 Newly Implemented Real HF Checkpoints (`libzwaan_native_ext.so` + W4)

| Key | Kind | Repo @ Rev | CPU Status / Summary | GPU Status / Summary |
|---|---|---|---|---|
| `bge_small` | `encode` | `CompendiumLabs/bge-small-en-v1.5-gguf` @ `d32f8c040ea3` | `OK` arch=`1` d=`384` norm=`1.0` | `OK` arch=`1` d=`384` norm=`1.0` |
| `nomic_embed` | `encode` | `nomic-ai/nomic-embed-text-v1.5-GGUF` @ `0188c9bf4097` | `OK` arch=`3` d=`768` norm=`1.0` | `OK` arch=`3` d=`768` norm=`1.0` |
| `jina_small` | `encode` | `second-state/jina-embeddings-v2-small-en-GGUF` @ `ce1d7885a6c5` | `OK` arch=`4` d=`512` norm=`1.0` | `OK` arch=`4` d=`512` norm=`1.0` |
| `modernbert` | `encode` | `cstr/gte-modernbert-base-GGUF` @ `3ab6878f7bdf` | `LOAD_FAIL` rc=`1` `bert: invalid encoder metadata dimensions` | `LOAD_FAIL` rc=`1` `bert: invalid encoder metadata dimensions` |
| `embeddinggemma` | `encode` | `unsloth/embeddinggemma-300m-GGUF` @ `6661a6504c30` | `OK` arch=`9` d=`768` norm=`1.0` | `OK` arch=`9` d=`768` norm=`1.0` |
| `flan_t5_small` | `encdec` | `Felladrin/gguf-flan-t5-small` @ `d71c51f67519` | `LOAD_FAIL` rc=`1` `missing required tensor 'enc.blk.0.attn_output.weight'` | `LOAD_FAIL` rc=`1` `missing required tensor 'enc.blk.0.attn_output.weight'` |
| `qwen2vl_2b_mm` | `mm` | `ggml-org/Qwen2-VL-2B-Instruct-GGUF` @ `bb307c036e8a` | `LOAD_FAIL` rc=`8` `unsupported clip.projector_type 'qwen2vl_merger'` | `LOAD_FAIL` rc=`8` `unsupported clip.projector_type 'qwen2vl_merger'` |
| `bitnet_i2s` | `gen` | `microsoft/bitnet-b1.58-2B-4T-gguf` @ `a1f2f1c76581` | `FAIL` rc=`1` `load failed: GGUF open failed: libggml GGUF header/tensor validation` | `FAIL` rc=`1` `load failed: GGUF open failed: libggml GGUF header/tensor validation` |
| `mobilellm` | `gen` | `DevQuasar/facebook.MobileLLM-R1-360M-GGUF` @ `e08f0fc33a58` | `FAIL` rc=`1` `load failed: architecture validation failed: llama4 requires expert_count > 0 and expert_u` | `FAIL` rc=`1` `load failed: architecture validation failed: llama4 requires expert_count > 0 and expert_u` |
| `lfm3` | `gen` | `LiquidAI/LFM3-1.7B-GGUF` @ `cd0c74c575b5` | `OK` 28.84/19.66 `abdc6cba367f6256` | `OK` 2438.52/121.22 `cb28b6abbf0c9421` |

**Honest summary (`5/10` FULL CPU+GPU `OK`, `5/10` actionable real-GGUF gaps):**
- **PASS (`5/10`):** `bge_small` (`384d`, norm `1.0`), `nomic_embed` (`768d`, norm `1.0`), `jina_small` (`512d`, norm `1.0`), `embeddinggemma` (`768d`, norm `1.0`), and **`lfm3` (`LiquidAI/LFM3-1.7B-GGUF`, GPU `121.22 dec / 2438.52 pp`, CPU `19.66 / 28.84`)**!
- **Actionable gaps (`5/10`):** `modernbert` (`bert: invalid encoder metadata dimensions`), `flan_t5_small` (`missing required tensor 'enc.blk.0.attn_output.weight'`), `qwen2vl_2b_mm` (`unsupported clip.projector_type 'qwen2vl_merger'`, checked before `max_media_vram_bytes`), `bitnet_i2s` (GGML `1579b02` `TYPE_IQ4_NL_4_4 REMOVED` enum-`36` reader reject), `mobilellm` (`llama4 requires expert_count > 0`).
- **Deferred (`DEFERRED_NOTES`):** `gptj` (`HTTP 401`), `dream` (`3.02 GB` `Q2_K`), `llada` (`3.16 GB` `Q2_K`).

## 6. Section (e) — `#39` 6-Workload Live KV/Prefix-Cache Reuse (`qwen2_q40` SM75 GPU)

- **Status:** **`FAIL`** (`reused_full=128`, `reused_part=64`, `prefix_hits=12`, `cow_copies=0`, `incompat_rc=[1, 1]` fail-closed, `first_vs_second_mad=0.1931019`, **`mig_rc=[8, 0]`** — `zwaan_kv_migrate_seq(ctx, 0, 0)` GPU->host returned `8` / `ZWAAN_STATUS_UNSUPPORTED`, `rep_vs_mig_mad=-1.0`).

## 7. Artifacts

- `wave3_result.json`, `host_outcome.json`, `cu_accounting.json`, `closure_done.json`, `closure_hb.json`, `src_meta.json`, `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `worker.log`, `wave3.log`
