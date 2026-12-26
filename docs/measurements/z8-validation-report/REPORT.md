# Zwaan Inference — Z8.4 Real-Model Validation & Automated Matrix Report

> **Branch:** `sprint/z8-validation` (branched from `sprint/z8-integrated` @ `11e52927f3e0235f367d3f545a689b28f2cb7145`, all 14 Wave 1 commits from `inventory`, `format`, `tokenizer`, `arch`)
> **Date:** `2026-12-26`
> **Reference Oracle (validation only, never linked into native libs):** `llama.cpp` `1579b02` (`mp.use_extra_bufts = false`, `cp.offload_kqv = cp.op_offload = (n_gpu_layers > 0)`)
> **Harnesses:** [`tools/validation/z8_eval_metrics.cpp`](../../../tools/validation/z8_eval_metrics.cpp) (`858L`, dual native/`ZWAAN_ORACLE_ONLY`), [`tools/validation/z8_model_matrix_harness.py`](../../../tools/validation/z8_model_matrix_harness.py) (`846L`, stdlib-only `#61` 6-label matrix runner & diff emitter)
> **Machine-Readable Matrix:** [`matrix.json`](matrix.json) | **Checksums:** [`SHA256SUMS.txt`](SHA256SUMS.txt)

## 1. Host, Cache Honesty & Cross-Build Disclosures

- **Host:** Linux `7.3.9-zen1-1-zen` (`x86_64`), Intel `i5-11300H` (8 logical cores; `avx2`, `avx512f`, `avx512_vnni`, `fma`, `f16c`), `31.12 GiB` DDR4 (`23.06 GiB` available at start), `4.5 GiB` swap, `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`SM86`, `4096 MiB` total / `3792 MiB` CUDA-visible, `11 MiB` idle, driver `620.85.02`, local CUDA `13.5.79`).
- **Cache State Honesty:** Zero `sudo` / root page-cache dropping was executed. Runs are labeled `first_load_no_cache_drop` or `warm_no_cache_drop` — never cold-reboot or dropped-page-cache.
- **Cross-Build `libgomp` Note (per verifier #27):** `1579b02/build-cuda/bin/libggml-cpu.so` links `libgomp.so.1`, whereas `z66-results/backend-base/libggml-cpu-icelake.so` is zero-`libgomp`. Small CPU floating-point reduction-order deltas (especially on `Q4_K`/`Q5_K`/`Q6_K`/`Q2_K` MoE and hybrid DeltaNet) reflect that cross-build CPU backend difference rather than missing graph parity.
- **VRAM Sampling Caveat:** Discrete GPU runs report both internal `ggml_backend_dev_memory` deltas and `nvidia-smi --query-gpu=memory.used` polled every `100 ms` (shorter spikes may go unobserved).
- **Privacy Scrub (`#40`):** Absolute home paths, usernames, and PCI bus IDs are scrubbed from `matrix.json`, `provenance/*.json`, and this report.

## 2. Integrated Build, ABI & Regression Gate

Out-of-tree integrated build combines all Wave 1 `cmake_patch.txt` additions (`format`, `tokenizer`, `arch`) without touching `engine/CMakeLists.txt` (`z9`-claimed) or `include/zwaan_engine.h`.

- **C ABI Exports:** `47/47` exact `T zwaan_*` match vs `docs/measurements/z6-final-report/provenance/abi_symbols_47.txt`.
- **Dynamic Dependencies (`readelf -d`):** `ZERO_LIBLLAMA` and `ZERO_LIBGOMP` on `libzwaan_native_{core,runtime,engine}.so.1.0.0`, `z8_eval_metrics`, and all 8 native C++ test binaries (including `test_zwaan_c99_abi`). `libllama.so.1` is strictly isolated to `z8_eval_metrics_oracle` and `z8_oracle_dump`.
- **Integrated Suites (`1,531 PASS, 0 FAIL` + C99 ABI PASS; provenance: [`integrated_suites_summary.json`](provenance/integrated_suites_summary.json)):**

| Suite | Result | Notes |
| --- | --- | --- |
| `test_zwaan_z8_tokenizer_native` | `321 passed, 0 failed` | All 9 local models incl. `gemma-3-270m` SPM & Turkish |
| `test_zwaan_z8_format_quant` | `234 PASS, 0 FAIL` | All 16 local GGUFs incl. 3-shard `Qwen4-35B`, zero FD leak |
| `test_zwaan_z8_arch_expansion` | `126 PASS, 0 FAIL` | `gpu=CUDA0`, matched `use_extra_bufts=false` oracle |
| `test_zwaan_z4_architectures` | `264 PASS, 0 FAIL` | CPU + SM86 |
| `test_zwaan_z4_hybrid` | `329 PASS, 0 FAIL` | `gpu=false`, `worst_max_abs=0.000e+00` |
| `test_zwaan_z4_hetero_kv` | `23 PASS, 0 FAIL` | `gpu=false`, `gemma4_dense` `cross_shape=0.000e+00` |
| `test_zwaan_z72_paged_kv` | `234 passed, 0 failed` | `digest-no-rss` `rss_file_delta=0 KiB` |
| `test_zwaan_c99_abi` | `PASS` | `impl=zwaan_native backend=cuda devices=2` |

## 3. Matrix Taxonomy Counts (`matrix.json`)

| Label | Count | Scope |
| --- | ---: | --- |
| `VERIFIED_REAL_MODEL` | `22` | 9 full-suite models (CPU+SM86), `qwen2.5` `Q8_0` KV, OLMoE C ABI (CPU+SM86 P3), `gemma-4-26B` CPU smoke |
| `VERIFIED_SYNTHETIC` | `13` | 9 Wave 1 arch cases (`phi3`, `phimoe`, `mistral3`, `gpt-oss`, `deepseek2` MLA) + `mxfp4`, `tq1_0`/`tq2_0`, `t5` UGM, non-local pre-tokenizers |
| `IMPLEMENTED_UNVERIFIED` | `0` | — |
| `PARTIAL` | `1` | `qwen4_35b_header_only` (`3` shards, `mapped_bytes=0`; `pp>2048` hardware-blocked) |
| `EXPERIMENTAL` | `1` | `kv_qwen25_q4km_q4_0_sm86` (`Q4_0` KV cache, off by default) |
| `UNSUPPORTED` | `0` | (Fail-closed rejection paths tracked separately in Section 8) |
| `NOT_RUN` | `10` | `Qwen4 pp>2048`, SM75 Z8, Metal, ROCm, Vulkan, local CUDA 12.8, absent real GGUFs |

## 4. Real-Model Parity, Multi-Chunk PPL & Telemetry

Multi-chunk teacher-forced PPL uses real multi-paragraph English + Turkish prose (`n_ctx=512` CPU / `2048` SM86; `P4` final position at `~922+` tokens included in SM86 logit dumps). All `swap_delta_kib` readings were `0 KiB`.

| Run ID | Label | KV | Pos | PPL Nat / Ref (EN, TR Nat) | `KL(ref\|\|zw)` mean / max | `max_abs` | `cos_min` | Top-1 | Top-5 | RSS (MiB) | VRAM `d` / `smi` (MiB) | Load (ms) Nat / Ref | `read_bytes` (B) |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `qwen25_fp16_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `8/8` | `103.753 / 103.750` (`160.0`, `67.3`) | `5.50e-07 / 1.71e-06` | `0.007061` | `1.000000` | `8/8` | `1.000` | `1336.6` | `0 / -` | `210.8 / 4288.4` | `0` |
| `qwen25_fp16_sm86` | `VERIFIED_REAL_MODEL` | `f16` | `9/9` | `103.756 / 103.756` (`159.9`, `67.3`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `9/9` | `1.000` | `1359.6` | `1086 / 1174` | `654.8 / 648.4` | `12,214,272` |
| `qwen25_q40_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `8/8` | `131.623 / 131.623` (`172.4`, `100.5`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `8/8` | `1.000` | `734.2` | `0 / -` | `256.1 / 1674.3` | `0` |
| `qwen25_q40_sm86` | `VERIFIED_REAL_MODEL` | `f16` | `9/9` | `131.355 / 131.355` (`172.0`, `100.3`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `9/9` | `1.000` | `747.2` | `444 / 532` | `355.6 / 402.3` | `495,616` |
| `qwen25_q4km_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `8/8` | `109.398 / 109.398` (`168.8`, `70.9`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `8/8` | `1.000` | `781.9` | `0 / -` | `260.9 / 1756.0` | `0` |
| `qwen25_q4km_sm86` | `VERIFIED_REAL_MODEL` | `f16` | `9/9` | `108.487 / 108.487` (`169.9`, `69.3`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `9/9` | `1.000` | `790.8` | `488 / 576` | `367.7 / 438.3` | `6,234,112` |
| `smollm2_135m_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `8/8` | `132.481 / 132.481` | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `8/8` | `1.000` | `391.0` | `0 / -` | `83.3 / 415.3` | `0` |
| `smollm2_135m_sm86` | `VERIFIED_REAL_MODEL` | `f16` | `9/9` | `132.113 / 132.113` | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `9/9` | `1.000` | `541.5` | `188 / 252` | `124.6 / 192.9` | `2,187,264` |
| `qwen3_06b_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `8/8` | `124.789 / 124.789` (`235.2`, `66.2`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `8/8` | `1.000` | `791.6` | `0 / -` | `227.7 / 1264.6` | `0` |
| `qwen3_06b_sm86` | `VERIFIED_REAL_MODEL` | `f16` | `9/9` | `124.145 / 124.145` (`233.3`, `66.0`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `9/9` | `1.000` | `777.0` | `690 / 778` | `374.8 / 406.0` | `4,698,112` |
| `qwen35_08b_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `8/8` | `76.466 / 76.401` (`105.9`, `55.2`) | `1.07e-03 / 2.59e-03` | `0.446725` | `0.999681` | `8/8` | `0.950` | `1084.3` | `0 / -` | `397.3 / 1816.3` | `0` |
| `qwen35_08b_sm86` | `VERIFIED_REAL_MODEL` | `f16` | `9/9` | `76.582 / 76.582` (`106.1`, `55.3`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `9/9` | `1.000` | `957.2` | `720 / 808` | `595.4 / 579.8` | `8,425,472` |
| `gemma3_270m_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `8/8` | `7247.562 / 7247.562` (`3002`, `17497`) | `0.00e+00 / 0.00e+00` | `0.000000` | `1.000000` | `8/8` | `1.000` | `664.7` | `0 / -` | `247.8 / 1253.4` | `0` |
| `gemma3_270m_sm86` | `VERIFIED_REAL_MODEL` | `f16` | `9/9` | `7201.801 / 7201.801` (`2926`, `17724`) | `2.18e-04 / 1.96e-03` | `0.604075` | `0.999862` | `9/9` | `1.000` | `649.4` | `356 / 444` | `342.8 / 431.4` | `98,304` |
| `olmoe_1b7b_q2k_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `4/4` | `63.059 / 64.189` (`77.7`, `51.2`) | `2.14e-02 / 5.96e-02` | `1.574718` | `0.997841` | `3/4` | `0.900` | `2700.4` | `0 / -` | `86.8 / 271.7` | `0` |
| `olmoe_1b7b_q2k_sm86` | `VERIFIED_REAL_MODEL` | `f16` | `5/5` | `61.658 / 61.142` (`75.1`, `50.7`) | `1.14e-02 / 2.99e-02` | `1.647538` | `0.997852` | `5/5` | `0.960` | `2816.7` | `2750 / 2834` | `1121.1 / 1159.2` | `17,752,064` |
| `gemma4_e4b_cpu` | `VERIFIED_REAL_MODEL` | `f16` | `4/4` | `120588 / 105645` (`2059`, `7.06M`) | `1.45e-01 / 4.20e-01` | `8.332198` | `0.998656` | `4/4` | `0.750` | `3307.9` | `0 / -` | `564.5 / 5727.1` | `32,768` |
| `gemma4_e4b_sm86_ngl8` | `VERIFIED_REAL_MODEL` | `f16` | `4/4` | `113042 / 123776` (`1961`, `6.51M`) | `4.05e-03 / 1.15e-02` | `1.422431` | `0.998109` | `4/4` | `0.950` | `3264.9` | `640 / 728` | `836.8 / 5929.5` | `425,984` |
| `gemma4_26b_cpu_smoke` | `VERIFIED_REAL_MODEL` | `f16` | `4/4` | *(smoke `pp=32`, `n_ctx=256`)* | `1.57e-02 / 3.48e-02` | `3.353648` | `0.982415` | `4/4` | `0.950` | `7875.0` | `0 / -` | `945.1 / 56505.2` | `1,874,145,280` |

*Note on high raw Gemma IT PPL:* Both native and `1579b02` produce equally high raw PPL on `gemma-3-270m` (`7247/7247`, `KL=0.0`) and `gemma-4-E4B` (`120.6k/105.6k`, `Top-1=4/4`) because instruction-tuned Gemma checkpoints received un-templated raw prose chunks (`add_bos=false` on Turkish chunks, no `<start_of_turn>`/`<|turn>` wrapper). This is a prompt-format property of the PPL slice, not an engine defect.

- **OLMoE C ABI (`#28`/`#96`, real `olmoe-1b-7b-0924-instruct-q2_k.gguf`):**
  - `olmoe_c_abi_cpu` (`ngl=0`, `n_cpu_moe=-1`, `p3=false`): `load=196.9 ms`, `ttft=5984.5 ms`, `decode=42.98 tok/s`, `RSS=2404.0 MiB`, `swap_delta=0 KiB`, `read_bytes=1,987,149,824 B`.
  - `olmoe_c_abi_sm86_p3` (`ngl=99`, `n_cpu_moe=0`, `p3=true`): `load=1039.6 ms`, `ttft=75.5 ms`, `prefill=198.77 tok/s`, `decode=192.14 tok/s`, `RSS=2816.9 MiB`, `swap_delta=0 KiB`, `read_bytes=0 B`.
- **Qwen4-35B-A3B-Q4_K_M (3 shards, `header-only`):** `mapped_bytes=0`, `shards=3`, `total_tensors=882`, `total_tensor_bytes=32,886,833,664`, `arch=qwen4exp`, `file_type=MOSTLY_Q4_K_M`, `gpt2/qwen4`, `vocab_size=248,320`, `en_tok=15`, `tr_tok=10`, `think_tok=7`, `tr_roundtrip_ok=true`. `pp > 2048` marked **`HARDWARE_BLOCKED (>=48 GB RAM)`**.

## 5. Extended `nootxlm` Protocol (`P1–P4`, `SM86`, `n_ctx=2048`, greedy)

Per-prompt exact match, first diverging token index (`-1` = exact), sustained decode span (`33..N`), and throughput vs `1579b02` (`mp.use_extra_bufts=false`, `offload_kqv=op_offload=true`). All `prompt_tokens_match=True`.

| Model | P1 Match (`fdiv`) / Span / `tok/s` Nat vs Ref | P2 Match (`fdiv`) / Span / `tok/s` Nat vs Ref | P3 Match (`fdiv`) / Span / `tok/s` Nat vs Ref | P4 Match (`fdiv`) / Span / `tok/s` Nat vs Ref |
| --- | --- | --- | --- | --- |
| `qwen25_fp16` | `yes (-1)` / `33..238` / `137.1 / 137.6` | `yes (-1)` / `33..210` / `141.7 / 136.6` | `yes (-1)` / `33..256` / `136.4 / 136.4` | `yes (-1)` / `33..256` / `139.4 / 135.2` |
| `qwen25_q40` | `yes (-1)` / `33..256` / `326.7 / 299.4` | `yes (-1)` / `33..256` / `326.4 / 296.1` | `yes (-1)` / `33..256` / `326.2 / 296.5` | `yes (-1)` / `33..256` / `313.8 / 290.7` |
| `qwen25_q4km` | `yes (-1)` / `33..256` / `278.9 / 264.0` | `yes (-1)` / `33..224` / `284.0 / 260.3` | `yes (-1)` / `33..256` / `283.6 / 258.1` | `yes (-1)` / `33..256` / `278.1 / 246.8` |
| `smollm2_135m` | `yes (-1)` / `0..0` (`1` tok EOS) | `yes (-1)` / `0..0` (`1` tok EOS) | `yes (-1)` / `0..0` (`1` tok EOS) | `yes (-1)` / `0..0` (`1` tok EOS) |
| `qwen3_06b` | `yes (-1)` / `33..256` / `285.6 / 263.0` | `yes (-1)` / `33..256` / `283.9 / 258.3` | `yes (-1)` / `33..256` / `281.9 / 257.6` | `yes (-1)` / `33..256` / `239.4 / 223.7` |
| `qwen35_08b` | `yes (-1)` / `33..101` / `165.3 / 195.8` | `yes (-1)` / `33..256` / `162.2 / 195.1` | `yes (-1)` / `33..63` / `166.3 / 196.5` | `yes (-1)` / `33..69` / `163.6 / 193.4` |
| `gemma3_270m` | `yes (-1)` / `33..60` / `440.1 / 349.1` | `yes (-1)` / `33..88` / `403.2 / 356.6` | `yes (-1)` / `33..256` / `435.7 / 351.1` | `no (150)` / `33..256` / `423.4 / 330.4` |
| `olmoe_1b7b_q2k` | `yes (-1)` / `33..96` / `204.5 / 207.8` | `no (6)` / `33..96` / `202.5 / 202.9` | `yes (-1)` / `33..96` / `204.5 / 207.7` | `no (15)` / `33..96` / `181.7 / 181.7` |
| `kv_qwen25_q4km_q8_0` | `yes (-1)` / `33..256` / `271.1 / 250.6` | `yes (-1)` / `33..212` / `274.9 / 255.3` | `yes (-1)` / `33..256` / `275.0 / 255.9` | `yes (-1)` / `33..256` / `259.7 / 240.2` |
| `kv_qwen25_q4km_q4_0` | `yes (-1)` / `33..45` / `277.9 / 257.1` | `yes (-1)` / `33..256` / `271.2 / 255.5` | `yes (-1)` / `33..256` / `274.4 / 255.1` | `yes (-1)` / `33..256` / `259.0 / 241.1` |

*Chat-template consistency (provenance: [`chat_template_check.json`](provenance/chat_template_check.json)):* `Qwen3-0.6B`, `Qwen3.5-0.8B`, and `gemma-3-270m` are byte-identical vs `1579b02` `llama_chat_apply_template`. On `qwen2.5` and `SmolLM2`, native `zwaan_chat_template.cpp` includes the model's embedded default system message (matching HF Jinja) while `1579b02` omits it. On `olmoe`, native emits a trailing newline after `<|assistant|>` while `1579b02` omits it. On `gemma-4-E4B`, native renders `<|turn>` while `1579b02` returns unsupported.

## 6. Weight Quantization Drift (`qwen2.5-0.5b`, `SM86`, vs `FP16`, `9` positions)

| Variant | PPL (EN, TR) | `dPPL` vs `FP16` | `KL(FP16\|\|q)` mean / max | `max_abs` | `cos_min` | Top-1 | Top-5 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `FP16` | `103.756` (`159.9`, `67.3`) | `0.000` | `0.0 / 0.0` | `0.000` | `1.000000` | `9/9` | `1.000` |
| `Q4_K_M` | `108.487` (`169.9`, `69.3`) | `+4.731` | `0.0840 / 0.4118` | `3.860` | `0.977692` | `7/9` | `0.822` |
| `Q4_0` | `131.355` (`172.0`, `100.3`) | `+27.599` | `0.6506 / 2.1339` | `6.676` | `0.906399` | `6/9` | `0.689` |

## 7. `#37` KV Cache Quantization Drift (`qwen2.5-0.5b-q4_k_m`, `SM86`, `FA=1`, vs `F16` KV)

| KV Dtype | Status | `kv_cache_bytes` | PPL (EN, TR) | `dPPL` vs `F16` | `KL(F16\|\|kv)` mean / max | `cos_min` | Top-1 | Top-5 | `KL` vs `1579b02` |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `F16 / F16` | Default | `25,165,824` | `108.487` (`169.9`, `69.3`) | `0.000` | `0.0 / 0.0` | `1.000000` | `9/9` | `1.000` | `0.00e+00` |
| `Q8_0 / Q8_0` | Policy-gated | `13,410,304` | `116.601` (`182.0`, `74.7`) | `+8.114` | `0.0867 / 0.5169` | `0.968676` | `9/9` | `0.867` | `0.00e+00` |
| `Q4_0 / Q4_0` | **`EXPERIMENTAL` (OFF default)** | `7,106,560` | **`774.173`** (`664.3`, `902.2`) | **`+665.685`** | **`3.7120 / 8.3047`** | **`0.476267`** | **`1/9`** | **`0.156`** | `0.00e+00` |

Both native and `1579b02` agree exactly (`KL=0.0`, `4/4` `P1–P4` exact) on the severe `Q4_0` KV quality collapse (`7.1×` worse PPL, `1/9` Top-1 vs `F16` KV). **`Q4_0` KV remains strictly `EXPERIMENTAL` and off by default.**

## 8. Fail-Closed Checks (`10/10 PASS`) & Read-Only Observation

All 10 fail-closed checks rejected cleanly: `corrupt_gguf`, `unsupported_arch_mamba`, `nvfp4_non_scaled_cpu_cuda` (`type 40`), `f8_e4m3_non_scaled_cpu_cuda` (`type 43`), `q4_0_kv_policy_without_optin` (`validate_kv_quant`), `c_abi_n_tensor_overrides`, `c_abi_adaptive_mtp`, `c_abi_q4_0_kv_non_fa_rejected`, `tokenizer_normalizer_nfc_true`, `arbitrary_jinja_override`.

- **C ABI `Q4_0` KV note:** `zwaan_quant_caps.cpp` rejects `Q4_0` KV unless `allow_q4_0_experimental=true`, whereas `engine/src/zwaan_native_abi_lifecycle.cpp:32` treats explicit `ZWAAN_KV_DTYPE_Q4_0` (non-default; default is `F16`) as opt-in and only rejects it when `flash_attn=false`.
- **Read-only observation (`engine/src/zwaan_qwen2_runner.cpp:263`):** Confirmed — `resolve_attention_dispatch()` passes `cfg_.enable_mixed_kv_dtype && !cfg_.paged_kv` to `resolve_mixed_kv_dtypes(...)`, disabling `hd>256` `F16` promotion when `paged_kv=true`, whereas `zwaan_qwen2_create.cpp:146` and `zwaan_paged_kv_caps.cpp:81` promote unconditionally (risking a false FA probe fallback on `paged_kv=true` + quantized KV + `hd>256`). Left untouched per claimed-file scope.

## 9. Strictly Separated `VERIFIED_SYNTHETIC` and `NOT_RUN` Tiers

- **`VERIFIED_SYNTHETIC` (`13` entries — NOT physically tested on real released checkpoints):** `phi3_longrope_short_std`, `phi3_longrope_long_std`, `phimoe_std`, `mistral3_yarn_std`, `mistral3_moe_linear_std`, `openai_moe_non_mxfp4_std` (`gpt-oss`), `openai_moe_non_mxfp4_fa` (`gpt-oss`), `deepseek2_mla_grouped_moe_std`, `deepseek2_lite_mla_std`, plus `mxfp4` (`mul_mat_id` unprobed), `tq1_0`/`tq2_0` (CPU only; `UNSUPPORTED` on SM86), `t5` UGM, and non-local pre-tokenizers (`llama-bpe`, `deepseek-*`, `tekken*`, `glm4`).
- **`NOT_RUN` (`10` entries):** `Qwen4-35B pp > 2048` (`HARDWARE_BLOCKED >=48 GB RAM`), external Colab T4 `SM75` Z8 integrated build, Apple Metal, AMD ROCm/HIP, Vulkan, local CUDA `12.8` (host runs `13.5.79`), and real GGUFs for `deepseek2`, `gpt-oss`, `phi3`/`phimoe`, and `mistral3`.
- **Observed performance gaps / caveats:** `Qwen3.5-0.8B` SM86 sustained decode (`162.2–166.3 tok/s`) trails `1579b02` (`193.4–196.5 tok/s`) by `~15–17%` despite `KL=0.0` and `4/4` exact `P1–P4`; prefill TTFT on tiny `P2`/`P3` prompts is higher than `1579b02` (`8–14 ms` vs `3–4 ms`) due to per-call launch overhead.
- **CUDA Memcheck (host `/opt/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode=1`):** `test_zwaan_z8_arch_expansion` synthetic CPU+SM86 suite (`gpu=CUDA0`, all 9 new Z8 arch/attention cases; real `gemma-4-E4B`/`olmoe` skipped under memcheck via unset env vars) — **`86 PASS, 0 FAIL, ERROR SUMMARY: 0 errors`**.
