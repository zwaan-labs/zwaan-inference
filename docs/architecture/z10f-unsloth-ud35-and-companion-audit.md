# Unsloth Dynamic v3.5 (`Qwen4-35B-A3B`) & Companion Drafter Audit (S0-C)

- **Worktree / Base:** `sprint/z10f-arch-reg` synced to `547cedca2d303735fd8f85c3656b7bc4ca78b09f` (`docs/plans/z10f-final-audit.md` immutable).
- **Method:** Read-only HF API + HTTP `Range` GGUF v3 header probes (zero multi-GB downloads, zero registry edits) + local source checks against pinned unmodified GGML `1579b02` (`engine/src/*` and `scratch/llama.cpp-v240/`).
- **Hardware note:** T4 (`15360 MiB` VRAM, `50.99 GiB` RAM) is `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`), separate from local RTX 3050 Ti SM86 (`4 GB`).
- **Evidence tags:** `[VERIFIED-HEADER]` = HTTP Range GGUF v3 header parsed verbatim; `[VERIFIED-API]` = HF REST API JSON; `[VERIFIED-CODE]` = read directly in repo or `llama.cpp-v240`; `[UNVERIFIED]` = fetch failed/not probed; `[ABSENT]` = not present in checked upstream/repos.

## 1. Unsloth Dynamic v3.5 (`unsloth/Qwen4-35B-A3B-GGUF`)

### 1.1 Revision Timeline & Exact File-Size Diff `[VERIFIED-API]`

| Label | 40-char Commit SHA | Date (UTC) | Title / Notes |
|---|---|---|---|
| Old measured baseline | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` | `2026-12-09T11:43:14Z` | `Add DFlash2 drafter GGUFs (Q8_0, Q4_K_M) under MTP/` (preserved immutable) |
| UD v3.5 commit series | `ea92ea1cc044428761d60352882e3085eb41769d` .. `61e125a455b30ec3f2c024c3dc241c12587fad19` | `2026-12-28T14:15:16Z`–`14:21:26Z` | 11 commits titled `Unsloth Dynamic v3.5` |
| Companion run baseline | `b068eeccbecff93347583944ec4d42bca763b8ce` | `2026-12-28T15:43:36Z` | `Update README.md` (`MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` sha256 `6105d544...`) |
| Current `main` | `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` | `2026-12-29T06:20:50Z` | `Update README.md` (latest HF HEAD at audit time) |

Exact shard-1 byte diffs (`3260a77d` -> `e1bd2361`; every unlisted shard-1 and all shard-2 `engram` files are byte-size identical):

| File (`*-00001-of-00002.gguf`) | Old (`3260a77d`) B | New (`e1bd2361`) B | Delta B | Shard-2 (`engram`) B / dtype |
|---|---:|---:|---:|---|
| `UD-Q4_K_M` | `23,664,328,800` | `23,664,328,800` | **`0`** | `11,520,258,240` (`IQ4_NL`) |
| `UD-Q4_K_XL` | `24,719,106,144` | `25,096,552,544` | `+377,446,400` | `11,520,258,240` (`IQ4_NL`) |
| `UD-Q3_K_XL` | `19,360,743,520` | `19,360,743,520` | `0` | `11,520,258,240` (`IQ4_NL`) |
| `UD-IQ4_XS` | `20,516,282,464` | `20,516,282,464` | `0` | `11,520,258,240` (`IQ4_NL`) |
| `UD-IQ3_S` | `18,288,935,008` | `18,365,120,608` | `+76,185,600` | `11,520,258,240` (`IQ4_NL`) |
| `UD-IQ3_XXS` | `17,214,963,808` | `17,301,864,544` | `+86,900,736` | `11,520,258,240` (`IQ4_NL`) |
| `UD-IQ2_XS` | `12,954,108,000` | `12,999,819,360` | `+45,711,360` | `11,520,258,240` (`IQ4_NL`) |
| `UD-IQ2_XXS` | `11,876,524,128` | `12,396,617,824` | `+520,093,696` | `11,520,258,240` (`IQ4_NL`) |
| `UD-IQ1_M` | `10,825,818,208` | `11,463,876,704` | `+638,058,496` | `11,520,258,240` (`IQ4_NL`) |
| `UD-IQ1_S` | `9,752,076,384` | `10,373,881,952` | `+621,805,568` | `11,520,258,240` (`IQ4_NL`) |
| `UD-Q8_K_XL` | `40,530,169,952` | `41,651,081,312` | `+1,120,911,360` | `21,760,487,616` (`Q8_0`) |

Also in repo (`e1bd2361`): `engram/Qwen4-35B-A3B-engram-{IQ4_NL,Q5_1,Q8_0,BF16}.gguf_file` (`11.52 / 15.36 / 21.76 / 40.96 GB`, standalone `per_layer_token_embd.weight` swap tables; K-quants forbidden because row width is `128`), `MTP/mtp-Qwen4-35B-A3B-{Q4_K,Q5_K,Q6_K,Q8_0,BF16}.gguf` (`1.58–3.76 GB`), `MTP/dflash-Qwen4-35B-A3B-{Q4_K_M,Q8_0}.gguf` (`240,357,440` / `431,124,544 B`), `mmproj-{F16,BF16,F32}.gguf` (`0.90–1.79 GB`).

### 1.2 GGUF Header Metadata & Tensor Dtype Distribution `[VERIFIED-HEADER]`

All 6 probed shard-1 files report `n_tensors=911`, `n_kv=70`, `hdr=11,006,548 B`, `general.architecture="qwen4exp"`, `general.quantization_version=2`, `quantize.imatrix.file="Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf"`, `entries_count=632`, `chunks_count=93`. `UD-Q4_K_M` old (`3260a77d`) == new (`e1bd2361`) **bit-for-bit in KV, `role_dtypes`, and per-layer expert layout** (`KV diff = {}`, `role_dtypes diff = {}`). `UD-Q4_K_XL` old -> new differs **only** at two top-level tensors: `token_embd.weight: IQ4_NL -> Q8_0`, `output.weight: Q6_K -> Q8_0`.

| Variant (rev) | Full Tensor Dtype Histogram (`911` tensors) | `token_embd` / `output` | `attn_{q,k,v,o}` (blk 0..39, +blk 40) | `attn_qkv_gate` / `ssm_out` (30) | Expert Layer Patterns (`40` trunk + `1` MTP `blk.40`) |
|---|---|---|---|---|---|
| `UD-Q4_K_M` old & new | `F32:335 Q8_0:413 Q5_K:66 Q4_K:48 BF16:24 IQ4_XS:16 Q6_K:8 F16:1` | `Q5_K` / `Q8_0` | `Q8_0` (`Q5_K` blk 40) | `Q8_0` / `Q8_0` | 8×(`IQ4_XS,IQ4_XS,Q5_K`) [0–7], 24×(`Q4_K,Q4_K,Q5_K`) [8–31], 8×(`Q5_K,Q5_K,Q6_K`) [32–39], 1×(`Q5_K,Q5_K,Q5_K`) [40] |
| `UD-Q4_K_XL` old | `F32:335 Q8_0:412 Q5_K:65 Q4_K:48 Q6_K:25 BF16:24 IQ4_NL:1 F16:1` | `IQ4_NL` / `Q6_K` | `Q8_0` (`Q5_K` blk 40) | `Q8_0` / `Q8_0` | 16×(`Q4_K,Q4_K,Q5_K`), 16×(`Q5_K,Q5_K,Q6_K`), 8×(`Q4_K,Q4_K,Q6_K`), 1×(`Q5_K,Q5_K,Q5_K`) |
| `UD-Q4_K_XL` new | `F32:335 Q8_0:414 Q5_K:65 Q4_K:48 Q6_K:24 BF16:24 F16:1` | **`Q8_0` / `Q8_0`** | `Q8_0` (`Q5_K` blk 40) | `Q8_0` / `Q8_0` | Identical to old `UD-Q4_K_XL` |
| `UD-Q3_K_XL` new | `F32:335 Q8_0:412 Q4_K:57 IQ3_S:48 IQ4_XS:32 BF16:24 IQ4_NL:1 Q6_K:1 F16:1` | `IQ4_NL` / `Q6_K` | `Q8_0` (`Q4_K` blk 40) | `Q8_0` / `Q8_0` | 24×(`IQ3_S,IQ3_S,Q4_K`), 16×(`IQ4_XS,IQ4_XS,Q4_K`), 1×(`Q4_K,Q4_K,Q4_K`) |
| `UD-IQ4_XS` new | `F32:335 Q8_0:302 Q6_K:81 IQ4_XS:80 Q5_K:48 Q4_K:40 BF16:24 F16:1` | `Q5_K` / `Q6_K` | `Q8_0` (`Q5_K` blk 40) | `Q5_K` / `Q8_0` | 40×(`IQ4_XS,IQ4_XS,Q4_K`), 1×(`Q5_K,Q5_K,Q5_K`) |
| `UD-IQ3_S` new | `F32:335 Q8_0:332 Q5_K:61 IQ4_XS:48 IQ3_S:40 Q4_K:33 BF16:24 Q6_K:21 IQ3_XXS:16 F16:1` | `Q5_K` / `Q6_K` | `q,o:Q6_K; k,v:Q8_0` | `Q5_K` / `Q5_K` | 16×(`IQ3_S,IQ3_S,IQ4_XS`), 16×(`IQ4_XS,IQ4_XS,Q4_K`), 8×(`IQ3_XXS,IQ3_XXS,IQ3_S`), 1×(`Q4_K,Q4_K,Q4_K`) |
| `UD-IQ3_XXS` new | `F32:335 Q8_0:362 IQ3_S:80 Q5_K:31 Q4_K:25 BF16:24 Q6_K:21 IQ3_XXS:16 IQ4_XS:16 F16:1` | `Q5_K` / `Q6_K` | `q,o:Q6_K; k,v:Q8_0` | `Q5_K` / `Q8_0` | 16×(`IQ3_S,IQ3_S,IQ4_XS`), 8×(`IQ3_XXS,IQ3_XXS,IQ3_S`), 8×(`IQ3_S,IQ3_S,Q4_K`), 8×(`IQ3_S,IQ3_S,IQ3_S`), 1×(`Q4_K,Q4_K,Q4_K`) |

- **Shard 2 (`UD-Q4_K_M-00002-of-00002.gguf`):** `n_tensors=1`, `n_kv=3`, `per_layer_token_embd.weight` in `IQ4_NL`.
- **`MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf`:** `n_tensors=32`, `dtypes={Q4_K:17, F32:11, BF16:2, Q8_0:2}`, `qwen4exp`, `nextn_predict_layers=1`, `block_count=41`.

### 1.3 Quant & Subsystem Cross-Check (`zwaan_quant_caps.cpp` & GGML `1579b02`) `[VERIFIED-CODE]`

| Type (ID) | `zwaan_quant_caps.cpp` CPU / SM86 | `zwaan_gguf_shards.cpp` | `ExpertCache` / `HybridSplitExecutor` | `NativeMtp` / `DFlash2` | Notes |
|---|---|---|---|---|---|
| `F32 (0)`, `F16 (1)`, `BF16 (30)` | `Verified` / `Verified` | Accept | Full (dense/norm/indexer/PLE) | Full | `BF16` used on `indexer.{q,k}_proj`, `ple_{key,value}` |
| `Q5_1 (7)` | `Verified` / `Verified` | Accept | `engram/Q5_1` uses CPU `tr->to_float` upload (`zwaan_moe_split_hybrid.cpp:768-776`) | Accept | Matches `ggml-cuda` lacking direct `Q5_K/IQ4_NL -> F32` `CPY` |
| `Q8_0 (8)`, `Q4_K (12)`, `Q5_K (13)`, `Q6_K (14)` | `Verified` / `Verified` | Accept | Full (grouped `ExpertGroupKey`) | Full | Verified on real `Qwen4-35B-A3B` SM75 runs |
| `IQ4_NL (20)` | `Verified` / `Verified` | Accept | PLE row CPU dequant (`to_float`) + F32 H2D upload | Accept | Used on shard-2 `engram` & `UD-Q3_K_XL` `tok_embd` |
| `IQ3_XXS (18)`, `IQ3_S (21)`, `IQ4_XS (23)` | `Verified` / `Verified` | Accept | **Supported via heterogeneous `ExpertGroupKey` pools** (`zwaan_expert_cache.cpp:485-510`, `zwaan_expert_cache_groups.cpp:180+`) | Accept | Synthetic `mul_mat/get_rows` verified locally; **no real `IQ3_*` model run yet** |
| `IQ2_XXS (16)`, `IQ2_XS (17)`, `IQ1_S (19)`, `IQ1_M (29)` | `ImplementedUnverified` | Accept | Unverified on real models | Unverified | Appear in `UD-IQ2_*` / `UD-IQ1_*` (avoid as S1 primary target) |
| `NVFP4 (40)`, `F8_E4M3 (43)` | `Unsupported` | Accept metadata | Plain `mul_mat` aborts (`ggml_needs_scale=true`) | Unsupported | Fail-closed in `zwaan_quant_caps.cpp:75,78` |

**Key `ExpertCache` verdict:** `UD-Q4_K_M` already exercises `3` distinct trunk `ExpertGroupKey` pools (`0..7`, `8..31`, `32..39`) and `UD-IQ3_XXS` exercises `4` trunk pools (`zwaan_expert_cache.cpp:485-510`); no `non_uniform_expert_shapes` rejection exists for per-layer mixed quants (the only `uniform_ne` restriction at `:546` is for `ARGETRC v1` static profile loading).

---

## 2. Real Companion Drafter Audit (T4 16 GB High-RAM Fittable, Non-Gated)

### 2.1 DFlash2 — Shared-`fc` vs Per-Layer `ctx_mix` `[VERIFIED-HEADER]`, `[VERIFIED-CODE]`

| Repo @ Pinned SHA (`gated=false`) | File (bytes) | `block_count` / `block_size` / `target_layers` | `ctx_mix`? | `enc.output_norm` / `causal` / `mask_id` |
|---|---|---|---|---|
| `unsloth/Qwen4-35B-A3B-GGUF @ b068eeccbecff93347583944ec4d42bca763b8ce` | `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`240,357,440`) | `5` / `8` / `[20,24,28,32,36]` | **No (shared `fc`)** | `enc.output_norm.weight` / `true` / `248077` |
| `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF @ 66d7eb473e4a26ce6331e7cf78a2551b439e341a` | `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`240,356,608`) | `5` / `8` / `[20,24,28,32,36]` | **No (shared `fc`)** | `enc.output_norm.weight` / `true` / `248077` (`target_feature="hc_mixed"`) |
| `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF @ 18ec66faef5b2ed667ff8811f304ba380c872290` | `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` (`362,124,704`) | `5` / `8` / `[6,16,26,36,46]` (`n_embd=2560`) | **No (shared `fc`)** | `enc.output_norm.weight` / **`false`** / `248077` |
| `LiquidAI/LFM3-1.7B-DFlash2-GGUF @ d061c25fbbc1c516a1e0ff077e0195bf860d2277` | `LFM3-1.7B-DFlash2-Q4_K_M.gguf` (`206,208,736`) | `5` / `16` / `[3,7,11,19,23]` | **No (shared `fc`)** | `enc.output_norm.weight` / unset / `124893` |
| `ggml-org/Muse-Glimmer-1.5-30B-GGUF @ 4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa` | `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (`1,573,620,736`) | `5` / `16` / `[2,14,26,38,50]` | **No (shared `fc`)** | `enc.output_norm.weight` / **`false`** / `201818` |

**ROOT CAUSE OF T4 `dflash2` FAILURE (`closure-phase-d-spec-v2`):**
- Upstream `llama.cpp` `src/llama-arch.cpp:690` defines `{ LLM_TENSOR_ENC_OUTPUT_NORM, "enc.output_norm" }` (**dot**).
- Zwaan `zwaan_encdec_runner.cpp:109` & `zwaan_encoder_runner.cpp:338` use `"enc.output_norm.weight"` (correct), **but** `zwaan_spec_dflash2.cpp:167,208,382` and `zwaan_spec_runner.cpp:459` check **`"enc_output_norm.weight"`** (underscore)!
- Every single one of the 5 probed DFlash2 GGUFs is **shared-`fc`**, NOT `ctx_mix`, and ships **`enc.output_norm.weight`**. Fixing that 1-char typo immediately unblocks header admission for `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (note 2 secondary gaps in `zwaan_spec_dflash2.cpp`: `:572` fills draft mask tokens with `0` instead of `tokenizer.ggml.mask_token_id`, and `:520,615,619` ignore `sliding_window` / `causal=false` / `rope_sections`).
- **Upstream `ctx_mix` spec** (`dflash.cpp:115-120,180-187,389-429`): when `blk.0.ctx_mix.weight` exists, `fc.weight` and `enc.output_norm.weight` are `TENSOR_NOT_REQUIRED`; each layer requires `blk.{i}.ctx_mix.weight {n_target}`, `blk.{i}.ctx_norm.weight {n_embd}`, `blk.{i}.attn_k_ctx.weight {n_embd, n_embd_k_gqa}`, `blk.{i}.attn_v_ctx.weight {n_embd, n_embd_v_gqa}`, `blk.{i}.attn_k_ctx_norm.weight {n_embd_head_k}`. Math: permute `feats` to `[n_target, n_embd, n_tokens]` -> `cur = rms_norm(ctx_mix @ feats) * ctx_norm` -> `K = rope(rms_norm(attn_k_ctx @ cur) * attn_k_ctx_norm)`, `V = attn_v_ctx @ cur` -> `store_inject_kv(K, V, i)`. **All ops (`permute`, `cont`, `mul_mat`, `rms_norm`, `rope_ext`, `set_rows`) exist in unmodified GGML `1579b02`.** Zwaan currently rejects it via `dflash2_ctx_mix_unsupported` (`zwaan_spec_dflash2.cpp:166-169`). No `ctx_mix` GGUF was found among the 5 probed repos above (`[ABSENT]` in that sample; upstream uses it for Inkling2 DSpark).

### 2.2 EAGLE-3 `[VERIFIED-HEADER]`, `[VERIFIED-CODE]`

| Pair (Target + Draft, `gated=false`) | Pinned SHA & File Sizes | Combined Size | Header vs `zwaan_spec_runner.cpp` / `zwaan_spec_steps.cpp` |
|---|---|---|---|
| **Recommended:** `Qwen/Qwen3-8B-GGUF` + `williamliao/Qwen3-8B-EAGLE3-Speculator-GGUF` | Target `7c41481f57cb95916b40956ab2f0b139b296d974`: `Qwen3-8B-Q4_K_M.gguf` (`5,027,783,488 B`); Draft `44480ff4ea6330788818f7f5fc9a69b326dc4c06`: `Qwen3-8B-speculator.eagle3-F16.gguf` (`2,049,930,400 B`) | **`6.59 GiB`** | `15` tensors (`F16:10, F32:4, I64:1`), `target_layers=[2,18,33]`, `target_hidden_size=4096`, `norm_before_residual=true`, own `token_embd`/`output`, `d2t[32000]:I64`, no `enc.output_norm` needed. **MISMATCH:** `zwaan_spec_steps.cpp:63-64` hardcodes `GGML_ROPE_TYPE_NEOX`, whereas `llama-model.cpp:3855` uses `LLAMA_ROPE_TYPE_NORM`! Verify converter layout on S1. |
| Secondary: `ggml-org/gpt-oss-20b-GGUF` + `EntityDeletr/EAGLE3-gpt-oss-20b-GGUF` | Target `41e8a94d15d62070b36cf4553a0250717ecf46b8`: `gpt-oss-20b-MXFP4.gguf` (`12,109,566,624 B`); Draft `59583c672a860e9d21ed87fff1cf1cf7c4351cd8`: `EAGLE3-gpt-oss-20b.gguf` (`336,157,216 B`) | **`11.59 GiB`** | `14` tensors (`Q5_1/Q5_K/Q6_K/Q8_0/F32/I64`), `target_layers=[2,12,21]`, `d2t[64000]:I64`, `rope.scaling=yarn(factor=32, orig=4096)` (**ignored** by `zwaan_spec_steps.cpp:63-64`!), **borrows target `token_embd`** (hits S0-D GPU-resident `read_tok_embd_rows()` hazard unless S0-D lands). |

Also note `zwaan_spec_runner.cpp:459` checks `"enc_output_norm.weight"` instead of `"enc.output_norm.weight"` — breaks any EAGLE-3.1 draft with `norm_before_fc=true`.

### 2.3 Gemma 4 Assistant (`gemma4-assistant`) `[VERIFIED-HEADER]`, `[VERIFIED-CODE]`

| Repo @ Pinned SHA (`gated=false`) | File (bytes) | `general.architecture` | Key Metadata |
|---|---|---|---|
| `AtomicChat/gemma-4-E2B-it-assistant-GGUF @ c540008a0f33650558acdc87c823f7d1591191e3` | `gemma-4-E2B-it-assistant.Q4_K_M.gguf` (`76,788,832`) | `gemma4-assistant` | `n_embd=256`, `n_embd_out=1536`, `n_layer=4`, `head_count=4`, `head_count_kv=1`, `key_len=512`, `key_len_swa=256`, `swa=512`, `[T,T,T,F]`, `shared_kv_layers=4` |
| `AtomicChat/gemma-4-E4B-it-assistant-GGUF @ d87ced306ffb9d82e032e60b34beef4a702e308b` | `gemma-4-E4B-it-assistant.Q4_K_M.gguf` (`77,231,200`) | `gemma4-assistant` | Same except `n_embd_out=2560`, `head_count_kv=2` |
| `srmiles/gemma-4-E2B-it-assistant-GGUF @ e6d11bd08d67fe91905c7f6c52c2d96338485052` | `gemma-4-E2B-it-assistant-official.bf16.gguf` (`170,193,824`) | `gemma4-assistant` | Identical schema (`BF16:23, F32:26`, `49` tensors) |
| `oneiron-dev/gemma-4-E2B-it-MTP-GGUF` (`main`) | `F16` (`49` tensors) | `gemma4-assistant` | Identical schema (`F16:22, F32:26, Q4_0:1`) |
| `magnitudedev/gemma-4-E2B-it-qat-MTP-GGUF @ b162b6d707634cd9e985a65cfc8b1d3cc73b9fbb` | `gemma-4-E2B-it-qat-MTP-Q4_0.gguf` (`59,235,648`) | `gemma4-assistant` | Identical schema (`Q4_0:23, F32:26`) |
| `unsloth/gemma-4-E2B-it-GGUF @ 0314792d7f1f7e229411f620751375812bb9faf2` | `MTP/mtp-gemma-4-E2B-it-Q8_0.gguf` (`97,817,664`) | `[UNVERIFIED]` | Remote closed connection during Range probe (`gemma-4-E2B-it-Q4_K_M.gguf` target = `3,106,738,272 B`) |

- **`gemma4_mtp` status:** `[ABSENT]` across `llama-arch.cpp:66-67` and all 5 probed repos — every real Gemma 4 assistant/"MTP" GGUF uses **`gemma4-assistant`**.
- **6 concrete Zwaan `SpecDraftRunner` mismatches vs real `gemma4-assistant` GGUFs:**
  1. `zwaan_spec_runner.cpp:469-474`: expects `nextn.proj_pre.weight` / `blk.0.nextn.proj_pre.weight`; real GGUF & `llama-arch.cpp:797` use **`nextn.pre_projection.weight`**.
  2. `zwaan_spec_runner.cpp:475`: expects `nextn.proj_post.weight`; real GGUF & `llama-arch.cpp:798` use **`nextn.post_projection.weight`**.
  3. `zwaan_spec_runner.cpp:497`: expects `blk.%d.attn_post_norm.weight`; real GGUF & `llama-arch.cpp:575` use **`blk.%d.post_attention_norm.weight`**.
  4. `zwaan_spec_runner.cpp:507`: expects `blk.%d.ffn_post_norm.weight`; real GGUF & `llama-arch.cpp:595` use **`blk.%d.post_ffw_norm.weight`**.
  5. `zwaan_spec_runner.cpp:502`: expects `blk.%d.rope_freqs.weight`; all 5 real GGUFs place **`rope_freqs.weight`** `[256]` at top level (vs `gemma4-assistant.cpp:68` per-layer `blk.3`).
  6. **Hetero head_dim + shared target KV:** `blk.0..2` have `head_dim=256` (`attn_q [256,1024]`) while `blk.3` has `head_dim=512` (`attn_q [256,2048]`, `attn_q_norm [512]`); `SpecDraftRunner` stores scalar `head_dim`, and `zwaan_spec_steps.cpp:221-226` fabricates `k = slice(q); v = k` when `wk/wv` are absent instead of reading target shared KV (`gemma4-assistant.cpp:113-114,148-149`). (`GGML_ROPE_TYPE_NEOX` matches `llama-model.cpp:3918`.)

---

## 3. Recommended SHA-Pinned S1 Checkpoints & Required Follow-Up Deltas

| Role | Repo @ SHA | File(s) | Size | Prerequisite Fix |
|---|---|---|---|---|
| Qwen4 UD3.5 baseline (keep immutable) | `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` | `UD-Q4_K_M` (2 shards) | `32.77 GiB` | Already measured |
| Qwen4 UD3.5 new test | `unsloth/Qwen4-35B-A3B-GGUF @ e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` | `UD-IQ3_XXS` (`16.11 GiB` s1) or `UD-Q4_K_XL` (`23.37 GiB` s1) + s2 (`10.73 GiB`) | `26.84–34.10 GiB` | Exercises `IQ3_XXS/IQ3_S` real weights or `Q8_0` embd/head |
| DFlash2 shared-`fc` (Qwen4) | `unsloth/Qwen4-35B-A3B-GGUF @ b068eeccbecff93347583944ec4d42bca763b8ce` | `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` | `0.22 GiB` | Fix `enc.output_norm.weight` + `mask_token_id` + SWA |
| DFlash2 shared-`fc` (LFM3) | `LiquidAI/LFM3-1.7B-GGUF @ cd0c74c575b5c416f3011b5b4c298077f26ca8c2` + `LiquidAI/LFM3-1.7B-DFlash2-GGUF @ d061c25fbbc1c516a1e0ff077e0195bf860d2277` | `Q4_K_M` + `DFlash2-Q4_K_M` | `1.22 GiB` | Same `enc.output_norm.weight` + `mask_token_id` |
| EAGLE-3 (T4 fast pair) | `Qwen/Qwen3-8B-GGUF @ 7c41481f57cb95916b40956ab2f0b139b296d974` + `williamliao/Qwen3-8B-EAGLE3-Speculator-GGUF @ 44480ff4ea6330788818f7f5fc9a69b326dc4c06` | `Q4_K_M` + `eagle3-F16` | `6.59 GiB` | Check/fix `ROPE_TYPE_NORM` vs `NEOX` in `zwaan_spec_steps.cpp` |
| Gemma 4 Assistant | `unsloth/gemma-4-E2B-it-GGUF @ 0314792d7f1f7e229411f620751375812bb9faf2` + `AtomicChat/gemma-4-E2B-it-assistant-GGUF @ c540008a0f33650558acdc87c823f7d1591191e3` | `Q4_K_M` + `assistant.Q4_K_M` | `2.96 GiB` | 6 tensor/head_dim/shared-KV fixes above |

**S0-D / S2 Schema & Registry Deltas (not edited in S0):**
1. Fix `"enc_output_norm.weight"` -> `"enc.output_norm.weight"` in `zwaan_spec_dflash2.cpp:167,208,382` and `zwaan_spec_runner.cpp:459` (keep fallback alias only if legacy synthetic tests require it).
2. Add `mask_token_id`, `sliding_window`, `causal`, and `rope_sections` handling in `DFlash2Drafter`; optionally implement `ctx_mix` branch (`blk.{i}.{ctx_mix,ctx_norm,attn_k_ctx,attn_v_ctx,attn_k_ctx_norm}.weight`) for Inkling2 DSpark.
3. Align `SpecDraftRunner` tensor names to `llama-arch.cpp` (`nextn.{pre,post}_projection`, `post_attention_norm`, `post_ffw_norm`, top-level `rope_freqs.weight`), per-layer `head_dim_swa`/`head_dim`, and target shared-KV borrowing for `gemma4-assistant`.
4. Registry (`compatibility-registry.json`, S2 refresh): record `gemma4-assistant` alias note (confirm `gemma4_mtp` absent upstream), `dflash2` `enc.output_norm.weight` / `ctx_mix` primitive note, and UD3.5 `IQ3_XXS/IQ3_S` real-model verification status once S1 runs.
