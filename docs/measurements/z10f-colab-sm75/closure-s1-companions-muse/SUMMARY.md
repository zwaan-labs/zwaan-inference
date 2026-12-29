# S1 Batch 1 — Real Companion Drafters & `Muse-Glimmer-1.5-30B` (Colab Tesla T4 SM75)

- **Environment:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`, `zero_competitor_claims: true`)
- **Note:** `100 tok/s` is a research target only; native and speculative metrics remain strictly separated.
- **Engine tree SHA:** `06be1afbdddd652fe6c74100d9d43dda8887723a` (ALL 14 S0+S0-E commits integrated, unmodified GGML `1579b02`)
- **Hardware:** Tesla T4 (SM 7.5, 15360 MiB), Intel Xeon @ 2.00 GHz (8 vCPU, AVX-512F/BW/VL), 50.99 GiB RAM

## CU Accounting & Termination

| Run ID | Mode | Session | Runner SHA | Outcome | `cu_before -> cu_after` | Delta | `session_terminated` |
|---|---|---|---|---|---|---|---|
| `task-1440` | `companions_real` | `zwaan-z10f-s1-comp-sm75` | `715e9d03712f5cc024c744ef779956e540a27b6b` | **`PASS`** (`280` JSONL rows) | `994.79 -> 994.12` | **`0.67 CU`** | `true` |
| `task-1455` | `muse_glimmer` (attempt 1) | `zwaan-z10f-s1-muse-sm75` | `715e9d03712f5cc024c744ef779956e540a27b6b` | `HEARTBEAT_STALL` (`>480s` inside `llama.cpp` build at `93%`; preserved in `muse/attempt1-task1455/`) | `994.12 -> 993.83` | **`0.29 CU`** | `true` |
| `task-1474` | `muse_glimmer` (retry) | `zwaan-z10f-s1-muse-r2-sm75` | `f1fab686c72745c247b4cff0dc5a7dbb82ece278` | **`PASS`** (`7` JSONL rows: `1` caps + `2` phase_mark + `4` run, + matched `llama.cpp`) | `993.83 -> 993.40` | **`0.43 CU`** | `true` |

- **Batch 1 total spend:** `0.67 + 0.29 + 0.43 = 1.39 CU` (within **`<= 2.50 CU`** cap) | **Delayed settle:** `0.00 CU`
- **Cumulative F1 delta:** `9.86 + 1.39 = 11.25 CU` | **Final balance:** `993.40 CU`
- **Live post-run check (`2026-12-29T12:09+03:00`):** `No active sessions found on server.`, `Active assignments: 0`, `Usage rate: 0.00/hr`

## 1. Computed SHA-256 Backfill (All Size Matches `true`)

| Artifact | Repo @ Pinned Rev | Bytes | SHA-256 |
|---|---|---|---|
| `LFM3-1.7B-Q4_K_M.gguf` | `LiquidAI/LFM3-1.7B-GGUF @ cd0c74c5` | `1099627808` | `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4` |
| `LFM3-1.7B-DFlash2-Q4_K_M.gguf` | `LiquidAI/LFM3-1.7B-DFlash2-GGUF @ d061c25f` | `206208736` | `1cc8d1243dbf03d7c3e11e29293f809db664dc3f54724a3561e2c30373569204` |
| `Qwen3-8B-Q4_K_M.gguf` | `Qwen/Qwen3-8B-GGUF @ 7c41481f` | `5027783488` | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| `Qwen3-8B-speculator.eagle3-F16.gguf` | `williamliao/Qwen3-8B-EAGLE3-Speculator-GGUF @ 44480ff4` | `2049930400` | `d6cf1f3cf29e9cd72c02fb11f989f5192f2b24e142741fdc2de8cd590140f2f2` |
| `gemma-4-E2B-it-Q4_K_M.gguf` | `unsloth/gemma-4-E2B-it-GGUF @ 0314792d` | `3106738272` | `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8` |
| `gemma-4-E2B-it-assistant.Q4_K_M.gguf` | `AtomicChat/gemma-4-E2B-it-assistant-GGUF @ c540008a` | `76788832` | `033e776be4bfc7e5687b1d318f5d53548d824f23a2adcde28fe34a00f8fda6c3` |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` | `unsloth/Muse-Glimmer-1.5-30B-GGUF @ 3fd47b68` | `13124419872` | `918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1` |

## 2. `companions_real` Results (`5` workloads × `3` reps, `max_new=64`, `swap=0` all rows)

*(Each target lacks embedded MTP; `native_mtp_force` failed closed cleanly `rc=5` as expected. Note: under runner `715e9d0`, `companions/s1_result.json` recorded top-level `status: "PASS"` despite `gemma4_e2b_assistant` `TARGET_LOAD_FAIL` (`rc=1`, preserved in `load_fail` rows); this status-classification bug is fixed in the subsequent harness commit.)*

| Pair | `ZWAAN_DRAFT_NGL` | `probe == load` | Arm | `rc=0` / Exact | `active_method` | Committed `tok/s` mean | `native_base` mean | `acc/prop` (`%`) | Avg `d/v/r/x ms` | `fb/sw` | Proc Peak RSS MiB* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `lfm3_dflash2` | `0` (CPU) | **PASS** (`dflash2` admitted) | `native_off` | `15/15` / `15/15` | `[0]` | `113.01` | `126.27` | `0/0` (`0.0%`) | `0.0 / 2841.2 / 0.0 / 0.0` | `0/0` | `1633.7` |
| `lfm3_dflash2` | `0` (CPU) | PASS | `ngram_force` | `15/15` / `15/15` | `[1]` | **`184.07`** (`+62.9%`) | `97.70` | `435/600` (`72.5%`) | `0.0 / 412.9 / 36.2 / 0.7` | `0/0` | `1633.7` |
| `lfm3_dflash2` | `0` (CPU) | PASS | `companion_force` | `15/15` / `15/15` | `[5]` | `8.10` | `83.22` | **`0/3630` (`0.0%`)** | `5788.7 / 1369.8 / 711.6 / 5.8` | `0/0` | `1633.7` |
| `lfm3_dflash2` | `0` (CPU) | PASS | `adaptive_auto` | `15/15` / `15/15` | `[0, 1]` | `105.52` | `119.50` | `281/395` (`71.1%`) | `126.8 / 410.5 / 38.2 / 0.9` | **`6/4`** | `1633.7` |
| `lfm3_dflash2` | `99` (GPU) | **PASS** (`dflash2` admitted) | `native_off` | `15/15` / `15/15` | `[0]` | `108.73` | `115.32` | `0/0` (`0.0%`) | `0.0 / 551.2 / 0.0 / 0.0` | `0/0` | `833.5` |
| `lfm3_dflash2` | `99` (GPU) | PASS | `ngram_force` | `15/15` / `15/15` | `[1]` | **`177.15`** (`+62.9%`) | `89.39` | `435/600` (`72.5%`) | `0.0 / 366.8 / 40.2 / 0.7` | `0/0` | `833.5` |
| `lfm3_dflash2` | `99` (GPU) | PASS | `companion_force` | `15/15` / `15/15` | `[5]` | `25.45` | `134.68` | **`3/3618` (`0.1%`)** | `1273.7 / 746.5 / 463.4 / 4.1` | `0/0` | `833.5` |
| `lfm3_dflash2` | `99` (GPU) | PASS | `adaptive_auto` | `15/15` / `15/15` | `[1]` | **`130.36`** (`+19.9%`) | `117.48` | `339/462` (`73.4%`) | `37.0 / 399.1 / 42.9 / 1.1` | `0/0` | `833.5` |
| `qwen3_8b_eagle3` | `0` (CPU) | **PASS** (`eagle3` admitted) | `native_off` | `15/15` / `15/15` | `[0]` | `24.92` | `27.12` | `0/0` (`0.0%`) | `0.0 / 3485.3 / 0.0 / 0.0` | `0/0` | `4761.3` |
| `qwen3_8b_eagle3` | `0` (CPU) | PASS | `ngram_force` | `15/15` / `15/15` | `[1]` | **`37.77`** (`+51.6%`) | `28.34` | `345/504` (`68.5%`) | `0.1 / 1722.3 / 0.0 / 0.0` | `0/0` | `4761.3` |
| `qwen3_8b_eagle3` | `0` (CPU) | PASS | `companion_force` | `15/15` / `15/15` | `[3]` | `8.56` | `28.91` | **`267/2610` (`10.2%`)** | `3415.0 / 3455.2 / 0.4 / 0.0` | `0/0` | `4761.3` |
| `qwen3_8b_eagle3` | `0` (CPU) | PASS | `adaptive_auto` | `15/15` / `15/15` | `[1]` | `24.27` | `41.95` | `270/378` (`71.4%`) | `48.2 / 1162.8 / 0.1 / 0.0` | `0/0` | `4761.3` |
| `qwen3_8b_eagle3` | `99` (GPU) | **PASS** (`eagle3` admitted) | `native_off` | `15/15` / `15/15` | `[0]` | `26.80` | `27.41` | `0/0` (`0.0%`) | `0.0 / 2286.2 / 0.0 / 0.0` | `0/0` | `2636.0` |
| `qwen3_8b_eagle3` | `99` (GPU) | PASS | `ngram_force` | `15/15` / `15/15` | `[1]` | **`39.96`** (`+49.1%`) | `29.18` | `345/504` (`68.5%`) | `0.1 / 1715.0 / 0.0 / 0.0` | `0/0` | `2636.0` |
| `qwen3_8b_eagle3` | `99` (GPU) | PASS | `companion_force` | `15/15` / `15/15` | `[3]` | `17.39` | `23.19` | **`267/2610` (`10.2%`)** | `709.7 / 2713.4 / 0.3 / 0.0` | `0/0` | `2636.0` |
| `qwen3_8b_eagle3` | `99` (GPU) | PASS | `adaptive_auto` | `15/15` / `15/15` | `[1]` | **`31.53`** (`+17.6%`) | `29.85` | `270/378` (`71.4%`) | `10.0 / 1760.7 / 0.0 / 0.0` | `0/0` | `2636.0` |
| `gemma4_e2b_assistant` | `0` & `99` | **`TARGET_LOAD_FAIL`** | n/a | `0` | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

*\*`Proc Peak RSS MiB` reports the monotonic process-level peak RSS for the `(pair, ZWAAN_DRAFT_NGL)` process rather than isolated per-arm RSS. Pre-draft native-only peaks from raw `s1_rows.jsonl`: `lfm3_dflash2` `1235.3 MiB` (`ngl=0`) / `605.3 MiB` (`ngl=99`), `qwen3_8b_eagle3` `813.4 MiB` (`ngl=0`) / `686.5 MiB` (`ngl=99`).*

- **Option A (`ZWAAN_DRAFT_NGL=0` vs `99`) PROVEN LIVE on CUDA:** `lfm3_dflash2` `draft_us` `5788.7 -> 1273.7 ms` (`4.5×`, RSS `1633.7 -> 833.5 MiB`); `qwen3_8b_eagle3` `draft_us` `3415.0 -> 709.7 ms` (`4.8×`, RSS `4761.3 -> 2636.0 MiB`).
- **Live `AdaptiveSpecController` fallback & switching PROVEN:** `lfm3_dflash2` `draft_ngl=0` fired **`fallback_events=6, method_switches=4`** (recovered from slow CPU DFlash2 to `ngram`/`native`, `100%` bit-exact).

## 3. `muse_glimmer` Results (`unsloth/Muse-Glimmer-1.5-30B-GGUF @ 3fd47b68`, `UD-IQ3_XXS`)

- **Native vs `llama.cpp 1579b02` (`ctx=512, pp=64, gen=32, ngl=99, op_offload=0`):**
  - **`greedy_exact_vs_llama: true` (`matched_prefix_len: 32/32`, `first_mismatch_idx: null`, `prompts_match: true`)!**
  - **Prefill:** Zwaan **`225.491 tok/s`** (`ttft=283.825 ms`) vs `llama.cpp` `101.2 tok/s` (`ttft=632.412 ms`) -> **`+122.8%`** (`2.23×`)
  - **Decode:** Zwaan `8.7150 tok/s` (`itl_p50=114.655 ms, p95=117.319 ms`) vs `llama.cpp` `9.024 tok/s` (`-3.4%`)
  - **Memory / load:** `n_layers=52, n_embd=6656, vocab=202048, using_fa=1, paged_kv=1, gpu_alloc=11782.5 MiB, vram_delta=11958 MiB, rss=936.08 MiB, swap_delta=0, load_ms=3553.35 ms`.
- **`pre="inkling2"` tokenization & v2 spec sanity (`natural_language, max_new=64, swap=0`):** `native_off` (`8.383 tok/s`), `ngram_force` (`8.526 tok/s, 1/8 acc, rb=16 us`), and `adaptive_auto` (`8.397 tok/s, 1/4 acc, rb=6 us`) all produced **identical `tokens_fnv1a: 86f3abcbfe4bcd2c`**.

## Concrete Bugs Found (Engine Follow-Up)

1. **`lfm3_dflash2` near-zero acceptance (`0/3630` CPU, `3/3618` GPU = `0.0–0.1%`):** loads & rolls back `100%` bit-exact, but draft predictions mismatch target (verify `DFlash2` `target_feature`/`mask_token_id`/`rope`/attention semantics on real `LFM3-1.7B-DFlash2`).
2. **`qwen3_8b_eagle3` low acceptance (`267/2610 = 10.2%`, identical CPU & GPU):** `zwaan_spec_steps.cpp:63-70` already uses `GGML_ROPE_TYPE_NORMAL` (fixed in `53a67a5`), so RoPE type is not the cause; S2 must investigate token/hidden alignment (`(embd(t_j), g_j) -> t_{j+1}`), `fc` concat order, `eagle3.target_layers` indexing, `d2t` remap, `norm_before_residual`/`hidden_norm` placement, and accepted-token KV advancement.
3. **`gemma-4-E2B-it` target `LOAD_FAIL`:** `"architecture validation failed: invalid or missing gemma4.feed_forward_length"` blocked live `gemma4-assistant` testing (real checkpoint schema mismatch).

## Artifacts

- `cu_accounting.json` | `companions/*` | `muse/*` | `muse/attempt1-task1455/*` | `SUMMARY.md`
