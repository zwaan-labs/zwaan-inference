# Phase 2 — Track 1A Live SM75 Verification & Bug #2 `first_div` Trace (Colab Tesla T4 SM75)

- **Environment:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`, `zero_competitor_claims: true`)
- **Note:** `100 tok/s` is a research target only; native and speculative metrics remain strictly separated.
- **Base integrated commit:** `481708487ebcc1d56832d836ec01aebfc78cfea2` (Track 1A `af980fc` + Track 1B `4817084`, engine tree `6af73c9e9db6eb9b5dd6fbc506ef64aacfd554aa`)
- **Hardware:** Tesla T4 (SM 7.5, 15360 MiB), Intel Xeon @ 2.00 GHz (8 vCPU, AVX-512F/BW/VL, no VNNI), 50.99 GiB RAM (see `hw_fingerprint.json`)

## Runs, CU Accounting & Termination

| Run ID | Session | Runner SHA | Outcome | `cu_before -> cu_after` | Delta | `session_terminated` |
|---|---|---|---|---|---|---|
| `task-1315` | `zwaan-z10f-phase-d-spec-v2-sm75` | `055d690ef22d37af84f6e68b51f136400be6890d` | `TIMEOUT_EXPIRED_150S` on cold `ablation_gpu_base` (`0` rows; raw logs in `attempt1-task1315/`) | `995.62 -> 995.29` | **`0.33 CU`** | `true` |
| `task-1347` | `zwaan-z10f-phase-d-spec-v2r-sm75` | `903fc6f1a38f73a514e7767d063536861fc6a4c3` | **`TIMEOUT`** at `max_wait_s=900` (`51` streamed JSONL rows captured: full `caps_probe` + `dflash2_force` + full `matrix` + `3/4` `first_div`; `ablation_groups` not reached) | `995.29 -> 994.79` | **`0.50 CU`** | `true` |

- **Total Phase 2 spend:** `0.33 + 0.50 = 0.83 CU` (within `<= 0.85 CU` approved cap) | **Delayed settle:** `0.00 CU`
- **Cumulative F1 delta:** `9.03 + 0.83 = 9.86 CU` | **Final balance:** `994.79 CU`
- **Live post-run verification (`2026-12-28T23:02+03:00`):** `No active sessions found on server.`, `Active assignments: 0`, `Usage rate: 0.00/hr`

## 1. Track 1A (`af980fc`) Live SM75 Verification

- Model: `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` + companion `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf @ b068eecc` (`240357440 B`, sha256 `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca`)
- **`model_load_done`: `23090 ms` | `ctx_done`: `38588 ms`** (`fa=1, tb=8`)
- **Bug #1 (`probe == load`) FIXED:**
  - `caps` (`null_draft`, `rc=0, count=2`): `ngram` (`admitted=true`), `native_mtp` (`admitted=true`).
  - `caps` (`dflash_companion`, `rc=0, count=3`): `ngram` (`admitted=true`), `native_mtp` (`admitted=true`), **`dflash2` `admitted=false`, `reject_reason="missing DFlash2 tensor: enc_output_norm.weight"`** (exact match to `dflash2_force` `rc=1, err="missing DFlash2 tensor: enc_output_norm.weight"`).
  - *(Note: the actual `unsloth` companion file triggered `"missing DFlash2 tensor: enc_output_norm.weight"` rather than `"dflash2_ctx_mix_unsupported"`, indicating it does not match the `ctx_mix`-without-`fc.weight` guard branch; probe and load now agree verbatim.)*
- **`AUTO` resilience verified (`15/15 rc=0`):** Passing `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` to `adaptive_auto` no longer fails session creation — it skipped the incompatible companion cleanly, warmed up `native_baseline_tok_s` (`14.82–17.64 tok/s`), and ran `ngram` (`active_method=1, active_k=2`).
- **`save_recurrent_snapshot` `xfer_us` timing EXPOSED (explains prior `~3.1 s` overhead!):**
  - `adaptive_auto` (`ngram, k=2`): **`672–946 ms`** (when proposals > 0)
  - `ngram_force` (`k=4`): **`399–803 ms`**
  - **`native_mtp_force` (`k=4`): `2120–2714 ms`!** (Snapshot saving alone accounts for ~`2.1–2.7 s` of `native_mtp_force`'s `5.86–13.58 s` total!)
- **Open Track 1A gap:** Despite `native_baseline_tok_s = 14.82–15.60` and speculative `committed_tok_s = 4.95–6.88`, `adaptive_auto` emitted **`fallback_events=0, method_switches=0`** across all `5×3` runs (`32` tokens), showing regression fallback did not trip within the 32-token horizon (except `natural_language`, where `0/0` proposals kept it at `13.38 tok/s` native speed).

## 2. Full Matrix (`51` JSONL rows, `n_seq_max=1, max_new=32, repeats=3, swap=0`)

| Workload | Arm | `rc=0` | Exact vs `native_off` | `method/k` | Committed `tok/s` mean (reps) | `native_base` mean | `acc/prop` | `xfer ms` (reps) | `verify ms` (reps) | `rollback ms` (reps) | `total ms` (reps) | `fb/sw` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `code` | `native_off` | `3/3` | `3/3` | `0/0` | `7.46` (`0.19, 11.51, 10.67`) | `12.39` | `0/0` | `0, 0, 0` | `29400, 1827, 1930` | `0, 0, 0` | `167129, 2780, 2999` | `0/0` |
| `code` | `adaptive_auto` | `3/3` | `3/3` | `1/2` | `4.95` (`1.39, 6.37, 7.09`) | `14.82` | `4/11` | `810, 799, 805` | `4452, 2180, 2072` | `16769, 721, 697` | `22973, 5027, 4515` | `0/0` |
| `repetitive_text` | `native_off` | `3/3` | `3/3` | `0/0` | `10.51` (`3.28, 14.20, 14.04`) | `14.14` | `0/0` | `0, 0, 0` | `5054, 1843, 1878` | `0, 0, 0` | `9749, 2254, 2279` | `0/0` |
| `repetitive_text` | `adaptive_auto` | `3/3` | `3/3` | `1/2` | `5.38` (`4.62, 5.58, 5.95`) | `15.09` | `0/13` | `944, 946, 933` | `3818, 3078, 2431` | `1212, 1275, 1173` | `6929, 5738, 5375` | `0/0` |
| `natural_language` | `native_off` | `3/3` | `3/3` | `0/0` | `9.28` (`2.21, 13.36, 12.27`) | `13.38` | `0/0` | `0, 0, 0` | `6544, 1815, 1936` | `0, 0, 0` | `14445, 2396, 2609` | `0/0` |
| `natural_language` | `adaptive_auto` | `3/3` | `3/3` | `1/2` | `13.38` (`13.02, 13.66, 13.47`) | `17.64` | `0/0` | `0, 0, 0` | `1813, 1776, 1780` | `0, 0, 0` | `2458, 2343, 2376` | `0/0` |
| `natural_language` | `ngram_force` | `3/3` | **`0/3`** | `1/4` | `7.40` (`4.53, 8.77, 8.91`) | `14.58` | `2/12` | `405, 399, 404` | `5455, 2089, 2052` | `625, 558, 564` | `7065, 3649, 3590` | `0/0` |
| `natural_language` | `native_mtp_force` | `3/3` | **`0/3`** | `2/4` | `3.21` (`2.36, 3.86, 3.42`) | `12.12` | `10/20` | **`2714, 2670, 2681`** | `4845, 2387, 3520` | `1798, 1723, 1735` | `13579, 8299, 9365` | `0/0` |
| `reasoning` | `native_off` | `3/3` | `3/3` | `0/0` | `10.27` (`5.40, 12.73, 12.67`) | `14.72` | `0/0` | `0, 0, 0` | `3225, 1846, 1891` | `0, 0, 0` | `5921, 2514, 2525` | `0/0` |
| `reasoning` | `adaptive_auto` | `3/3` | `3/3` | `1/2` | `6.88` (`6.79, 7.80, 6.05`) | `15.60` | `2/10` | `672, 684, 673` | `2315, 2108, 3283` | `659, 668, 680` | `4713, 4102, 5293` | `0/0` |
| `editing` | `native_off` | `3/3` | `3/3` | `0/0` | `10.34` (`6.28, 12.27, 12.48`) | `15.34` | `0/0` | `0, 0, 0` | `3021, 1871, 1878` | `0, 0, 0` | `5099, 2608, 2564` | `0/0` |
| `editing` | `adaptive_auto` | `3/3` | **`0/3`** | `1/2` | `6.83` (`6.51, 7.53, 6.44`) | `15.51` | `4/12` | `803, 814, 813` | `2389, 2047, 2752` | `658, 666, 694` | `4913, 4249, 4972` | `0/0` |
| `editing` | `ngram_force` | `3/3` | **`0/3`** | `1/4` | `6.19` (`6.46, 5.36, 6.74`) | `15.56` | `6/24` | `802, 803, 802` | `2585, 2821, 2244` | `873, 1624, 918` | `4954, 5968, 4749` | `0/0` |
| `editing` | `native_mtp_force` | `3/3` | **`0/3`** | `2/4` | `4.92` (`4.61, 5.46, 4.71`) | `11.74` | `14/16` | **`2128, 2120, 2139`** | `2918, 2013, 2795` | `347, 347, 355` | `6948, 5860, 6796` | `0/0` |

## 3. Bug #2 `first_div` Trace (SM75 Real `Qwen4-35B-A3B`)

- `natural_language` **`k=1` (`blen=2`): `pos: null`** — **zero divergences across all 31 steps!**
- `natural_language` **`k=4` (`blen=5`, `draft=[21, 18295, 21966, 13]`): `pos=1`**, `ref_tok=13 (16.795803)` vs **`got_tok=15 (17.014065)`**, `top1_margin=0.218262` (zero prior rollbacks!).
- `editing` **`k=1` (`blen=1, draft_len=0`!): `pos=29`**, `ref_tok=39752 (15.620088)` vs **`got_tok=12996 (16.974693)`**, `top1_margin=0.423176` — AND `adaptive_auto` (`k=2`) gave `37201` at `pos=29`!
  - **Key verdict:** Divergence on `editing` happens even with **`draft_len=0` (`prefill + eval_batch(1)`)** vs incremental `native_off` decode, proving sensitivity to prefill/batching numerical differences (amplified across 40 layers of discrete MoE top-`k`(8) routing) rather than strictly `L=5` or rollback. `natural_language` `L=5` remains open for the `ablation_groups` matrix (`repack=0`, `oo=0`, `fa=0`, `CPU ngl=0`) if a follow-up budget is authorized (`task-1347` hit `max_wait_s=900` right before `ablation_groups`, with `code native_off rep0` taking `167.1s` cold page-in).
- Exact matrix token diffs: `natural_language`: `adaptive_auto` exact, `ngram_force` `first_mm=1 (13 vs 15)`, `native_mtp_force` `first_mm=16 (15339 vs 1902)`; `editing`: `adaptive_auto` `first_mm=29 (39752 vs 37201)`, `ngram_force` `first_mm=27 (198 vs 271)`, `native_mtp_force` `first_mm=31 (1992 vs 26532)`.

## Artifacts

- `phase_d_spec_v2_rows.jsonl` (`51` lines) | `phase_d_spec_v2_result.json` | `cu_accounting.json` | `host_outcome.json` | `closure_hb.json` | `hw_fingerprint.json` | `build_fingerprints.json` | `c0_result.json` | `src_meta.json` | `phase_d_spec_v2.log` | `worker.log` | `spec_v2_stderr.log` | `attempt1-task1315/*` | `SUMMARY.md`
