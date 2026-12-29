# Wave 3B-R3 Native — Colab Tesla T4 SM75 (`8045408`)

- **Environment:** `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`, `zero_competitor_claims: true`).
- **Immutability:** `closure-wave3b-r2/` (`19c5c31e`) and `closure-wave3b-r2-tail/` (`9c1b119a`) are untouched.
- **Commits:** runner `f80523410b9d23af828f21ece512b5f1e0d501af`, integrated base `80454085e64d343e62c26d675696aabead95a290`, engine tree `0e9e73e7669edd8a636a08e48ca6858b13652c39`, unmodified GGML `1579b02545274244eb159d204218d8dfab37baf0`.
- **Hardware:** `Tesla T4` (CC `7.5`, `15360 MiB` VRAM, `14913 MiB` free, driver `580.82.07`), `52214 MiB` RAM, `235.57 GiB` free disk.
- **Run / Teardown / CU:** `task-1129` (`22m45s`, `zwaan-z10f-qwen4-r3-sm75`), `outcome=PASS`, `session_terminated: true`, `Active assignments: 0`, `Usage rate: 0.00/hr`, `997.75 -> 997.13 = 0.62 CU` (cumulative F1 spend: `7.52 CU`).
- **Model:** `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` (`UD-Q4_K_M`, 2 shards, `32.77 GiB`). `100 tok/s` is a research target only.

## 3a. Correctness Retests

- **`modernbert`:** CPU `LOAD_FAIL` / GPU `LOAD_FAIL` — progressed `nl=0 -> nl=22`, still missing `nf=0, nh=0, hkv=0, hd=0` (`bert: invalid encoder metadata dimensions (nl=22, ne=768, nf=0, nh=0, hkv=0, hd=0, nv=50368, nt=181, t=[tokenizer.merges,token_embd.weight,embd_ln.weight,final_norm.weight,enc.0.ln2.weight,enc.0.attn.q.weight,enc.0.attn.k.weight,enc.0.attn.v.weight])`).
- **`olmoe_q40` (`K==1`):** **`OK`** — `ec_active=1`, `ec_groups=1`, `ec_cap=256`, `ec_res=235`, `ec_arena_mib=864`, `ec_hr=0.4010` (vs R2 `0.1603`), `b_hr=0.4010`, `amort=6.77x`, `ev_alloc=420`, `budget=4 (adaptive)`, `free_post=13555.8 MiB`, `swap_d=0`, `dec=7.14`, `ttft=94620.7 ms` (first-touch disk read).

## 3b. `ec_slots` Sweep (`off`, `0` auto, `1024`, `2048`; `ctx=512, pp=64, gen=32`, single-trial)

- **Selected for Stage 1:** **`ec_slots=2048`** — `fallback_auto_regressed (d0=9.83 < 0.85*17.54)`.
- **Trunk check:** `passed=True` (`n_layers=40`, `offloaded_layers=40`, `active_cpu_experts_no_cache=320.0`).

| `ec_slots` | `cap` | `res` | `fill` | `ev_alloc` | `init_ev_ms` | `post_free` | `smi_min` | `ec_hr` / `b_hr` | `amort` | `promo_B` / `ms` | `budget` | `sd_tot_ms` | `dec` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| `off` | — | — | — | — | — | — | 11990 | 0.0000 / — | — | — / — | — (None) | — | **15.56** |
| `0` | 5238 | 1183 | 0.226 | 2091 | 20.87 | 2237.8 | 2152 | 0.5571 / 0.5328 | 9.52x | 1,092,616,192 / 591.3 | 20 (adaptive) | 3110.9 | **9.83** |
| `1024` | 1024 | 927 | 0.905 | 1801 | 15.45 | 10145.8 | 10060 | 0.6108 / 0.5925 | 11.13x | 1,039,368,192 / 452.4 | 11 (adaptive) | 2487.4 | **12.26** |
| `2048` | 2048 | 1140 | 0.557 | 2032 | 17.41 | 8223.8 | 8138 | 0.5545 / 0.5301 | 10.25x | 1,009,844,224 / 305.4 | 12 (adaptive) | 1728.0 | **17.54** |

- **Key findings:** Lazy events cut `ec_slots=0` allocations from eager `12,014` -> **`2,091`** (`20.87 ms`), and headroom scaling raised `smi_min` from `708` -> **`2,152 MiB`** (`post_free=2,237.8 MiB`). `ec_owner_violations=0` on all arms. However, adaptive promo burst (`budget=11–20`, `promo_bytes=1.01–1.09 GB`, `promo_dma_ms=305–591 ms`) slowed `ec_slots=0` (`9.83 tok/s`) and `1024` (`12.26 tok/s`) relative to `2048` (`17.54 tok/s`), triggering fallback to `2048` (note: in `2048` single-trial, `g2` had `res=0` while `g0`/`g1` filled first).

## 3c. Stage 1 Matched Native `Qwen4-35B-A3B UD-Q4_K_M` (`ec_slots=2048`, `swap_d=0`, `owner_violations=0` ALL)

| `ctx`/`pp` | Kind | Phases | Trial Dec (tok/s) | Mean Dec / PP | `ec_hr` / `b_hr` (last) | `amort` | `res` / `ev` | `hs_tot_ms` (hits/miss) | `llama oo=0` Dec / PP / Exact | `llama oo=1` Dec / PP / Exact |
|---|---|---|---|---|---|---:|---|---|---|---|
| `512/64` | cold | `cold_start` | `13.99` | 13.99 / 35.14 | 0.2542 / 0.2425 | 4.17x | 605 / 1037 | 2174.6 (591/1215) | — | — |
| `512/64` | warm | `warm_up,steady_state,steady_state` | `18.32/6.93/23.31` | 16.19 / 49.54 | 0.8900 / 0.8809 | 29.31x | 1881 / 3555 | 1289.2 (1239/513) | 13.08/6.90/`False` (pre=0) | 12.26/0.69/`False` (pre=6) |
| `2048/256` | cold | `cold_start` | `10.88` | 10.88 / 23.98 | 0.2611 / 0.2491 | 4.74x | 548 / 959 | 2806.2 (571/1201) | — | — |
| `2048/256` | warm | `warm_up,steady_state,steady_state` | `15.16/23.74/13.78` | 17.56 / 60.76 | 0.6667 / 0.6540 | 14.39x | 1851 / 3483 | 2207.3 (1210/993) | 12.70/48.30/`False` (pre=0) | 13.91/84.83/`False` (pre=2) |
| `8192/512` | cold | `cold_start` | `13.67` | 13.67 / 34.68 | 0.3512 / 0.3348 | 6.66x | 522 / 950 | 2224.6 (694/1110) | — | — |
| `8192/512` | warm | `warm_up,steady_state,steady_state` | `18.87/23.04/25.50` | 22.47 / 71.43 | 0.9614 / 0.9589 | 45.49x | 1627 / 3046 | 1175.2 (1240/217) | 13.13/62.71/`True` (pre=32) | 14.43/145.15/`False` (pre=1) |

- **Highlight (strictly measured T4 SM75 result):** At `ctx=8192/pp=512`, warm trials ramped `18.87 -> 23.04 ->` **`25.50 tok/s`** (mean **`22.47 tok/s`**, `ec_hr=0.9614`, `b_hr=0.9589`, `amort=45.49x`) with **`32/32` exact greedy parity vs `llama.cpp --cpu-moe --op-offload 0`** (`13.135 tok/s`).

## 3d. Stage 2 Option B Recurrent `zwaan_spec_ngram_*` (`n_seq_max=1`, `max_new=32`, Separate from Stage 1)

- **Status:** **`PARTIAL`** (`rc=1`, **`4/4 rc=0`**, `all_greedy_exact=False`). `796cd8f` eliminated Wave 3B-R2 tail's `rc=8` on real `SampledFingerprint` `Qwen4-35B-A3B`.

| Workload | Native (`enabled=false`) | Speculative (`enabled=true`) | `acc` / `props` (`rate`) | `verify`/`rb` | `verify_ms` | `exact` | Δ E2E `tok/s` |
|---|---|---|---|---|---:|---|---:|
| `code` | `rc=0`, `5.139` (`80c53df98a1edf8d`) | `rc=0`, `1.302` (`80c53df98a1edf8d`) | 5/22 (`0.227`) | 6/6 | 1197.7 | `True` | -74.7% |
| `repetitive_text` | `rc=0`, `9.496` (`3c63538a7c41010e`) | `rc=0`, `4.529` (`3c63538a7c41010e`) | 0/24 (`0.000`) | 8/8 | 2561.8 | `True` | -52.3% |
| `natural_language` | `rc=0`, `7.177` (`b07ed6cf1792ae18`) | `rc=0`, `6.705` (`2cef790a84454f77`) | 2/12 (`0.167`) | 3/3 | 610.0 | `False` | -6.6% |
| `reasoning` | `rc=0`, `6.917` (`9a397bb829772505`) | `rc=0`, `6.318` (`9a397bb829772505`) | 3/21 (`0.143`) | 6/5 | 1045.8 | `True` | -8.7% |

- **Honest findings:** (1) `natural_language` diverged at `idx=1` (`[16, 13, ...]` vs `[16, 15, ...]`, unchecked root cause — likely host-bounce/verify-batch near-tie or state nuance). (2) Speculative N-gram was slower than native on all 4 workloads (`-6.6%` to `-74.7%`), validating default-OFF cost gating.

## Artifacts

- `qwen4_t4_r3_native_result.json`, `host_outcome.json`, `cu_accounting.json`, `c0_result.json`, `hw_fingerprint.json`, `build_fingerprints.json`, `closure_done.json`, `closure_hb.json`, `src_meta.json`, `qwen4_t4_r3_native.log`, `worker.log`.
